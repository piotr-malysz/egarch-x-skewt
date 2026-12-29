"""Risk limits for single markets and the risk of a book, as seen from the last close.

A bad day is the average of the worst 2.5 % of days (expected shortfall 97.5 %)."""
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from . import events
from .config import ALPHA, HORIZON, NORMAL_ES, SIDES
from .data import MARKETS, build_data, last_volatility, series_data
from .models import BOOK_MODEL, CALENDAR, MARKET_MODEL, MARKET_MODEL_X, MODELS
from .skewt import skewt_ppf, tail_multiples

AHEAD = 35  # days of reports to look ahead, enough for the next WASDE
PATHS = 50_000
CASH_LEVEL = 0.99
TAIL_DAYS = 2000  # sessions in which the book's own worst days are looked up
MIN_TRADED = 0.7  # a past session counts for the book if at least this share of its markets traded

BOOK = MODELS[BOOK_MODEL]


@dataclass
class MarketState:
    """The next session of one market."""
    session: pd.Timestamp
    sd: float  # volatility of the next session, % a day, with its reports and the days since the last close
    sd_plain: float  # the same without them
    nu: float
    lam: float
    mu: float
    trend: float  # return of the past year over its volatility
    vol60: float
    effects: dict  # ln variance added by each entry of the calendar


def market_state(code, r, ranges=None):
    """Estimates the market model on the whole history; an EGARCH-X where the range of each session is given."""
    d = build_data(r, ranges, code=code)
    m = MODELS[MARKET_MODEL if ranges is None else MARKET_MODEL_X]
    q = m.fit(d, m.start).x
    p = dict(zip(m.params, m.expand(q)))
    effects = {k: p[name] for k, name in zip(events.EFFECTS, CALENDAR)}
    _, s2, nu, lam = m.path(q, d)
    sd = math.sqrt(s2[-1])
    return MarketState(session=events.next_session(d.dates), sd=sd, nu=float(nu[-1]), lam=float(lam[-1]), mu=p["mu"],
                       sd_plain=sd * math.exp(-0.5 * float(d.calendar[-1] @ list(effects.values()))),
                       trend=float(d.trend[-1]), vol60=last_volatility(d.r), effects=effects)


def market_limits(states, budget):
    """What a bad day costs a long and a short position, and the positions that would lose ``budget`` % of capital."""
    rows = {}
    for c, s in states.items():
        es = {side: float(tail_multiples(ALPHA, s.nu, s.lam, sign)[1][0]) * s.sd - sign * s.mu
              for side, sign in SIDES.items()}
        rows[c] = {
            "market": MARKETS[c].name, "trend": s.trend,
            "volatility": s.sd_plain * math.sqrt(252), "60-day volatility": s.vol60 * math.sqrt(252),
            "bad day long": es["long"], "bad day short": es["short"],
            "max long": 100 * budget / es["long"], "max short": 100 * budget / es["short"],
            "max by rule": 100 * budget / (NORMAL_ES * s.vol60),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def coming_reports(states, used, days=AHEAD):
    """Reports of the next weeks by day and market: how much they cut the limit, and how much of it is used then.

    The cut compares the day with an ordinary one at today's volatility. ``used``: % of the limit for the next session.
    """
    rows = []
    for c, s in states.items():
        known = events.reports(c, s.session, s.session + pd.Timedelta(days=days))
        if c in events.PETROLEUM + events.GAS:
            known = known.iloc[:1]  # weekly
        for day, kinds in known.iterrows():
            names = [k for k in known if kinds[k]]
            size = math.exp(0.5 * sum(s.effects[k] for k in names))
            rows.append({"date": day.date(), "report": " + ".join(events.LABELS[k] for k in names), "code": c,
                         "market": MARKETS[c].name, "limit cut %": 100 * (1 - 1 / size),
                         "used then %": used[c] * size * s.sd_plain / s.sd})
    table = pd.DataFrame(rows, columns=["date", "report", "code", "market", "limit cut %", "used then %"])
    return table.sort_values(["date", "report"], kind="stable").set_index("date")


def dates_warning(session):
    """A line for the report when the list of USDA dates does not reach the end of the weeks shown."""
    last = events.usda_reports().index[-1]
    if last > session + pd.Timedelta(days=AHEAD):
        return ""
    return f"\nThe USDA dates end on {last.date()}: add the new ones to {events.USDA_FILE.name}.\n"


def load_book(path):
    """Positions in % of capital by market code, from a CSV with the columns market and position."""
    book = pd.read_csv(path)
    if not {"market", "position"} <= set(book.columns):
        raise ValueError(f"{path} needs the columns market and position")
    book = book.groupby("market")["position"].sum().astype(float)
    unknown = [c for c in book.index if c not in MARKETS]
    if unknown:
        raise ValueError(f"unknown markets {', '.join(unknown)}; known codes: {', '.join(MARKETS)}")
    book = book[book != 0.0]
    if book.empty:
        raise ValueError(f"{path} has no open positions")
    return book


def book_history(returns, book):
    """Daily P&L of today's positions in every past session, % of capital, one column per market."""
    r = returns[list(book.index)]
    r = r[r.notna().sum(axis=1) >= MIN_TRADED * len(book)]
    return 100.0 * (np.exp(r.fillna(0.0) / 100.0) - 1.0) * book / 100.0


def _rescale(q, k):
    """The free parameters of the book model when the P&L is multiplied by ``k``."""
    p = BOOK.expand(q)
    p[BOOK.params.index("mu")] *= k
    p[BOOK.params.index("omega")] *= k * k
    return p[BOOK.free]


def fit_book(x, start=None):
    """GARCH(1,1) with Hansen's skewed t on the P&L history of the book itself; returns the free parameters.

    The P&L is scaled to unit variance for the estimation, so that the size of the book does not matter."""
    k = float(np.std(x))
    return _rescale(BOOK.fit(series_data(x / k), BOOK.start if start is None else _rescale(start, 1 / k)).x, k)


def book_tail(x, q, alpha=ALPHA):
    """VaR and expected shortfall of the next session (positive, % of capital), and the variances up to it."""
    _, s2, nu, lam = BOOK.path(q, series_data(x))
    v, e = tail_multiples(alpha, nu[-1], lam[-1], 1)
    sd, mu = math.sqrt(s2[-1]), BOOK.expand(q)[0]
    return float(v) * sd - mu, float(e[0]) * sd - mu, s2


@njit(cache=True)
def _paths(z, mu, omega, alpha, beta, s2, end, worst):
    for k in range(z.shape[0]):
        h, total, low = s2, 0.0, 0.0
        for t in range(z.shape[1]):
            e = math.sqrt(h) * z[k, t]
            total += mu + e
            low = min(low, total)
            h = omega + alpha * e * e + beta * h
        end[k], worst[k] = total, low


def simulate_book(q, s2_next, horizon=HORIZON, paths=PATHS, seed=0):
    """P&L after ``horizon`` sessions and the worst point on the way, % of capital, positions unchanged."""
    p = dict(zip(BOOK.params, BOOK.expand(q)))
    u = np.random.default_rng(seed).random((paths, horizon))
    end, worst = np.empty(paths), np.empty(paths)
    _paths(skewt_ppf(u, p["nu"], p["lam"]), p["mu"], p["omega"], p["alpha"], p["beta"], s2_next, end, worst)
    return end, worst


def contributions(history, s2, es):
    """Splits the bad day of the book by market, in the proportions of its own worst 2.5 % of days.

    Days are ranked by the P&L over the volatility forecast for that day, so calm and turbulent years count alike."""
    z = history.div(np.sqrt(s2[:-1]), axis=0).iloc[-TAIL_DAYS:]
    worst = z.sum(axis=1).nsmallest(max(int(len(z) * ALPHA), 1)).index
    share = -z.loc[worst].mean()
    return share / share.sum() * es


def book_risk(returns, book):
    """The whole book: bad day by model and by rule, loss after a month, cash for margin calls; then by market."""
    history = book_history(returns, book)
    x = history.sum(axis=1).to_numpy()
    q = fit_book(x)
    _, es, s2 = book_tail(x, q)
    end, worst = simulate_book(q, s2[-1])
    total = {"bad day": es, "bad day by rule": NORMAL_ES * last_volatility(x), "month": -float(np.quantile(end, ALPHA)),
             "cash": -float(np.quantile(worst, 1.0 - CASH_LEVEL))}
    part = contributions(history, s2, es)
    table = pd.DataFrame({"position": book, "part of the bad day": part, "%": 100 * part / es})
    return total, table.sort_values("%", ascending=False)


def down(x, digits):
    """``x`` rounded down: a limit that is printed must be safe to use as it stands."""
    k = 10.0**digits
    return np.floor(np.asarray(x) * k + 1e-9) / k


def room(es, limit, used):
    """How many times today's size all positions together can have, and the market that sets it (None: the book itself).

    The book has a limit and so has every market in it. Both must hold, so the smaller number counts.
    ``used``: % of its own limit that each position uses."""
    tightest = used.idxmax()
    book, market = limit / es, 100.0 / used[tightest]
    return (book, None) if book <= market else (market, tightest)


def report(returns, book, limit, budget, ranges=None):
    """Tables of the limits, the coming reports and the book, and the report as text."""
    ranges = {} if ranges is None else ranges
    states = {c: market_state(c, returns[c], ranges[c] if c in ranges else None) for c in returns}
    table = market_limits(states, budget)
    table["position"] = book.reindex(table.index).fillna(0.0)
    allowed = np.where(table.position >= 0, table["max long"], table["max short"])
    table["used %"] = 100.0 * table.position.abs() / allowed
    coming = coming_reports(states, table["used %"])
    total, parts = book_risk(returns, book)

    es, cash = total["bad day"], total["cash"]
    note = f"worst point within {HORIZON} sessions, initial margin not included;"
    whole = f"{'within' if es <= limit else 'BREACHED'}, {100 * es / limit:.0f}% used"
    over = table[table["used %"] > 100.0]
    names = [f"{m} ({abs(p):g} held, at most {down(100 * abs(p) / u, 1):.1f})"
             for m, p, u in zip(over.market, over.position, over["used %"])]
    size, tightest = room(es, limit, table["used %"])
    shown = table.assign(**{c: down(table[c], 1) for c in ("max long", "max short", "max by rule")})
    most = table.loc[table["used %"].idxmax()]
    single = f"BREACHED: {', '.join(names)}" if names else f"within, most used: {most.market} ({most['used %']:.0f}%)"
    who = "the book" if tightest is None else table.market[tightest]
    digits = {"trend": 1, "volatility": 0, "60-day volatility": 0, "used %": 0}
    mine = coming[coming.code.isin(book.index)].drop(columns="code")
    text = f"""
Limits for {min(s.session for s in states.values()).date()}, the session after {returns.index[-1].date()}. \
A bad day is the average of the worst {ALPHA:.1%} of days.
max long, max short: the position, in % of capital, that loses {budget:g}% of capital on a bad day
max by rule: the same from the 60-day volatility and a normal tail; trend: return of the past year over its volatility
volatility: of an ordinary day; the limits also know the reports of the session and the days since the last close
All limits are rounded down; round the number of contracts down as well.

{shown.round({c: digits.get(c, 1) for c in shown.columns[1:]}).to_string()}

Reports in the next {AHEAD // 7} weeks on markets of the book (EIA: the next one, then every week)
limit cut: against an ordinary day; used then: how much of the limit the position uses that day, at today's volatility

{mine.round(0).to_string() if len(mine) else "none"}
{dates_warning(max(s.session for s in states.values()))}
Book of {len(book)} positions, % of capital
  bad day                          {es:6.2f}   limit {limit:g}: {whole}
  limits of single markets                  {single}
  all positions together           {down(size, 2):6.2f}   times today's size at most, set by {who}
  bad day by the 60-day rule       {total["bad day by rule"]:6.2f}
  loss after {HORIZON} sessions, {ALPHA:.1%}     {total["month"]:6.2f}
  cash for margin calls, {CASH_LEVEL:.0%}       {cash:6.2f}   {note}
                                          a minimum: in the backtest it fell short in 2-3% of months, not 1%

Where the bad day comes from (negative: the position offsets the others)

{parts.round({"position": 1, "part of the bad day": 2, "%": 0}).to_string()}
"""
    return {"limits": table, "reports": coming, "book": parts}, total, text


def save(tables, out):
    """Writes limits.csv, reports.csv and book.csv to the folder ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index_label="date" if name == "reports" else "code", float_format="%.3f")
