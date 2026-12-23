"""Risk limits for a book of commodity futures from GARCH with Hansen's skewed t.

    python risk_limits.py                              # limits for 28 markets and the risk of example_book.csv
    python risk_limits.py --book my_book.csv --limit 2 # your positions; the book may lose 2 % of capital on a bad day

``my_book.csv`` has two columns: market (a code such as CL) and position (notional in % of capital, negative = short).
A bad day is the average of the worst 2.5 % of days (expected shortfall 97.5 %).
"""
import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

import commodity_data as cd
import compare_garch as cg
import egarch_x_skewt as ex

HORIZON = 21
PATHS = 50_000
CASH_LEVEL = 0.99
TAIL_DAYS = 2000  # sessions in which the book's own worst days are looked up
NORMAL_VAR, NORMAL_ES = 1.960, 2.338  # multiples of volatility at 97.5 %


@dataclass
class MarketState:
    """The next session of one market, as seen from the last close."""
    sd: float
    nu: float
    lam: float
    mu: float
    trend: float  # return of the past year over its volatility
    vol60: float


def ewma_vol(x):
    """60-day EWMA volatility at the last observation."""
    x = np.asarray(x, float)
    w = 0.5 ** (np.arange(len(x))[::-1] / cg.HALFLIFE)
    return math.sqrt(float(w @ x ** 2 / w.sum()))


def market_state(r, rng=None):
    """Estimates the market model (EGARCH, skewness follows the 12-month trend) on the whole history.

    With ``rng``, the range variance of each session, the variance is an EGARCH-X."""
    d = cg.build_data(r, rng)
    m = cg.BY_NAME[cg.MAIN if rng is None else cg.MAIN_X]
    q = m.fit(d, m.start).x
    _, s2, nu, lam = m.path(q, d)
    return MarketState(math.sqrt(s2[-1]), float(nu[-1]), float(lam[-1]), m.expand(q)[0], float(d.trend[-1]), ewma_vol(d.r))


def market_limits(states, budget):
    """What a bad day costs a long and a short position, and the positions that would lose ``budget`` % of capital."""
    rows = {}
    for c, s in states.items():
        es = {side: float(ex.tail(cg.ALPHA, s.nu, s.lam, sign)[1][0]) * s.sd - sign * s.mu for side, sign in cg.SIDES.items()}
        rows[c] = {"market": cd.MARKETS[c].name, "trend": s.trend, "volatility": s.sd * math.sqrt(252),
                   "60-day volatility": s.vol60 * math.sqrt(252), "bad day long": es["long"], "bad day short": es["short"],
                   "max long": 100 * budget / es["long"], "max short": 100 * budget / es["short"],
                   "max by rule": 100 * budget / (NORMAL_ES * s.vol60)}
    return pd.DataFrame.from_dict(rows, orient="index")


def book_history(returns, book):
    """Daily P&L of today's positions in every past session, % of capital, one column per market."""
    r = returns[list(book.index)]
    r = r[r.notna().sum(axis=1) >= 0.7 * len(book)]
    return 100.0 * (np.exp(r.fillna(0.0) / 100.0) - 1.0) * book / 100.0


def as_data(x, dates=None):
    n = len(x)
    return cg.Data(dates, np.asarray(x, float), np.zeros(n), np.zeros(n, bool), np.zeros(n), float(np.mean(np.asarray(x)[:250] ** 2)))


BOOK_MODEL = cg.BY_NAME[f"GARCH / {cg.SKEW}"]


def fit_book(x, start=None):
    """GARCH(1,1) with Hansen's skewed t on the P&L history of the book itself; returns the free parameters."""
    return BOOK_MODEL.fit(as_data(x), BOOK_MODEL.start if start is None else start).x


def book_tail(x, q, alpha=cg.ALPHA):
    """VaR, expected shortfall (positive, % of capital) and variance of the next session, and the past variances."""
    _, s2, nu, lam = BOOK_MODEL.path(q, as_data(x))
    v, e = ex.tail(alpha, nu[-1], lam[-1], 1)
    sd, mu = math.sqrt(s2[-1]), BOOK_MODEL.expand(q)[0]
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
    mu, omega, alpha, _, beta, nu, lam = BOOK_MODEL.expand(q)
    u = np.random.default_rng(seed).random((paths, horizon))
    end, worst = np.empty(paths), np.empty(paths)
    _paths(ex.skewt_ppf(u, nu, lam), mu, omega, alpha, beta, s2_next, end, worst)
    return end, worst


def contributions(history, s2, es):
    """Splits the bad day of the book by market, in the proportions of its own worst 2.5 % of days.

    Days are ranked by the P&L over the volatility forecast for that day, so calm and turbulent years count alike."""
    z = history.div(np.sqrt(s2[:-1]), axis=0).iloc[-TAIL_DAYS:]
    worst = z.sum(axis=1).nsmallest(max(int(len(z) * cg.ALPHA), 1)).index
    share = -z.loc[worst].mean()
    return share / share.sum() * es


def load_book(path):
    book = pd.read_csv(path)
    if not {"market", "position"} <= set(book.columns):
        raise ValueError(f"{path} needs the columns market and position")
    book = book.groupby("market")["position"].sum().astype(float)
    unknown = [c for c in book.index if c not in cd.MARKETS]
    if unknown:
        raise ValueError(f"unknown markets {', '.join(unknown)}; known codes: {', '.join(cd.MARKETS)}")
    book = book[book != 0.0]
    if book.empty:
        raise ValueError(f"{path} has no open positions")
    return book


def book_risk(returns, book):
    """The book on one line: bad day by model and by rule, loss after a month, cash for margin calls; and by market."""
    history = book_history(returns, book)
    x = history.sum(axis=1).to_numpy()
    q = fit_book(x)
    _, es, s2 = book_tail(x, q)
    end, worst = simulate_book(q, s2[-1])
    total = {"bad day": es, "bad day by rule": NORMAL_ES * ewma_vol(x), "month": -float(np.quantile(end, cg.ALPHA)),
             "cash": -float(np.quantile(worst, 1.0 - CASH_LEVEL))}
    part = contributions(history, s2, es)
    table = pd.DataFrame({"position": book, "part of the bad day": part, "%": 100 * part / es})
    return total, table.sort_values("%", ascending=False)


def report(returns, book, limit, budget, out=None, ranges=None):
    ranges = {} if ranges is None else ranges
    states = {c: market_state(returns[c], ranges[c] if c in ranges else None) for c in returns}
    tab = market_limits(states, budget)
    tab["position"] = book.reindex(tab.index).fillna(0.0)
    tab["used %"] = 100.0 * tab.position.abs() / np.where(tab.position >= 0, tab["max long"], tab["max short"])
    total, parts = book_risk(returns, book)

    print(f"\nLimits for the session after {returns.index[-1].date()}. A bad day is the average of the worst {cg.ALPHA:.1%} of days.")
    print(f"max long, max short: the position, in % of capital, that loses {budget:g}% of capital on a bad day")
    print("max by rule: the same from the 60-day volatility and a normal tail; trend: return of the past year over its volatility\n")
    digits = {"trend": 1, "volatility": 0, "60-day volatility": 0, "used %": 0}
    print(tab.round({c: digits.get(c, 1) for c in tab.columns[1:]}).to_string())
    es = total["bad day"]
    verdict = f"within, could grow by a factor of {limit / es:.2f}" if es <= limit else f"BREACHED, scale all positions by {limit / es:.2f}"
    print(f"\nBook of {len(book)} positions, % of capital")
    print(f"  bad day                          {es:6.2f}   limit {limit:g}: {verdict}")
    print(f"  bad day by the 60-day rule       {total['bad day by rule']:6.2f}")
    print(f"  loss after {HORIZON} sessions, 2.5%     {total['month']:6.2f}")
    print(f"  cash for margin calls, {CASH_LEVEL:.0%}       {total['cash']:6.2f}   worst point within {HORIZON} sessions, without initial margin;")
    print("                                          a minimum: in the backtest it fell short in 2-3% of months, not 1%")
    print("\nWhere the bad day comes from (negative: the position offsets the others)\n")
    print(parts.round({"position": 1, "part of the bad day": 2, "%": 0}).to_string())
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        tab.to_csv(out / "limits.csv", index_label="code", float_format="%.3f")
        parts.to_csv(out / "book.csv", index_label="code", float_format="%.3f")
        print(f"\nSaved: {out / 'limits.csv'}, {out / 'book.csv'}")
    return tab, total, parts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--book", default="example_book.csv", help="CSV with market and position (%% of capital)")
    ap.add_argument("--limit", type=float, default=2.0, help="largest loss of the book on a bad day, %% of capital")
    ap.add_argument("--budget", type=float, default=0.5, help="largest loss of one market on a bad day, %% of capital")
    ap.add_argument("--prices", help="your own CSV of roll-adjusted closes instead of the pinned file")
    ap.add_argument("--ranges", action="store_true", help="use the daily high and low from Yahoo where they are usable (19 markets)")
    ap.add_argument("--out", default="results/today", help="folder for the tables")
    a = ap.parse_args(argv)
    if a.limit <= 0 or a.budget <= 0:
        ap.error("--limit and --budget must be positive")
    try:
        book, returns = load_book(a.book), cd.load_returns(a.prices)
    except (FileNotFoundError, ValueError) as err:
        ap.error(str(err))
    missing = [c for c in book.index if c not in returns]
    if missing:
        ap.error(f"no prices for {', '.join(missing)}")
    report(returns, book, a.limit, a.budget, a.out, cd.load_ranges(returns) if a.ranges else None)


if __name__ == "__main__":
    main()
