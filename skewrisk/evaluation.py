"""How well the limits held: by model, against the 60-day rule, by the trend of the past year and by the calendar."""
import numpy as np
import pandas as pd

from . import events
from .config import ALPHA, SIDES
from .data import MARKETS, SECTORS, build_data, ewma_volatility, past_year_trend
from .forecasts import RULE, RULE_TAIL, model_tails, rule_tails
from .models import MARKET_MODEL, MODELS, SYM
from .stats import dm_test, fz0, kupiec, robust_standard_errors

RULES = (RULE, RULE_TAIL)
BASE = f"GARCH / {SYM}"  # log scores are measured from this model
LOG_SCORE = "log score vs GARCH-t"
PERIODS = {"1991-2026": slice(None), "1991-2004": slice(None, "2004"), "2005-2015": slice("2005", "2015"),
           "2016-2026": slice("2016", None)}
RISE, FLAT, FALL = "after a strong rise", "no trend", "after a strong fall"
STATES = {RISE: lambda t: t > 1, FLAT: lambda t: t.abs() <= 1 / 3, FALL: lambda t: t < -1}
WITH, AGAINST, NEUTRAL = "with a strong trend", "against a strong trend", "no strong trend"
STOCKS, SURVEY, WASDE, GAS, OIL, BREAK, PLAIN = (
    "Grain Stocks", "WASDE with crop survey, Aug-Nov", "other WASDE", "EIA gas storage", "EIA petroleum",
    "after a weekend or holiday", "other days")


def daily_scores(forecasts, returns):
    """One row per market, side, model and day: P&L of the position, VaR, expected shortfall, breach and FZ0 loss."""
    parts = []
    for code, models in forecasts.items():
        r = returns[code].dropna()
        days = models[MARKET_MODEL].index
        rules = rule_tails(r)
        for side, sign in SIDES.items():
            tails = {n: t[side].reindex(days) for n, t in rules.items()}
            tails |= {n: model_tails(f, side) for n, f in models.items()}
            x = sign * r.reindex(days)
            for name, t in tails.items():
                parts.append(pd.DataFrame({"market": code, "side": side, "model": name, "x": x, "v": t.v, "e": t.e,
                                           "hit": x < -t.v, "loss": fz0(x, -t.v, -t.e, ALPHA)}, index=days))
    return pd.concat(parts).rename_axis("date").reset_index()


def _loss_by_day(scores, model, side):
    return scores[(scores.model == model) & (scores.side == side)].groupby("date").loss.mean()


def _breaches(s):
    hit = s[s.hit]
    return {"breaches %": 100 * s.hit.mean(), "loss / ES on breach": (-hit.x / hit.e).mean()}


def summarize(scores, forecasts, markets=None):
    """One row per model available in all ``markets``: coverage and accuracy of the limits, long and short."""
    markets = list(forecasts) if markets is None else markets
    s = scores[scores.market.isin(markets)]
    counts = s.groupby("model", sort=False).market.nunique()
    rows = {}
    for n in counts.index[counts == len(markets)]:
        row = {}
        if n not in RULES:
            row[LOG_SCORE] = sum((forecasts[c][n].ll - forecasts[c][BASE].ll).sum() for c in markets)
        for side in SIDES:
            m = s[(s.model == n) & (s.side == side)]
            per = m.groupby("market").hit.agg(["sum", "size"]).to_numpy()
            b = _breaches(m)
            row[f"{side}: breaches %"] = b["breaches %"]
            row[f"{side}: markets rejected"] = sum(kupiec(np.arange(t) < h, ALPHA)[1] < 0.05 for h, t in per)
            row[f"{side}: loss / ES on breach"] = b["loss / ES on breach"]
            row[f"{side}: FZ0"] = m.loss.mean()
            if n != RULE:
                row[f"{side}: DM t"] = dm_test((_loss_by_day(s, RULE, side) - _loss_by_day(s, n, side)).to_numpy())[0]
        rows[n] = row
    return pd.DataFrame(rows).T


def compare(scores, forecasts, a, b, markets=None):
    """Tests of model ``a`` against ``b`` (positive: ``a`` is better): log score, and the loss of the limits by side."""
    markets = list(forecasts) if markets is None else markets
    row = {"model": a, "against": b}
    if b not in RULES:
        gain = pd.concat([forecasts[c][a].ll - forecasts[c][b].ll for c in markets], axis=1)
        for label, period in (("", "1991-2026"), (" 2005-2015", "2005-2015"), (" 2016-2026", "2016-2026")):
            daily = gain.loc[PERIODS[period]].sum(axis=1)
            row["log score" + label], row["t" + label] = daily.sum(), dm_test(daily.to_numpy())[0]
    s = scores[scores.market.isin(markets)]
    for side in SIDES:
        d = (_loss_by_day(s, b, side) - _loss_by_day(s, a, side)).dropna()
        row[f"{side} t"], row[f"{side} p"] = dm_test(d.to_numpy())
    return row


def shocks(returns):
    """Daily returns over the 60-day volatility, with the past year's trend, both known at the previous close."""
    parts = []
    for c in returns:
        r = returns[c].dropna()
        d = {"market": c, "z": r / ewma_volatility(r).shift(1), "trend": past_year_trend(r).shift(1)}
        parts.append(pd.DataFrame(d).dropna())
    return pd.concat(parts).rename_axis("date").reset_index()


def trend_tails(d, size=3.0):
    """Days per 1000 with a move beyond ``size`` volatilities, by the trend of the past year. No model involved."""
    d = d.set_index("date").sort_index()
    sector = d.market.map(lambda c: MARKETS[c].sector)
    groups = {k: d.loc[v] for k, v in PERIODS.items()} | {s: d[sector == s] for s in SECTORS}
    return pd.DataFrame({
        name: {f"{move} {state}": 1000 * (sign * g.z[pick(g.trend)] > size).mean()
               for move, sign in (("drops", -1), ("jumps", 1)) for state, pick in STATES.items()}
        for name, g in groups.items()}).T


def trend_tail_ratio(d, size=3.0, block=4, draws=5000):
    """Large drops after a strong rise relative to no trend, with a 90 % interval from blocks of four quarters.

    Also returns in how many markets they are more frequent, and the number of markets."""
    d = d.assign(quarter=d.date.dt.to_period("Q"), hit=d.z < -size)
    rise, flat = (d[STATES[s](d.trend)] for s in (RISE, FLAT))
    cells = [s.groupby("quarter").hit.agg(["sum", "size"]) for s in (rise, flat)]
    x = cells[0].join(cells[1], how="outer", lsuffix="_rise", rsuffix="_flat").fillna(0).to_numpy()

    def ratio(v):
        return (v[0] / v[1]) / (v[2] / v[3])

    rng, n = np.random.default_rng(0), len(x)
    boot = []
    for _ in range(draws):
        starts = rng.integers(0, n, n // block + 1)
        boot.append(ratio(x[((starts[:, None] + np.arange(block)) % n).ravel()[:n]].sum(0)))
    more = (rise.groupby("market").hit.mean() > flat.groupby("market").hit.mean()).sum()
    return ratio(x.sum(0)), *np.percentile(boot, [5, 95]), int(more), d.market.nunique()


def limits_by_trend(scores, d, models):
    """How the limits held for positions with, against and without a strong 12-month trend."""
    rows = pd.MultiIndex.from_frame(scores[["market", "date"]])
    trend = d.set_index(["market", "date"]).trend.reindex(rows).to_numpy()
    aligned = trend * scores.side.map(SIDES).to_numpy()
    groups = {WITH: aligned > 1, AGAINST: aligned < -1, NEUTRAL: np.abs(aligned) <= 1}
    table = {(state, n): _breaches(scores[m & (scores.model == n).to_numpy()])
             for state, m in groups.items() for n in models}
    return pd.DataFrame.from_dict(table, orient="index").rename_axis(["position", "model"])


def kind_of_day(code, sessions):
    """What the calendar holds for each session of one market; the first match of the list above counts."""
    e = events.effects(code, sessions)
    eia = GAS if code in events.GAS else OIL
    names = np.select([e.grain_stocks > 0, e.crop_survey > 0, e.wasde > 0, e.eia > 0, e.gap > 0],
                      [STOCKS, SURVEY, WASDE, eia, BREAK], PLAIN)
    return pd.Series(names, e.index)


def limits_by_day(scores, returns, models):
    """How the limits held on report days, after a break and on other days; long and short positions together.

    Two tables: by kind of day for all markets, and for the days of Grain Stocks by market."""
    kinds = pd.concat({c: kind_of_day(c, returns[c].dropna().index) for c in scores.market.unique()})
    s = scores[scores.model.isin(models)]
    day = kinds.reindex(pd.MultiIndex.from_frame(s[["market", "date"]])).to_numpy()

    def table(s, by, order):
        rows = {(k, n): {"days": len(g) // len(SIDES), **_breaches(g)} for (k, n), g in s.groupby([by, "model"])}
        return pd.DataFrame.from_dict({(k, n): rows[k, n] for k in order for n in models if (k, n) in rows},
                                      orient="index")

    s = s.assign(day=day, name=s.market.map(lambda c: MARKETS[c].name))
    stocks = s[s.day == STOCKS]
    worst = stocks[stocks.model == models[0]].groupby("name").hit.mean().sort_values(ascending=False).index
    return (table(s, "day", (STOCKS, SURVEY, WASDE, GAS, OIL, BREAK, PLAIN)).rename_axis(["day", "model"]),
            table(stocks, "name", worst).rename_axis(["market", "model"]))


def effect_t(code, r, params, names=("l_trend",)):
    """Robust t-statistics at the whole-sample estimate of the market model."""
    m, d = MODELS[MARKET_MODEL], build_data(r, code=code)
    q = params.to_numpy()[m.free]
    se = robust_standard_errors(lambda v: m.nll(v, d), lambda v: m.path(v, d)[0], q, m.bounds_for(d))
    return [q[k] / se[k] for k in ([m.params[i] for i in m.free].index(n) for n in names)]
