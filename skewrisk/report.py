"""Scores saved forecasts and writes the tables, the charts and results/summary.md."""
import math

import numpy as np
import pandas as pd

from . import evaluation as ev
from . import plotting
from .config import FIGURES_DIR, FIRST_YEAR, RESULTS_DIR
from .data import MARKETS
from .forecasts import RULE, RULE_TAIL
from .models import CALENDAR, MARKET_MODEL, MARKET_MODEL_X, SHOCK_SKEW, SKEW, SYM, TREND_MODEL, TREND_SKEW


def _cell(v, digits):
    if v is None or (isinstance(v, (float, np.floating)) and math.isnan(v)):
        return ""
    return f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)


def markdown(df, digits):
    """A markdown table with the index as first columns; ``digits`` maps columns to decimals (default 2)."""
    df = df.reset_index()
    rows = [" | ".join(_cell(v, digits.get(c, 2)) for c, v in zip(df.columns, r)) for r in df.itertuples(index=False)]
    head = " | ".join(map(str, df.columns))
    return "\n".join([f"| {head} |", "|" + "---|" * len(df.columns), *(f"| {r} |" for r in rows)])


def write(forecasts, params, returns):
    """Everything behind README.md and DETAILS.md except the book backtest."""
    scores = ev.daily_scores(forecasts, returns)
    ranged = [c for c in forecasts if MARKET_MODEL_X in forecasts[c]]
    moves = ev.shocks(returns)
    const = f"EGARCH / {SKEW}"
    pairs = [(const, f"EGARCH / {SYM}"), (TREND_MODEL, const), (f"EGARCH / {SHOCK_SKEW}", const),
             (f"Robust EGARCH / {TREND_SKEW}", TREND_MODEL), (f"EGARCH + calendar / {TREND_SKEW}", TREND_MODEL),
             (MARKET_MODEL, TREND_MODEL), (MARKET_MODEL, RULE), (MARKET_MODEL, RULE_TAIL)]
    tests = [ev.compare(scores, forecasts, a, b) for a, b in pairs]
    tests.append(ev.compare(scores, forecasts, MARKET_MODEL_X, MARKET_MODEL, ranged))
    par = pd.DataFrame({MARKETS[c].name: p[MARKET_MODEL] for c, p in params.items()}).T
    par = par.drop(columns=["delta_rv", "l_shock"]).replace(dict.fromkeys(CALENDAR, {0.0: np.nan}))
    par["robust t of l_trend"] = [ev.effect_t(c, returns[c], p[MARKET_MODEL])[0] for c, p in params.items()]
    by_day, stocks = ev.limits_by_day(scores, returns, [RULE, TREND_MODEL, MARKET_MODEL])
    tables = {
        "model_scores": ev.summarize(scores, forecasts).rename_axis("model"),
        "model_scores_range": ev.summarize(scores, forecasts, ranged).rename_axis("model"),
        "tests": pd.DataFrame(tests).set_index("model"),
        "trend_tails": ev.trend_tails(moves).rename_axis("sample"),
        "limits_by_trend": ev.limits_by_trend(scores, moves, [RULE, RULE_TAIL, const, TREND_MODEL, MARKET_MODEL]),
        "limits_by_day": by_day,
        "grain_stocks_days": stocks,
        "parameters": par.rename_axis("market"),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    for name, t in tables.items():
        t.to_csv(RESULTS_DIR / f"{name}.csv", float_format="%.4f")
    plotting.tails_by_trend(tables["trend_tails"], tables["limits_by_trend"], FIGURES_DIR / "tails_by_trend.png")
    plotting.report_days(by_day, stocks, FIGURES_DIR / "report_days.png")
    plotting.model_comparison(tables["model_scores"], FIGURES_DIR / "model_comparison.png")
    n = sum(len(f[MARKET_MODEL]) for f in forecasts.values())
    text = _summary(tables, ev.trend_tail_ratio(moves), n, len(ranged), returns.index[-1].date())
    (RESULTS_DIR / "summary.md").write_text(text, encoding="utf-8")
    return tables, text


def _summary(t, ratio, forecasts, ranged, last):
    scores, tests = t["model_scores"], t["tests"]
    score_digits = {c: 0 if "rejected" in c or "log score" in c else 3 if "FZ0" in c else 2 for c in scores}
    test_digits = {c: 0 if c.startswith("log score") else 3 if c.endswith(" p") else 2 for c in tests}
    par = t["parameters"]
    times, low, high, more, markets = ratio
    negative = (par["l_trend"] < 0).sum()
    return f"""# Results

Written by `skewrisk compare`. Forecasts one session ahead, {FIRST_YEAR} to {last}, parameters re-estimated every
January; {len(par)} markets, {forecasts} forecasts per model. Limits: expected shortfall 97.5 %.

## Models, all markets

{markdown(scores, score_digits)}

DM t: Diebold-Mariano test of the FZ0 loss against the 60-day rule with a normal tail, positive = the model is better.
Markets rejected: Kupiec test of the breach rate at 5 %.

## Models, the {ranged} markets with a daily range

{markdown(t["model_scores_range"], score_digits)}

## Tests

{markdown(tests, test_digits)}

## Days per 1000 with a move beyond three 60-day volatilities, by the trend of the past year

{markdown(t["trend_tails"], dict.fromkeys(t["trend_tails"], 1))}

Large drops after a strong rise against no trend: {times:.2f} times as many, 90 % interval {low:.2f} to {high:.2f}
(blocks of four quarters); more in {more} of {markets} markets. `l_trend` is negative in {negative} of them.

## Limits by the direction of the position

{markdown(t["limits_by_trend"], {"loss / ES on breach": 3})}

## Limits by kind of day

Long and short positions together; one day of one market counts once in `days`.

{markdown(t["limits_by_day"], {"loss / ES on breach": 3})}

## Days of Grain Stocks, by market

{markdown(t["grain_stocks_days"], {"loss / ES on breach": 3})}

## Parameters of the market model, whole sample

`d_`: ln variance added by an entry of the calendar; `d_gap` is multiplied by ln of the days since the last close.

{markdown(par, dict.fromkeys(par, 3))}
"""
