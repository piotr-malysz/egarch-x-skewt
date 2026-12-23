"""One-session-ahead forecasts: the models re-estimated every January, and the 60-day rule they are compared with."""
import multiprocessing as mp
import time

import numpy as np
import pandas as pd
import scipy.stats as stats

from .config import ALPHA, FIRST_YEAR, HALFLIFE, MIN_OBS, SIDES
from .data import MARKETS, build_data, ewma_volatility
from .models import MARKET_MODEL, MODELS
from .skewt import tail_multiples

RULE = "60-day volatility, normal tail"
RULE_TAIL = "60-day volatility, own past tail"
TAIL_HISTORY = 2000  # sessions behind the market's own past tail


def forecast_years(dates, first=FIRST_YEAR):
    """Years with at least MIN_OBS sessions before them."""
    return [y for y in range(first, dates[-1].year + 1) if (dates < f"{y}-01-01").sum() >= MIN_OBS]


def _walk_forward(model, code, r, ranges):
    """Forecasts of one model for one market, and its parameters estimated on the whole sample."""
    whole = build_data(r, ranges, code=code)
    parts, q = [], None
    for y in forecast_years(whole.dates):
        d = build_data(r, ranges, f"{y}-01-01", code) if model.needs_range else whole
        n, stop = int((d.dates < f"{y}-01-01").sum()), int((d.dates < f"{y + 1}-01-01").sum())
        if stop == n:
            continue
        q = model.fit(d.head(n), q).x  # a global search in the first year, then a local one from last year's estimate
        ll, s2, nu, lam = (v[n:stop] for v in model.path(q, d))
        table = {"r": d.r[n:stop], "ll": ll, "s2": s2, "nu": nu, "lam": lam, "mu": model.expand(q)[0]}
        parts.append(pd.DataFrame(table, index=d.dates[n:stop]))
    return pd.concat(parts), pd.Series(model.expand(model.fit(whole, q).x), model.params)


def forecast_market(job):
    """Every model for one market; models with a range only where ``ranges`` is given."""
    code, r, ranges = job
    models = [m for m in MODELS.values() if ranges is not None or not m.needs_range]
    out = {m.name: _walk_forward(m, code, r, ranges) for m in models}
    return code, {n: v[0] for n, v in out.items()}, {n: v[1] for n, v in out.items()}


def forecast_all(returns, ranges, workers=None):
    """Forecasts and whole-sample parameters: {market: {model: table}} and {market: {model: parameters}}."""
    jobs = [(c, returns[c].dropna(), ranges[c].dropna() if c in ranges else None) for c in returns]
    forecasts, params, t0 = {}, {}, time.time()
    with mp.get_context("spawn").Pool(workers or mp.cpu_count()) as pool:
        for code, out, par in pool.imap_unordered(forecast_market, jobs):
            forecasts[code], params[code] = out, par
            n = len(out[MARKET_MODEL])
            print(f"  {MARKETS[code].name:18s} {n:5d} forecasts  ({time.time() - t0:.0f}s)", flush=True)
    return {c: forecasts[c] for c in returns}, {c: params[c] for c in returns}


def rule_tails(r):
    """VaR and expected shortfall of one market by the 60-day rule: volatility at the previous close times a multiple.

    The multiple is the normal one, or the average of the market's own past tail days, set each January."""
    r = r.dropna()
    s = ewma_volatility(r).shift(1)
    v0 = -float(stats.norm.ppf(ALPHA))
    e0 = float(stats.norm.pdf(v0) / ALPHA)
    out = {RULE: {}, RULE_TAIL: {}}
    for side, sign in SIDES.items():
        z = sign * r / s
        v, e = pd.Series(np.nan, r.index), pd.Series(np.nan, r.index)
        for y in range(FIRST_YEAR, r.index[-1].year + 1):
            past = np.sort(z[z.index < f"{y}-01-01"].dropna().to_numpy()[-TAIL_HISTORY:])
            if len(past) >= MIN_OBS - HALFLIFE:
                k = max(int(len(past) * ALPHA), 1)
                v[r.index.year == y], e[r.index.year == y] = -past[k - 1], -past[:k].mean()
        out[RULE][side] = pd.DataFrame({"v": v0 * s, "e": e0 * s})
        out[RULE_TAIL][side] = pd.DataFrame({"v": v * s, "e": e * s})
    return out


def model_tails(f, side, alpha=ALPHA):
    """VaR and expected shortfall (positive, % of the position) of one side from a table of forecasts."""
    s, sign = np.sqrt(f["s2"].to_numpy()), SIDES[side]
    nu, lam = f["nu"].to_numpy(), f["lam"].to_numpy()
    if len(np.unique(lam)) > 200:  # moving skewness: interpolate the multiples on a grid of lam, year by year
        v, e = np.empty(len(f)), np.empty(len(f))
        for n in np.unique(nu):
            m = nu == n
            grid = np.linspace(lam[m].min() - 1e-9, lam[m].max() + 1e-9, 41)
            gv, ge = tail_multiples(alpha, np.full(41, n), grid, sign)
            v[m], e[m] = np.interp(lam[m], grid, gv), np.interp(lam[m], grid, ge)
    else:
        pairs, inverse = np.unique(np.column_stack([nu, lam]), axis=0, return_inverse=True)
        gv, ge = tail_multiples(alpha, pairs[:, 0], pairs[:, 1], sign)
        v, e = gv[inverse.ravel()], ge[inverse.ravel()]
    mu = f["mu"].to_numpy() * sign
    return pd.DataFrame({"v": v * s - mu, "e": e * s - mu}, index=f.index)
