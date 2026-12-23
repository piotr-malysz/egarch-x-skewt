"""GARCH models of 28 commodity futures as risk limits: which one gets the tail of a long and of a short position right?

Walk-forward: every January from 2005 the parameters are re-estimated on all earlier data and used for one-day-ahead
forecasts of the year. Every model is compared with the rule most desks use, a 60-day EWMA volatility times a normal
quantile, on each side of the market separately.

    python compare_garch.py            # about 20 minutes on two cores; writes tables and charts to results/
"""
import argparse
import math
import multiprocessing as mproc
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.special as sp
import scipy.stats as stats
from numba import njit

import commodity_data as cd
import egarch_x_skewt as ex

FIRST_YEAR = 2005  # first forecast year; estimation starts in 1990
MIN_OBS = 1000
MIN_RANGES = 250  # fewer sessions with a range before the forecast year: the range is not used that year
ALPHA = 0.025  # tail of the expected shortfall, as in the Basel market risk rules
HALFLIFE = 60  # sessions, EWMA of the rule of thumb
TREND = 252
RESULTS = Path("results")
CACHE = cd.DATA_DIR / "forecasts.pkl"


@dataclass
class Data:
    dates: pd.DatetimeIndex
    r: np.ndarray
    x_rv: np.ndarray  # centered ln range variance; 0 where the session has no usable range
    has_rv: np.ndarray
    trend: np.ndarray  # return of the past year over its volatility, known at the close of the session
    s2_init: float

    def head(self, n):
        return Data(self.dates[:n], self.r[:n], self.x_rv[:n], self.has_rv[:n], self.trend[:n], self.s2_init)


def build_data(r, rng=None, center_end=None):
    """Arrays of one market. ``x_rv`` is centered with sessions before ``center_end`` only, and is zero without enough of them."""
    r = r.dropna()
    dates = r.index
    x, has = np.zeros(len(r)), np.zeros(len(r), bool)
    if rng is not None:
        ln = np.log(rng.reindex(dates))
        has = ln.notna().to_numpy()
        train = has & (dates < pd.Timestamp(center_end)) if center_end else has
        if train.sum() < MIN_RANGES:
            has = np.zeros(len(r), bool)
        else:
            x = np.where(has, ln.to_numpy() - ln.to_numpy()[train].mean(), 0.0)
    total = r.rolling(TREND, min_periods=TREND).sum() / (r.rolling(TREND, min_periods=TREND).std() * math.sqrt(TREND))
    return Data(dates, r.to_numpy(np.float64), x, has, total.fillna(0.0).clip(-3, 3).to_numpy(np.float64),
                float(np.mean(r.to_numpy()[:250] ** 2)))


@njit(cache=True)
def gjr_filter(p, r, s2_init):
    mu, omega, alpha, gamma, beta, nu, lam = p[0], p[1], p[2], p[3], p[4], p[5], p[6]
    logc, ka, kb = ex.skewt_consts(nu, lam)
    T = r.shape[0]
    s2 = np.empty(T + 1)
    ll = np.empty(T)
    s2[0] = s2_init
    for t in range(T):
        e = r[t] - mu
        ll[t] = ex.skewt_logpdf(e / math.sqrt(s2[t]), nu, lam, logc, ka, kb) - 0.5 * math.log(s2[t])
        arch = alpha + gamma if e < 0.0 else alpha
        s2[t + 1] = max(omega + arch * e * e + beta * s2[t], 1e-8)
    return ll, s2


@njit(cache=True)
def realized_egarch_filter(p, r, x, has, s2_init):
    """Realized EGARCH(1,1) of Hansen and Huang (2016).

    ln h_t = omega + beta ln h_{t-1} + tau1 z_{t-1} + tau2 (z_{t-1}^2 - 1) + gamma u_{t-1}
    ln x_t = xi + phi ln h_t + d1 z_t + d2 (z_t^2 - 1) + u_t,  u_t ~ N(0, sigma_u^2)

    ``has``: False on sessions without a usable range; they carry u = 0 and no measurement density.
    """
    mu, omega, beta, tau1, tau2, gamma = p[0], p[1], p[2], p[3], p[4], p[5]
    xi, phi, d1, d2, sig_u, nu, lam = p[6], p[7], p[8], p[9], p[10], p[11], p[12]
    logc, ka, kb = ex.skewt_consts(nu, lam)
    T = r.shape[0]
    ln_h = np.empty(T + 1)
    ll_r = np.empty(T)
    ll_x = np.zeros(T)
    ln_h[0] = math.log(s2_init)
    for t in range(T):
        z = (r[t] - mu) * math.exp(-0.5 * ln_h[t])
        ll_r[t] = ex.skewt_logpdf(z, nu, lam, logc, ka, kb) - 0.5 * ln_h[t]
        u = 0.0
        if has[t]:
            u = x[t] - xi - phi * ln_h[t] - d1 * z - d2 * (z * z - 1.0)
            ll_x[t] = -0.5 * (math.log(2.0 * math.pi) + 2.0 * math.log(sig_u) + (u / sig_u) ** 2)
        ln = omega + beta * ln_h[t] + tau1 * z + tau2 * (z * z - 1.0) + gamma * u
        ln_h[t + 1] = min(max(ln, -12.0), 8.0)
    return ll_r, ll_x, np.exp(ln_h)


def skewt_neg_m2(nu, lam):
    logc, a, b = ex.skewt_consts(nu, lam)
    k = math.exp(logc) * (nu - 2.0) / (nu - 1.0)
    F = lambda m: sp.stdtr(nu, m * math.sqrt(nu / (nu - 2.0)))
    P1 = lambda m: -k * (1.0 + m * m / (nu - 2.0)) ** (-(nu - 1.0) / 2.0)
    P2 = lambda m: m * P1(m) + sp.stdtr(nu - 2.0, m)
    L, R = 1.0 - lam, 1.0 + lam
    if a <= 0.0:
        m = a / L
        e = L * (L * L * P2(m) - 2 * a * L * P1(m) + a * a * F(m))
    else:
        m = a / R
        e = (L * (0.5 * L * L + 2 * a * L * k + 0.5 * a * a)
             + R * (R * R * (P2(m) - 0.5) - 2 * a * R * (P1(m) + k) + a * a * (F(m) - 0.5)))
    return e / (b * b)


def gjr_ok(p):
    return p[2] + p[3] >= 0.0 and p[2] + p[3] * skewt_neg_m2(p[5], p[6]) + p[4] < 1.0


def constant(value, n):
    return np.full(n, value)


def run_gjr(p, d):
    ll, s2 = gjr_filter(p, d.r, d.s2_init)
    return ll, s2, constant(p[5], len(s2)), constant(p[6], len(s2))


def run_egarch_x(p, d):
    ll, ln_s2, lam = ex.run_filter(p, d.r, d.x_rv, d.trend, d.s2_init)
    return ll, np.exp(ln_s2), constant(p[6], len(ln_s2)), lam


def run_realized_e(p, d):
    ll_r, _, s2 = realized_egarch_filter(p, d.r, d.x_rv, d.has_rv, d.s2_init)
    return ll_r, s2, constant(p[11], len(s2)), constant(p[12], len(s2))


def realized_e_joint(p, d):
    ll_r, ll_x, _ = realized_egarch_filter(p, d.r, d.x_rv, d.has_rv, d.s2_init)
    return ll_r + ll_x


class Model:
    """A variance model with a return distribution.

    ``objective`` is the log likelihood maximized in estimation, by default the log density of the returns. Realized
    EGARCH maximizes the joint likelihood of returns and the range, but is scored on the returns like the others."""

    def __init__(self, variance, dist, names, bounds, start, fixed, run, check=None, objective=None, needs_range=False):
        self.variance, self.dist, self.needs_range = variance, dist, needs_range
        self.name = f"{variance} / {dist}"
        self.free = [i for i, n in enumerate(names) if n not in fixed]
        self.names = [names[i] for i in self.free]
        self.bounds = [bounds[i] for i in self.free]
        self.start = np.array([start[i] for i in self.free], float)
        self.base = np.zeros(len(names))
        for n, v in fixed.items():
            self.base[names.index(n)] = v
        self.run, self.check = run, check
        self.objective = objective if objective is not None else (lambda p, d: run(p, d)[0])

    def expand(self, q):
        p = self.base.copy()
        p[self.free] = q
        return p

    def nll(self, q, d):
        p = self.expand(q)
        if self.check is not None and not self.check(p):
            return 1e10
        ll = self.objective(p, d).sum()
        return -ll if np.isfinite(ll) else 1e10

    def fit(self, d, start=None):
        """Differential evolution when ``start`` is None; otherwise a local search from last year's estimate."""
        if start is None:
            return opt.differential_evolution(self.nll, bounds=self.bounds, args=(d,), **ex.DE_OPTIONS)
        lo, hi = np.array(self.bounds).T
        best = None
        for q0 in (start, self.start):
            res = opt.minimize(self.nll, np.clip(q0, lo, hi), args=(d,), method="L-BFGS-B", bounds=self.bounds)
            if best is None or res.fun < best.fun:
                best = res
        return best

    def path(self, q, d):
        return self.run(self.expand(q), d)


GJ_NAMES = ["mu", "omega", "alpha", "gamma", "beta", "nu", "lam"]
GJ_BOUNDS = [(-0.5, 0.5), (1e-6, 1.0), (0.0, 0.5), (-0.3, 0.5), (0.0, 0.999), (2.5, 30.0), (-0.9, 0.9)]
GJ_START = [0.0, 0.03, 0.05, 0.0, 0.93, 7.0, 0.0]
RE_NAMES = ["mu", "omega", "beta", "tau1", "tau2", "gamma", "xi", "phi", "d1", "d2", "sigma_u", "nu", "lam"]
RE_BOUNDS = [(-0.5, 0.5), (-1.0, 1.0), (0.3, 0.999), (-0.4, 0.4), (-0.2, 0.3), (0.0, 1.0), (-4.0, 3.0), (0.2, 2.5),
             (-1.0, 1.0), (-0.5, 0.5), (0.05, 3.0), (2.5, 30.0), (-0.9, 0.9)]
RE_START = [0.0, 0.02, 0.98, 0.0, 0.03, 0.1, -1.0, 1.0, 0.0, 0.1, 0.8, 7.0, 0.0]

SYM, SKEW = "t", "skewed t"
SHOCK, TREND_SKEW = "skewed t, lam follows the last shock", "skewed t, lam follows the 12-month trend"
CONST = {"l_shock": 0.0, "l_trend": 0.0}


def _egarch(dist, fixed, ranges):
    name = "EGARCH-X" if ranges else "EGARCH"
    fixed = fixed if ranges else {"delta_rv": 0.0, **fixed}
    return Model(name, dist, ex.PARAM_NAMES, ex.BOUNDS, ex.START, fixed, run_egarch_x, needs_range=ranges)


MODELS = [
    Model("GARCH", SYM, GJ_NAMES, GJ_BOUNDS, GJ_START, {"gamma": 0.0, "lam": 0.0}, run_gjr, gjr_ok),
    Model("GARCH", SKEW, GJ_NAMES, GJ_BOUNDS, GJ_START, {"gamma": 0.0}, run_gjr, gjr_ok),
    Model("GJR-GARCH", SYM, GJ_NAMES, GJ_BOUNDS, GJ_START, {"lam": 0.0}, run_gjr, gjr_ok),
    Model("GJR-GARCH", SKEW, GJ_NAMES, GJ_BOUNDS, GJ_START, {}, run_gjr, gjr_ok),
    _egarch(SYM, {"lam": 0.0, **CONST}, False),
    _egarch(SKEW, CONST, False),
    _egarch(SHOCK, {"l_trend": 0.0}, False),
    _egarch(TREND_SKEW, {"l_shock": 0.0}, False),
    _egarch(SYM, {"lam": 0.0, **CONST}, True),
    _egarch(SKEW, CONST, True),
    _egarch(TREND_SKEW, {"l_shock": 0.0}, True),
    Model("Realized EGARCH", SKEW, RE_NAMES, RE_BOUNDS, RE_START, {}, run_realized_e, None, realized_e_joint, True),
]
BY_NAME = {m.name: m for m in MODELS}
MAIN = f"EGARCH / {TREND_SKEW}"  # closes only, all 28 markets; the model behind risk_limits.py
MAIN_X = f"EGARCH-X / {TREND_SKEW}"  # the same with the daily range, 19 markets; risk_limits.py --ranges


def refit_years(d, first=FIRST_YEAR):
    """Forecast years with at least MIN_OBS sessions of history."""
    return [y for y in range(first, d.dates[-1].year + 1) if (d.dates < f"{y}-01-01").sum() >= MIN_OBS]


def forecast_market(args):
    """One-day-ahead forecasts of every model for one market, and the parameters estimated on the whole sample."""
    code, r, rng = args
    out, params = {}, {}
    whole = build_data(r, rng)
    for m in MODELS:
        if m.needs_range and rng is None:
            continue
        parts, prev = [], None
        for y in refit_years(whole):
            d = build_data(r, rng, f"{y}-01-01") if m.needs_range else whole
            n, stop = int((d.dates < f"{y}-01-01").sum()), int((d.dates < f"{y + 1}-01-01").sum())
            if stop == n:
                continue
            res = m.fit(d.head(n), prev)  # global search in the first year, then local from last year's estimate
            prev = res.x
            ll, s2, nu, lam = m.path(res.x, d)
            parts.append(pd.DataFrame({"r": d.r[n:stop], "ll": ll[n:stop], "s2": s2[n:stop], "nu": nu[n:stop],
                                       "lam": lam[n:stop], "mu": m.expand(res.x)[0]}, index=d.dates[n:stop]))
        out[m.name] = pd.concat(parts)
        final = m.fit(whole, prev)
        params[m.name] = pd.Series(m.expand(final.x), index=range(len(m.base)))
        params[m.name].attrs["nll"] = final.fun
    return code, out, params


def forecast_all(returns, ranges, workers=None):
    jobs = [(c, returns[c].dropna(), ranges[c].dropna() if c in ranges else None) for c in returns]
    forecasts, params, t0 = {}, {}, time.time()
    with mproc.get_context("spawn").Pool(workers or mproc.cpu_count()) as pool:
        for code, out, par in pool.imap_unordered(forecast_market, jobs):
            forecasts[code], params[code] = out, par
            print(f"  {cd.MARKETS[code].name:18s} {len(out[MAIN]):5d} forecasts  ({time.time() - t0:.0f}s)", flush=True)
    order = [c for c in returns if c in forecasts]
    return {c: forecasts[c] for c in order}, {c: params[c] for c in order}


RULE = "60-day volatility, normal tail"
RULE_TAIL = "60-day volatility, own past tail"
SIDES = {"long": 1, "short": -1}


def rule_forecasts(r):
    """The desk's rule for one market: EWMA volatility known at the previous close times a tail multiple, either the
    normal one or the average of the market's own past standardized tail days (last 2000 sessions, set each January)."""
    r = r.dropna()
    s = np.sqrt((r ** 2).ewm(halflife=HALFLIFE, min_periods=HALFLIFE).mean()).shift(1)
    v0 = -float(stats.norm.ppf(ALPHA))
    e0 = float(stats.norm.pdf(v0) / ALPHA)
    out = {RULE: {}, RULE_TAIL: {}}
    for side, sign in SIDES.items():
        z = sign * r / s
        v, e = pd.Series(np.nan, r.index), pd.Series(np.nan, r.index)
        for y in range(FIRST_YEAR, r.index[-1].year + 1):
            past = np.sort(z[z.index < f"{y}-01-01"].dropna().to_numpy()[-2000:])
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
    if len(np.unique(lam)) > 200:  # time-varying skewness: interpolate the multiples on a grid of lam, year by year
        v, e = np.empty(len(f)), np.empty(len(f))
        for n in np.unique(nu):
            m = nu == n
            grid = np.linspace(lam[m].min() - 1e-9, lam[m].max() + 1e-9, 41)
            gv, ge = ex.tail(alpha, np.full(41, n), grid, sign)
            v[m], e[m] = np.interp(lam[m], grid, gv), np.interp(lam[m], grid, ge)
    else:
        pairs, inv = np.unique(np.column_stack([nu, lam]), axis=0, return_inverse=True)
        gv, ge = ex.tail(alpha, pairs[:, 0], pairs[:, 1], sign)
        v, e = gv[inv.ravel()], ge[inv.ravel()]
    mu = f["mu"].to_numpy() * sign
    return pd.DataFrame({"v": v * s - mu, "e": e * s - mu}, index=f.index)


def daily_scores(forecasts, returns):
    """Long table: market, side, model, date, P&L of the position, VaR, ES, breach and FZ0 loss."""
    parts = []
    for code, models in forecasts.items():
        r = returns[code].dropna()
        idx = models[MAIN].index
        rules = rule_forecasts(r)
        for side, sign in SIDES.items():
            tails = {n: rules[n][side].reindex(idx) for n in rules}
            tails |= {n: model_tails(f, side) for n, f in models.items()}
            x = sign * r.reindex(idx)
            for name, t in tails.items():
                parts.append(pd.DataFrame({"market": code, "side": side, "model": name, "x": x, "v": t.v, "e": t.e,
                                           "hit": x < -t.v, "loss": ex.fz0(x, -t.v, -t.e, ALPHA)}, index=idx))
    return pd.concat(parts).rename_axis("date").reset_index()


def summarize(scores, forecasts, markets=None, start=None, stop=None, ref=RULE):
    """One row per model: coverage and accuracy of the expected shortfall, long and short, pooled over markets."""
    s = scores
    if markets is not None:
        s = s[s.market.isin(markets)]
    if start:
        s = s[s.date >= start]
    if stop:
        s = s[s.date < stop]
    names = [n for n in s.model.unique() if s[s.model == n].market.nunique() == s.market.nunique()]
    rows = {}
    base_ll = f"GARCH / {SYM}"
    for n in names:
        row = {}
        if n not in (RULE, RULE_TAIL):
            row["log score vs GARCH-t"] = sum(
                (f[n].ll - f[base_ll].ll).loc[start:stop].sum() for c, f in forecasts.items() if markets is None or c in markets)
        for side in SIDES:
            m = s[(s.model == n) & (s.side == side)]
            per = m.groupby("market").hit.agg(["sum", "size"])
            hit = m[m.hit]
            row[f"{side}: breaches %"] = 100 * m.hit.mean()
            row[f"{side}: markets rejected"] = sum(ex.kupiec(np.arange(t) < h, ALPHA)[1] < 0.05 for h, t in per.to_numpy())
            row[f"{side}: loss / ES on breach"] = (-hit.x / hit.e).mean()
            by_day = m.groupby("date").loss.mean()
            row[f"{side}: FZ0"] = m.loss.mean()
            if n != ref:
                other = s[(s.model == ref) & (s.side == side)].groupby("date").loss.mean()
                row[f"{side}: DM t"] = ex.dm_test((other - by_day).to_numpy())[0]
        rows[n] = row
    return pd.DataFrame(rows).T


STATES = {"after a strong rise": lambda t: t > 1, "no trend": lambda t: t.abs() <= 1 / 3, "after a strong fall": lambda t: t < -1}


def shocks(returns):
    """Daily returns over the 60-day volatility, with the past year's trend, both known at the previous close."""
    parts = []
    for c in returns:
        r = returns[c].dropna()
        s = np.sqrt((r ** 2).ewm(halflife=HALFLIFE, min_periods=HALFLIFE).mean()).shift(1)
        trend = r.rolling(TREND).sum() / (r.rolling(TREND).std() * math.sqrt(TREND))
        parts.append(pd.DataFrame({"market": c, "z": r / s, "trend": trend.shift(1)}).dropna())
    return pd.concat(parts).rename_axis("date").reset_index()


def trend_tails(d, size=3.0):
    """Days per 1000 with a move beyond ``size`` 60-day volatilities, by the trend of the past year. No model involved."""
    rows = {}
    periods = {"1991-2026": slice(None), "1991-2004": slice(None, "2004"), "2005-2015": slice("2005", "2015"), "2016-2026": slice("2016", None)}
    dd = d.set_index("date").sort_index()
    groups = {**{k: dd.loc[v] for k, v in periods.items()}, **{s: dd[dd.market.map(lambda c: cd.MARKETS[c].sector) == s] for s in cd.SECTORS}}
    for name, g in groups.items():
        rows[name] = {f"{move} {state}": 1000 * (sign * g.z[pick(g.trend)] > size).mean()
                      for move, sign in (("drops", -1), ("jumps", 1)) for state, pick in STATES.items()}
    return pd.DataFrame(rows).T


def trend_tail_ratio(d, size=3.0, block=4, draws=5000):
    """Large drops after a strong rise relative to no trend, with a 90 % interval from blocks of four quarters."""
    d = d.assign(q=d.date.dt.to_period("Q"), hit=d.z < -size)
    cells = [d[STATES[s](d.trend)].groupby("q").hit.agg(["sum", "size"]) for s in ("after a strong rise", "no trend")]
    x = cells[0].join(cells[1], how="outer", lsuffix="_a", rsuffix="_b").fillna(0).to_numpy()
    ratio = lambda v: (v[0] / v[1]) / (v[2] / v[3])
    rng = np.random.default_rng(0)
    n = len(x)
    boot = [ratio(x[((rng.integers(0, n, n // block + 1)[:, None] + np.arange(block)) % n).ravel()[:n]].sum(0)) for _ in range(draws)]
    per = [g[STATES[s](g.trend)].hit.mean() for _, g in d.groupby("market") for s in ("after a strong rise", "no trend")]
    more = sum(a > b for a, b in zip(per[::2], per[1::2]))
    return ratio(x.sum(0)), *np.percentile(boot, [5, 95]), more, d.market.nunique()


def by_trend(scores, d, models):
    """Coverage of the limits for positions with, against and without a strong 12-month trend."""
    trend = d.set_index(["market", "date"]).trend
    aligned = trend.reindex(pd.MultiIndex.from_frame(scores[["market", "date"]])).to_numpy() * scores.side.map(SIDES).to_numpy()
    rows = []
    for state, m in (("with a strong trend", aligned > 1), ("against a strong trend", aligned < -1), ("no strong trend", np.abs(aligned) <= 1)):
        for n in models:
            q = scores[m & (scores.model == n).to_numpy()]
            hit = q[q.hit]
            rows.append({"position": state, "model": n, "breaches %": 100 * q.hit.mean(), "loss / ES on breach": (-hit.x / hit.e).mean()})
    return pd.DataFrame(rows).set_index(["position", "model"])


def compare(scores, forecasts, a, b, markets=None):
    """Tests of model ``a`` against ``b``: log score and FZ0 loss of each side, daily sums or means over markets."""
    row = {"model": a, "against": b}
    if b not in (RULE, RULE_TAIL):
        for label, start, stop in (("", None, None), (" 2005-2015", None, "2015"), (" 2016-2026", "2016", None)):
            d = pd.concat([f[a].ll - f[b].ll for c, f in forecasts.items() if a in f and (markets is None or c in markets)], axis=1).loc[start:stop]
            row["log score" + label] = d.sum(axis=1).sum()
            row["t" + label] = ex.dm_test(d.sum(axis=1).to_numpy())[0]
    s = scores if markets is None else scores[scores.market.isin(markets)]
    for side in SIDES:
        q = s[s.side == side]
        x = (q[q.model == b].groupby("date").loss.mean() - q[q.model == a].groupby("date").loss.mean()).dropna()
        row[f"{side} t"], row[f"{side} p"] = ex.dm_test(x.to_numpy())
    return row


INK, INK2, SURFACE, GRID, AXIS = "#0b0b0b", "#52514e", "#fcfcfb", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"


def _axes(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_title(title, loc="left", color=INK, fontsize=11)


def _bars(ax, x, series, fmt, width=0.38):
    n = len(series)
    for k, (label, values, color) in enumerate(series):
        pos = np.asarray(x) + (k - (n - 1) / 2) * width
        ax.bar(pos, values, width=width, color=color, edgecolor=SURFACE, linewidth=1.5, label=label)
        for p, v in zip(pos, values):
            ax.text(p, v, fmt.format(v), ha="center", va="bottom", fontsize=9, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)


def plot_trend(tails, limits, path):
    """Left: large moves by the trend of the past year. Right: how often the limit of a position with the trend failed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"wspace": 0.16})
    fig.patch.set_facecolor(SURFACE)
    row, states = tails.loc["1991-2026"], ["after a strong fall", "no trend", "after a strong rise"]
    _bars(a, range(3), [("drop", [row[f"drops {s}"] for s in states], ORANGE), ("jump", [row[f"jumps {s}"] for s in states], BLUE)], "{:.1f}")
    a.set_xticks(range(3), states)
    _axes(a, "Days per 1000 with a move beyond 3 volatilities")
    a.set_ylim(0, 10.8)
    a.set_xlabel("return of the past 12 months", color=INK2, fontsize=9)
    order = ["against a strong trend", "no strong trend", "with a strong trend"]
    _bars(b, range(3), [("60-day volatility rule", [limits.loc[(s, RULE), "breaches %"] for s in order], AXIS),
                        ("GARCH with Hansen's skewed t", [limits.loc[(s, MAIN), "breaches %"] for s in order], BLUE)], "{:.1f}%")
    b.axhline(100 * ALPHA, color=INK2, linewidth=1.0, linestyle="--")
    b.text(2.48, 100 * ALPHA, "promised:\n2.5%", color=INK2, fontsize=9, ha="left", va="center", linespacing=1.3)
    b.set_xticks(range(3), order)
    b.set_xlim(-0.5, 2.45)
    b.set_ylim(0, 4.3)
    _axes(b, "Days on which a position lost more than its 97.5% limit")
    b.set_xlabel("direction of the position", color=INK2, fontsize=9)
    for ax in (a, b):
        ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left", ncol=2)
    fig.suptitle("After a strong trend the tail against the trend grows, and the volatility rule does not see it",
                 x=0.125, y=1.02, ha="left", color=INK, fontsize=13)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_models(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in table.index if n not in (RULE, RULE_TAIL)]
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True, gridspec_kw={"wspace": 0.08})
    fig.patch.set_facecolor(SURFACE)
    panels = [("log score vs GARCH-t", "Log score gain over GARCH / t", "{:.0f}"), ("long", "Long: lower tail loss than the rule, %", "{:.1f}"),
              ("short", "Short: lower tail loss than the rule, %", "{:.1f}")]
    for ax, (col, title, fmt) in zip(axes, panels):
        v = table.loc[names, col] if col in table else 100 * (1 - table.loc[names, f"{col}: FZ0"] / table.loc[RULE, f"{col}: FZ0"])
        colors = [ORANGE if n == MAIN else BLUE for n in names]
        ax.barh(y, v, height=0.7, color=colors, edgecolor=SURFACE)
        for yy, x in zip(y, v):
            ax.text(max(x, 0), yy, " " + fmt.format(x), va="center", fontsize=9, color=INK2)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.axvline(0, color=INK2, linewidth=0.8)
        ax.set_xlim(min(0, v.min() * 1.15), v.max() * 1.18)
        _axes(ax, title)
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def trend_t(r, p):
    """Robust (quasi-ML) t-statistic of l_trend at the whole-sample estimate."""
    m, d = BY_NAME[MAIN], build_data(r)
    q = p[m.free]
    se = ex.robust_standard_errors(lambda v: m.nll(v, d), lambda v: m.path(v, d)[0], q, m.bounds)
    return q[-1] / se[-1]


def markdown(df, digits):
    """A small markdown table; ``digits`` maps columns to decimals (default 2)."""
    df = df.reset_index()
    cell = lambda c, v: "" if v is None or (isinstance(v, float) and math.isnan(v)) else (f"{v:.{digits.get(c, 2)}f}" if isinstance(v, (float, np.floating)) else str(v))
    rows = [" | ".join(cell(c, v) for c, v in zip(df.columns, r)) for r in df.itertuples(index=False)]
    return "\n".join([f"| {' | '.join(map(str, df.columns))} |", "|" + "---|" * len(df.columns), *(f"| {r} |" for r in rows)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cached", action="store_true", help=f"score the forecasts saved in {CACHE} instead of estimating again")
    ap.add_argument("--workers", type=int, help="processes (default: all cores)")
    a = ap.parse_args(argv)
    returns = cd.load_returns()
    if a.cached:
        forecasts, params = pd.read_pickle(CACHE)
    else:
        forecasts, params = forecast_all(returns, cd.load_ranges(), a.workers)
        pd.to_pickle((forecasts, params), CACHE)

    RESULTS.mkdir(exist_ok=True)
    scores = daily_scores(forecasts, returns)
    ranged = [c for c in forecasts if f"EGARCH-X / {SKEW}" in forecasts[c]]
    table, table_x = summarize(scores, forecasts), summarize(scores, forecasts, ranged)
    d = shocks(returns)
    tails, ratio = trend_tails(d), trend_tail_ratio(d)
    limits = by_trend(scores, d, [RULE, RULE_TAIL, f"EGARCH / {SKEW}", MAIN])
    const, sym = f"EGARCH / {SKEW}", f"EGARCH / {SYM}"
    tests = pd.DataFrame([compare(scores, forecasts, const, sym), compare(scores, forecasts, MAIN, const),
                          compare(scores, forecasts, f"EGARCH / {SHOCK}", const), compare(scores, forecasts, MAIN, RULE),
                          compare(scores, forecasts, MAIN, RULE_TAIL), compare(scores, forecasts, MAIN_X, MAIN, ranged)])
    par = pd.DataFrame({cd.MARKETS[c].name: params[c][MAIN].set_axis(ex.PARAM_NAMES) for c in params}).T.drop(columns=["delta_rv", "l_shock"])
    par["robust t of l_trend"] = [trend_t(returns[c], params[c][MAIN].to_numpy()) for c in params]
    for name, t in (("model_scores", table), ("model_scores_range", table_x), ("tests", tests.set_index("model")), ("trend_tails", tails),
                    ("limits_by_trend", limits), ("parameters", par)):
        t.to_csv(RESULTS / f"{name}.csv", float_format="%.4f")
    plot_trend(tails, limits, RESULTS / "tails_by_trend.png")
    plot_models(table, RESULTS / "model_comparison.png")

    dg = {c: 0 for c in table.columns if "rejected" in c or "log score" in c} | {c: 3 for c in table.columns if "FZ0" in c}
    negative = int((par["l_trend"] < 0).sum())
    text = f"""# Results

Written by `python compare_garch.py`. Forecasts one session ahead, {FIRST_YEAR} to {returns.index[-1].date()}, parameters re-estimated every
January; {len(forecasts)} markets, {len(scores) // (2 * scores.model.nunique()) if len(ranged) == len(forecasts) else sum(len(f[MAIN]) for f in forecasts.values())} forecasts per model. Limits: expected shortfall 97.5 %.

## Models, all markets

{markdown(table.rename_axis("model"), dg)}

DM t: Diebold-Mariano test of the FZ0 loss against the 60-day rule with a normal tail, positive = the model is better.
Markets rejected: Kupiec test of the breach rate at 5 %.

## Models, the {len(ranged)} markets with a daily range

{markdown(table_x.rename_axis("model"), dg)}

## Tests

{markdown(tests.set_index("model"), {c: 0 for c in tests if c.startswith("log score")} | {c: 3 for c in tests if c.endswith(" p")})}

## Days per 1000 with a move beyond three 60-day volatilities, by the trend of the past year

{markdown(tails.rename_axis("sample"), {c: 1 for c in tails})}

Large drops after a strong rise against no trend: {ratio[0]:.2f} times as many, 90 % interval {ratio[1]:.2f} to {ratio[2]:.2f} (blocks of four
quarters); more in {ratio[3]} of {ratio[4]} markets. `l_trend` is negative in {negative} of {len(par)} markets.

## Limits by the direction of the position

{markdown(limits, {"loss / ES on breach": 3})}

## Parameters of the market model, whole sample

{markdown(par.rename_axis("market"), {c: 3 for c in par})}
"""
    (RESULTS / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
