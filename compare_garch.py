import math
import time
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.special as sp
import scipy.stats as stats
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numba import njit

import egarch_nu_t as nt
import egarch_x_skewt as ex

DATA_START, DATA_END = "2005-01-01", "2026-01-01"
SHORT = ("2019-01-01", "2021-01-01")
IN_SAMPLE = ("2005-01-01", "2019-01-01")
OUT_SAMPLE_END = "2026-01-01"
REFIT_YEARS = 1  # re-estimate every REFIT_YEARS on an expanding window; 0 = one fit on IN_SAMPLE
DM_LAGS = 5
OUT_PNG = "garch_comparison.png"
SHOW_PLOT = True


@dataclass
class Data:
    dates: pd.DatetimeIndex
    r: np.ndarray
    x_rv: np.ndarray
    x_vol: np.ndarray
    rv: np.ndarray
    vol: np.ndarray
    s2_init: float

    def head(self, n):
        return Data(self.dates[:n], self.r[:n], self.x_rv[:n], self.x_vol[:n],
                    self.rv[:n], self.vol[:n], self.s2_init)


def build_data(df, start, end, center_end=None):
    start_ts = pd.Timestamp(start)
    s = df.loc[start_ts:pd.Timestamp(end) - pd.Timedelta(days=1)]
    if s[["r", "rv", "vol_rel"]].isna().any().any():
        raise RuntimeError("Missing data; increase the warm-up period.")
    warm = df.loc[start_ts - pd.Timedelta(days=ex.WARMUP_CALENDAR_DAYS):start_ts - pd.Timedelta(days=1), "r"]
    log_rv = np.log(np.maximum(s["rv"].to_numpy(np.float64), 1e-4))
    mask = s.index < pd.Timestamp(center_end) if center_end else np.ones(len(s), bool)
    return Data(s.index, s["r"].to_numpy(np.float64), log_rv - log_rv[mask].mean(),
                np.log(s["vol_rel"].to_numpy(np.float64)), s["rv"].to_numpy(np.float64),
                s["vol_rel"].to_numpy(np.float64), float(np.mean(warm.dropna().to_numpy() ** 2)))


@njit(cache=True)
def gjr_x_filter(p, r, rv, vol, s2_init):
    mu, omega, alpha, gamma, beta = p[0], p[1], p[2], p[3], p[4]
    pi_rv, pi_v, nu, lam = p[5], p[6], p[7], p[8]
    logc, ka, kb = ex.skewt_consts(nu, lam)
    T = r.shape[0]
    s2 = np.empty(T)
    ll = np.empty(T)
    for t in range(T):
        if t == 0:
            s2[0] = s2_init
        else:
            e = r[t - 1] - mu
            arch = alpha + gamma if e < 0.0 else alpha
            s2[t] = max(omega + arch * e * e + beta * s2[t - 1] + pi_rv * rv[t - 1] + pi_v * vol[t - 1], 1e-8)
        z = (r[t] - mu) / math.sqrt(s2[t])
        ll[t] = ex.skewt_logpdf(z, nu, lam, logc, ka, kb) - 0.5 * math.log(s2[t])
    return ll, s2


@njit(cache=True)
def tgarch_filter(p, r, s2_init):
    mu, omega, alpha, gamma, beta, nu, lam = p[0], p[1], p[2], p[3], p[4], p[5], p[6]
    logc, ka, kb = ex.skewt_consts(nu, lam)
    T = r.shape[0]
    s = np.empty(T)
    ll = np.empty(T)
    for t in range(T):
        if t == 0:
            s[0] = math.sqrt(s2_init)
        else:
            e = r[t - 1] - mu
            arch = alpha + gamma if e < 0.0 else alpha
            s[t] = max(omega + arch * abs(e) + beta * s[t - 1], 1e-4)
        ll[t] = ex.skewt_logpdf((r[t] - mu) / s[t], nu, lam, logc, ka, kb) - math.log(s[t])
    return ll, s * s


@njit(cache=True)
def realized_garch_filter(p, r, x, vol, s2_init):
    """Log-linear Realized GARCH(1,1) of Hansen, Huang and Shek (2012), with an optional volume term.

    ln h_t = omega + beta ln h_{t-1} + gamma ln x_{t-1} + delta_vol vol_{t-1}
    ln x_t = xi + phi ln h_t + tau1 z_t + tau2 (z_t^2 - 1) + u_t,  u_t ~ N(0, sigma_u^2)

    ``x`` is the centered log realized measure (x_rv). Returns the log density of the return, the log density of the
    realized measure given the return, and h_t.
    """
    mu, omega, beta, gamma, xi, phi = p[0], p[1], p[2], p[3], p[4], p[5]
    tau1, tau2, sig_u, d_vol, nu, lam = p[6], p[7], p[8], p[9], p[10], p[11]
    logc, ka, kb = ex.skewt_consts(nu, lam)
    T = r.shape[0]
    ln_h = np.empty(T)
    ll_r = np.empty(T)
    ll_x = np.empty(T)
    for t in range(T):
        if t == 0:
            ln_h[0] = math.log(s2_init)
        else:
            ln_h[t] = omega + beta * ln_h[t - 1] + gamma * x[t - 1] + d_vol * vol[t - 1]
            ln_h[t] = min(max(ln_h[t], -12.0), 8.0)
        z = (r[t] - mu) * math.exp(-0.5 * ln_h[t])
        ll_r[t] = ex.skewt_logpdf(z, nu, lam, logc, ka, kb) - 0.5 * ln_h[t]
        u = x[t] - xi - phi * ln_h[t] - tau1 * z - tau2 * (z * z - 1.0)
        ll_x[t] = -0.5 * (math.log(2.0 * math.pi) + 2.0 * math.log(sig_u) + (u / sig_u) ** 2)
    return ll_r, ll_x, np.exp(ln_h)


@njit(cache=True)
def realized_egarch_filter(p, r, x, vol, s2_init):
    """Realized EGARCH(1,1) of Hansen and Huang (2016), with an optional volume term.

    ln h_t = omega + beta ln h_{t-1} + tau1 z_{t-1} + tau2 (z_{t-1}^2 - 1) + gamma u_{t-1} + delta_vol vol_{t-1}
    ln x_t = xi + phi ln h_t + d1 z_t + d2 (z_t^2 - 1) + u_t,  u_t ~ N(0, sigma_u^2)
    """
    mu, omega, beta, tau1, tau2, gamma = p[0], p[1], p[2], p[3], p[4], p[5]
    xi, phi, d1, d2, sig_u, d_vol, nu, lam = p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13]
    logc, ka, kb = ex.skewt_consts(nu, lam)
    T = r.shape[0]
    ln_h = np.empty(T)
    ll_r = np.empty(T)
    ll_x = np.empty(T)
    z_prev, u_prev = 0.0, 0.0
    for t in range(T):
        if t == 0:
            ln_h[0] = math.log(s2_init)
        else:
            ln_h[t] = (omega + beta * ln_h[t - 1] + tau1 * z_prev + tau2 * (z_prev * z_prev - 1.0)
                       + gamma * u_prev + d_vol * vol[t - 1])
            ln_h[t] = min(max(ln_h[t], -12.0), 8.0)
        z = (r[t] - mu) * math.exp(-0.5 * ln_h[t])
        ll_r[t] = ex.skewt_logpdf(z, nu, lam, logc, ka, kb) - 0.5 * ln_h[t]
        u = x[t] - xi - phi * ln_h[t] - d1 * z - d2 * (z * z - 1.0)
        ll_x[t] = -0.5 * (math.log(2.0 * math.pi) + 2.0 * math.log(sig_u) + (u / sig_u) ** 2)
        z_prev, u_prev = z, u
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
    return p[2] + p[3] >= 0.0 and p[2] + p[3] * skewt_neg_m2(p[7], p[8]) + p[4] < 1.0


def tgarch_ok(p):
    return p[2] + p[3] >= 0.0 and p[4] + (p[2] + 0.5 * p[3]) * ex.skewt_e_abs(p[5], p[6]) < 1.0


def run_gjr_x(p, d):
    ll, s2 = gjr_x_filter(p, d.r, d.rv, d.vol, d.s2_init)
    return ll, s2, np.full(len(ll), p[7]), np.full(len(ll), p[8])


def run_tgarch(p, d):
    ll, s2 = tgarch_filter(p, d.r, d.s2_init)
    return ll, s2, np.full(len(ll), p[5]), np.full(len(ll), p[6])


def run_egarch_x(p, d):
    ll, ln_s2 = ex.run_filter(p, d.r, d.x_rv, d.x_vol, d.s2_init)
    return ll, np.exp(ln_s2), np.full(len(ll), p[7]), np.full(len(ll), p[8])


def run_realized(p, d):
    ll_r, _, s2 = realized_garch_filter(p, d.r, d.x_rv, d.x_vol, d.s2_init)
    return ll_r, s2, np.full(len(ll_r), p[10]), np.full(len(ll_r), p[11])


def realized_joint(p, d):
    ll_r, ll_x, _ = realized_garch_filter(p, d.r, d.x_rv, d.x_vol, d.s2_init)
    return ll_r + ll_x


def run_realized_e(p, d):
    ll_r, _, s2 = realized_egarch_filter(p, d.r, d.x_rv, d.x_vol, d.s2_init)
    return ll_r, s2, np.full(len(ll_r), p[12]), np.full(len(ll_r), p[13])


def realized_e_joint(p, d):
    ll_r, ll_x, _ = realized_egarch_filter(p, d.r, d.x_rv, d.x_vol, d.s2_init)
    return ll_r + ll_x


def realized_ok(p):
    return abs(p[2] + p[3] * p[5]) < 1.0  # persistence of ln h: beta + gamma * phi


def t_logpdf(z2, nu):
    w = nu - 2.0
    return (sp.gammaln(0.5 * (nu + 1)) - sp.gammaln(0.5 * nu)
            - 0.5 * np.log(np.pi * w) - 0.5 * (nu + 1) * np.log1p(z2 / w))


def run_egarch_nu_t(p, d):
    _, ln_s2, nu, *_ = nt.egarch_x_filter(p, d.r, d.x_rv, d.x_vol, d.s2_init)
    z2 = (d.r - p[0]) ** 2 * np.exp(-ln_s2)
    return t_logpdf(z2, nu) - 0.5 * ln_s2, np.exp(ln_s2), nu, np.zeros(len(nu))


class Model:
    """A variance model with a return distribution.

    ``objective`` is the log likelihood maximized in estimation; by default the log density of the returns. Realized
    GARCH maximizes the joint likelihood of returns and the realized measure, but its forecasts are scored, like every
    other model's, on the returns alone (the partial log likelihood of Hansen, Huang and Shek 2012).
    """

    def __init__(self, variance, dist, names, bounds, fixed, run, check=None, objective=None):
        self.variance, self.dist = variance, dist
        self.name = f"{variance} / {dist}"
        self.free = [i for i, n in enumerate(names) if n not in fixed]
        self.names = [names[i] for i in self.free]
        self.bounds = [bounds[i] for i in self.free]
        self.base = np.zeros(len(names))
        for n, v in fixed.items():
            self.base[names.index(n)] = v
        self.run, self.check = run, check
        self.objective = objective if objective is not None else (lambda p, d: run(p, d)[0])

    @property
    def k(self):
        return len(self.free)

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

    def fit(self, d):
        res = opt.differential_evolution(self.nll, bounds=self.bounds, args=(d,), **ex.DE_OPTIONS)
        lo, hi = np.array(self.bounds).T
        res.at_bound = [n for n, x, a, b in zip(self.names, res.x, lo, hi)
                        if min(x - a, b - x) < 1e-4 * (b - a)]
        return res

    def path(self, q, d):
        return self.run(self.expand(q), d)

    def return_loglik(self, q, d):
        return float(self.path(q, d)[0].sum())


GJ_NAMES = ["mu", "omega", "alpha", "gamma", "beta", "pi_rv", "pi_v", "nu", "lam"]
GJ_BOUNDS = [(-0.5, 0.5), (1e-6, 1.0), (0.0, 0.5), (-0.3, 0.5), (0.0, 0.999),
             (0.0, 1.0), (0.0, 1.0), (3.0, 20.0), (-0.9, 0.9)]
TG_NAMES = ["mu", "omega", "alpha", "gamma", "beta", "nu", "lam"]
RG_NAMES = ["mu", "omega", "beta", "gamma", "xi", "phi", "tau1", "tau2", "sigma_u", "delta_vol", "nu", "lam"]
RE_NAMES = ["mu", "omega", "beta", "tau1", "tau2", "gamma", "xi", "phi", "d1", "d2", "sigma_u", "delta_vol", "nu", "lam"]
RE_BOUNDS = [(-0.5, 0.5), (-1.0, 1.0), (0.3, 0.999), (-0.4, 0.2), (-0.2, 0.3), (0.0, 1.0), (-3.0, 3.0), (0.2, 2.0),
             (-1.0, 1.0), (-0.5, 0.5), (0.05, 3.0), (-0.5, 0.5), (3.0, 20.0), (-0.9, 0.9)]
RG_BOUNDS = [(-0.5, 0.5), (-1.0, 1.0), (0.0, 0.999), (0.0, 1.0), (-3.0, 3.0), (0.2, 2.0),
             (-1.0, 1.0), (-0.5, 0.5), (0.05, 3.0), (-0.5, 0.5), (3.0, 20.0), (-0.9, 0.9)]
TG_BOUNDS = [(-0.5, 0.5), (1e-6, 1.0), (0.0, 0.5), (-0.3, 0.5), (0.0, 0.999), (3.0, 20.0), (-0.9, 0.9)]

VARIANCE_MODELS = [
    ("GARCH(1,1)", GJ_NAMES, GJ_BOUNDS, {"gamma": 0.0, "pi_rv": 0.0, "pi_v": 0.0}, run_gjr_x, gjr_ok),
    ("GJR-GARCH(1,1)", GJ_NAMES, GJ_BOUNDS, {"pi_rv": 0.0, "pi_v": 0.0}, run_gjr_x, gjr_ok),
    ("TGARCH(1,1)", TG_NAMES, TG_BOUNDS, {}, run_tgarch, tgarch_ok),
    ("EGARCH(1,1)", ex.PARAM_NAMES, ex.BOUNDS, {"delta_rv": 0.0, "delta_vol": 0.0}, run_egarch_x, None),
    ("GARCH-X", GJ_NAMES, GJ_BOUNDS, {"gamma": 0.0}, run_gjr_x, gjr_ok),
    ("EGARCH-X", ex.PARAM_NAMES, ex.BOUNDS, {}, run_egarch_x, None),
    ("Realized GARCH", RG_NAMES, RG_BOUNDS, {"delta_vol": 0.0}, run_realized, realized_ok),
    ("Realized EGARCH", RE_NAMES, RE_BOUNDS, {"delta_vol": 0.0}, run_realized_e, None),
    ("Realized EGARCH-X", RE_NAMES, RE_BOUNDS, {}, run_realized_e, None),
]
JOINT = {"Realized GARCH": realized_joint, "Realized EGARCH": realized_e_joint, "Realized EGARCH-X": realized_e_joint}
SYM, SKEW = "t", "skew-t"
MODELS = [Model(v, dist, names, bounds, {**fixed, **dfix}, run, check, JOINT.get(v))
          for v, names, bounds, fixed, run, check in VARIANCE_MODELS
          for dist, dfix in ((SYM, {"lam": 0.0}), (SKEW, {}))]
MODELS.append(Model("EGARCH-X nu_t", SYM, nt.PARAM_NAMES, nt.BOUNDS, {}, run_egarch_nu_t))
REF = f"EGARCH-X / {SKEW}"
BASE = f"GARCH(1,1) / {SYM}"


def dm_test(d, lags=DM_LAGS):
    d = np.asarray(d, float)
    T, m = len(d), d.mean()
    u = d - m
    var = u @ u / T
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / T
    t = m / math.sqrt(var / T)
    return t, 2 * stats.norm.sf(abs(t))


def var_quantile(mu, s2, nu, lam, a):
    return mu + np.sqrt(s2) * ex.skewt_ppf(a, nu, lam)


def lr_skew_pvalues(loglik):
    out = {}
    for name, ll in loglik.items():
        sym = name.replace(f"/ {SKEW}", f"/ {SYM}")
        if name.endswith(SKEW) and sym in loglik:
            out[name] = stats.chi2.sf(max(2 * (ll - loglik[sym]), 0.0), 1)
    return out


def kupiec_band(T, a, level=0.05):
    ok = [x / T for x in range(T + 1) if ex.kupiec(np.arange(T) < x, a)[1] >= level]
    return min(ok), max(ok)


def fmt_params(model, x):
    return "  ".join(f"{n}={v:.4g}" for n, v in zip(model.names, x))


def fit_all(d):
    fits = {}
    for m in MODELS:
        t0 = time.time()
        res = m.fit(d)
        fits[m.name] = res
        flag = f"  [at bound: {', '.join(res.at_bound)}]" if res.at_bound else ""
        print(f"  {m.name:24s} {time.time() - t0:5.1f}s  {fmt_params(m, res.x)}{flag}", flush=True)
    return fits


def in_sample_table(df):
    d = build_data(df, *SHORT)
    T = len(d.r)
    print(f"\n=== A. In sample: {ex.TICKER} {d.dates[0].date()} .. {d.dates[-1].date()}, T = {T} ===")
    fits = fit_all(d)
    rows = []
    for m in MODELS:
        ll = m.return_loglik(fits[m.name].x, d)
        rows.append({"model": m.name, "k": m.k, "log L": ll, "AIC": 2 * m.k - 2 * ll, "BIC": m.k * math.log(T) - 2 * ll})
    tab = pd.DataFrame(rows).set_index("model")
    tab["ΔAIC"] = tab["AIC"] - tab["AIC"].min()
    tab["ΔBIC"] = tab["BIC"] - tab["BIC"].min()
    tab["p LR lam=0"] = pd.Series(lr_skew_pvalues({n: -f.fun for n, f in fits.items()}))
    print("log L: log likelihood of the returns; Realized GARCH is estimated on the joint likelihood and its k includes")
    print("the measurement equation, so its AIC and BIC are conservative.")
    print()
    with pd.option_context("display.width", 200):
        print(tab.round({"log L": 2, "AIC": 2, "BIC": 2, "ΔAIC": 2, "ΔBIC": 2, "p LR lam=0": 4}).to_string())
    return tab


def refit_dates(first, end, years):
    if years <= 0:
        return [pd.Timestamp(first)]
    out, d = [], pd.Timestamp(first)
    while d < pd.Timestamp(end):
        out.append(d)
        d = d + pd.DateOffset(years=years)
    return out


def out_of_sample(df, refit_years=REFIT_YEARS):
    """Walk-forward evaluation: the parameters are re-estimated on all data before each refit date (expanding
    window, x_rv centered with the training mean only) and used for the forecasts up to the next refit date."""
    starts = refit_dates(IN_SAMPLE[1], OUT_SAMPLE_END, refit_years)
    blocks = {m.name: [] for m in MODELS}
    first_fits, n_oos_total = None, 0
    for b, start in enumerate(starts):
        stop = starts[b + 1] if b + 1 < len(starts) else pd.Timestamp(OUT_SAMPLE_END)
        full = build_data(df, IN_SAMPLE[0], OUT_SAMPLE_END, center_end=start)
        n_is = int((full.dates < start).sum())
        n_end = int((full.dates < stop).sum())
        if n_end <= n_is:
            continue
        print(f"\n=== B. Refit {b + 1}/{len(starts)}: estimation {full.dates[0].date()} .. {full.dates[n_is - 1].date()} "
              f"(T = {n_is}), forecasts {full.dates[n_is].date()} .. {full.dates[n_end - 1].date()} (T = {n_end - n_is}) ===")
        fits = fit_all(full.head(n_is))
        if first_fits is None:
            first_fits, first_n = fits, n_is
            first_ll = {m.name: m.return_loglik(fits[m.name].x, full.head(n_is)) for m in MODELS}
        for m in MODELS:
            x = fits[m.name].x
            ll, s2, nu, lam = (v[n_is:n_end] for v in m.path(x, full))
            blocks[m.name].append((ll, s2, nu, lam, np.full(n_end - n_is, m.expand(x)[0])))
        n_oos_total += n_end - n_is
        last = full
    n_first = int((last.dates < pd.Timestamp(IN_SAMPLE[1])).sum())
    r, rv = last.r[n_first:], np.maximum(last.rv[n_first:], 1e-4)
    n_oos = len(r)
    assert n_oos == n_oos_total
    how = f"refitted every {refit_years} year(s)" if refit_years > 0 else "estimated once"
    period = (f"{how} on an expanding window from {last.dates[0].year}, "
              f"forecasts {last.dates[n_first].year}–{last.dates[-1].year}, {n_oos} sessions")

    paths, rows = {}, []
    for m in MODELS:
        ll, s2, nu, lam, mu = (np.concatenate(parts) for parts in zip(*blocks[m.name]))
        paths[m.name] = ll
        ratio = rv / s2
        out = {}
        for a in (0.01, 0.05):
            hits = r < var_quantile(mu, s2, nu, lam, a)
            out[a] = (ex.kupiec(hits, a), ex.christoffersen(hits, a))
        rows.append({"model": m.name, "k": m.k, "in-sample BIC": m.k * math.log(first_n) - 2 * first_ll[m.name],
                     "log score": ll.sum(), "QLIKE": np.mean(ratio - np.log(ratio) - 1),
                     "VaR1% hits": 100 * out[0.01][0][0], "p Kupiec 1%": out[0.01][0][1],
                     "p indep. 1%": out[0.01][1][0], "p cond. cov. 1%": out[0.01][1][1],
                     "VaR5% hits": 100 * out[0.05][0][0], "p Kupiec 5%": out[0.05][0][1],
                     "p indep. 5%": out[0.05][1][0], "p cond. cov. 5%": out[0.05][1][1]})

    tab = pd.DataFrame(rows).set_index("model")
    tab.insert(3, "Δ vs GARCH/t", tab["log score"] - tab.loc[BASE, "log score"])
    dm = [dm_test(paths[n] - paths[REF]) if n != REF else (np.nan, np.nan) for n in tab.index]
    tab.insert(4, "DM t", [t for t, _ in dm])
    tab.insert(5, "p DM", [p for _, p in dm])
    tab["p LR lam=0"] = pd.Series(lr_skew_pvalues({n: -f.fun for n, f in first_fits.items()}))
    print("\nlog score: sum of forecast log densities (higher is better); QLIKE: lower is better;")
    print(f"DM t < 0: model worse than {REF}; VaR hits: % of days with a breach (targets 1% and 5%);")
    print("p indep.: Christoffersen test that breaches do not cluster; p cond. cov.: coverage and independence jointly;")
    print("in-sample BIC and p LR lam=0: first estimation window\n")
    with pd.option_context("display.width", 300):
        print(tab.round({"in-sample BIC": 1, "log score": 1, "Δ vs GARCH/t": 1, "DM t": 2,
                         "p DM": 3, "QLIKE": 4, "VaR1% hits": 2, "p Kupiec 1%": 3, "p indep. 1%": 3,
                         "p cond. cov. 1%": 3, "VaR5% hits": 2, "p Kupiec 5%": 3, "p indep. 5%": 3,
                         "p cond. cov. 5%": 3, "p LR lam=0": 4}).to_string())
    return tab, n_oos, period


def plot_comparison(tab, n_oos, period, path=OUT_PNG):
    surface, ink, ink2 = "#fcfcfb", "#0b0b0b", "#52514e"
    grid, axis_c, band_c = "#e1e0d9", "#c3c2b7", "#f0efec"
    colors = {SYM: "#2a78d6", SKEW: "#eb6834"}

    variances = list(dict.fromkeys(m.variance for m in MODELS))
    y = np.arange(len(variances))
    h = 0.38
    panels = [("Δ vs GARCH/t", "Out-of-sample log score\ngain over GARCH(1,1) / t", None),
              ("VaR1% hits", "VaR 1%: % of days with a breach", 0.01),
              ("VaR5% hits", "VaR 5%: % of days with a breach", 0.05)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), sharey=True,
                             gridspec_kw={"width_ratios": [1.5, 1, 1], "wspace": 0.12})
    fig.patch.set_facecolor(surface)
    for ax, (col, title, level) in zip(axes, panels):
        ax.set_facecolor(surface)
        ax.grid(axis="x", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=ink2, labelsize=9, length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(axis_c)
        if level is not None:
            lo, hi = kupiec_band(n_oos, level)
            ax.axvspan(100 * lo, 100 * hi, color=band_c, zorder=0)
            ax.axvline(100 * level, color=ink2, linewidth=1.0, linestyle="--")
        else:
            ax.axvline(0, color=ink2, linewidth=0.8)
        for dist, offset in ((SYM, -h / 2), (SKEW, h / 2)):
            names = [f"{v} / {dist}" for v in variances]
            vals = np.array([tab.loc[n, col] if n in tab.index else np.nan for n in names])
            ok = ~np.isnan(vals)
            ax.barh(y[ok] + offset, vals[ok], height=h, color=colors[dist], edgecolor=surface, linewidth=1.5)
            fmt = "{:+.0f}" if level is None else "{:.2f}"
            for yy, v in zip(y[ok] + offset, vals[ok]):
                ax.text(v, yy, " " + fmt.format(v), va="center", ha="left", fontsize=8, color=ink2)
        ax.set_title(title, loc="left", color=ink, fontsize=11)
        if level is not None:
            ax.set_xlim(0, max(tab[col].max() * 1.18, 100 * level * 1.6))
        else:
            ax.set_xlim(min(0, tab[col].min()) - 2, tab[col].max() * 1.15)
    axes[0].set_yticks(y, variances, color=ink2, fontsize=10)
    axes[0].invert_yaxis()
    handles = [Patch(color=colors[SYM], label="t distribution"),
               Patch(color=colors[SKEW], label="skewed t distribution"),
               Patch(facecolor=band_c, edgecolor=axis_c, label="Kupiec test does not reject coverage (p ≥ 0.05)"),
               Line2D([], [], color=ink2, linestyle="--", linewidth=1.0, label="target breach rate")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9,
               labelcolor=ink2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"{ex.TICKER}: GARCH models out of sample ({period})",
                 x=0.125, ha="left", color=ink, fontsize=13, y=1.0)

    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=surface)
    print(f"\n[INFO] Chart saved: {path}")
    if SHOW_PLOT and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def main():
    df = ex.load_data(ex.TICKER, DATA_START, DATA_END)
    in_sample_table(df)
    tab, n_oos, period = out_of_sample(df)
    plot_comparison(tab, n_oos, period)


if __name__ == "__main__":
    main()
