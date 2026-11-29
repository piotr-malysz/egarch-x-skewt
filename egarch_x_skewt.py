import hashlib
import math
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.special as sp
import scipy.stats as stats
import yfinance as yf
from numba import njit

TICKER = "SPY"
START_DATE = "2019-01-01"
END_DATE = "2021-01-01"
WARMUP_CALENDAR_DAYS = 120
VOLUME_WINDOW = 22
VAR_LEVELS = (0.01, 0.05)
OUT_PNG = "egarch_x_skewt.png"
SHOW_PLOT = True

LN_S2_BOUND = 10.0

PARAM_NAMES = ["mu", "omega", "alpha", "beta", "gamma", "delta_rv", "delta_vol", "nu", "lam"]
BOUNDS = [
    (-0.5, 0.5),
    (-1.0, 1.0),
    (-0.3, 0.5),
    (0.3, 0.998),
    (-0.4, 0.1),
    (0.0, 0.8),
    (-0.5, 0.5),
    (3.0, 20.0),
    (-0.9, 0.9),
]
DE_OPTIONS = dict(seed=42, maxiter=1000, popsize=15, tol=1e-8, polish=True)


DATA_DIR = Path("data")


def fetch_prices(ticker, fetch_start, end, refresh=False):
    """Daily OHLCV from yfinance, stored once in data/ and reused, so a rerun sees the same prices.

    Yahoo revises adjusted prices (dividends, splits) and old sessions, so the snapshot and its SHA-256 are what make
    the results reproducible. Delete the file or pass refresh=True to download again."""
    path = DATA_DIR / f"{ticker}_{pd.Timestamp(fetch_start).date()}_{pd.Timestamp(end).date()}.csv"
    if refresh or not path.exists():
        raw = yf.Ticker(ticker).history(start=fetch_start, end=end, auto_adjust=True)
        if raw.empty:
            raise RuntimeError(f"No data from yfinance for {ticker} ({pd.Timestamp(fetch_start).date()} .. {end}).")
        raw.index = raw.index.tz_localize(None).normalize()
        DATA_DIR.mkdir(exist_ok=True)
        raw[["Open", "High", "Low", "Close", "Volume"]].to_csv(path, index_label="Date")
    print(f"[data] {path} (sha256 {hashlib.sha256(path.read_bytes()).hexdigest()[:16]})")
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def load_data(ticker, start, end, warmup_days=WARMUP_CALENDAR_DAYS):
    fetch_start = pd.Timestamp(start) - pd.Timedelta(days=warmup_days)
    raw = fetch_prices(ticker, fetch_start, end)

    px = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
    tol = 1e-9
    valid = ((px[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
             & (px["High"] >= px[["Open", "Close"]].max(axis=1) * (1 - tol))
             & (px["Low"] <= px[["Open", "Close"]].min(axis=1) * (1 + tol))
             & (px["Volume"] > 0))
    if (~valid).any():
        print(f"[WARNING] Dropped {(~valid).sum()} sessions with inconsistent OHLCV: "
              f"{list(px.index[~valid].date)[:5]}")
    px = px[valid].copy()
    px["Open"] = px["Open"].clip(px["Low"], px["High"])
    px["Close"] = px["Close"].clip(px["Low"], px["High"])

    c_prev = px["Close"].shift(1)
    r_on = np.log(px["Open"] / c_prev)
    r_oc = np.log(px["Close"] / px["Open"])
    rng = np.log(px["High"] / px["Low"])
    gk = 0.5 * rng ** 2 - (2.0 * math.log(2.0) - 1.0) * r_oc ** 2

    df = pd.DataFrame(index=px.index)
    df["r"] = 100.0 * np.log(px["Close"] / c_prev)
    df["rv"] = 1e4 * (r_on ** 2 + gk)
    df["vol_rel"] = px["Volume"] / px["Volume"].shift(1).rolling(VOLUME_WINDOW).mean()
    return df


def prepare_sample(df, start, end):
    start_ts = pd.Timestamp(start)
    sample = df.loc[start_ts:pd.Timestamp(end) - pd.Timedelta(days=1)]
    warm = df.loc[:start_ts - pd.Timedelta(days=1), "r"].dropna()
    if len(warm) < VOLUME_WINDOW:
        raise RuntimeError(f"Warm-up too short: {len(warm)} sessions before {start}.")
    if sample[["r", "rv", "vol_rel"]].isna().any().any():
        raise RuntimeError("Missing values in the estimation sample; increase WARMUP_CALENDAR_DAYS.")

    rv = sample["rv"].to_numpy(np.float64)
    x_rv = np.log(np.maximum(rv, 1e-4))
    x_rv = x_rv - x_rv.mean()
    x_vol = np.log(sample["vol_rel"].to_numpy(np.float64))
    s2_init = float(np.mean(warm.to_numpy() ** 2))
    return sample.index, sample["r"].to_numpy(np.float64), x_rv, x_vol, rv, s2_init


@njit(cache=True)
def skewt_consts(nu, lam):
    logc = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(math.pi * (nu - 2.0))
    a = 4.0 * lam * math.exp(logc) * (nu - 2.0) / (nu - 1.0)
    b = math.sqrt(1.0 + 3.0 * lam * lam - a * a)
    return logc, a, b


@njit(cache=True)
def skewt_logpdf(z, nu, lam, logc, a, b):
    y = b * z + a
    s = 1.0 - lam if y < 0.0 else 1.0 + lam
    return math.log(b) + logc - 0.5 * (nu + 1.0) * math.log1p((y / s) ** 2 / (nu - 2.0))


def skewt_pdf(z, nu, lam):
    logc, a, b = skewt_consts(nu, lam)
    return np.array([math.exp(skewt_logpdf(float(x), nu, lam, logc, a, b)) for x in np.atleast_1d(z)])


def skewt_e_abs(nu, lam):
    logc, a, b = skewt_consts(nu, lam)
    k = math.exp(logc) * (nu - 2.0) / (nu - 1.0)

    def cdf(m):
        return sp.stdtr(nu, m * math.sqrt(nu / (nu - 2.0)))

    def partial(m):
        return -k * (1.0 + m * m / (nu - 2.0)) ** (-(nu - 1.0) / 2.0)

    if a <= 0.0:
        m = a / (1.0 - lam)
        e = (1.0 - lam) * (a * cdf(m) - (1.0 - lam) * partial(m))
    else:
        m = a / (1.0 + lam)
        e = ((1.0 - lam) * (0.5 * a + (1.0 - lam) * k)
             + (1.0 + lam) * (a * (cdf(m) - 0.5) - (1.0 + lam) * (partial(m) + k)))
    return 2.0 * e / b


def skewt_ppf(q, nu, lam):
    nu, lam = np.broadcast_arrays(np.asarray(nu, float), np.asarray(lam, float))
    c = np.exp(sp.gammaln(0.5 * (nu + 1)) - sp.gammaln(0.5 * nu)) / np.sqrt(np.pi * (nu - 2))
    a = 4 * lam * c * (nu - 2) / (nu - 1)
    b = np.sqrt(1 + 3 * lam ** 2 - a ** 2)
    scale = np.sqrt((nu - 2) / nu)
    left = q < 0.5 * (1 - lam)
    q_left = np.where(left, q / (1 - lam), 0.5)
    q_right = np.where(left, 0.5, 0.5 + (q - 0.5 * (1 - lam)) / (1 + lam))
    y = np.where(left, (1 - lam) * scale * stats.t.ppf(q_left, nu),
                 (1 + lam) * scale * stats.t.ppf(q_right, nu))
    return (y - a) / b


@njit(cache=True)
def egarch_x_skewt_filter(p, r, x_rv, x_vol, s2_init, eaz):
    mu, omega, alpha, beta, gam = p[0], p[1], p[2], p[3], p[4]
    d_rv, d_vol, nu, lam = p[5], p[6], p[7], p[8]
    logc, a, b = skewt_consts(nu, lam)
    T = r.shape[0]
    ln_s2 = np.empty(T)
    ll = np.empty(T)
    for t in range(T):
        if t == 0:
            ln_s2[0] = math.log(s2_init)
        else:
            z_prev = (r[t - 1] - mu) * math.exp(-0.5 * ln_s2[t - 1])
            ln = (omega + beta * ln_s2[t - 1] + alpha * (abs(z_prev) - eaz) + gam * z_prev
                  + d_rv * x_rv[t - 1] + d_vol * x_vol[t - 1])
            ln_s2[t] = min(max(ln, -LN_S2_BOUND), LN_S2_BOUND)
        z = (r[t] - mu) * math.exp(-0.5 * ln_s2[t])
        ll[t] = skewt_logpdf(z, nu, lam, logc, a, b) - 0.5 * ln_s2[t]
    return ll, ln_s2


def run_filter(params, r, x_rv, x_vol, s2_init):
    p = np.asarray(params, dtype=np.float64)
    return egarch_x_skewt_filter(p, r, x_rv, x_vol, s2_init, skewt_e_abs(p[7], p[8]))


def neg_loglik(params, r, x_rv, x_vol, s2_init):
    s = run_filter(params, r, x_rv, x_vol, s2_init)[0].sum()
    return -s if np.isfinite(s) else 1e10


def model_paths(p, r, x_rv, x_vol, s2_init):
    ll, ln_s2 = run_filter(p, r, x_rv, x_vol, s2_init)
    sigma = np.exp(0.5 * ln_s2)
    var = {a: p[0] + sigma * skewt_ppf(a, p[7], p[8]) for a in VAR_LEVELS}
    return dict(ll=ll, sigma=sigma, z=(r - p[0]) / sigma, var=var)


def numerical_hessian(f, x, rel_step=1e-4):
    k = len(x)
    h = rel_step * np.maximum(np.abs(x), 1e-2)
    hess = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            def fx(si, sj):
                y = x.copy()
                y[i] += si * h[i]
                y[j] += sj * h[j]
                return f(y)
            hess[i, j] = hess[j, i] = (fx(1, 1) - fx(1, -1) - fx(-1, 1) + fx(-1, -1)) / (4 * h[i] * h[j])
    return hess


def standard_errors(f, x, bounds):
    lo, hi = np.array(bounds).T
    at_bound = (x - lo < 1e-4 * (hi - lo)) | (hi - x < 1e-4 * (hi - lo))
    se = np.full(len(x), np.nan)
    free = np.where(~at_bound)[0]
    if free.size:
        hess = numerical_hessian(f, x)[np.ix_(free, free)]
        try:
            diag = np.diag(np.linalg.inv(hess))
            se[free] = np.where(diag > 0, np.sqrt(np.abs(diag)), np.nan)
        except np.linalg.LinAlgError:
            pass
    return se, at_bound


def numerical_scores(ll_t, x, rel_step=1e-4):
    """Per-observation gradients of the log-likelihood (T x k), by central differences."""
    h = rel_step * np.maximum(np.abs(x), 1e-2)
    cols = []
    for i in range(len(x)):
        up, dn = x.copy(), x.copy()
        up[i] += h[i]
        dn[i] -= h[i]
        cols.append((ll_t(up) - ll_t(dn)) / (2 * h[i]))
    return np.column_stack(cols)


def robust_standard_errors(f, ll_t, x, bounds):
    """Quasi-ML (Bollerslev-Wooldridge) sandwich errors H^-1 J H^-1, robust to a misspecified density.

    H is the Hessian of the negative log-likelihood and J the outer product of the per-observation scores, both
    restricted to the parameters that are not at a bound."""
    lo, hi = np.array(bounds).T
    at_bound = (x - lo < 1e-4 * (hi - lo)) | (hi - x < 1e-4 * (hi - lo))
    se = np.full(len(x), np.nan)
    free = np.where(~at_bound)[0]
    if free.size:
        hess = numerical_hessian(f, x)[np.ix_(free, free)]
        g = numerical_scores(ll_t, x)[:, free]
        try:
            h_inv = np.linalg.inv(hess)
            cov = h_inv @ (g.T @ g) @ h_inv
            diag = np.diag(cov)
            se[free] = np.where(diag > 0, np.sqrt(np.abs(diag)), np.nan)
        except np.linalg.LinAlgError:
            pass
    return se


def estimate(r, x_rv, x_vol, s2_init):
    args = (r, x_rv, x_vol, s2_init)
    res = opt.differential_evolution(neg_loglik, bounds=BOUNDS, args=args, **DE_OPTIONS)
    se, at_bound = standard_errors(lambda p: neg_loglik(p, *args), res.x, BOUNDS)
    res.se_robust = robust_standard_errors(lambda p: neg_loglik(p, *args), lambda p: run_filter(p, *args)[0], res.x, BOUNDS)
    return res, se, at_bound


def fit_symmetric(r, x_rv, x_vol, s2_init):
    i_lam = PARAM_NAMES.index("lam")

    def f(q, *args):
        return neg_loglik(np.insert(q, i_lam, 0.0), *args)

    res = opt.differential_evolution(f, bounds=[b for i, b in enumerate(BOUNDS) if i != i_lam],
                                     args=(r, x_rv, x_vol, s2_init), **DE_OPTIONS)
    res.x_full = np.insert(res.x, i_lam, 0.0)
    return res


def kupiec(hits, a):
    T, x = len(hits), int(np.sum(hits))
    pi = x / T
    ll0 = (T - x) * math.log(1 - a) + x * math.log(a)
    ll1 = (T - x) * math.log(1 - pi) + x * math.log(pi) if 0 < x < T else 0.0
    return pi, stats.chi2.sf(max(-2 * (ll0 - ll1), 0.0), 1)


def christoffersen(hits, a):
    """Christoffersen (1998) tests on a 0/1 breach series: independence (first-order Markov against i.i.d.) and
    conditional coverage (Kupiec and independence jointly). Returns the two p-values."""
    h = np.asarray(hits, int)
    prev, curr = h[:-1], h[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))

    def xlogy(x, y):
        return x * math.log(y) if x > 0 else 0.0

    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll_ind = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    ll_iid = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)
    lr_ind = max(2.0 * (ll_ind - ll_iid), 0.0)
    T, x = len(h), int(h.sum())
    pi = x / T
    ll0 = (T - x) * math.log(1 - a) + x * math.log(a)
    ll1 = xlogy(T - x, 1 - pi) + xlogy(x, pi)
    lr_uc = max(2.0 * (ll1 - ll0), 0.0)
    return stats.chi2.sf(lr_ind, 1), stats.chi2.sf(lr_uc + lr_ind, 2)


def report(dates, r, res, se, at_bound, sym, paths, sym_paths):
    T, k = len(r), len(res.x)
    nll, nll0 = res.fun, sym.fun
    print(f"\n=== EGARCH-X with Hansen's skewed t: {TICKER} "
          f"{dates[0].date()} .. {dates[-1].date()}, T = {T} ===")
    print(f"Differential evolution: {res.message} (iterations {res.nit}, evaluations {res.nfev})")
    robust = getattr(res, "se_robust", np.full(len(res.x), np.nan))
    print(f"\n{'parameter':10s} {'estimate':>9s} {'std. err.':>9s} {'t':>7s} {'robust se':>10s} {'robust t':>9s}")
    for name, val, s, sr, b in zip(PARAM_NAMES, res.x, se, robust, at_bound):
        if b:
            print(f"{name:10s} {val:9.4f} {'at bound':>9s}")
            continue
        cols = f"{s:9.4f} {val / s:7.2f}" if np.isfinite(s) else f"{'n/a':>9s} {'':>7s}"
        cols += f" {sr:10.4f} {val / sr:9.2f}" if np.isfinite(sr) else f" {'n/a':>10s}"
        print(f"{name:10s} {val:9.4f} {cols}")
    print("(std. err.: inverse Hessian; robust: quasi-ML sandwich, valid if the skewed t is only an approximation)")

    print(f"\nSkewed t:      log L = {-nll:.2f}   AIC = {2 * k + 2 * nll:.2f}   "
          f"BIC = {k * math.log(T) + 2 * nll:.2f}")
    print(f"Symmetric t:   log L = {-nll0:.2f}   AIC = {2 * (k - 1) + 2 * nll0:.2f}   "
          f"BIC = {(k - 1) * math.log(T) + 2 * nll0:.2f}   (nu = {sym.x_full[7]:.2f})")
    lr = max(2.0 * (nll0 - nll), 0.0)
    print(f"LR test lam = 0: LR = {lr:.2f}, p = {stats.chi2.sf(lr, 1):.2g}")

    vol_ann = paths["sigma"] * math.sqrt(252.0)
    z = paths["z"]
    print(f"\nConditional volatility (annualized): median {np.median(vol_ann):.1f}%, "
          f"max {vol_ann.max():.1f}% ({dates[int(np.argmax(vol_ann))].date()})")
    print(f"Standardized residuals: mean {z.mean():.3f}, variance {z.var():.3f}, "
          f"skewness {stats.skew(z):.2f} (model: 0, 1, negative skewness when lam < 0)")

    print("\nIn-sample VaR: share of days with a breach, Kupiec p-value and Christoffersen independence p-value")
    print("(p < 0.05: coverage rejected, or breaches cluster)")
    print(f"  {'level':8s} {'skewed t':>30s} {'symmetric t':>32s}")
    for a in VAR_LEVELS:
        b1, b0 = r < paths["var"][a], r < sym_paths["var"][a]
        h1, p1 = kupiec(b1, a)
        h0, p0 = kupiec(b0, a)
        i1, i0 = christoffersen(b1, a)[0], christoffersen(b0, a)[0]
        print(f"  {a:6.0%}   {100 * h1:6.2f}% (p = {p1:.3f}, ind. {i1:.3f})   {100 * h0:9.2f}% (p = {p0:.3f}, ind. {i0:.3f})")
    print("  (out-of-sample VaR test: compare_garch.py)")


def plot_results(dates, r, x_rv, x_vol, rv, params, paths, sym, path=OUT_PNG):
    p = dict(zip(PARAM_NAMES, params))
    surface, ink, ink2 = "#fcfcfb", "#0b0b0b", "#52514e"
    grid, axis_c = "#e1e0d9", "#c3c2b7"
    c1, c2, c3 = "#2a78d6", "#eb6834", "#1baf7a"

    fig = plt.figure(figsize=(12, 15))
    fig.patch.set_facecolor(surface)
    gs = fig.add_gridspec(4, 1, height_ratios=[3, 2, 2, 2.6], hspace=0.42)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax4 = fig.add_subplot(gs[3])
    for ax in (ax1, ax2, ax3, ax4):
        ax.set_facecolor(surface)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.tick_params(colors=ink2, labelsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(axis_c)

    def title(ax, text):
        ax.set_title(text, loc="left", color=ink, fontsize=11)

    def legend(ax, loc, ncol=1):
        ax.legend(loc=loc, ncol=ncol, frameon=False, fontsize=9, labelcolor=ink2)

    fig.suptitle(f"{TICKER}: EGARCH-X with Hansen's skewed t distribution\n"
                 f"$\\beta$={p['beta']:.3f}  $\\gamma$={p['gamma']:.3f}  "
                 f"$\\delta_{{RV}}$={p['delta_rv']:.3f}  $\\delta_V$={p['delta_vol']:.3f}  "
                 f"$\\nu$={p['nu']:.2f}  $\\lambda$={p['lam']:.3f}",
                 x=0.125, y=0.95, ha="left", color=ink, fontsize=13)

    v1, v5 = paths["var"][0.01], paths["var"][0.05]
    hits = r < v1
    ax1.plot(dates, r, color=c1, linewidth=0.8, label="daily log return, %")
    ax1.plot(dates, v5, color=c3, linewidth=1.3, label="VaR 5% (forecast from t−1)")
    ax1.plot(dates, v1, color=c2, linewidth=1.5, label="VaR 1% (forecast from t−1)")
    ax1.scatter(dates[hits], r[hits], s=30, color=c2, edgecolor=surface, linewidth=1.5, zorder=3,
                label=f"VaR 1% breach ({hits.sum()} of {len(r)} days)")
    ax1.axhline(0, color=axis_c, linewidth=0.8)
    ax1.set_ylabel("%", color=ink2, fontsize=9)
    title(ax1, "Returns and lower quantiles of the forecast distribution")
    legend(ax1, "lower left")

    ax2.plot(dates, np.sqrt(252.0 * rv), color=c2, linewidth=0.8, alpha=0.8,
             label="realized: GK + overnight gap, daily")
    ax2.plot(dates, paths["sigma"] * math.sqrt(252.0), color=c1, linewidth=1.6,
             label=r"conditional, from the model: $\sigma_t\sqrt{252}$")
    ax2.set_ylabel("%, annualized", color=ink2, fontsize=9)
    title(ax2, "Volatility: model forecast vs realized")
    legend(ax2, "upper right")

    ax3.plot(dates, x_rv, color=c1, linewidth=0.9, label="ln GK variance + overnight gap (centered)")
    ax3.plot(dates, x_vol, color=c2, linewidth=0.9, label=f"ln volume / mean of previous {VOLUME_WINDOW} sessions")
    ax3.axhline(0, color=axis_c, linewidth=0.8)
    ax3.set_ylabel("log", color=ink2, fontsize=9)
    title(ax3, "Exogenous variables (enter the $\\sigma_t^2$ equation lagged by one session)")
    legend(ax3, "upper right")
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for ax in (ax1, ax2):
        plt.setp(ax.get_xticklabels(), visible=False)

    z = paths["z"]
    lo, hi = min(z.min(), -4.0) - 0.5, max(z.max(), 4.0) + 0.5
    grid_z = np.linspace(lo, hi, 600)
    ax4.hist(z, bins=np.linspace(lo, hi, 50), density=True, color=axis_c, edgecolor=surface,
             linewidth=1.0, label="standardized residuals $z_t$")
    ax4.plot(grid_z, skewt_pdf(grid_z, p["nu"], p["lam"]), color=c1, linewidth=1.8,
             label=f"skewed t ($\\nu$={p['nu']:.1f}, $\\lambda$={p['lam']:.2f})")
    ax4.plot(grid_z, skewt_pdf(grid_z, sym.x_full[7], 0.0), color=c2, linewidth=1.5, linestyle="--",
             label=f"symmetric t ($\\nu$={sym.x_full[7]:.1f}, fitted separately)")
    ax4.set_yscale("log")
    ax4.set_ylim(1e-4, 1.0)
    ax4.set_xlabel("$z_t$", color=ink2, fontsize=10)
    ax4.set_ylabel("density (log scale)", color=ink2, fontsize=9)
    title(ax4, "Residual distribution: the left tail is longer than the right")
    legend(ax4, "upper left")

    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=surface)
    print(f"\n[INFO] Chart saved: {path}")
    if SHOW_PLOT and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def main():
    data = load_data(TICKER, START_DATE, END_DATE)
    dates, r, x_rv, x_vol, rv, s2_init = prepare_sample(data, START_DATE, END_DATE)
    res, se, at_bound = estimate(r, x_rv, x_vol, s2_init)
    sym = fit_symmetric(r, x_rv, x_vol, s2_init)
    paths = model_paths(res.x, r, x_rv, x_vol, s2_init)
    sym_paths = model_paths(sym.x_full, r, x_rv, x_vol, s2_init)
    report(dates, r, res, se, at_bound, sym, paths, sym_paths)
    plot_results(dates, r, x_rv, x_vol, rv, res.x, paths, sym)


if __name__ == "__main__":
    main()
