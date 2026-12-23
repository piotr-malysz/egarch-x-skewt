"""EGARCH-X with Hansen's (1994) skewed t: density, filter, estimation, standard errors and backtests.

    r_t     = mu + s_t z_t,   z_t ~ skewed t(nu, lam_t),  E z = 0, Var z = 1
    ln s2_t = omega + beta ln s2_{t-1} + alpha (|z_{t-1}| - E|z|) + gamma z_{t-1} + delta_rv x_rv_{t-1}
    lam_t   = 0.9 tanh(atanh(lam / 0.9) + l_shock z_{t-1} + l_trend trend_{t-1})

lam < 0: the left tail is the longer one, the risk of a long position; lam > 0: the right tail, the risk of a short one.
Letting the shape of the density move with past information is Hansen's autoregressive conditional density. Here it
moves with the return of the past year (l_trend) or the last shock (l_shock); with both at zero lam is constant.
gamma > 0: volatility rises after price increases. Without a range measure x_rv is zero and the variance is an EGARCH.
"""
import math

import numpy as np
import scipy.special as sp
import scipy.stats as stats
from numba import njit

LN_S2_BOUND = 10.0
LAM_MAX = 0.9

PARAM_NAMES = ["mu", "omega", "alpha", "beta", "gamma", "delta_rv", "nu", "lam", "l_shock", "l_trend"]
BOUNDS = [
    (-0.5, 0.5),
    (-1.0, 1.0),
    (-0.1, 0.6),
    (0.3, 0.999),
    (-0.4, 0.4),
    (0.0, 0.8),
    (2.5, 30.0),
    (-0.85, 0.85),
    (-0.5, 0.5),
    (-0.5, 0.5),
]
START = [0.0, 0.02, 0.12, 0.98, 0.0, 0.03, 7.0, 0.0, 0.0, 0.0]
DE_OPTIONS = dict(seed=42, maxiter=1000, popsize=15, tol=1e-8, polish=True)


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
def egarch_x_skewt_filter(p, r, x_rv, trend, s2_init, eaz):
    """Log densities (T), ln s2 and lam (T + 1): the last elements are the forecast for the session after the sample.

    ``x_rv[t]`` and ``trend[t]`` are known at the close of session t and act on session t + 1."""
    mu, omega, alpha, beta, gam, d_rv, nu, lam0, l_shock, l_trend = p
    T = r.shape[0]
    ll, ln_s2, lam = np.empty(T), np.empty(T + 1), np.empty(T + 1)
    base = math.atanh(lam0 / LAM_MAX)
    ln_s2[0], lam[0] = math.log(s2_init), lam0
    logc, a, b = skewt_consts(nu, lam0)
    moving = l_shock != 0.0 or l_trend != 0.0
    k = 4.0 * math.exp(logc) * (nu - 2.0) / (nu - 1.0)
    for t in range(T):
        if moving:
            a = lam[t] * k
            b = math.sqrt(1.0 + 3.0 * lam[t] * lam[t] - a * a)
        z = (r[t] - mu) * math.exp(-0.5 * ln_s2[t])
        ll[t] = skewt_logpdf(z, nu, lam[t], logc, a, b) - 0.5 * ln_s2[t]
        ln = omega + beta * ln_s2[t] + alpha * (abs(z) - eaz) + gam * z + d_rv * x_rv[t]
        ln_s2[t + 1] = min(max(ln, -LN_S2_BOUND), LN_S2_BOUND)
        lam[t + 1] = LAM_MAX * math.tanh(base + l_shock * z + l_trend * trend[t]) if moving else lam0
    return ll, ln_s2, lam


def run_filter(params, r, x_rv, trend, s2_init):
    """E|z| is taken at the skewness without a trend; omega absorbs the small difference when lam moves."""
    p = np.asarray(params, dtype=np.float64)
    return egarch_x_skewt_filter(p, r, x_rv, trend, s2_init, skewt_e_abs(p[6], p[7]))


def tail(alpha, nu, lam, side, n=400):
    """Standardized VaR and expected shortfall of one side, both positive: side = 1 for a long position (left tail),
    side = -1 for a short one (right tail). The right tail is the left tail of the mirrored density, lam -> -lam."""
    q = alpha * (np.arange(n) + 0.5) / n
    s = side * np.asarray(lam, float)
    return -skewt_ppf(alpha, nu, s), -np.mean(skewt_ppf(q[:, None], np.atleast_1d(nu), np.atleast_1d(s)), axis=0)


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


def fz0(x, v, e, alpha):
    """Joint loss of a VaR and expected shortfall forecast (Fissler and Ziegel 2016; Patton, Ziegel and Chen 2019).

    ``x`` is the P&L, ``v`` and ``e`` the quantile and the expected shortfall, both negative. Lower is better."""
    x, v, e = (np.asarray(a, float) for a in (x, v, e))
    return -np.where(x <= v, v - x, 0.0) / (alpha * e) + v / e + np.log(-e) - 1.0


def dm_test(d, lags=10):
    """Diebold-Mariano test of a zero mean loss difference with a Newey-West variance; returns t and the p-value."""
    d = np.asarray(d, float)
    T, m = len(d), d.mean()
    u = d - m
    var = u @ u / T
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / T
    t = m / math.sqrt(var / T)
    return t, 2 * stats.norm.sf(abs(t))
