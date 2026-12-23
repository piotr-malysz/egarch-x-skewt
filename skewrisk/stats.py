"""Standard errors and tests: coverage, joint loss of VaR and expected shortfall, equal accuracy."""
import math

import numpy as np
import scipy.stats as stats


def numerical_hessian(f, x, rel_step=1e-4):
    """Hessian of ``f`` at ``x`` by central differences."""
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
    at_bound = (x - lo <= 1e-4 * (hi - lo)) | (hi - x <= 1e-4 * (hi - lo))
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
    """Kupiec (1995) test that breaches occur with probability ``a``; returns the breach rate and the p-value."""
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
