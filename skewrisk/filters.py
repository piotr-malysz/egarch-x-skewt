"""Variance filters with Hansen's skewed t. Each returns log densities and forecasts one session beyond the sample.

EGARCH-X:

    r_t     = mu + s_t z_t,   z_t ~ skewed t(nu, lam_t),  E z = 0, Var z = 1
    ln s2_t = omega + beta ln s2_{t-1} + alpha (|z_{t-1}| - E|z|) + gamma z_{t-1} + delta_rv x_rv_{t-1}
    lam_t   = 0.9 tanh(atanh(lam / 0.9) + l_shock z_{t-1} + l_trend trend_{t-1})

Letting the shape of the density move with past information is Hansen's autoregressive conditional density. Here it
moves with the return of the past year (l_trend) or the last shock (l_shock); with both at zero lam is constant.
gamma > 0: volatility rises after price increases. Without a range measure x_rv is zero and the variance is an EGARCH.
"""
import math

import numpy as np
from numba import njit

from .skewt import skewt_consts, skewt_e_abs, skewt_logpdf

LN_S2_BOUND = 10.0
LAM_MAX = 0.9


@njit(cache=True)
def _egarch_x(p, r, x_rv, trend, s2_init, eaz):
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


def egarch_x_filter(params, r, x_rv, trend, s2_init):
    """The EGARCH-X above.

    E|z| is taken at the skewness without a trend; omega absorbs the small difference when lam moves."""
    p = np.asarray(params, dtype=np.float64)
    return _egarch_x(p, r, x_rv, trend, s2_init, skewt_e_abs(p[6], p[7]))


@njit(cache=True)
def gjr_filter(p, r, s2_init):
    """GJR-GARCH(1,1); gamma = 0 gives the plain GARCH(1,1)."""
    mu, omega, alpha, gamma, beta, nu, lam = p[0], p[1], p[2], p[3], p[4], p[5], p[6]
    logc, ka, kb = skewt_consts(nu, lam)
    T = r.shape[0]
    s2 = np.empty(T + 1)
    ll = np.empty(T)
    s2[0] = s2_init
    for t in range(T):
        e = r[t] - mu
        ll[t] = skewt_logpdf(e / math.sqrt(s2[t]), nu, lam, logc, ka, kb) - 0.5 * math.log(s2[t])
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
    logc, ka, kb = skewt_consts(nu, lam)
    T = r.shape[0]
    ln_h = np.empty(T + 1)
    ll_r = np.empty(T)
    ll_x = np.zeros(T)
    ln_h[0] = math.log(s2_init)
    for t in range(T):
        z = (r[t] - mu) * math.exp(-0.5 * ln_h[t])
        ll_r[t] = skewt_logpdf(z, nu, lam, logc, ka, kb) - 0.5 * ln_h[t]
        u = 0.0
        if has[t]:
            u = x[t] - xi - phi * ln_h[t] - d1 * z - d2 * (z * z - 1.0)
            ll_x[t] = -0.5 * (math.log(2.0 * math.pi) + 2.0 * math.log(sig_u) + (u / sig_u) ** 2)
        ln = omega + beta * ln_h[t] + tau1 * z + tau2 * (z * z - 1.0) + gamma * u
        ln_h[t + 1] = min(max(ln, -12.0), 8.0)
    return ll_r, ll_x, np.exp(ln_h)
