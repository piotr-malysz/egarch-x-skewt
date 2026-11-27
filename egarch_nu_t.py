import math

import numpy as np
from numba import njit

NU_MIN, NU_MAX = 2.2, 20.0
NU_PRED_MIN = 2.5
PRIOR_VAR_NU = 2.0
LN_S2_BOUND = 10.0
SMOOTH_EPS = 0.01

PARAM_NAMES = ["mu", "omega", "alpha", "beta", "gamma", "delta_rv", "delta_vol",
               "nu_base", "rho", "kappa"]
BOUNDS = [
    (-0.5, 0.5),
    (-1.0, 1.0),
    (-0.3, 0.5),
    (0.3, 0.998),
    (-0.4, 0.1),
    (0.0, 0.8),
    (-0.5, 0.5),
    (3.0, 20.0),
    (0.0, 0.99),
    (0.0, 5.0),
]


@njit(cache=True)
def digamma(x):
    r = 0.0
    while x < 6.0:
        r -= 1.0 / x
        x += 1.0
    f = 1.0 / (x * x)
    return (r + math.log(x) - 0.5 / x
            - f * (1.0 / 12.0 - f * (1.0 / 120.0 - f * (1.0 / 252.0 - f * (1.0 / 240.0 - f / 132.0)))))


@njit(cache=True)
def trigamma(x):
    r = 0.0
    while x < 6.0:
        r += 1.0 / (x * x)
        x += 1.0
    f = 1.0 / (x * x)
    return r + 1.0 / x + 0.5 * f + f / x * (1.0 / 6.0 - f * (1.0 / 30.0 - f * (1.0 / 42.0 - f / 30.0)))


@njit(cache=True)
def e_abs_z(nu):
    return math.exp(math.log(2.0) + 0.5 * math.log(nu - 2.0)
                    + math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu)
                    - 0.5 * math.log(math.pi) - math.log(nu - 1.0))


@njit(cache=True)
def std_t_logpdf(z2, nu):
    w = nu - 2.0
    return (math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu)
            - 0.5 * math.log(math.pi * w) - 0.5 * (nu + 1.0) * math.log1p(z2 / w))


@njit(cache=True)
def std_t_dnu(z2, nu):
    w = nu - 2.0
    b = z2 / (w * (w + z2))
    db = -z2 * (2.0 * w + z2) / (w * w * (w + z2) ** 2)
    g = (0.5 * digamma(0.5 * (nu + 1.0)) - 0.5 * digamma(0.5 * nu)
         - 0.5 / w - 0.5 * math.log1p(z2 / w) + 0.5 * (nu + 1.0) * b)
    h = (0.25 * trigamma(0.5 * (nu + 1.0)) - 0.25 * trigamma(0.5 * nu)
         + 0.5 / (w * w) + b + 0.5 * (nu + 1.0) * db)
    return g, h


@njit(cache=True)
def smooth_abs(x):
    return math.sqrt(x * x + SMOOTH_EPS * SMOOTH_EPS)


@njit(cache=True)
def soft_floor(x, lo):
    y = (x - lo) / SMOOTH_EPS
    return lo + SMOOTH_EPS * (y + math.log1p(math.exp(-y)) if y > 0.0 else math.log1p(math.exp(y)))


@njit(cache=True)
def laplace_update(z2, prior_mean, prior_var, max_iter=20, tol=1e-9):
    nu = min(max(prior_mean, NU_MIN), NU_MAX)
    for _ in range(max_iter):
        g, h = std_t_dnu(z2, nu)
        g -= (nu - prior_mean) / prior_var
        h -= 1.0 / prior_var
        if h >= -1e-12:
            break
        step = min(max(-g / h, -2.0), 2.0)
        nu_new = min(max(nu + step, NU_MIN), NU_MAX)
        done = abs(nu_new - nu) < tol
        nu = nu_new
        if done:
            break
    _, h = std_t_dnu(z2, nu)
    h -= 1.0 / prior_var
    var = -1.0 / h if h < -1e-12 else prior_var
    return nu, var


@njit(cache=True)
def egarch_x_filter(params, r, x_rv, x_vol, s2_init):
    mu, omega, alpha, beta, gam = params[0], params[1], params[2], params[3], params[4]
    d_rv, d_vol, nu_base, rho, kappa = params[5], params[6], params[7], params[8], params[9]

    T = r.shape[0]
    ln_s2 = np.empty(T)
    nu_pred = np.empty(T)
    nu_filt = np.empty(T)
    nu_var = np.empty(T)
    d2 = np.zeros(T)
    ll = 0.0

    for t in range(T):
        if t == 0:
            ln_s2[0] = math.log(s2_init)
            nu_pred[0] = min(soft_floor(nu_base, NU_PRED_MIN), NU_MAX)
        else:
            z_prev = (r[t - 1] - mu) * math.exp(-0.5 * ln_s2[t - 1])
            ln = (omega + beta * ln_s2[t - 1]
                  + alpha * (abs(z_prev) - e_abs_z(nu_pred[t - 1]))
                  + gam * z_prev + d_rv * x_rv[t - 1] + d_vol * x_vol[t - 1])
            ln_s2[t] = min(max(ln, -LN_S2_BOUND), LN_S2_BOUND)
            if t >= 2:
                d2[t] = ln_s2[t] - 2.0 * ln_s2[t - 1] + ln_s2[t - 2]
            target = nu_base + rho * (nu_filt[t - 1] - nu_base) - kappa * smooth_abs(d2[t])
            nu_pred[t] = min(soft_floor(target, NU_PRED_MIN), NU_MAX)

        e = r[t] - mu
        z2 = e * e * math.exp(-ln_s2[t])
        ll += std_t_logpdf(z2, nu_pred[t]) - 0.5 * ln_s2[t]
        nu_filt[t], nu_var[t] = laplace_update(z2, nu_pred[t], PRIOR_VAR_NU)

    return -ll, ln_s2, nu_pred, nu_filt, nu_var, d2


def neg_loglik(params, r, x_rv, x_vol, s2_init):
    val = egarch_x_filter(np.asarray(params, dtype=np.float64), r, x_rv, x_vol, s2_init)[0]
    return val if np.isfinite(val) else 1e10
