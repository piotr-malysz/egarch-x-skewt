"""Hansen's (1994) skewed t, standardized to mean zero and variance one.

lam < 0: the left tail is the longer one, the risk of a long position; lam > 0: the right tail, the risk of a short one.
"""
import math

import numpy as np
import scipy.special as sp
import scipy.stats as stats
from numba import njit


@njit(cache=True)
def skewt_consts(nu, lam):
    """ln c, a and b of Hansen's density."""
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
    """E|z|."""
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
    """Quantile function; the arguments are broadcast."""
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


def skewt_neg_m2(nu, lam):
    """E[z^2; z < 0], the share of the variance that comes from negative shocks."""
    logc, a, b = skewt_consts(nu, lam)
    k = math.exp(logc) * (nu - 2.0) / (nu - 1.0)

    def cdf(m):
        return sp.stdtr(nu, m * math.sqrt(nu / (nu - 2.0)))

    def partial(m):
        return -k * (1.0 + m * m / (nu - 2.0)) ** (-(nu - 1.0) / 2.0)

    def second(m):
        return m * partial(m) + sp.stdtr(nu - 2.0, m)

    left, right = 1.0 - lam, 1.0 + lam
    if a <= 0.0:
        m = a / left
        e = left * (left * left * second(m) - 2 * a * left * partial(m) + a * a * cdf(m))
    else:
        m = a / right
        e = (left * (0.5 * left * left + 2 * a * left * k + 0.5 * a * a)
             + right * (right * right * (second(m) - 0.5) - 2 * a * right * (partial(m) + k) + a * a * (cdf(m) - 0.5)))
    return e / (b * b)


def tail_multiples(alpha, nu, lam, side, n=400):
    """VaR and expected shortfall of one side in units of volatility, both positive.

    side = 1: a long position, the left tail; side = -1: a short one, the right tail, which is the left tail of the
    mirrored density (lam -> -lam)."""
    q = alpha * (np.arange(n) + 0.5) / n
    s = side * np.asarray(lam, float)
    return -skewt_ppf(alpha, nu, s), -np.mean(skewt_ppf(q[:, None], np.atleast_1d(nu), np.atleast_1d(s)), axis=0)
