"""The models: a variance equation with a t or skewed t distribution, and how to estimate it."""
import numpy as np
import scipy.optimize as opt

from .filters import egarch_x_filter, gjr_filter, realized_egarch_filter
from .skewt import skewt_neg_m2

DE_OPTIONS = dict(seed=42, maxiter=1000, popsize=15, tol=1e-8, polish=True)


class Model:
    """A variance model with a return distribution.

    ``params`` maps each name to its bounds and starting value; ``fixed`` holds the ones that are not estimated.
    ``run`` takes all parameters and the data and returns the log densities, and the variance, nu and lam up to one
    session after the data. ``objective`` is the log likelihood maximized in estimation, by default the log density of
    the returns. Realized EGARCH maximizes the joint likelihood of returns and the range, but is scored on the returns
    like the others."""

    def __init__(self, variance, dist, params, fixed, run, check=None, objective=None, needs_range=False):
        self.name, self.needs_range = f"{variance} / {dist}", needs_range
        self.params = list(params)
        self.free = [i for i, n in enumerate(self.params) if n not in fixed]
        self.bounds = [params[self.params[i]][:2] for i in self.free]
        self.start = np.array([params[self.params[i]][2] for i in self.free], float)
        self.base = np.array([fixed.get(n, 0.0) for n in self.params])
        self.run, self.check = run, check
        self.objective = objective if objective is not None else (lambda p, d: run(p, d)[0])

    def expand(self, q):
        """All parameters from the free ones."""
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
            return opt.differential_evolution(self.nll, bounds=self.bounds, args=(d,), **DE_OPTIONS)
        lo, hi = np.array(self.bounds).T
        best = None
        for q0 in (start, self.start):
            res = opt.minimize(self.nll, np.clip(q0, lo, hi), args=(d,), method="L-BFGS-B", bounds=self.bounds)
            if best is None or res.fun < best.fun:
                best = res
        return best

    def path(self, q, d):
        """Log densities, variance, nu and lam along the data for the free parameters ``q``."""
        return self.run(self.expand(q), d)


def _constant(value, n):
    return np.full(n, value)


def _run_gjr(p, d):
    ll, s2 = gjr_filter(p, d.r, d.s2_init)
    return ll, s2, _constant(p[5], len(s2)), _constant(p[6], len(s2))


def _stationary(p):
    return p[2] + p[3] >= 0.0 and p[2] + p[3] * skewt_neg_m2(p[5], p[6]) + p[4] < 1.0


def _run_egarch_x(p, d):
    ll, ln_s2, lam = egarch_x_filter(p, d.r, d.x_rv, d.trend, d.s2_init)
    return ll, np.exp(ln_s2), _constant(p[6], len(ln_s2)), lam


def _run_realized(p, d):
    ll_r, _, s2 = realized_egarch_filter(p, d.r, d.x_rv, d.has_rv, d.s2_init)
    return ll_r, s2, _constant(p[11], len(s2)), _constant(p[12], len(s2))


def _realized_joint(p, d):
    ll_r, ll_x, _ = realized_egarch_filter(p, d.r, d.x_rv, d.has_rv, d.s2_init)
    return ll_r + ll_x


# name: (lower bound, upper bound, starting value)
GJR_PARAMS = {
    "mu": (-0.5, 0.5, 0.0), "omega": (1e-6, 1.0, 0.03), "alpha": (0.0, 0.5, 0.05), "gamma": (-0.3, 0.5, 0.0),
    "beta": (0.0, 0.999, 0.93), "nu": (2.5, 30.0, 7.0), "lam": (-0.9, 0.9, 0.0),
}
EGARCH_PARAMS = {
    "mu": (-0.5, 0.5, 0.0), "omega": (-1.0, 1.0, 0.02), "alpha": (-0.1, 0.6, 0.12), "beta": (0.3, 0.999, 0.98),
    "gamma": (-0.4, 0.4, 0.0), "delta_rv": (0.0, 0.8, 0.03), "nu": (2.5, 30.0, 7.0), "lam": (-0.85, 0.85, 0.0),
    "l_shock": (-0.5, 0.5, 0.0), "l_trend": (-0.5, 0.5, 0.0),
}
REALIZED_PARAMS = {
    "mu": (-0.5, 0.5, 0.0), "omega": (-1.0, 1.0, 0.02), "beta": (0.3, 0.999, 0.98), "tau1": (-0.4, 0.4, 0.0),
    "tau2": (-0.2, 0.3, 0.03), "gamma": (0.0, 1.0, 0.1), "xi": (-4.0, 3.0, -1.0), "phi": (0.2, 2.5, 1.0),
    "d1": (-1.0, 1.0, 0.0), "d2": (-0.5, 0.5, 0.1), "sigma_u": (0.05, 3.0, 0.8), "nu": (2.5, 30.0, 7.0),
    "lam": (-0.9, 0.9, 0.0),
}

SYM, SKEW = "t", "skewed t"
SHOCK_SKEW, TREND_SKEW = "skewed t, lam follows the last shock", "skewed t, lam follows the 12-month trend"


def _gjr(dist, asymmetric=True):
    fixed = ({} if asymmetric else {"gamma": 0.0}) | ({"lam": 0.0} if dist == SYM else {})
    return Model("GJR-GARCH" if asymmetric else "GARCH", dist, GJR_PARAMS, fixed, _run_gjr, check=_stationary)


def _egarch(dist, ranges=False):
    fixed = {
        SYM: {"lam": 0.0, "l_shock": 0.0, "l_trend": 0.0},
        SKEW: {"l_shock": 0.0, "l_trend": 0.0},
        SHOCK_SKEW: {"l_trend": 0.0},
        TREND_SKEW: {"l_shock": 0.0},
    }[dist] | ({} if ranges else {"delta_rv": 0.0})
    return Model("EGARCH-X" if ranges else "EGARCH", dist, EGARCH_PARAMS, fixed, _run_egarch_x, needs_range=ranges)


_ALL = [
    _gjr(SYM, asymmetric=False), _gjr(SKEW, asymmetric=False), _gjr(SYM), _gjr(SKEW),
    _egarch(SYM), _egarch(SKEW), _egarch(SHOCK_SKEW), _egarch(TREND_SKEW),
    _egarch(SYM, ranges=True), _egarch(SKEW, ranges=True), _egarch(TREND_SKEW, ranges=True),
    Model("Realized EGARCH", SKEW, REALIZED_PARAMS, {}, _run_realized, objective=_realized_joint, needs_range=True),
]
MODELS = {m.name: m for m in _ALL}
MARKET_MODEL = f"EGARCH / {TREND_SKEW}"  # closes only, all 28 markets; behind the limits of a single market
MARKET_MODEL_X = f"EGARCH-X / {TREND_SKEW}"  # the same with the daily range, 19 markets
BOOK_MODEL = f"GARCH / {SKEW}"  # on the P&L history of a whole book
