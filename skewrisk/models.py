"""The models: a variance equation with a t or skewed t distribution, and how to estimate it."""
from functools import partial

import numpy as np
import scipy.optimize as opt

from .events import EFFECTS
from .filters import egarch_x_filter, gjr_filter, realized_egarch_filter
from .skewt import skewt_neg_m2

DE_OPTIONS = dict(seed=42, maxiter=1000, popsize=15, tol=1e-8, polish=True)
CALENDAR = {f"d_{k}": (-1.0, 3.0, 0.0) for k in EFFECTS}  # ln variance added by each column of the calendar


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
        self.calendar = {k: list(CALENDAR).index(self.params[i]) for k, i in enumerate(self.free)
                         if self.params[i] in CALENDAR}  # place among the free parameters: column of the calendar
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

    def bounds_for(self, d, calendar=True):
        """Bounds for these data; the effect of a report that never falls on a session of this market stays at zero."""
        used = d.calendar[:len(d.r)].any(axis=0) & calendar
        bounds = list(self.bounds)
        for k, column in self.calendar.items():
            if not used[column]:
                bounds[k] = (0.0, 0.0)
        return bounds

    def fit(self, d, start=None):
        """Differential evolution when ``start`` is None; otherwise a local search from last year's estimate.

        The effects of the calendar are left out of the evolution and enter in a local search from its result."""
        if start is None:
            bounds = self.bounds_for(d, calendar=False)
            found = opt.differential_evolution(self.nll, bounds=bounds, args=(d,), **DE_OPTIONS)
            if not self.calendar:
                return found
            starts = [found.x]
        else:
            starts = [start] if start is self.start else [start, self.start]
        bounds = self.bounds_for(d)
        lo, hi = np.array(bounds).T
        best = None
        for q0 in starts:
            res = opt.minimize(self.nll, np.clip(q0, lo, hi), args=(d,), method="L-BFGS-B", bounds=bounds)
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


def _run_egarch_x(p, d, robust):
    core, effects = p[:-len(EFFECTS)], p[-len(EFFECTS):]
    ll, ln_s2, lam = egarch_x_filter(core, d.r, d.x_rv, d.trend, d.calendar @ effects, d.s2_init, robust)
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
    "l_shock": (-0.5, 0.5, 0.0), "l_trend": (-0.5, 0.5, 0.0), **CALENDAR,
}
ROBUST_PARAMS = EGARCH_PARAMS | {"alpha": (-0.1, 0.6, 0.05), "beta": (0.3, 0.999, 0.985)}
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


def _egarch(dist, ranges=False, robust=False, calendar=False):
    fixed = {
        SYM: {"lam": 0.0, "l_shock": 0.0, "l_trend": 0.0},
        SKEW: {"l_shock": 0.0, "l_trend": 0.0},
        SHOCK_SKEW: {"l_trend": 0.0},
        TREND_SKEW: {"l_shock": 0.0},
    }[dist] | ({} if ranges else {"delta_rv": 0.0}) | ({} if calendar else dict.fromkeys(CALENDAR, 0.0))
    variance = f"{'robust ' * robust}EGARCH{'-X' * ranges}{' + calendar' * calendar}"
    return Model(variance[0].upper() + variance[1:], dist, ROBUST_PARAMS if robust else EGARCH_PARAMS, fixed,
                 partial(_run_egarch_x, robust=robust), needs_range=ranges)


_ALL = [
    _gjr(SYM, asymmetric=False), _gjr(SKEW, asymmetric=False), _gjr(SYM), _gjr(SKEW),
    _egarch(SYM), _egarch(SKEW), _egarch(SHOCK_SKEW), _egarch(TREND_SKEW), _egarch(TREND_SKEW, robust=True),
    _egarch(TREND_SKEW, calendar=True), _egarch(TREND_SKEW, robust=True, calendar=True),
    _egarch(SYM, ranges=True), _egarch(SKEW, ranges=True), _egarch(TREND_SKEW, ranges=True),
    _egarch(TREND_SKEW, ranges=True, robust=True, calendar=True),
    Model("Realized EGARCH", SKEW, REALIZED_PARAMS, {}, _run_realized, objective=_realized_joint, needs_range=True),
]
MODELS = {m.name: m for m in _ALL}
TREND_MODEL = f"EGARCH / {TREND_SKEW}"  # the market model without the calendar and the robust update
MARKET_MODEL = f"Robust EGARCH + calendar / {TREND_SKEW}"  # closes only, all 28 markets; behind the limits
MARKET_MODEL_X = f"Robust EGARCH-X + calendar / {TREND_SKEW}"  # the same with the daily range, 19 markets
BOOK_MODEL = f"GARCH / {SKEW}"  # the P&L of a whole book
