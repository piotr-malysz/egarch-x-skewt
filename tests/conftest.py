import numpy as np
import pandas as pd
import pytest

from skewrisk.data import ModelData
from skewrisk.events import EFFECTS
from skewrisk.filters import LAM_MAX
from skewrisk.skewt import skewt_e_abs, skewt_ppf

# mu, omega, alpha, beta, gamma, delta_rv, nu, lam, l_shock, l_trend
TRUE = np.array([0.02, 0.01, 0.12, 0.96, 0.03, 0.04, 7.0, -0.1, 0.0, -0.25])


@pytest.fixture(scope="session")
def true_params():
    return TRUE


@pytest.fixture(scope="session")
def sample(n=6000):
    """The EGARCH-X with trend-driven skewness itself, with an exogenous range and trend."""
    rng = np.random.default_rng(1)
    mu, omega, alpha, beta, gamma, d_rv, nu, lam0, _, l_trend = TRUE
    eaz = skewt_e_abs(nu, lam0)
    x_rv = 0.5 * rng.standard_normal(n)
    trend = np.sin(np.arange(n) / 150.0) * 1.5
    r, ln, lam = np.empty(n), 0.0, lam0
    for t in range(n):
        z = float(skewt_ppf(rng.uniform(1e-6, 1 - 1e-6), nu, lam))
        r[t] = mu + np.exp(0.5 * ln) * z
        ln = omega + beta * ln + alpha * (abs(z) - eaz) + gamma * z + d_rv * x_rv[t]
        lam = LAM_MAX * np.tanh(np.arctanh(lam0 / LAM_MAX) + l_trend * trend[t])
    return ModelData(pd.bdate_range("1990-01-01", periods=n), r, x_rv, np.ones(n, bool), trend,
                     np.zeros((n + 1, len(EFFECTS))), 1.0)


@pytest.fixture(scope="session")
def returns():
    """Three correlated markets with fat tails and slow swings in volatility, so that a GARCH is well identified."""
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2003-01-01", "2009-06-30")
    common = rng.standard_t(6, len(days))
    size = {"CL": 1.6, "GC": 0.7, "S": 1.0}
    swing = np.exp(0.6 * np.sin(np.arange(len(days)) / 60.0))
    return pd.DataFrame({c: s * swing * (0.5 * common + rng.standard_t(6, len(days))) for c, s in size.items()}, days)
