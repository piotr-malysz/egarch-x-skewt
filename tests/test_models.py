import numpy as np
import pytest

from skewrisk.filters import egarch_x_filter, gjr_filter, realized_egarch_filter
from skewrisk.models import MARKET_MODEL_X, MODELS, SKEW


def test_estimation_finds_the_trend_effect_on_skewness(sample):
    m = MODELS[MARKET_MODEL_X]
    q = m.fit(sample, m.start).x
    p = dict(zip(m.params, m.expand(q)))
    assert p["l_trend"] == pytest.approx(-0.25, abs=0.06)
    assert p["beta"] == pytest.approx(0.96, abs=0.02)
    assert p["nu"] == pytest.approx(7.0, abs=1.5)
    constant = MODELS[f"EGARCH-X / {SKEW}"]
    assert constant.fit(sample, constant.start).fun - m.nll(q, sample) > 20


def test_filter_uses_only_the_past(sample, true_params):
    d = sample
    base = egarch_x_filter(true_params, d.r, d.x_rv, d.trend, 1.0)
    r, x, trend = d.r.copy(), d.x_rv.copy(), d.trend.copy()
    r[100], x[100], trend[100] = 5.0, 3.0, 2.5
    new = egarch_x_filter(true_params, r, x, trend, 1.0)
    for a, b in zip(base[1:], new[1:]):  # variance and skewness of session 100 were set at the close of session 99
        assert np.array_equal(a[:101], b[:101])
        assert a[101] != b[101]


def test_gjr_without_asymmetry_is_a_garch():
    r = np.random.default_rng(4).standard_normal(300)
    _, s2 = gjr_filter(np.array([0.0, 0.1, 0.1, 0.0, 0.8, 8.0, 0.0]), r, 1.0)
    h = [1.0]
    for x in r:
        h.append(0.1 + 0.1 * x * x + 0.8 * h[-1])
    assert np.allclose(s2, h)


def test_realized_egarch_filter_recovers_the_simulated_variance():
    rng = np.random.default_rng(0)
    p = np.array([0.02, -0.01, 0.95, -0.15, 0.05, 0.2, 0.1, 1.0, -0.05, 0.15, 0.6, 200.0, 0.0])
    mu, omega, beta, tau1, tau2, gamma, xi, phi, d1, d2, sig_u = p[:11]
    n, ln = 2000, 0.0
    r, x, h = np.empty(n), np.empty(n), np.empty(n)
    for t in range(n):
        z, u = rng.standard_normal(), sig_u * rng.standard_normal()
        h[t] = np.exp(ln)
        r[t] = mu + np.exp(0.5 * ln) * z
        x[t] = xi + phi * ln + d1 * z + d2 * (z * z - 1) + u
        ln = omega + beta * ln + tau1 * z + tau2 * (z * z - 1) + gamma * u
    _, _, filtered = realized_egarch_filter(p, r, x, np.ones(n, bool), 1.0)
    assert np.allclose(filtered[:n], h, rtol=1e-8)
