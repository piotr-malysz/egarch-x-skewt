import numpy as np
import pandas as pd
import pytest

from skewrisk.data import ModelData
from skewrisk.events import EFFECTS
from skewrisk.filters import egarch_x_filter, gjr_filter, realized_egarch_filter
from skewrisk.models import MARKET_MODEL, MODELS, SKEW, TREND_SKEW
from skewrisk.skewt import skewt_consts, skewt_logpdf, skewt_ppf


def test_estimation_finds_the_trend_effect_on_skewness(sample):
    m = MODELS[f"EGARCH-X / {TREND_SKEW}"]
    q = m.fit(sample, m.start).x
    p = dict(zip(m.params, m.expand(q)))
    assert p["l_trend"] == pytest.approx(-0.25, abs=0.06)
    assert p["beta"] == pytest.approx(0.96, abs=0.02)
    assert p["nu"] == pytest.approx(7.0, abs=1.5)
    constant = MODELS[f"EGARCH-X / {SKEW}"]
    assert constant.fit(sample, constant.start).fun - m.nll(q, sample) > 20


@pytest.mark.parametrize("robust", [False, True])
def test_filter_uses_only_the_past(sample, true_params, robust):
    d, none = sample, np.zeros(len(sample.r) + 1)
    base = egarch_x_filter(true_params, d.r, d.x_rv, d.trend, none, 1.0, robust)
    r, x, trend = d.r.copy(), d.x_rv.copy(), d.trend.copy()
    r[100], x[100], trend[100] = 5.0, 3.0, 2.5
    new = egarch_x_filter(true_params, r, x, trend, none, 1.0, robust)
    for a, b in zip(base[1:], new[1:]):  # variance and skewness of session 100 were set at the close of session 99
        assert np.array_equal(a[:101], b[:101])
        assert a[101] != b[101]


@pytest.mark.parametrize("robust", [False, True])
def test_a_report_day_moves_only_its_own_variance(sample, true_params, robust):
    d, effect = sample, np.zeros(len(sample.r) + 1)
    _, plain, _ = egarch_x_filter(true_params, d.r, d.x_rv, d.trend, effect, 1.0, robust)
    effect[100], mu, r = 1.4, true_params[0], d.r.copy()
    r[100] = mu + (r[100] - mu) * np.exp(0.7)  # the same move in volatilities of a report day
    _, ln_s2, _ = egarch_x_filter(true_params, r, d.x_rv, d.trend, effect, 1.0, robust)
    assert np.allclose(ln_s2 - plain, effect, atol=1e-9)


def test_robust_news_is_the_score_of_the_density_and_levels_off():
    nu, lam = 5.0, -0.2
    p = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, nu, lam, 0.0, 0.0])  # tomorrow's ln variance is the news itself
    density = skewt_consts(nu, lam)

    def news(z):
        return egarch_x_filter(p, np.array([z]), np.zeros(1), np.zeros(1), np.zeros(2), 1.0, robust=True)[1][1]

    def ll(z, ln_s2):
        return skewt_logpdf(z * np.exp(-0.5 * ln_s2), nu, lam, *density) - 0.5 * ln_s2

    for z in (-3.0, -0.8, 0.02, 1.7):
        assert news(z) == pytest.approx((ll(z, 1e-5) - ll(z, -1e-5)) / 1e-5, abs=1e-4)
    assert news(-60.0) == pytest.approx(nu, rel=0.01) and news(60.0) == pytest.approx(nu, rel=0.01)
    draws = skewt_ppf((np.arange(20_000) + 0.5) / 20_000, nu, lam)
    assert np.mean([news(z) for z in draws]) == pytest.approx(0.0, abs=0.01)


def test_estimation_finds_the_effect_of_the_calendar(n=6000):
    rng = np.random.default_rng(2)
    m = MODELS[MARKET_MODEL]
    calendar = np.zeros((n + 1, len(EFFECTS)))
    calendar[::5, EFFECTS.index("gap")] = np.log(3)
    calendar[7::60, EFFECTS.index("grain_stocks")] = 1.0
    effect = calendar @ np.array([0.3 if k == "gap" else 1.4 for k in EFFECTS])
    z, h, r = skewt_ppf(rng.uniform(1e-6, 1 - 1e-6, n), 7.0, -0.1), 0.0, np.empty(n)
    for t in range(n):
        r[t] = np.exp(0.5 * (h + effect[t])) * z[t]
        h = 0.98 * h + 0.05 * (8 * z[t] ** 2 / (5 + z[t] ** 2) - 1)
    days = pd.bdate_range("1990-01-01", periods=n)
    d = ModelData(days, r, np.zeros(n), np.zeros(n, bool), np.zeros(n), calendar, 1.0)
    p = dict(zip(m.params, m.expand(m.fit(d, m.start).x)))
    assert p["d_gap"] == pytest.approx(0.3, abs=0.1) and p["d_grain_stocks"] == pytest.approx(1.4, abs=0.5)
    assert p["d_eia"] == p["d_wasde"] == 0.0  # never seen in these data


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
