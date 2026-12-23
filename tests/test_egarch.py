import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize

import commodity_data as cd
import compare_garch as cg
import egarch_x_skewt as ex


@pytest.mark.parametrize("nu,lam", [(5.0, -0.35), (8.0, 0.3), (4.0, 0.6)])
def test_skewt_is_standardized_and_quantile_matches_cdf(nu, lam):
    def f(z):
        return ex.skewt_pdf(np.array([z]), nu, lam)[0]

    mass = integrate.quad(f, -np.inf, np.inf, limit=200)[0]
    mean = integrate.quad(lambda z: z * f(z), -np.inf, np.inf, limit=200)[0]
    var = integrate.quad(lambda z: z * z * f(z), -np.inf, np.inf, limit=200)[0]
    eabs = integrate.quad(lambda z: abs(z) * f(z), -np.inf, np.inf, limit=200)[0]
    q = float(ex.skewt_ppf(0.01, nu, lam))
    assert mass == pytest.approx(1.0, abs=1e-6)
    assert mean == pytest.approx(0.0, abs=1e-6)
    assert var == pytest.approx(1.0, abs=1e-5)
    assert ex.skewt_e_abs(nu, lam) == pytest.approx(eabs, rel=1e-5)
    assert integrate.quad(f, -np.inf, q)[0] == pytest.approx(0.01, abs=1e-6)


@pytest.mark.parametrize("side", [1, -1])
def test_tail_is_the_average_loss_beyond_the_quantile_on_each_side(side):
    nu, lam, a = 6.0, -0.2, 0.025
    v, e = ex.tail(a, nu, lam, side)
    loss = integrate.quad(lambda x: x * ex.skewt_pdf(np.array([-side * x]), nu, lam)[0], float(v), np.inf, limit=200)[0] / a
    assert float(e[0]) == pytest.approx(loss, rel=5e-3)


def test_negative_skewness_makes_the_long_side_riskier():
    assert ex.tail(0.025, 7.0, -0.1, 1)[1][0] > ex.tail(0.025, 7.0, -0.1, -1)[1][0]
    assert ex.tail(0.025, 7.0, 0.0, 1)[1][0] == pytest.approx(ex.tail(0.025, 7.0, 0.0, -1)[1][0])


def test_christoffersen_detects_clustered_breaches():
    rng = np.random.default_rng(0)
    iid = rng.random(4000) < 0.05
    clustered = np.zeros(4000, bool)
    for start in rng.choice(3990, 40, replace=False):
        clustered[start : start + 5] = True
    assert ex.christoffersen(iid, 0.05)[0] > 0.01
    assert ex.christoffersen(clustered, 0.05)[0] < 1e-6


def test_fz0_loss_is_smallest_at_the_true_tail():
    x = np.random.default_rng(0).standard_normal(400_000)
    a = 0.025
    v, e = -1.95996, -2.33780
    best = ex.fz0(x, np.full_like(x, v), np.full_like(x, e), a).mean()
    for k in (0.9, 1.1):
        assert ex.fz0(x, np.full_like(x, k * v), np.full_like(x, k * e), a).mean() > best


TRUE = np.array([0.02, 0.01, 0.12, 0.96, 0.03, 0.04, 7.0, -0.1, 0.0, -0.25])


def _simulate(n=6000, seed=1):
    """The EGARCH-X with trend-driven skewness itself, with an exogenous trend."""
    rng = np.random.default_rng(seed)
    mu, omega, alpha, beta, gam, d_rv, nu, lam0, _, l_trend = TRUE
    eaz = ex.skewt_e_abs(nu, lam0)
    x_rv = 0.5 * rng.standard_normal(n)
    trend = np.sin(np.arange(n) / 150.0) * 1.5
    r, ln, lam = np.empty(n), 0.0, lam0
    for t in range(n):
        z = float(ex.skewt_ppf(rng.uniform(1e-6, 1 - 1e-6), nu, lam))
        r[t] = mu + np.exp(0.5 * ln) * z
        ln = omega + beta * ln + alpha * (abs(z) - eaz) + gam * z + d_rv * x_rv[t]
        lam = ex.LAM_MAX * np.tanh(np.arctanh(lam0 / ex.LAM_MAX) + l_trend * trend[t])
    return r, x_rv, trend


@pytest.fixture(scope="module")
def sample():
    r, x, trend = _simulate()
    return cg.Data(pd.bdate_range("1990-01-01", periods=len(r)), r, x, np.ones(len(r), bool), trend, 1.0)


def test_estimation_finds_the_trend_effect_on_skewness(sample):
    m = cg.BY_NAME[f"EGARCH-X / {cg.TREND_SKEW}"]
    p = m.expand(m.fit(sample, m.start).x)
    assert p[ex.PARAM_NAMES.index("l_trend")] == pytest.approx(-0.25, abs=0.06)
    assert p[ex.PARAM_NAMES.index("beta")] == pytest.approx(0.96, abs=0.02)
    assert p[ex.PARAM_NAMES.index("nu")] == pytest.approx(7.0, abs=1.5)
    const = cg.BY_NAME[f"EGARCH-X / {cg.SKEW}"]
    assert const.fit(sample, const.start).fun - m.nll(p[m.free], sample) > 20


def test_filter_uses_only_the_past(sample):
    d = sample
    base = ex.run_filter(TRUE, d.r, d.x_rv, d.trend, 1.0)
    r, x, tr = d.r.copy(), d.x_rv.copy(), d.trend.copy()
    r[100], x[100], tr[100] = 5.0, 3.0, 2.5
    new = ex.run_filter(TRUE, r, x, tr, 1.0)
    for a, b in zip(base[1:], new[1:]):  # variance and skewness of session 100 were set at the close of session 99
        assert np.array_equal(a[:101], b[:101])
        assert a[101] != b[101]


def test_robust_errors_are_finite(sample):
    m = cg.BY_NAME[f"EGARCH-X / {cg.TREND_SKEW}"]
    d = sample.head(3000)
    q = optimize.minimize(m.nll, TRUE[m.free], args=(d,), method="L-BFGS-B", bounds=m.bounds).x
    se = ex.robust_standard_errors(lambda v: m.nll(v, d), lambda v: m.path(v, d)[0], q, m.bounds)
    assert np.isfinite(se).sum() >= 7 and (se[np.isfinite(se)] > 0).all()


def test_range_is_centered_on_training_data_and_missing_ranges_are_neutral():
    idx = pd.bdate_range("2004-06-01", "2007-12-31")
    rng = np.random.default_rng(2)
    r = pd.Series(rng.standard_normal(len(idx)), idx)
    gk = pd.Series(np.exp(rng.standard_normal(len(idx)) + np.linspace(0, 2, len(idx))), idx)
    gk.iloc[50] = np.nan
    d = cg.build_data(r, gk, center_end="2006-01-01")
    train = d.dates < "2006-01-01"
    assert abs(d.x_rv[train & d.has_rv].mean()) < 1e-12
    assert d.x_rv[~train].mean() > 0.5
    assert d.x_rv[50] == 0.0 and not d.has_rv[50]
    late = gk.where(gk.index >= "2005-12-01")
    d = cg.build_data(r, late, center_end="2006-01-01")
    assert not d.has_rv.any() and (d.x_rv == 0).all()


def test_garman_klass_drops_flat_and_inconsistent_bars():
    bars = pd.DataFrame({"Open": [10.0, 10.0, 10.0], "High": [11.0, 10.0, 9.5], "Low": [9.0, 10.0, 9.0], "Close": [10.5, 10.0, 9.2]})
    gk = cd.garman_klass(bars)
    assert gk[0] > 0 and gk[1:].isna().all()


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
    _, _, h_f = cg.realized_egarch_filter(p, r, x, np.ones(n, bool), 1.0)
    assert np.allclose(h_f[:n], h, rtol=1e-8)


def test_rule_uses_the_previous_close():
    idx = pd.bdate_range("1998-01-01", "2006-12-29")
    r = pd.Series(np.random.default_rng(3).standard_normal(len(idx)), idx)
    a = cg.rule_forecasts(r)
    r2 = r.copy()
    r2.iloc[-1] = 25.0
    b = cg.rule_forecasts(r2)
    for name in a:
        for side in cg.SIDES:
            pd.testing.assert_frame_equal(a[name][side], b[name][side])
