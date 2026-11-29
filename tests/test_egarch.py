
import numpy as np
import pandas as pd
import pytest
from scipy import integrate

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


def test_christoffersen_detects_clustered_breaches():
    rng = np.random.default_rng(0)
    iid = rng.random(4000) < 0.05
    clustered = np.zeros(4000, bool)
    for start in rng.choice(3990, 40, replace=False):
        clustered[start : start + 5] = True
    assert ex.christoffersen(iid, 0.05)[0] > 0.01
    assert ex.christoffersen(clustered, 0.05)[0] < 1e-6


TRUE = np.array([0.05, 0.0, 0.12, 0.95, -0.08, 0.03, 0.05, 7.0, -0.2])


def _sample(n=2500, seed=1):
    """Simulates the EGARCH-X skewed-t model itself, so all parameters are identified."""
    rng = np.random.default_rng(seed)
    mu, omega, alpha, beta, gam, d_rv, d_vol, nu, lam = TRUE
    eaz = ex.skewt_e_abs(nu, lam)
    z = np.array([float(ex.skewt_ppf(u, nu, lam)) for u in rng.uniform(1e-6, 1 - 1e-6, n)])
    x_rv = rng.standard_normal(n) * 0.5
    x_vol = rng.standard_normal(n) * 0.3
    ln_s2 = np.empty(n)
    ln_s2[0] = 0.0
    for t in range(1, n):
        ln_s2[t] = omega + beta * ln_s2[t - 1] + alpha * (abs(z[t - 1]) - eaz) + gam * z[t - 1] + d_rv * x_rv[t - 1] + d_vol * x_vol[t - 1]
    r = mu + np.exp(0.5 * ln_s2) * z
    return r, x_rv, x_vol, 1.0


def test_scores_add_up_to_gradient_and_robust_errors_are_finite():
    r, x_rv, x_vol, s2 = _sample()
    p = TRUE.copy()
    args = (r, x_rv, x_vol, s2)
    scores = ex.numerical_scores(lambda q: ex.run_filter(q, *args)[0], p)
    h = 1e-5
    grad = [(-ex.neg_loglik(p + h * e, *args) + ex.neg_loglik(p - h * e, *args)) / (2 * h) for e in np.eye(len(p))]
    np.testing.assert_allclose(scores.sum(axis=0), grad, rtol=1e-3, atol=1e-3)
    from scipy import optimize

    fit = optimize.minimize(ex.neg_loglik, TRUE, args=args, method="L-BFGS-B", bounds=ex.BOUNDS)
    se = ex.robust_standard_errors(lambda q: ex.neg_loglik(q, *args), lambda q: ex.run_filter(q, *args)[0], fit.x, ex.BOUNDS)
    plain, at_bound = ex.standard_errors(lambda q: ex.neg_loglik(q, *args), fit.x, ex.BOUNDS)
    free = ~at_bound & np.isfinite(plain)
    assert free.sum() >= 5
    assert np.isfinite(se[free]).all() and (se[free] > 0).all()


def test_refit_dates_and_training_only_centering():
    dates = cg.refit_dates("2019-01-01", "2022-06-01", 1)
    assert [d.year for d in dates] == [2019, 2020, 2021, 2022]
    assert cg.refit_dates("2019-01-01", "2026-01-01", 0) == [pd.Timestamp("2019-01-01")]
    idx = pd.bdate_range("2004-06-01", "2007-12-31")
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"r": rng.standard_normal(len(idx)), "rv": np.exp(rng.standard_normal(len(idx))),
                       "vol_rel": np.exp(0.1 * rng.standard_normal(len(idx)))}, index=idx)
    d = cg.build_data(df, "2005-01-01", "2008-01-01", center_end="2006-01-01")
    train = d.dates < pd.Timestamp("2006-01-01")
    assert abs(d.x_rv[train].mean()) < 1e-12
    assert abs(d.x_rv[~train].mean()) > 1e-6
