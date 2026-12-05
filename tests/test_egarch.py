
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


def _simulate_realized_egarch(p, T=3000, seed=0):
    rng = np.random.default_rng(seed)
    mu, omega, beta, tau1, tau2, gamma, xi, phi, d1, d2, sig_u = p[:11]
    ln_h = np.empty(T)
    r, x = np.empty(T), np.empty(T)
    ln_h[0], z_prev, u_prev = 0.0, 0.0, 0.0
    for t in range(T):
        if t > 0:
            ln_h[t] = omega + beta * ln_h[t - 1] + tau1 * z_prev + tau2 * (z_prev**2 - 1) + gamma * u_prev
        z, u = rng.standard_normal(), sig_u * rng.standard_normal()
        r[t] = mu + np.exp(0.5 * ln_h[t]) * z
        x[t] = xi + phi * ln_h[t] + d1 * z + d2 * (z * z - 1) + u
        z_prev, u_prev = z, u
    return r, x, np.exp(ln_h)


def test_realized_egarch_filter_recovers_the_simulated_variance():
    # nu = 200 and lam = 0: the skewed t is practically normal, like the simulation
    p = np.array([0.02, -0.01, 0.95, -0.15, 0.05, 0.2, 0.1, 1.0, -0.05, 0.15, 0.6, 0.0, 200.0, 0.0])
    r, x, h = _simulate_realized_egarch(p)
    vol = np.zeros_like(r)
    ll_r, ll_x, h_f = cg.realized_egarch_filter(p, r, x, vol, 1.0)
    assert np.allclose(h_f, h, rtol=1e-8)
    worse = p.copy()
    worse[5] = 0.0  # drop the realized-measure channel
    ll_r2, ll_x2, _ = cg.realized_egarch_filter(worse, r, x, vol, 1.0)
    assert (ll_r + ll_x).sum() > (ll_r2 + ll_x2).sum()


def test_realized_models_are_scored_on_returns_but_fitted_on_the_joint_likelihood():
    m = next(m for m in cg.MODELS if m.name == "Realized EGARCH / skew-t")
    p = np.array([0.02, -0.01, 0.95, -0.15, 0.05, 0.2, 0.1, 1.0, -0.05, 0.15, 0.6, 0.0, 8.0, -0.1])
    r, x, _ = _simulate_realized_egarch(p, T=500)
    d = cg.Data(pd.bdate_range("2020-01-01", periods=500), r, x, np.zeros(500), np.exp(x), np.ones(500), 1.0)
    ll_r, ll_x, _ = cg.realized_egarch_filter(p, r, x, np.zeros(500), 1.0)
    assert m.run(p, d)[0].sum() == pytest.approx(ll_r.sum())
    assert m.objective(p, d).sum() == pytest.approx((ll_r + ll_x).sum())
