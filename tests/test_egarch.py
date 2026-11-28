import math

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from scipy import integrate

import compare_garch as cg
import egarch_x_skewt as ex

CASES = [(5.0, 0.0), (7.57, -0.35), (4.0, 0.4), (12.0, -0.7)]
TRUE = np.array([0.05, 0.0, 0.12, 0.95, -0.12, 0.05, 0.05, 7.0, -0.3])


def _pdf(nu, lam):
    return lambda z: ex.skewt_pdf(np.array([z]), nu, lam)[0]


@pytest.mark.parametrize(("nu", "lam"), CASES)
def test_skewt_is_standardized(nu, lam):
    pdf = _pdf(nu, lam)
    assert integrate.quad(pdf, -np.inf, np.inf)[0] == pytest.approx(1.0, abs=1e-6)
    assert integrate.quad(lambda z: z * pdf(z), -np.inf, np.inf)[0] == pytest.approx(0.0, abs=1e-6)
    assert integrate.quad(lambda z: z * z * pdf(z), -np.inf, np.inf)[0] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(("nu", "lam"), CASES)
def test_skewt_moments_used_by_the_models(nu, lam):
    pdf = _pdf(nu, lam)
    e_abs = integrate.quad(lambda z: -z * pdf(z), -np.inf, 0)[0] + integrate.quad(lambda z: z * pdf(z), 0, np.inf)[0]
    neg_m2 = integrate.quad(lambda z: z * z * pdf(z), -np.inf, 0)[0]
    assert ex.skewt_e_abs(nu, lam) == pytest.approx(e_abs, rel=1e-6)
    assert cg.skewt_neg_m2(nu, lam) == pytest.approx(neg_m2, rel=1e-6)


@pytest.mark.parametrize(("nu", "lam"), CASES)
@pytest.mark.parametrize("q", [0.01, 0.05, 0.5, 0.95])
def test_skewt_ppf_inverts_the_cdf(nu, lam, q):
    z = float(ex.skewt_ppf(q, nu, lam))
    assert integrate.quad(_pdf(nu, lam), -np.inf, z)[0] == pytest.approx(q, abs=1e-6)


def test_kupiec_accepts_exact_rate_and_rejects_double_rate():
    exact = np.arange(1000) % 100 == 0
    assert ex.kupiec(exact, 0.01)[1] == pytest.approx(1.0)
    double = np.arange(1000) % 50 == 0
    assert ex.kupiec(double, 0.01)[1] < 0.01


def test_christoffersen_detects_clustered_breaches():
    rng = np.random.default_rng(0)
    pvals = np.array([ex.christoffersen(rng.random(2000) < 0.05, 0.05) for _ in range(300)])
    rejection = (pvals < 0.05).mean(axis=0)
    assert np.all((rejection > 0.01) & (rejection < 0.10))

    clustered = np.zeros(2000, bool)
    for start in rng.choice(np.arange(0, 2000, 20), size=20, replace=False):
        clustered[start : start + 5] = True
    p_ind, p_cc = ex.christoffersen(clustered, clustered.mean())
    assert p_ind < 1e-6 and p_cc < 1e-6


def simulate(params, T=3000, seed=1):
    rng = np.random.default_rng(seed)
    mu, omega, alpha, beta, gam, d_rv, d_vol, nu, lam = params
    eaz = ex.skewt_e_abs(nu, lam)
    z = ex.skewt_ppf(rng.random(T), nu, lam)
    x_rv = np.zeros(T)
    x_vol = np.zeros(T)
    for t in range(1, T):
        x_rv[t] = 0.7 * x_rv[t - 1] + rng.normal(0, 0.5)
        x_vol[t] = 0.3 * x_vol[t - 1] + rng.normal(0, 0.3)
    ln_s2 = np.empty(T)
    r = np.empty(T)
    ln_s2[0] = 0.0
    for t in range(T):
        if t:
            zp = (r[t - 1] - mu) * math.exp(-0.5 * ln_s2[t - 1])
            ln_s2[t] = (omega + beta * ln_s2[t - 1] + alpha * (abs(zp) - eaz) + gam * zp
                        + d_rv * x_rv[t - 1] + d_vol * x_vol[t - 1])
        r[t] = mu + math.exp(0.5 * ln_s2[t]) * z[t]
    return r, x_rv, x_vol, 1.0


def test_filter_matches_simulation_and_likelihood_peaks_near_truth():
    r, x_rv, x_vol, s2 = simulate(TRUE)
    ll, ln_s2 = ex.run_filter(TRUE, r, x_rv, x_vol, s2)
    assert np.all(np.isfinite(ll))
    base = ex.neg_loglik(TRUE, r, x_rv, x_vol, s2)
    for i, step in enumerate([0.05, 0.1, 0.06, 0.03, 0.08, 0.05, 0.05, 3.0, 0.3]):
        for sign in (-1, 1):
            p = TRUE.copy()
            p[i] += sign * step
            assert ex.neg_loglik(p, r, x_rv, x_vol, s2) > base - 2.0, ex.PARAM_NAMES[i]


def test_robust_and_hessian_errors_agree_for_a_correct_model():
    r, x_rv, x_vol, s2 = simulate(TRUE, T=4000, seed=2)
    args = (r, x_rv, x_vol, s2)
    f = lambda p: ex.neg_loglik(p, *args)
    se, at_bound = ex.standard_errors(f, TRUE, ex.BOUNDS)
    se_rob, _ = ex.robust_standard_errors(f, lambda p: ex.run_filter(p, *args)[0], TRUE, ex.BOUNDS)
    assert not at_bound.any()
    ok = np.isfinite(se) & np.isfinite(se_rob)
    assert ok.sum() >= 7
    assert np.median(se_rob[ok] / se[ok]) == pytest.approx(1.0, abs=0.35)


def test_dm_test_sign_and_models_are_built():
    rng = np.random.default_rng(3)
    t, p = cg.dm_test(rng.normal(0.3, 1.0, 2000))
    assert t > 5 and p < 1e-6
    assert len(cg.MODELS) == 13
    assert cg.REF in {m.name for m in cg.MODELS}
