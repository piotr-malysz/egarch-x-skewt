import numpy as np
import pytest
from scipy import integrate

from skewrisk.skewt import skewt_e_abs, skewt_neg_m2, skewt_pdf, skewt_ppf, tail_multiples


@pytest.mark.parametrize("nu,lam", [(5.0, -0.35), (8.0, 0.3), (4.0, 0.6)])
def test_density_is_standardized_and_agrees_with_its_moments_and_quantile(nu, lam):
    def expect(g, lo=-np.inf, hi=np.inf):
        return integrate.quad(lambda z: g(z) * skewt_pdf(z, nu, lam)[0], lo, hi, limit=200)[0]

    q = float(skewt_ppf(0.01, nu, lam))
    assert expect(lambda z: 1.0) == pytest.approx(1.0, abs=1e-6)
    assert expect(lambda z: z) == pytest.approx(0.0, abs=1e-6)
    assert expect(lambda z: z * z) == pytest.approx(1.0, abs=1e-5)
    assert skewt_e_abs(nu, lam) == pytest.approx(expect(abs), rel=1e-5)
    assert skewt_neg_m2(nu, lam) == pytest.approx(expect(lambda z: z * z, hi=0.0), rel=1e-4)
    assert expect(lambda z: 1.0, hi=q) == pytest.approx(0.01, abs=1e-6)


@pytest.mark.parametrize("side", [1, -1])
def test_tail_is_the_average_loss_beyond_the_quantile_on_each_side(side):
    nu, lam, a = 6.0, -0.2, 0.025
    v, e = tail_multiples(a, nu, lam, side)
    loss = integrate.quad(lambda x: x * skewt_pdf(-side * x, nu, lam)[0], float(v), np.inf, limit=200)[0] / a
    assert float(e[0]) == pytest.approx(loss, rel=5e-3)


def test_negative_skewness_makes_the_long_side_riskier():
    def es(lam, side):
        return tail_multiples(0.025, 7.0, lam, side)[1][0]

    assert es(-0.1, 1) > es(-0.1, -1)
    assert es(0.0, 1) == pytest.approx(es(0.0, -1))
