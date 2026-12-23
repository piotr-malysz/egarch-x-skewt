import numpy as np
import pandas as pd
import pytest

from skewrisk.config import ALPHA, SIDES
from skewrisk.evaluation import (
    AGAINST,
    BREAK,
    PLAIN,
    STOCKS,
    WITH,
    kind_of_day,
    limits_by_day,
    limits_by_trend,
    trend_tail_ratio,
    trend_tails,
)
from skewrisk.forecasts import model_tails, rule_tails
from skewrisk.skewt import tail_multiples
from skewrisk.stats import christoffersen, dm_test, fz0, robust_standard_errors


def test_christoffersen_detects_clustered_breaches():
    rng = np.random.default_rng(0)
    independent = rng.random(4000) < 0.05
    clustered = np.zeros(4000, bool)
    for start in rng.choice(3990, 40, replace=False):
        clustered[start:start + 5] = True
    assert christoffersen(independent, 0.05)[0] > 0.01
    assert christoffersen(clustered, 0.05)[0] < 1e-6


def test_fz0_loss_is_smallest_at_the_true_tail():
    x = np.random.default_rng(0).standard_normal(400_000)
    v, e = -1.95996, -2.33780
    best = fz0(x, v, e, ALPHA).mean()
    for k in (0.9, 1.1):
        assert fz0(x, k * v, k * e, ALPHA).mean() > best


def test_diebold_mariano_has_the_right_sign():
    noise = np.random.default_rng(0).standard_normal(2000)
    assert dm_test(noise + 0.2)[0] > 5 and dm_test(noise - 0.2)[0] < -5


def test_robust_errors_of_a_mean_match_the_textbook():
    x = 2.0 * np.random.default_rng(3).standard_normal(5000)

    def ll(p):
        return -0.5 * (x - p[0]) ** 2  # the wrong variance: only the sandwich form gets the error right

    se = robust_standard_errors(lambda p: -ll(p).sum(), ll, np.array([x.mean()]), [(-5, 5)])
    assert se[0] == pytest.approx(x.std() / np.sqrt(len(x)), rel=1e-3)


def test_rule_uses_the_previous_close():
    days = pd.bdate_range("1998-01-01", "2006-12-29")
    r = pd.Series(np.random.default_rng(3).standard_normal(len(days)), days)
    changed = r.copy()
    changed.iloc[-1] = 25.0
    a, b = rule_tails(r), rule_tails(changed)
    for name in a:
        for side in SIDES:
            pd.testing.assert_frame_equal(a[name][side], b[name][side])


def test_moving_skewness_is_interpolated_accurately():
    lam = np.linspace(-0.3, 0.2, 500)
    f = pd.DataFrame({"s2": 4.0, "nu": 6.0, "lam": lam, "mu": 0.01})
    v, e = tail_multiples(ALPHA, 6.0, lam, 1)
    t = model_tails(f, "long")
    assert np.allclose(t.v, 2 * v - 0.01, rtol=1e-4) and np.allclose(t.e, 2 * e - 0.01, rtol=1e-4)


def test_tails_by_trend_on_known_moves():
    days = pd.bdate_range("1995-01-02", periods=6000)
    trend = np.where(np.arange(6000) % 2 == 0, 1.5, 0.0)
    z = np.zeros(6000)
    z[::100], z[1::400] = -4.0, -4.0  # 60 drops in 3000 days after a rise, 15 in 3000 without a trend
    d = pd.DataFrame({"date": days, "market": "GC", "z": z, "trend": trend})
    assert trend_tails(d).loc["metals", "drops after a strong rise"] == pytest.approx(20.0)
    ratio, lo, hi, more, markets = trend_tail_ratio(d, draws=200)
    assert ratio == pytest.approx(4.0) and lo <= ratio <= hi and (more, markets) == (1, 1)


def test_direction_of_a_position_is_measured_against_the_trend():
    day = pd.Timestamp("2010-01-04")
    d = pd.DataFrame({"market": ["CL"], "date": [day], "trend": [1.5]})
    scores = pd.DataFrame({"market": "CL", "date": day, "side": ["long", "short"], "model": "m", "x": [-3.0, 3.0],
                           "e": [2.0, 2.0], "hit": [True, False]})
    t = limits_by_trend(scores, d, ["m"])
    assert t.loc[(WITH, "m"), "breaches %"] == 100 and t.loc[(WITH, "m"), "loss / ES on breach"] == 1.5
    assert t.loc[(AGAINST, "m"), "breaches %"] == 0


def test_limits_are_sorted_by_the_kind_of_day():
    days = pd.DatetimeIndex(["2027-01-08", "2027-01-11", "2027-01-12", "2027-01-13"])
    assert kind_of_day("C", days).tolist() == [PLAIN, BREAK, STOCKS, PLAIN]
    returns = pd.DataFrame({"C": [1.0, -1.0, -5.0, 1.0], "GC": [1.0, 1.0, 1.0, 1.0]}, days)
    scores = pd.DataFrame([{"market": c, "date": d, "side": side, "model": "m", "x": sign * returns.loc[d, c], "e": 2.0,
                            "hit": sign * returns.loc[d, c] < -2}
                           for c in returns for d in days for side, sign in SIDES.items()])
    by_day, stocks = limits_by_day(scores, returns, ["m"])
    assert by_day.loc[(STOCKS, "m"), "days"] == 1 and by_day.loc[(STOCKS, "m"), "breaches %"] == 50  # the long only
    assert by_day.loc[(BREAK, "m"), "days"] == 2 and by_day.loc[(PLAIN, "m"), "days"] == 5  # gold has no report
    assert stocks.loc[("Corn", "m"), "loss / ES on breach"] == 2.5
