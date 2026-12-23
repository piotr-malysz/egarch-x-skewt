import numpy as np
import pandas as pd
import pytest

import book_backtest as bb
import compare_garch as cg
import risk_limits as rl


@pytest.fixture(scope="module")
def returns():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2003-01-01", "2009-06-30")
    common = rng.standard_t(6, len(idx))
    return pd.DataFrame({c: s * (0.5 * common + rng.standard_t(6, len(idx))) for c, s in (("CL", 1.6), ("GC", 0.7), ("S", 1.0))}, idx)


def test_a_position_at_its_limit_loses_the_budget():
    state = rl.MarketState(sd=2.0, nu=6.0, lam=-0.15, mu=0.01, trend=1.4, vol60=1.8)
    row = rl.market_limits({"CL": state}, budget=0.5).loc["CL"]
    assert row["max long"] * row["bad day long"] / 100 == pytest.approx(0.5)
    assert row["max short"] * row["bad day short"] / 100 == pytest.approx(0.5)
    assert row["max long"] < row["max short"]


def test_book_parts_add_up_and_risk_scales_with_the_book(returns):
    book = pd.Series({"CL": 10.0, "GC": 20.0, "S": -8.0})
    total, table = rl.book_risk(returns, book)
    assert table["part of the bad day"].sum() == pytest.approx(total["bad day"])
    assert total["cash"] > total["bad day"] > 0
    double, _ = rl.book_risk(returns, 2 * book)
    assert double["bad day"] == pytest.approx(2 * total["bad day"], rel=0.05)


def test_one_session_simulation_matches_the_formula(returns):
    x = rl.book_history(returns, pd.Series({"CL": 10.0, "S": 10.0})).sum(axis=1).to_numpy()
    q = rl.fit_book(x)
    v, e, s2 = rl.book_tail(x, q)
    end, worst = rl.simulate_book(q, s2[-1], horizon=1, paths=400_000)
    assert -np.quantile(end, cg.ALPHA) == pytest.approx(v, rel=0.02)
    assert -np.sort(end)[: int(len(end) * cg.ALPHA)].mean() == pytest.approx(e, rel=0.03)
    assert (worst <= end + 1e-12).all() and (worst <= 0).all()


def test_backtest_does_not_see_the_future(returns, monkeypatch):
    monkeypatch.setattr(bb, "START", 2008)
    simple = 100 * (np.exp(returns / 100) - 1)
    w = pd.DataFrame(10.0, returns.index, returns.columns)
    a, _ = bb.backtest(simple, w)
    changed = simple.copy()
    changed.iloc[-60:] = 9.0
    b, _ = bb.backtest(changed, w)
    n = len(a) - 60
    pd.testing.assert_frame_equal(a.iloc[: n + 1, 1:], b.iloc[: n + 1, 1:])


def test_book_file_is_checked(tmp_path):
    f = tmp_path / "book.csv"
    f.write_text("market,position\nCL,5\nCL,-2\nGC,0\n")
    assert rl.load_book(f).to_dict() == {"CL": 3.0}
    f.write_text("market,position\nXX,5\n")
    with pytest.raises(ValueError, match="unknown markets XX"):
        rl.load_book(f)
    f.write_text("ticker,size\nCL,5\n")
    with pytest.raises(ValueError, match="needs the columns"):
        rl.load_book(f)
