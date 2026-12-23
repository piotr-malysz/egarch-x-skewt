import numpy as np
import pandas as pd
import pytest

from skewrisk import data


def test_range_is_centered_on_training_data_and_missing_ranges_are_neutral():
    days = pd.bdate_range("2004-06-01", "2007-12-31")
    rng, n = np.random.default_rng(2), len(days)
    r = pd.Series(rng.standard_normal(n), days)
    gk = pd.Series(np.exp(rng.standard_normal(n) + np.linspace(0, 2, n)), days)
    gk.iloc[50] = np.nan
    d = data.build_data(r, gk, center_end="2006-01-01")
    train = d.dates < "2006-01-01"
    assert abs(d.x_rv[train & d.has_rv].mean()) < 1e-12
    assert d.x_rv[~train].mean() > 0.5
    assert d.x_rv[50] == 0.0 and not d.has_rv[50]


def test_a_range_that_starts_too_late_is_left_out():
    days = pd.bdate_range("2004-06-01", "2007-12-31")
    r = pd.Series(np.random.default_rng(2).standard_normal(len(days)), days)
    late = (r ** 2 + 0.1).where(days >= "2005-12-01")
    d = data.build_data(r, late, center_end="2006-01-01")
    assert not d.has_rv.any() and (d.x_rv == 0).all()


def test_garman_klass_drops_flat_and_inconsistent_bars():
    bars = pd.DataFrame({"Open": [10.0, 10.0, 10.0], "High": [11.0, 10.0, 9.5], "Low": [9.0, 10.0, 9.0],
                         "Close": [10.5, 10.0, 9.2]})
    gk = data.garman_klass(bars)
    assert gk[0] > 0 and gk[1:].isna().all()


def test_last_volatility_is_the_end_of_the_series():
    r = pd.Series(np.random.default_rng(1).standard_normal(400))
    assert data.last_volatility(r) == pytest.approx(data.ewma_volatility(r).iloc[-1])


def test_own_closes_are_read_and_checked(tmp_path):
    f = tmp_path / "closes.csv"
    f.write_text("date,CL,GC,OTHER\n2026-01-02,70,2600,1\n2026-01-05,71.4,2600,1\n2026-01-06,70.7,2652,1\n")
    r = data.load_returns(f)
    assert list(r) == ["CL", "GC"]
    assert r["CL"].iloc[0] == pytest.approx(100 * np.log(1.02))
    assert np.isnan(r["GC"].iloc[0])  # an unchanged close is stale
    f.write_text("date,ABC\n2026-01-02,70\n2026-01-05,71\n")
    with pytest.raises(ValueError, match="no known market codes"):
        data.load_returns(f)


def test_bars_are_downloaded_again_only_when_too_old(tmp_path, monkeypatch):
    calls = []

    class Ticker:
        def __init__(self, symbol):
            calls.append(symbol)

        def history(self, **_):
            days = pd.bdate_range("2026-01-01", "2026-03-31", tz="America/New_York")
            return pd.DataFrame(1.0, days, ["Open", "High", "Low", "Close", "Volume"])

    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    monkeypatch.setattr("yfinance.Ticker", Ticker)
    data.fetch_bars("CL=F")
    data.fetch_bars("CL=F")
    data.fetch_bars("CL=F", until="2026-03-31")
    assert len(calls) == 1
    data.fetch_bars("CL=F", until="2026-04-15")
    assert len(calls) == 2
