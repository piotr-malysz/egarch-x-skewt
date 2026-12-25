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


def test_roll_returns_are_those_of_one_contract():
    assert data.sha256(data.ROLL_RETURNS) == "d5b5e33886e57e9dd1adc37747f4ae3ce0da03dbd1b8b71c5517b343b469cb26"
    table = pd.read_csv(data.ROLL_RETURNS, parse_dates=["date"]).set_index(["date", "market"])
    assert (table[["settlement", "before"]] > 0).all().all() and not table.index.duplicated().any()
    # 1 March 2022: the April ULSD contract went from 2.931 (contract 2 on 28 February) to 3.151 (contract 1)
    day = table.loc[(pd.Timestamp("2022-03-01"), "HO1 Comdty")]
    assert day.kind == "roll" and (day.before, day.settlement) == (2.931, 3.151)
    r = data.roll_returns()
    assert set(r) == {"CL", "HO", "XB"} and r.loc["2022-03-01", "HO"] == pytest.approx(100 * np.log(3.151 / 2.931))


def test_only_the_pinned_file_gets_the_returns_of_roll_days(tmp_path, monkeypatch):
    days = "2022-02-25,100,50\n2022-02-28,102,51\n2022-03-01,102,51\n2022-03-02,110,52\n"
    pinned, own = tmp_path / "pinned.csv", tmp_path / "own.csv"
    pinned.write_text("date,HO1 Comdty,NG1 Comdty\n" + days)
    own.write_text("date,HO,NG\n" + days)
    monkeypatch.setattr(data, "download_prices", lambda: pinned)
    r, mine = data.load_returns(), data.load_returns(own)
    # ULSD rolled on 1 March and the table has its return; gas repeats a close too and stays stale
    assert r.loc["2022-03-01", "HO"] == pytest.approx(100 * np.log(3.151 / 2.931))
    assert "2022-03-01" not in mine.index and "2022-03-01" not in r["NG"].dropna().index
    # every other return is the one of the closes
    pd.testing.assert_frame_equal(r.drop(pd.Timestamp("2022-03-01")), mine)
