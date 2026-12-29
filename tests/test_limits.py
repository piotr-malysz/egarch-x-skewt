import re

import numpy as np
import pandas as pd
import pytest

from skewrisk import backtest, limits
from skewrisk.cli import main
from skewrisk.config import ALPHA
from skewrisk.events import EFFECTS, usda_reports


def state(session, sd=2.0, sd_plain=2.0, **effects):
    return limits.MarketState(session=pd.Timestamp(session), sd=sd, sd_plain=sd_plain, nu=6.0, lam=-0.15, mu=0.01,
                              trend=1.4, vol60=1.8, effects=dict.fromkeys(EFFECTS, 0.0) | effects)


def test_a_position_at_its_limit_loses_the_budget():
    row = limits.market_limits({"CL": state("2026-07-13")}, budget=0.5).loc["CL"]
    assert row["max long"] * row["bad day long"] / 100 == pytest.approx(0.5)
    assert row["max short"] * row["bad day short"] / 100 == pytest.approx(0.5)
    assert row["max long"] < row["max short"]


def test_coming_reports_show_the_cut_of_the_limit():
    corn = state("2027-01-04", sd=2.0 * np.sqrt(1.3), wasde=np.log(1.44), grain_stocks=np.log(4.0))  # after a weekend
    table = limits.coming_reports({"C": corn, "CL": state("2027-01-04", eia=0.0)}, {"C": 50.0, "CL": 0.0}, days=10)
    assert table.loc[table.code == "C"].index.astype(str).tolist() == ["2027-01-12"]
    row = table.set_index("code").loc["C"]
    assert row["report"] == "WASDE + Grain Stocks"
    assert row["limit cut %"] == pytest.approx(100 * (1 - 1 / 2.4))
    assert row["used then %"] == pytest.approx(50.0 * 2.4 / np.sqrt(1.3))
    assert table.loc[table.code == "CL"].index.astype(str).tolist() == ["2027-01-06"]  # weekly: only the next one


def test_the_report_warns_when_the_usda_dates_run_out():
    last = usda_reports().index[-1]
    assert limits.dates_warning(last - pd.Timedelta(days=limits.AHEAD + 1)) == ""
    assert str(last.date()) in limits.dates_warning(last - pd.Timedelta(days=7))


def test_the_limit_of_a_report_day_knows_the_report(returns):
    s = limits.market_state("S", returns.loc[:"2009-06-29", "S"])
    assert str(s.session.date()) == "2009-06-30"  # the last session of June: Grain Stocks
    assert s.sd / s.sd_plain == pytest.approx(np.exp(0.5 * s.effects["grain_stocks"]))


def test_book_parts_add_up_and_risk_scales_with_the_book(returns):
    book = pd.Series({"CL": 10.0, "GC": 20.0, "S": -8.0})
    total, table = limits.book_risk(returns, book)
    assert table["part of the bad day"].sum() == pytest.approx(total["bad day"])
    assert total["cash"] > total["bad day"] > 0
    for size in (0.1, 2.0, 50.0):
        scaled, _ = limits.book_risk(returns, size * book)
        for k in ("bad day", "month", "cash"):
            assert scaled[k] == pytest.approx(size * total[k], rel=1e-3)


def test_the_smaller_limit_sets_the_size_of_the_book():
    used = pd.Series({"KC": 110.6, "GC": 65.7, "CO": 0.0})
    assert limits.room(1.08, 2.0, used) == (pytest.approx(100 / 110.6), "KC")  # the book alone would allow 1.85
    assert limits.room(1.08, 2.0, used / 4) == (pytest.approx(2.0 / 1.08), None)


def test_a_market_over_its_limit_keeps_the_book_from_growing(returns):
    tables, total, text = limits.report(returns, pd.Series({"CL": 40.0, "S": -1.0}), limit=50.0, budget=0.5)
    used = tables["limits"].loc["CL", "used %"]
    assert total["bad day"] < 50.0 and used > 100.0
    assert "BREACHED: WTI crude (40 held" in text
    assert f"{np.floor(100 * 100 / used) / 100:.2f}   times today's size at most, set by WTI crude" in text


def test_limits_are_rounded_down():
    assert limits.down(0.906, 2) == 0.90 and limits.down(3.69, 1) == 3.6
    assert limits.down(0.9, 2) == 0.90 and limits.down(12.0, 1) == 12.0  # a round number stays


@pytest.mark.parametrize("limit, budget", [(50.0, 0.5), (0.7, 5.0)])  # a market sets the size, then the book itself
def test_the_printed_size_keeps_every_limit(returns, limit, budget):
    book = pd.Series({"CL": 11.0, "S": -7.0, "GC": 9.0})
    _, _, text = limits.report(returns, book, limit=limit, budget=budget)
    size = float(re.search(r"all positions together +([\d.]+) +times", text).group(1))
    tables, total, _ = limits.report(returns, size * book, limit=limit, budget=budget)
    assert size > 0 and tables["limits"]["used %"].max() <= 100.0 + 1e-6 and total["bad day"] <= limit * (1 + 1e-4)


def test_one_session_simulation_matches_the_formula(returns):
    x = limits.book_history(returns, pd.Series({"CL": 10.0, "S": 10.0})).sum(axis=1).to_numpy()
    q = limits.fit_book(x)
    v, e, s2 = limits.book_tail(x, q)
    end, worst = limits.simulate_book(q, s2[-1], horizon=1, paths=400_000)
    assert -np.quantile(end, ALPHA) == pytest.approx(v, rel=0.02)
    assert -np.sort(end)[:int(len(end) * ALPHA)].mean() == pytest.approx(e, rel=0.03)
    assert (worst <= end + 1e-12).all() and (worst <= 0).all()


def test_backtest_does_not_see_the_future(returns):
    simple = 100 * (np.exp(returns / 100) - 1)
    weights = pd.DataFrame(10.0, returns.index, returns.columns)
    a, _ = backtest.backtest(simple, weights)
    changed = simple.copy()
    changed.iloc[-60:] = 9.0
    b, _ = backtest.backtest(changed, weights)
    n = len(a) - 60
    pd.testing.assert_frame_equal(a.iloc[:n + 1, 1:], b.iloc[:n + 1, 1:])


def test_book_file_is_checked(tmp_path):
    f = tmp_path / "book.csv"
    f.write_text("market,position\nCL,5\nCL,-2\nGC,0\n")
    assert limits.load_book(f).to_dict() == {"CL": 3.0}
    for text, message in (("market,position\nXX,5\n", "unknown markets XX"),
                          ("ticker,size\nCL,5\n", "needs the columns"),
                          ("market,position\nCL,0\n", "no open positions")):
        f.write_text(text)
        with pytest.raises(ValueError, match=message):
            limits.load_book(f)


def test_command_line_report_on_own_prices(returns, tmp_path, capsys):
    prices, book, out = tmp_path / "closes.csv", tmp_path / "book.csv", tmp_path / "out"
    (100 * np.exp(returns.cumsum() / 100)).to_csv(prices)
    book.write_text("market,position\nCL,40\nS,-10\n")
    main(["limits", "--book", str(book), "--prices", str(prices), "--limit", "0.5", "--out", str(out)])
    text = capsys.readouterr().out
    assert "BREACHED" in text and "Limits for 2009-07-01, the session after 2009-06-30" in text
    assert list(pd.read_csv(out / "limits.csv").code) == ["CL", "GC", "S"]
    assert "2009-07-10" in pd.read_csv(out / "reports.csv").query("code == 'S'").date.tolist()  # the next WASDE
    assert set(pd.read_csv(out / "book.csv").code) == {"CL", "S"}


@pytest.mark.parametrize("args", [["limits", "--book", "missing.csv"], ["limits", "--limit", "-1"], []])
def test_command_line_errors_are_short(args, capsys):
    with pytest.raises(SystemExit) as err:
        main(args)
    assert err.value.code == 2
    assert "Traceback" not in capsys.readouterr().err
