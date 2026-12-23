import numpy as np
import pandas as pd
import pytest

from skewrisk import events


def test_usda_dates_are_complete_and_match_the_published_schedule():
    u = events.usda_reports()
    assert u.index.is_monotonic_increasing and u.index.is_unique and (u.index.dayofweek < 5).all()
    per_year = u.groupby(u.index.year).sum().loc[2007:]
    assert (per_year.grain_stocks == 4).all()
    assert per_year.wasde[per_year.wasde != 12].to_dict() == {2013: 11, 2019: 11, 2025: 11}  # government shutdowns
    year = u.loc["2027"]
    assert [d.day for d in year.index[year.wasde]] == [12, 10, 10, 9, 12, 11, 9, 12, 10, 8, 10, 10]
    assert year.index[year.grain_stocks].strftime("%m-%d").tolist() == ["01-12", "03-31", "06-30", "09-30"]


@pytest.mark.parametrize("code, week, day", [
    ("NG", "2024-06-17", "2024-06-21"), ("NG", "2024-07-01", "2024-07-03"), ("NG", "2025-11-10", "2025-11-14"),
    ("NG", "2025-12-22", None), ("NG", "2026-11-23", "2026-11-25"), ("NG", "2026-12-21", "2026-12-23"),
    ("NG", "2026-07-06", "2026-07-09"), ("CL", "2026-01-19", "2026-01-22"), ("CL", "2026-11-09", "2026-11-12"),
    ("CL", "2027-07-05", "2027-07-08"), ("CL", "2026-07-06", "2026-07-08"),
])
def test_eia_days_match_its_published_schedule(code, week, day):
    dates = events.eia_dates(code, week, pd.Timestamp(week) + pd.Timedelta(days=4))
    assert [str(d.date()) for d in dates] == ([] if day is None else [day])


def test_calendar_of_a_market():
    days = pd.DatetimeIndex(["2027-01-08", "2027-01-11", "2027-01-13", "2027-01-14"])  # closed on the day of the report
    e = events.effects("C", days)
    assert np.allclose(e.gap, np.log([1, 3, 2, 1]))
    assert e.wasde.tolist() == e.grain_stocks.tolist() == [0, 0, 1, 0]  # counts for the first session after it
    assert e.crop_survey.sum() == e.eia.sum() == 0
    assert events.effects("NG", days).eia.tolist() == [0, 0, 0, 1]
    assert events.effects("GC", days)[list(events.EFFECTS[1:])].to_numpy().sum() == 0
    assert events.effects("C", pd.DatetimeIndex(["2026-08-11", "2026-08-12"])).crop_survey.tolist() == [0, 1]


def test_next_session_respects_the_holidays_of_the_market():
    london = pd.bdate_range("2022-01-03", "2026-01-16")
    chicago = london[~london.isin(pd.to_datetime(["2023-01-16", "2024-01-15", "2025-01-20"]))]
    assert events.next_session(london) == pd.Timestamp("2026-01-19")  # Martin Luther King Day
    assert events.next_session(chicago) == pd.Timestamp("2026-01-20")
    assert events.next_session(london[:-1]) == london[-1]
