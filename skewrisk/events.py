"""What is known about a session before it starts: scheduled reports and the days since the last close.

A report counts for the first session on or after its date. All of them come out before the settlement of their day.
USDA dates are listed in usda_reports.csv; the weekly EIA reports follow the agency's rule for weeks with a holiday.
"""
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries import holiday as hol

EFFECTS = ("gap", "wasde", "crop_survey", "grain_stocks", "eia")
LABELS = {"wasde": "WASDE", "crop_survey": "crop survey", "grain_stocks": "Grain Stocks", "eia": "EIA"}

USDA_FILE = Path(__file__).with_name("usda_reports.csv")
USDA = ("C", "W", "KW", "MW", "S", "SM", "BO", "RS", "CT")
SURVEY_MONTHS = (8, 9, 10, 11)  # WASDE comes with the yields of the crop surveys
PETROLEUM = ("CL", "CO", "HO", "XB", "QS")  # Weekly Petroleum Status Report
GAS = ("NG",)  # Weekly Natural Gas Storage Report
GAS_SINCE = pd.Timestamp("2002-05-06")  # published by the EIA from here; the older report changed its day and hour
GAS_MOVED = {"2021-01-21": "2021-01-22", "2025-01-09": "2025-01-08", "2025-12-24": "2025-12-29",
             "2026-12-24": "2026-12-23"}  # announced by the EIA outside its rule

MAX_GAP = 6  # days; longer breaks are holes in the data
EXCHANGE_HOLIDAYS = [  # not every market rests on all of them, see next_session
    hol.Holiday("New Year's Day", month=1, day=1, observance=hol.sunday_to_monday), hol.USMartinLutherKingJr,
    hol.USPresidentsDay, hol.GoodFriday, hol.USMemorialDay,
    hol.Holiday("Juneteenth", month=6, day=19, observance=hol.nearest_workday),
    hol.Holiday("Independence Day", month=7, day=4, observance=hol.nearest_workday), hol.USLaborDay,
    hol.USThanksgivingDay, hol.Holiday("Christmas", month=12, day=25, observance=hol.nearest_workday),
]


@cache
def usda_reports():
    """Dates of WASDE (published with Crop Production) and of Grain Stocks, 1995 to the last published schedule."""
    return pd.read_csv(USDA_FILE, index_col="date", parse_dates=True).astype(bool)


def eia_dates(code, start, end):
    """Days of the weekly EIA report on this market between two dates."""
    monday = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=7), end, freq="W-MON")
    closed = hol.USFederalHolidayCalendar().holidays(monday[0], pd.Timestamp(end) + pd.Timedelta(days=7))
    mon, tue, wed, thu = ((monday + pd.Timedelta(days=k)).isin(closed) for k in range(4))
    if code in PETROLEUM:  # Wednesday, a day later in a week that starts with a holiday
        day = np.where(mon | tue | wed, 3, 2)
    else:  # Thursday
        day = np.select([thu, tue | wed], [2, 4], 3)
    dates = pd.DatetimeIndex(monday + pd.to_timedelta(day, unit="D"))
    if code in GAS:
        dates = pd.DatetimeIndex([pd.Timestamp(GAS_MOVED.get(str(d.date()), d)) for d in dates if d >= GAS_SINCE])
    return dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]


def reports(code, start, end):
    """Report days of one market between two dates: a table of True and False by day and kind of report."""
    kinds = {}
    if code in USDA:
        u = usda_reports().loc[start:end]
        kinds = {"wasde": u.index[u.wasde], "crop_survey": u.index[u.wasde & u.index.month.isin(SURVEY_MONTHS)],
                 "grain_stocks": u.index[u.grain_stocks]}
    elif code in PETROLEUM + GAS:
        kinds = {"eia": eia_dates(code, start, end)}
    days = pd.DatetimeIndex(sorted(set().union(*kinds.values())))
    return pd.DataFrame({k: days.isin(v) for k, v in kinds.items()}, index=days)


def effects(code, days):
    """The columns EFFECTS for the sessions ``days`` of one market: ln of the days since the last one, and 0 or 1."""
    days = pd.DatetimeIndex(days)
    table = pd.DataFrame(0.0, days, EFFECTS)
    table["gap"] = np.log(days.to_series().diff().dt.days.fillna(1).clip(1, MAX_GAP))
    known = reports(code, days[0], days[-1])
    session = days.searchsorted(known.index)
    for k in known:
        table.iloc[session[known[k].to_numpy()], table.columns.get_loc(k)] = 1.0
    return table


def next_session(days):
    """The first weekday after the last session, holidays that this market mostly kept in the past three years aside."""
    day = days[-1] + pd.offsets.BDay()
    while _closed(day, days):
        day += pd.offsets.BDay()
    return day


def _closed(day, days):
    for rule in EXCHANGE_HOLIDAYS:
        if day in rule.dates(day, day):
            past = rule.dates(max(days[0], day - pd.DateOffset(years=3)), days[-1])
            return 2 * past.isin(days).sum() <= len(past)
    return False
