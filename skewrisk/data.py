"""Daily returns of 28 commodity futures, a range-based variance where usable highs and lows exist, and model inputs.

Returns come from roll-adjusted closes (Artur Sepp's TrendFollowingSystems, pinned commit, SHA-256 checked, not
redistributed). Highs and lows come from Yahoo's continuous front contracts: their closes jump when the contract rolls,
but the range inside one session does not, so only the range is used.
"""
import hashlib
import math
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import events
from .config import DATA_DIR, HALFLIFE, MIN_RANGES, START, TREND

SOURCE_COMMIT = "6d886c6aa755ab28354ff99d95e2ed6f3ba872b6"
SOURCE_URL = ("https://raw.githubusercontent.com/ArturSepp/TrendFollowingSystems/"
              f"{SOURCE_COMMIT}/src/trendfollowing/resources/futures/tf_system_data_prices.csv")
SOURCE_SHA256 = "454c0292dea4d817526042ff10db9e7b35b6c5c1ebb210f97ca97a449a739ace"
PRICES = DATA_DIR / "tf_system_data_prices.csv"
ROLL_RETURNS = Path(__file__).with_name("roll_returns.csv")
MIN_RANGE = 0.80  # share of sessions with a high above the low that a market needs before its range is used


@dataclass(frozen=True)
class Market:
    column: str
    name: str
    sector: str
    yahoo: str | None = None


MARKETS = {
    "CL": Market("CL1 Comdty", "WTI crude", "energy", "CL=F"),
    "CO": Market("CO1 Comdty", "Brent crude", "energy", "BZ=F"),
    "HO": Market("HO1 Comdty", "ULSD", "energy", "HO=F"),
    "XB": Market("XB1 Comdty", "RBOB gasoline", "energy", "RB=F"),
    "QS": Market("QS1 Comdty", "Gasoil", "energy"),
    "NG": Market("NG1 Comdty", "Natural gas", "energy", "NG=F"),
    "GC": Market("GC1 Comdty", "Gold", "metals", "GC=F"),
    "SI": Market("SI1 Comdty", "Silver", "metals", "SI=F"),
    "HG": Market("HG1 Comdty", "Copper", "metals", "HG=F"),
    "PL": Market("PL1 Comdty", "Platinum", "metals", "PL=F"),
    "PA": Market("PA1 Comdty", "Palladium", "metals", "PA=F"),
    "C": Market("C 1 Comdty", "Corn", "grains", "ZC=F"),
    "W": Market("W 1 Comdty", "Chicago wheat", "grains", "ZW=F"),
    "KW": Market("KW1 Comdty", "Kansas wheat", "grains", "KE=F"),
    "MW": Market("MWE1 Comdty", "Minneapolis wheat", "grains"),
    "S": Market("S 1 Comdty", "Soybeans", "grains", "ZS=F"),
    "SM": Market("SM1 Comdty", "Soybean meal", "grains", "ZM=F"),
    "BO": Market("BO1 Comdty", "Soybean oil", "grains", "ZL=F"),
    "RS": Market("RS1 Comdty", "Canola", "grains"),
    "LC": Market("LC1 Comdty", "Live cattle", "livestock", "LE=F"),
    "FC": Market("FC1 Comdty", "Feeder cattle", "livestock", "GF=F"),
    "LH": Market("LH1 Comdty", "Lean hogs", "livestock", "HE=F"),
    "SB": Market("SB1 Comdty", "Sugar No. 11", "softs", "SB=F"),
    "QW": Market("QW1 Comdty", "White sugar", "softs"),
    "KC": Market("KC1 Comdty", "Arabica coffee", "softs", "KC=F"),
    "CC": Market("CC1 Comdty", "NY cocoa", "softs"),
    "QC": Market("QC1 Comdty", "London cocoa", "softs"),
    "CT": Market("CT1 Comdty", "Cotton", "softs", "CT=F"),
}
SECTORS = ("energy", "metals", "grains", "livestock", "softs")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download_prices(path=PRICES):
    """The pinned file of closes; downloaded once, always checked against its hash."""
    path = Path(path)
    if path.exists() and sha256(path) == SOURCE_SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(SOURCE_URL, timeout=120) as response, open(tmp, "wb") as fh:
        shutil.copyfileobj(response, fh)
    if sha256(tmp) != SOURCE_SHA256:
        tmp.unlink()
        raise ValueError(f"checksum mismatch for {SOURCE_URL}")
    return tmp.replace(path)


def roll_returns(path=ROLL_RETURNS):
    """Log returns in % of the days on which the pinned file repeats a close although the contract moved.

    For WTI, RBOB and ULSD the file has no return on the first session after a contract expires and, mostly before 1994,
    on some days around it. The table holds the EIA's settlement of the contract on such a day and on the session
    before: contract 1 over contract 2 after an expiry (``kind`` roll), contract 1 over contract 1 otherwise."""
    table = pd.read_csv(path, parse_dates=["date"])
    table["code"] = table.market.map({m.column: c for c, m in MARKETS.items()})
    table["r"] = 100.0 * np.log(table.settlement / table.before)
    return table.pivot(index="date", columns="code", values="r")


def load_returns(path=None, start=START):
    """Daily log returns in %, one column per market code. Unchanged closes are treated as stale and dropped, except
    where the EIA's settlements give the return of the day (``roll_returns``).

    ``path``: your own CSV of roll-adjusted closes (dates in the first column, market codes such as CL or GC as
    headers) instead of the pinned file; nothing is filled in it."""
    if path is None:
        px = pd.read_csv(download_prices(), index_col=0, parse_dates=True)
        px = px.rename(columns={m.column: c for c, m in MARKETS.items()})
    else:
        px = pd.read_csv(path, index_col=0, parse_dates=True)
    codes = [c for c in MARKETS if c in px.columns]
    if not codes:
        raise ValueError(f"no known market codes in {path}; expected headers such as {', '.join(list(MARKETS)[:5])}")
    px = px[codes].astype(float).sort_index()
    r = 100.0 * np.log(px.where(px > 0)).diff()
    r = r.where(r != 0.0)
    if path is None:
        known = roll_returns().reindex(index=r.index, columns=r.columns)
        r = known.where(known.notna(), r)
    r = r.loc[start:]
    return r[r.notna().any(axis=1)]


def fetch_bars(symbol, until=None):
    """Yahoo daily bars of a continuous contract, kept in data/ so that a rerun sees the same bars.

    They are downloaded again only when they end before ``until``."""
    path = DATA_DIR / f"yahoo_{symbol.replace('=', '_')}.csv"
    if path.exists():
        bars = pd.read_csv(path, index_col="Date", parse_dates=True)
        if until is None or bars.index[-1] >= pd.Timestamp(until):
            return bars
    import yfinance as yf

    raw = yf.Ticker(symbol).history(period="max", auto_adjust=False, actions=False)
    if raw.empty:
        raise RuntimeError(f"no Yahoo data for {symbol}")
    raw.index = raw.index.tz_localize(None).normalize()
    DATA_DIR.mkdir(exist_ok=True)
    raw[["Open", "High", "Low", "Close"]].to_csv(path, index_label="Date")
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def garman_klass(bars):
    """Garman-Klass variance of the session, in %^2; missing where the bar is flat or inconsistent."""
    o, h, lo, c = (bars[k].where(bars[k] > 0) for k in ("Open", "High", "Low", "Close"))  # crude was negative in 2020
    ok = (h > lo) & (h >= np.maximum(o, c) * (1 - 1e-9)) & (lo <= np.minimum(o, c) * (1 + 1e-9))
    gk = 0.5 * np.log(h / lo) ** 2 - (2.0 * math.log(2.0) - 1.0) * np.log(c / o) ** 2
    return (1e4 * gk).where(ok & (gk > 0))


def load_ranges(codes=None, until=None):
    """Range variance per market, only for markets with enough usable bars."""
    out = {}
    for c in MARKETS if codes is None else codes:
        if MARKETS[c].yahoo is None:
            continue
        gk = garman_klass(fetch_bars(MARKETS[c].yahoo, until))
        if gk.loc["2005":].notna().mean() >= MIN_RANGE:
            out[c] = gk
    return pd.DataFrame(out)


def ewma_volatility(r):
    """60-day EWMA volatility at each close, in % a day; shift by one session to use it as a forecast."""
    return np.sqrt((r ** 2).ewm(halflife=HALFLIFE, min_periods=HALFLIFE).mean())


def last_volatility(x):
    """The same at the last observation of an array."""
    x = np.asarray(x, float)
    w = 0.5 ** (np.arange(len(x))[::-1] / HALFLIFE)
    return math.sqrt(float(w @ x ** 2 / w.sum()))


def past_year_trend(r):
    """Return of the past 252 sessions over its volatility, known at each close."""
    past = r.rolling(TREND, min_periods=TREND)
    return past.sum() / (past.std() * math.sqrt(TREND))


@dataclass
class ModelData:
    """Model inputs of one market, or of a book."""
    dates: pd.DatetimeIndex | None
    r: np.ndarray
    x_rv: np.ndarray  # centered ln range variance; 0 where the session has no usable range
    has_rv: np.ndarray
    trend: np.ndarray
    calendar: np.ndarray  # the columns of events.EFFECTS for every session and for the one after the last
    s2_init: float

    def head(self, n):
        dates = None if self.dates is None else self.dates[:n]
        return ModelData(dates, self.r[:n], self.x_rv[:n], self.has_rv[:n], self.trend[:n], self.calendar[:n + 1],
                         self.s2_init)


def build_data(r, ranges=None, center_end=None, code=None):
    """Inputs of one market. The range is centered with sessions before ``center_end`` only, and left out without
    enough of them. ``code``: the market whose report days are used; without it the calendar is empty."""
    r = r.dropna()
    dates, n = r.index, len(r)
    x, has = np.zeros(n), np.zeros(n, bool)
    if ranges is not None:
        ln = np.log(ranges.reindex(dates)).to_numpy()
        usable = ~np.isnan(ln)
        train = usable & (dates < pd.Timestamp(center_end)) if center_end else usable
        if train.sum() >= MIN_RANGES:
            has, x = usable, np.where(usable, ln - ln[train].mean(), 0.0)
    trend = past_year_trend(r).fillna(0.0).clip(-3, 3)
    calendar = np.zeros((n + 1, len(events.EFFECTS)))
    if code is not None:
        calendar = events.effects(code, dates.append(pd.DatetimeIndex([events.next_session(dates)]))).to_numpy()
    return ModelData(dates, r.to_numpy(float), x, has, trend.to_numpy(float), calendar,
                     float(np.mean(r.to_numpy()[:250] ** 2)))


def series_data(x):
    """Inputs for a plain series without a range, a trend or a calendar, such as the P&L of a book."""
    x = np.asarray(x, float)
    n = len(x)
    return ModelData(None, x, np.zeros(n), np.zeros(n, bool), np.zeros(n), np.zeros((n + 1, len(events.EFFECTS))),
                     float(np.mean(x[:250] ** 2)))
