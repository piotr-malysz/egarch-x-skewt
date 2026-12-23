"""Daily returns of 28 commodity futures and, where a usable high and low exist, a range-based variance.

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

SOURCE_COMMIT = "6d886c6aa755ab28354ff99d95e2ed6f3ba872b6"
SOURCE_URL = ("https://raw.githubusercontent.com/ArturSepp/TrendFollowingSystems/"
              f"{SOURCE_COMMIT}/src/trendfollowing/resources/futures/tf_system_data_prices.csv")
SOURCE_SHA256 = "454c0292dea4d817526042ff10db9e7b35b6c5c1ebb210f97ca97a449a739ace"
DATA_DIR = Path("data")
PRICES = DATA_DIR / "tf_system_data_prices.csv"
START = "1990-01-01"
MIN_RANGE = 0.80  # a market gets the range regressor only if at least this share of its sessions has a high above the low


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


def load_returns(path=None, start=START):
    """Daily log returns in %, one column per market code. Unchanged closes are treated as stale and dropped.

    ``path``: your own CSV of roll-adjusted closes (dates in the first column, market codes such as CL or GC as
    headers) instead of the pinned file."""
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
    r = r.where(r != 0.0).loc[start:]
    return r[r.notna().any(axis=1)]


def fetch_bars(symbol, refresh=False):
    """Yahoo daily bars of a continuous contract, stored once in data/ so that a rerun sees the same bars."""
    path = DATA_DIR / f"yahoo_{symbol.replace('=', '_')}.csv"
    if refresh or not path.exists():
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
    o, h, lo, c = (bars[k] for k in ("Open", "High", "Low", "Close"))
    ok = (lo > 0) & (h > lo) & (h >= np.maximum(o, c) * (1 - 1e-9)) & (lo <= np.minimum(o, c) * (1 + 1e-9))
    gk = 0.5 * np.log(h / lo) ** 2 - (2.0 * math.log(2.0) - 1.0) * np.log(c / o) ** 2
    return (1e4 * gk).where(ok & (gk > 0))


def load_ranges(codes=None):
    """Range variance per market (columns: codes with enough usable bars)."""
    out = {}
    for c in codes if codes is not None else MARKETS:
        if MARKETS[c].yahoo is None:
            continue
        gk = garman_klass(fetch_bars(MARKETS[c].yahoo))
        if gk.loc["2005":].notna().mean() >= MIN_RANGE:
            out[c] = gk
    return pd.DataFrame(out)
