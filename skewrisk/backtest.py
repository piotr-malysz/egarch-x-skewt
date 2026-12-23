"""Would the limits of a whole book have held? Two books of 27 markets, 2008-2026: trend-following and long-only.

Both books give every market the same 60-day volatility and are rebalanced every five sessions. A forecast uses today's
weights on past returns, known at the previous close; the GARCH parameters are re-estimated each January.
"""
import math

import numpy as np
import pandas as pd

from .config import ALPHA, HORIZON, NORMAL_ES, NORMAL_VAR, TREND
from .data import ewma_volatility, last_volatility
from .limits import book_tail, fit_book, simulate_book
from .stats import christoffersen, dm_test, fz0, kupiec

START = 2008
SKIP = ("XB",)  # RBOB futures start in October 2005
MIN_MARKETS = 20  # sessions with fewer markets trading are left out
REBALANCE = 5
WINDOW = 1500  # sessions filtered for each set of weights; the starting value has died out by then
RULE_WINDOW = 600
CASH = {0.95: 1.645, 0.99: 2.326}  # level: normal multiple of the usual end-of-month VaR


def books(returns):
    """Weights known at the close of each session; about 10 % volatility a year if markets were independent."""
    size = 100.0 * 10.0 / math.sqrt(252) / (ewma_volatility(returns).ffill() * math.sqrt(returns.shape[1]))
    direction = np.sign(returns.fillna(0.0).rolling(TREND).sum())
    hold = pd.Series(np.arange(len(returns)) % REBALANCE == 0, returns.index)
    weights = {"trend-following": size * direction, "long-only": size}
    return {name: w.where(hold, axis=0).ffill().fillna(0.0) for name, w in weights.items()}


def backtest(simple, weights):
    """Two tables: the bad day forecast every session, and every 21 sessions the cash for margin calls.

    Each holds the forecasts of the model and of the 60-day rule next to what followed."""
    r, w, index = simple.to_numpy(), weights.to_numpy() / 100.0, simple.index
    daily, monthly, q, year = [], [], None, None
    first = index.searchsorted(pd.Timestamp(f"{START}-01-01"))
    for t in range(first, len(index)):
        now = w[t - 1]  # weights set at the previous close
        if index[t].year != year:
            year = index[t].year
            q = fit_book(r[:t] @ now, q)
        x = r[max(t - WINDOW, 0):t] @ now
        v, e, s2 = book_tail(x, q)
        vol = last_volatility(x[-RULE_WINDOW:])
        daily.append((index[t], r[t] @ now, v, e, NORMAL_VAR * vol, NORMAL_ES * vol))
        if (t - first) % HORIZON == 0 and t + HORIZON <= len(index):
            _, worst = simulate_book(q, s2[-1], paths=20_000, seed=t)
            path = np.cumsum(r[t:t + HORIZON] @ now)
            row = {"date": index[t], "worst": max(-path.min(), 0.0)}
            for level, normal in CASH.items():
                row[f"model {level:.0%}"] = -np.quantile(worst, 1 - level)
                row[f"rule {level:.0%}"] = normal * vol * math.sqrt(HORIZON)
            monthly.append(row)
    d = pd.DataFrame(daily, columns=["date", "pnl", "model v", "model e", "rule v", "rule e"]).set_index("date")
    return d, pd.DataFrame(monthly).set_index("date")


def summarize(name, d, m):
    """Rows of the two result tables for one book."""
    loss = {k: fz0(d.pnl, -d[f"{k} v"], -d[f"{k} e"], ALPHA) for k in ("rule", "model")}
    t, p = dm_test(loss["rule"] - loss["model"])
    day, month = [], []
    for k in ("rule", "model"):
        hit = d.pnl < -d[f"{k} v"]
        day.append({"book": name, "forecast": k, "sessions": len(d), "breaches %": 100 * hit.mean(),
                    "p coverage": kupiec(hit, ALPHA)[1], "p independence": christoffersen(hit, ALPHA)[0],
                    "loss / ES on breach": (-d.pnl[hit] / d.loc[hit, f"{k} e"]).mean(), "FZ0": loss[k].mean(),
                    "DM t against rule": t if k == "model" else np.nan, "p DM": p if k == "model" else np.nan})
        short = {f"{q:.0%} cash too small, %": 100 * (m.worst > m[f"{k} {q:.0%}"]).mean() for q in CASH}
        month.append({"book": name, "forecast": k, "windows": len(m), **short,
                      "average cash 99%": m[f"{k} 99%"].mean()})
    return day, month


def run(returns):
    """The tables of both books: one session ahead, and cash for a month."""
    returns = returns[[c for c in returns if c not in SKIP]]
    returns = returns[returns.notna().sum(axis=1) >= MIN_MARKETS]
    simple = 100.0 * (np.exp(returns.fillna(0.0) / 100.0) - 1.0)
    day, month = [], []
    for name, w in books(returns).items():
        a, b = summarize(name, *backtest(simple, w))
        day += a
        month += b
    return pd.DataFrame(day), pd.DataFrame(month)
