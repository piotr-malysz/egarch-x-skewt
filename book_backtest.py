"""Would the limits of a whole book have held? Two books of 27 markets, 2008-2026: trend-following and long-only.

    python book_backtest.py    # under a minute; writes results/book_*.csv

Both books give every market the same 60-day volatility and are rebalanced every five sessions. A forecast uses today's
weights on past returns, known at the previous close; the GARCH parameters are re-estimated each January.
"""
import math

import numpy as np
import pandas as pd

import commodity_data as cd
import compare_garch as cg
import egarch_x_skewt as ex
import risk_limits as rl

START = 2008
SKIP = ("XB",)  # RBOB futures start in October 2005
REBALANCE = 5
WINDOW = 1500  # sessions filtered for each set of weights; the starting value has died out by then
CASH = {"95%": 1.645, "99%": 2.326}  # normal multiples of the usual end-of-month VaR


def books(returns):
    """Weights known at the close of each session; about 10 % volatility a year if markets were independent."""
    vol = np.sqrt((returns ** 2).ewm(halflife=cg.HALFLIFE, min_periods=cg.HALFLIFE).mean()).ffill()
    size = 100.0 * 10.0 / math.sqrt(252) / (vol * math.sqrt(returns.shape[1]))
    sign = np.sign(returns.fillna(0.0).rolling(cg.TREND).sum())
    hold = pd.Series(np.arange(len(returns)) % REBALANCE == 0, returns.index)
    return {name: w.where(hold, axis=0).ffill().fillna(0.0) for name, w in (("trend-following", size * sign), ("long-only", size))}


def backtest(simple, weights):
    """Daily bad-day forecasts, and every 21 sessions the cash for margin calls against the worst point that followed."""
    r, w = simple.to_numpy(), weights.to_numpy() / 100.0
    index = simple.index
    daily, monthly, q, year = [], [], None, None
    first = index.searchsorted(pd.Timestamp(f"{START}-01-01"))
    for t in range(first, len(index)):
        now = w[t - 1]  # weights set at the previous close
        if index[t].year != year:
            year = index[t].year
            q = rl.fit_book(r[:t] @ now, q)
        x = r[max(t - WINDOW, 0):t] @ now
        v, e, s2 = rl.book_tail(x, q)
        vol = rl.ewma_vol(x[-600:])
        daily.append((index[t], r[t] @ now, v, e, rl.NORMAL_VAR * vol, rl.NORMAL_ES * vol))
        if (t - first) % rl.HORIZON == 0 and t + rl.HORIZON <= len(index):
            _, worst = rl.simulate_book(q, s2[-1], paths=20_000, seed=t)
            path = np.cumsum(r[t:t + rl.HORIZON] @ now)
            monthly.append((index[t], max(-path.min(), 0.0), *(-np.quantile(worst, 1 - float(k[:-1]) / 100) for k in CASH),
                            *(m * vol * math.sqrt(rl.HORIZON) for m in CASH.values())))
    d = pd.DataFrame(daily, columns=["date", "pnl", "model v", "model e", "rule v", "rule e"]).set_index("date")
    m = pd.DataFrame(monthly, columns=["date", "worst", *(f"model {k}" for k in CASH), *(f"rule {k}" for k in CASH)]).set_index("date")
    return d, m


def summarize(name, d, m):
    loss = {k: ex.fz0(d.pnl, -d[f"{k} v"], -d[f"{k} e"], cg.ALPHA) for k in ("rule", "model")}
    t, p = ex.dm_test(loss["rule"] - loss["model"])
    day, month = [], []
    for k in ("rule", "model"):
        hit = d.pnl < -d[f"{k} v"]
        day.append({"book": name, "forecast": k, "sessions": len(d), "breaches %": 100 * hit.mean(), "p coverage": ex.kupiec(hit, cg.ALPHA)[1],
                    "loss / ES on breach": (-d.pnl[hit] / d.loc[hit, f"{k} e"]).mean(), "FZ0": loss[k].mean(),
                    "DM t against rule": t if k == "model" else np.nan, "p DM": p if k == "model" else np.nan})
        month.append({"book": name, "forecast": k, "windows": len(m), **{f"{q} cash too small, %": 100 * (m.worst > m[f"{k} {q}"]).mean() for q in CASH},
                      "average cash 99%": m[f"{k} 99%"].mean()})
    return day, month


def main():
    returns = cd.load_returns()
    returns = returns[[c for c in returns if c not in SKIP]]
    returns = returns[returns.notna().sum(axis=1) >= 20]
    simple = 100.0 * (np.exp(returns.fillna(0.0) / 100.0) - 1.0)
    day, month = [], []
    for name, w in books(returns).items():
        a, b = summarize(name, *backtest(simple, w))
        day += a
        month += b
    day, month = pd.DataFrame(day), pd.DataFrame(month)
    cg.RESULTS.mkdir(exist_ok=True)
    day.to_csv(cg.RESULTS / "book_one_day.csv", index=False, float_format="%.4f")
    month.to_csv(cg.RESULTS / "book_one_month.csv", index=False, float_format="%.4f")
    print("Bad day of the book, one session ahead (targets: 2.5 % breaches, loss / ES = 1)\n\n" + day.round(3).to_string(index=False))
    print(f"\nCash for margin calls over {rl.HORIZON} sessions (targets: too small in 5 % and 1 % of windows)\n\n" + month.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
