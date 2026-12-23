# egarch-x-skewt

How large can a commodity position be before a bad day costs more than the budget? Most desks answer with a 60-day
volatility and a normal tail, the same for longs and shorts. Does a GARCH with Hansen's (1994) skewed t set better
limits?

**Answer: yes for single markets, and most of all for positions that follow a strong trend.** After a strong rise,
large one-day drops are twice as frequent as in a market without a trend. The volatility rule does not see it;
Hansen's skewness, tied to the 12-month trend, partly does. For a whole book the gain is smaller.

## Key results

28 commodity futures, one-day-ahead forecasts from January 2005 to July 2026, parameters re-estimated every January.
A bad day is the average of the worst 2.5% of days (expected shortfall 97.5%).

| Position in one market | 60-day volatility rule | GARCH with Hansen's skewed t |
|---|---|---|
| Days beyond the limit, long / short (promised: 2.5%) | 2.9% / 2.8% | **2.7% / 2.6%** |
| Loss on those days against the promised one, long / short | 13% / 8% larger | **1% larger / 2% smaller** |
| Position with a strong trend: days beyond the limit, loss | 3.5%, 16% larger | **3.0%, 1% larger** |

- **The model beats the rule on both sides:** Diebold-Mariano t = 5.2 for longs and 8.1 for shorts on the joint loss of
  VaR and expected shortfall. Most of this comes from the GARCH variance; the skewed t adds a smaller, significant part.
- **The tail grows against the trend.** Drops beyond three volatilities: 8.8 per 1000 days after a strong rise, 4.3
  without a trend, a ratio of 2.1 (90% interval 1.7 to 2.5), higher in 26 of 28 markets and in every period and sector.
- **Skewness that follows the trend improves the density forecast** by 82 log points over constant skewness (t = 5.0;
  +59 in 2005-2015, +23 in 2016-2026). Skewness that follows the last shock looks better in sample and fails out of sample.
- **For a whole book** the rule's coverage is rejected for a trend-following and a long-only book (3.0%, p = 0.03) and
  the model's is not (2.8%). The gain in accuracy is significant only for the long-only book (t = 2.2, against 0.8).

![Tails by trend](figures/tails_by_trend.png)

*Left: large moves by the return of the past year, no model involved. Right: how often the limit of a position failed.*

## Use it

```bash
pip install -e .
skewrisk limits                                                  # the example book
skewrisk limits --book my_book.csv --prices my_closes.csv --limit 2 --budget 0.5
```

`my_book.csv` holds market codes and positions in % of capital. For each market the report gives the largest long and
short position within the budget and how much of it is used. For the book it gives the bad day against its limit, the loss
after a month, the cash to keep for margin calls, and which positions the bad day comes from. Your files (`my_*.csv`)
and reports (`output/`) stay out of git. An extract for 10 July 2026:

| Market | Trend | Bad day long / short | Max long / short, % of capital | Max by the rule |
|---|---|---|---|---|
| RBOB gasoline | 1.4 | 7.9% / 6.4% | 6.3 / 7.8 | 7.8 |
| Gold | 0.6 | 4.5% / 4.1% | 11.1 / 12.3 | 11.8 |
| Arabica coffee | 0.7 | 12.4% / 12.5% | 4.0 / 4.0 | 6.8 |

**The pinned prices end on 10 July 2026.** For today's limits pass your own roll-adjusted closes with `--prices`.

## How it was done

```
r_t     = mu + s_t z_t,   z_t ~ skewed t(nu, lam_t)
ln s2_t = omega + beta ln s2_{t-1} + alpha (|z_{t-1}| - E|z|) + gamma z_{t-1} + delta_rv x_rv_{t-1}
lam_t   = 0.9 tanh(atanh(lam / 0.9) + l_trend trend_{t-1})
```

- **Models:** GARCH, GJR-GARCH, EGARCH, EGARCH-X with the daily high-low range, and Realized EGARCH, with t and skewed t.
- **Book:** a GARCH(1,1) with Hansen's skewed t on the past P&L of today's positions.
- **Tests:** Kupiec coverage, Fissler-Ziegel loss with Diebold-Mariano tests, log scores, block bootstrap.

## More

- [DETAILS.md](DETAILS.md): files, data, every result, what was tried and dropped, what it means for a portfolio manager,
  limitations and references
- [results/summary.md](results/summary.md): the full tables of the model comparison; the CSV files are next to it

## Data and licence

Roll-adjusted futures closes from Artur Sepp's
[TrendFollowingSystems](https://github.com/ArturSepp/TrendFollowingSystems), downloaded from a pinned commit, checked against
a SHA-256 hash and not redistributed; highs and lows from Yahoo Finance. Code: MIT. Not investment advice.
