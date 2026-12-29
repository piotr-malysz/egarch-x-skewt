# egarch-x-skewt

How large can a commodity position be before a bad day costs more than the budget? Most desks answer with a 60-day
volatility and a normal tail, the same every day and for longs and shorts. Does a GARCH with Hansen's (1994) skewed t
set better limits?

**Answer: yes for single markets, most of all on report days and for positions that follow a strong trend.** On the days
of USDA's quarterly Grain Stocks the rule fails five times as often as promised; a model that knows the report calendar
nearly keeps its promise. After a strong rise, large one-day drops are twice as frequent as in a market without a trend;
Hansen's skewness, tied to the 12-month trend, partly sees it. For a whole book the gain is smaller.

## Key results

28 commodity futures, one-day-ahead forecasts from January 2005 to July 2026, parameters re-estimated every January.
A bad day is the average of the worst 2.5% of days (expected shortfall 97.5%).

| Position in one market | 60-day volatility rule | GARCH with Hansen's skewed t and the calendar |
|---|---|---|
| Days beyond the limit, long / short (promised: 2.5%) | 2.9% / 2.8% | **2.6% / 2.6%** |
| Loss on those days against the promised one, long / short | 13% / 8% larger | **1% larger / 2% smaller** |
| Days beyond the limit when Grain Stocks come out, 9 crops | 12.6% | **3.1%** |
| ... on WASDE days with crop surveys, August to November | 6.4% | **1.6%** |
| ... in the first session after a weekend or holiday | 3.4% | **2.5%** |
| Position with a strong trend: days beyond the limit, loss | 3.5%, 15% larger | **2.9%, 1% larger** |

- **The model beats the rule on both sides:** Diebold-Mariano t = 6.6 for longs and 9.1 for shorts on the joint loss of
  VaR and expected shortfall. Most of this comes from the GARCH variance; the calendar adds the next largest part.
- **The calendar is worth more than any change to the density:** 638 log points (t = 7.4), in both halves of the sample.
  Crops gain most, then natural gas. On Grain Stocks days the limit for corn is 60% lower than on an ordinary day.
- **A robust update adds 122 log points on top** (t = 5.9): one extreme day raises the next forecasts less.
- **The tail grows against the trend.** Drops beyond three volatilities: 8.7 per 1000 days after a strong rise, 4.3
  without a trend, a ratio of 2.0 (90% interval 1.7 to 2.5), higher in 25 of 28 markets and in every period and sector.
  Skewness that follows the trend improves the density forecast by 80 log points over constant skewness (t = 4.9).
- **For a whole book** the rule's coverage is rejected for a trend-following and a long-only book (3.1% and 3.0%, p = 0.01
  and 0.02) and the model's is not (2.9% in both). The gain in accuracy is significant only for the long-only book
  (t = 2.2, against 0.6).

![Report days](figures/report_days.png)

![Tails by trend](figures/tails_by_trend.png)

*Left: large moves by the return of the past year, no model involved. Right: how often the limit of a position failed.*

## Use it

```bash
pip install -e .
skewrisk limits                                                  # the example book
skewrisk limits --book my_book.csv --prices my_closes.csv --limit 2 --budget 0.5
```

`my_book.csv` holds market codes and positions in % of capital. For each market the report gives the largest long and
short position within the budget for the next session and how much of it is used, then the reports of the next five weeks
that touch the book. For the book it gives the bad day against its limit, the size that all positions together can have,
the loss after a month, the cash to keep for margin calls, and which positions the bad day comes from. Limits are
rounded down. Your files (`my_*.csv`) and reports (`output/`) stay out of git.

Two extracts for the example book, for Monday 13 July 2026:

| Market | Trend | Bad day long / short | Max long / short, % of capital | Max by the rule |
|---|---|---|---|---|
| RBOB gasoline | 1.4 | 7.6% / 6.2% | 6.5 / 8.1 | 7.7 |
| Gold | 0.6 | 4.7% / 4.2% | 10.6 / 11.9 | 11.7 |
| Arabica coffee | 0.7 | 13.8% / 13.9% | 3.6 / 3.5 | 6.7 |

| Coming report | Market | Limit against an ordinary day | Used by the position that day |
|---|---|---|---|
| 12 August, WASDE with crop survey | Corn | 48% lower | 145% |
| 12 August, WASDE with crop survey | Soybeans | 48% lower | 141% |

The book uses 54% of its own limit, but coffee is over the limit of its market: 4.0% of capital against 3.6%. The tighter
limit counts, so the report does not let this book grow. In the same proportions it may have at most 0.90 of its size.

**The pinned prices end on 10 July 2026.** For today's limits pass your own roll-adjusted closes with `--prices`.

## How it was done

```
r_t     = mu + s_t z_t,   z_t ~ skewed t(nu, lam_t)
ln s2_t = h_t + c_t
h_t     = omega + beta h_{t-1} + alpha (w_{t-1} - 1) + gamma sign(z_{t-1}) w_{t-1} + delta_rv x_rv_{t-1}
c_t     = d_gap ln(days since the last close) + the effects of the reports due that day
lam_t   = 0.9 tanh(atanh(lam / 0.9) + l_trend trend_{t-1})
```

- **Calendar:** WASDE and Grain Stocks of the USDA, the weekly EIA reports, weekends and holidays. `c_t` acts on its own
  day only, and shocks are measured against it.
- **Robust update:** `w` is the score of Hansen's density; it grows with the square of ordinary shocks and levels off for
  extreme ones (Harvey and Sucarrat 2014).
- **Compared with:** GARCH, GJR-GARCH, EGARCH, EGARCH-X with the daily high-low range, and Realized EGARCH, with t and skewed
  t, each step on its own.
- **Book:** a GARCH(1,1) with Hansen's skewed t on the past P&L of today's positions.
- **Tests:** Kupiec coverage, Fissler-Ziegel loss with Diebold-Mariano tests, log scores, block bootstrap.

## More

- [DETAILS.md](DETAILS.md): files, data, every result, what was tried and dropped, what it means for a portfolio manager,
  limitations and references
- [results/summary.md](results/summary.md): the full tables of the model comparison; the CSV files are next to it

## Data and licence

Roll-adjusted futures closes from Artur Sepp's
[TrendFollowingSystems](https://github.com/ArturSepp/TrendFollowingSystems), downloaded from a pinned commit, checked against
a SHA-256 hash and not redistributed; the returns that it lacks for WTI, RBOB and ULSD on roll days from the EIA's futures
settlements (`skewrisk/roll_returns.csv`); highs and lows from Yahoo Finance; report dates from the USDA and the EIA. Code:
MIT. Not investment advice.
