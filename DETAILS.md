# egarch-x-skewt: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [Files](#files) · [Usage](#usage) · [Data](#data) · [Model](#model) · [Results](#results) · [Tried and dropped](#tried-and-dropped) · [What this means for a portfolio manager](#what-this-means-for-a-portfolio-manager) · [Limitations](#limitations) · [Corrections](#corrections) · [References](#references)

## Files

```
skewrisk/        the package
inputs/          example_book.csv: twelve positions in the direction of their 12-month trend
results/         tables of the study; results/example is the report on the example book
figures/         charts of the study
tests/           one file per part of the package
data/, output/   downloads and your own reports, not in git
```

| Module | Contents |
|---|---|
| `skewt.py` | Hansen's skewed t: density, quantile, average loss in the tail of a long and of a short position |
| `events.py`, `usda_reports.csv` | The calendar: report days, days since the last close, the next session of each market |
| `filters.py` | Variance filters: GARCH and GJR, EGARCH-X with calendar, robust update and moving skewness, Realized EGARCH |
| `models.py` | The list of models with bounds and starting values, and maximum likelihood |
| `data.py`, `roll_returns.csv` | 28 markets: pinned closes, returns of roll days, Yahoo highs and lows, volatility and trend, model inputs |
| `forecasts.py` | Forecasts re-estimated every January, and the 60-day rule |
| `stats.py` | Robust standard errors, Kupiec, Christoffersen, Fissler-Ziegel, Diebold-Mariano |
| `evaluation.py`, `report.py`, `plotting.py` | Scores, tables and charts of the study |
| `limits.py` | The manager's report: limits per market and side, coming reports, risk of the book, cash for margin calls |
| `backtest.py` | Would the limits of a whole book have held, 2008-2026 |
| `config.py`, `cli.py` | Shared settings; the `skewrisk` command |

## Usage

```bash
pip install -e .             # requirements-lock.txt: the tested versions
skewrisk limits              # about 40 seconds; prints the report and writes three tables to output/
skewrisk compare             # about 50 minutes on two cores; --cached scores saved forecasts again
skewrisk backtest            # about 90 seconds
pip install -e ".[dev]" && pytest && ruff check .
```

Options of `skewrisk limits`:

| Option | Meaning |
|---|---|
| `--book FILE` | columns `market` (code such as CL) and `position` (notional in % of capital, negative = short) |
| `--limit 2` | largest loss of the book on a bad day, % of capital |
| `--budget 0.5` | largest loss of one market on a bad day, % of capital |
| `--prices FILE` | your own roll-adjusted closes: dates in the first column, market codes as headers; nothing is filled in them |
| `--ranges` | adds the daily high-low range from Yahoo in the 19 markets where it is usable, up to the last close |
| `--out FOLDER` | where the tables go: `limits.csv`, `reports.csv`, `book.csv` |

The limits are for the next session of each market, with its reports and the days since the last close. The report then
lists what is due in the next five weeks on markets of the book: how much lower the limit will be that day than on an
ordinary one, and how much of it the position would use at today's volatility.

Market codes: CL, CO, HO, XB, QS, NG (energy); GC, SI, HG, PL, PA (metals); C, W, KW, MW, S, SM, BO, RS (grains);
LC, FC, LH (livestock); SB, QW, KC, CC, QC, CT (softs).

## Data

- **Closes:** first generic futures, roll-adjusted, from January 1990 (RBOB from October 2005) to 10 July 2026. Unchanged closes
  are treated as stale and dropped, except those of the next point.
- **Roll days of WTI, RBOB and ULSD:** on the first session after a contract expires the file repeats the last price of these
  three. The return of that day is computed instead from the EIA's daily futures settlements: contract 1 on the day over
  contract 2 on the session before, which are the same contract. This adds 548 returns for WTI, 329 for ULSD and 207 for RBOB.
  `skewrisk/roll_returns.csv` lists both settlements behind each filled day; the ones marked `repeat`, nine in ten before 1994,
  are other days on which the file repeats a price. The table comes from `fill_missing` in
  [refining-margins](https://github.com/piotr-malysz/refining-margins), which checks it against the file. Where the EIA lacks
  one of the two prices the day stays missing: 158 ULSD roll days (144 of them before 2004), 17 for WTI, 6 for RBOB and every
  roll day after April 2024, when the EIA stopped publishing futures prices.
- **Ranges:** Yahoo's continuous contracts. Their closes jump on roll days, but the range inside one session does not,
  so only the Garman-Klass variance of the session is used. A market needs a high above the low on 80% of sessions since
  2005; 19 pass. Dates were checked: same-day returns of the two sources correlate at 0.65 to 1.00, neighbouring days
  near zero.
- **Trend:** the return of the past 252 sessions over its volatility. Strong means above 1 or below -1, no trend means
  between -1/3 and 1/3.
- **USDA reports:** `usda_reports.csv` lists WASDE (published with Crop Production) and Grain Stocks from 1995 to December
  2027. They count for corn, wheat, soybeans and products, canola and cotton.
  - Sources: the [NASS list of briefings](https://www.nass.usda.gov/newsroom/executive-briefings) for 2011-2026, the
    [USDA archive](https://esmis.nal.usda.gov/publication/world-agricultural-supply-and-demand-estimates) before (its file
    names as collected in [cornstudy](https://github.com/ThryB64/cornstudy), about 40 of them checked against the reports
    and two corrected) and the [federal schedule](https://www.whitehouse.gov/wp-content/uploads/2026/10/FY2027-PFEI.pdf) for 2027.
  - Grain Stocks come out on the last business day of March, June and September and with the January WASDE. All 48 dates
    found in USDA sources (2008-2027) fit this rule, so it also fills 1995-2007.
  - Six WASDE months without a confirmed date are left out: February, March and August 1995, March 1996, April 2000 and
    March 2006. In October 2013, January 2019 and October 2025 the government was closed and there was no report.
  - Check on prices: on Grain Stocks days the squared move of corn is 3 to 7 times the usual one in every period since 1995,
    and about the usual one the day before.
- **EIA reports:** petroleum on Wednesday, on Thursday if the week starts with a holiday; gas storage on Thursday since May
  2002, on Friday after a holiday on Tuesday or Wednesday, on Wednesday if Thursday is one. The rule gives every exception in
  the [schedules](https://ir.eia.gov/ngs/schedule.html) seen for 2016-2027 except four, which are listed in `events.py`.

## Model

The equations are in the [README](README.md#how-it-was-done). Three things set the limits apart from a plain EGARCH:

- **Skewness that follows the trend.** Hansen's paper lets the shape of the density move with past information. `lam` is the
  skewness without a trend and `l_trend` the effect of the trend. A negative `l_trend` makes the left tail longer after a
  rise and the right tail longer after a fall, so the tail grows against the trend.
- **The calendar.** `c_t` adds to the log variance of session t what is known the evening before: `d_gap` times the log of
  the days since the last close, and one effect each for WASDE, WASDE with crop surveys (August to November), Grain Stocks
  and the EIA report. It acts on that session only. The shock is measured against the raised variance, so a normal move on
  a report day does not raise the volatility of the days that follow.
- **The robust update.** An EGARCH lets the log variance grow with the size of the shock without a bound, so one outlier can
  multiply tomorrow's volatility. Here the news is the score of the density, as in the Beta-skew-t-EGARCH of Harvey and
  Sucarrat (2014), with Hansen's parametrization: quadratic for ordinary shocks, capped at `nu` for extreme ones.

In the EGARCH-X the range (`x_rv`) enters too. Volume, used in the earlier SPY version, is left out: it added nothing there,
and futures volume jumps between contracts. The limit of a position is the expected shortfall of its own side: the left tail
for a long, the right tail for a short.

Estimation is by maximum likelihood on an expanding window from 1990: differential evolution in the first year, then a
local search every January from two starting points. The effects of the calendar enter in a local search from the result of
the evolution; a report that never falls on a session of a market keeps an effect of zero.

## Results

### Models against the rule, all 28 markets

149,109 forecasts per model. FZ0 is the joint loss of VaR and expected shortfall (lower is better); DM t compares it with the
60-day rule.

| Model | Beyond the limit, long / short | Loss on breach / promised | Markets rejected | DM t | Log score vs GARCH-t |
|---|---|---|---|---|---|
| 60-day volatility, normal tail | 2.88% / 2.78% | 1.13 / 1.08 | 10 / 8 | | |
| 60-day volatility, own past tail | 2.43% / 2.50% | 1.02 / 1.01 | 0 / 0 | 2.2 / 0.8 | |
| GARCH, t | 2.69% / 2.51% | 1.01 / 0.98 | 9 / 8 | 5.0 / 7.3 | 0 |
| GARCH, skewed t | 2.66% / 2.57% | 1.00 / 0.98 | 4 / 9 | 5.0 / 7.8 | +108 |
| GJR-GARCH, skewed t | 2.67% / 2.56% | 1.01 / 0.98 | 5 / 9 | 5.1 / 7.7 | +157 |
| EGARCH, t | 2.73% / 2.52% | 1.01 / 0.98 | 11 / 8 | 5.1 / 7.4 | +127 |
| EGARCH, skewed t | 2.68% / 2.58% | 1.01 / 0.98 | 7 / 8 | 5.1 / 7.9 | +240 |
| EGARCH, skewed t, skewness follows the trend | 2.68% / 2.60% | 1.01 / 0.98 | 5 / 8 | 5.3 / 8.1 | +321 |
| ... with the robust update | 2.65% / 2.58% | 1.01 / 0.99 | 5 / 8 | 5.5 / 8.4 | +424 |
| ... with the calendar | 2.68% / 2.59% | 1.01 / 0.98 | 7 / 8 | 6.3 / 8.8 | +959 |
| **... with both: the market model** | 2.65% / 2.58% | 1.01 / 0.98 | 6 / 8 | **6.6 / 9.1** | **+1081** |

- **The GARCH variance does most of the work.** Any member of the family lowers the loss of the limits by 3 to 4%.
- **The calendar comes second.** It brings the gain to 4.7% for longs and 3.9% for shorts: +638 log points (t = 7.4; +352 in
  2005-2015, +286 in 2016-2026), FZ0 t = 4.6 and 4.1.
- **The robust update adds a little everywhere:** +103 log points without the calendar (t = 5.3), FZ0 t = 2.9 and 2.6.
- **Both together** gain 760 log points over the model without them (t = 8.6) and lead in 23 of 28 markets: corn +157,
  soybeans +107, natural gas +84, Chicago wheat +70. The five that lose, gasoil most, lose at most 5 points.
- **Hansen's skewness adds to it.** Against the symmetric t: +114 log points (t = 5.4), FZ0 t = 3.0 for longs and 2.2 for shorts.
- **Following the trend adds more to the density than to the limits:** +80 log points over constant skewness (t = 4.9), but
  the limit loss improves only for longs, and barely (t = 2.0, p = 0.050; shorts p = 0.93).
- **Correct on average is not accurate.** The rule with the market's own past tail is never rejected on coverage, because its
  multiple is set to be right on average. The model still beats it clearly (DM t = 8.0 and 10.5): it knows when.

![Model comparison](figures/model_comparison.png)

### Report days

Long and short positions together. "Days" counts one market on one day.

| Kind of day | Days | Beyond the limit: 60-day rule | model without the calendar | market model |
|---|---|---|---|---|
| Grain Stocks | 783 | 12.6% | 13.2% | **3.1%** |
| WASDE with crop surveys, August to November | 738 | 6.4% | 6.4% | **1.6%** |
| other WASDE | 1,359 | 2.8% | 3.0% | 2.8% |
| EIA gas storage | 1,123 | 3.0% | 3.1% | 1.8% |
| EIA petroleum | 5,354 | 2.9% | 2.6% | 2.0% |
| after a weekend or holiday | 32,750 | 3.4% | 3.2% | **2.5%** |
| other days | 107,002 | 2.5% | 2.3% | 2.7% |

![Report days](figures/report_days.png)

- **Grain Stocks is the most dangerous day of the calendar.** The rule fails on 24% of these days in corn, 16% in soybeans and
  Chicago wheat, 14% in Kansas wheat and soybean meal; the market model on 5%, 2%, 6%, 4% and 3%. Boos (2024) finds the same
  order of reports for the variance of corn, soybeans and wheat.
- **How much lower the limit is, against an ordinary day:** Grain Stocks 60% in corn, 52% in soybeans, 45% in Chicago wheat;
  WASDE with crop surveys 48% in corn and soybeans; a Monday 15% in corn, 24% in natural gas; the EIA report 18% in natural
  gas, 10% in WTI. A WASDE outside the survey months moves little on its own.
- **The effect is stable.** The squared shock of corn on Grain Stocks days was 6.5 times the expected one in 2005-2010, 8.2 times
  in 2011-2018 and 6.7 times in 2019-2026.
- **Part of the fat tails of crops was the calendar.** Once it is known, the degrees of freedom of corn rise from 8 to 15, of
  soybeans from 8 to 11 and of Chicago wheat from 15 to 19.
- **On ordinary days the model allows slightly larger positions** than the one without the calendar, which spread the risk
  of the report days over all days.
- **On the days of the crop surveys and the EIA reports the limits are now on the careful side.**

### The daily range, 19 markets

The range adds 129 log points to the market model (t = 5.2) and lowers the loss of the limits by 0.3% for longs (t = 3.3) and
0.2% for shorts (t = 2.0). `skewrisk limits --ranges` uses it. The default uses closes only, because the gain in the limits is
small and depends on Yahoo's bars.

### Tails and the trend

Days per 1000 with a move beyond three 60-day volatilities:

| Sample | Drops: after a rise | no trend | after a fall | Jumps: after a rise | no trend | after a fall |
|---|---|---|---|---|---|---|
| 1991-2026 | **8.7** | 4.3 | 5.8 | 5.1 | 3.8 | **6.8** |
| 1991-2004 | 7.2 | 3.7 | 6.4 | 5.2 | 5.0 | 7.1 |
| 2005-2015 | 9.2 | 4.7 | 4.3 | 3.5 | 2.7 | 6.1 |
| 2016-2026 | 10.3 | 4.5 | 6.6 | 6.5 | 3.5 | 7.0 |
| metals | 15.3 | 5.1 | 6.3 | 5.6 | 3.6 | 7.9 |
| livestock | 4.2 | 3.5 | 12.5 | 1.6 | 2.4 | 6.3 |

`l_trend` is negative in 26 of 28 markets and beyond two robust standard errors in 18, most clearly in gold, silver, soybean
oil and London cocoa. For stocks the link from past gains to negative skewness is known (Chen, Hong and Stein 2001).

For a position that follows a strong trend the model's limit still fails on 2.9% of days instead of 2.5%. Strong
trends make both tails heavier, and the model moves only the skewness.

### Whole books, 2008 to July 2026

Two books of 27 markets with equal 60-day volatility per market, rebalanced every five sessions.

| Book | Forecast | Beyond the limit | p coverage | Loss on breach / promised | DM t |
|---|---|---|---|---|---|
| Trend-following | 60-day rule | 3.09% | 0.013 | 1.10 | |
| Trend-following | GARCH, skewed t | 2.92% | 0.076 | 1.04 | 0.6 |
| Long-only | 60-day rule | 3.05% | 0.021 | 1.15 | |
| Long-only | GARCH, skewed t | 2.87% | 0.110 | 1.06 | 2.2 |

In both books the rule's breaches also come in clusters (Christoffersen independence test, p = 0.049 for the trend book
and 0.005 for the long-only one); the model's do not (p = 0.15 and 0.94).

Cash for margin calls: the worst point of the next 21 sessions, 222 windows. The rule here is the usual end-of-month VaR.

| Book | Forecast | 95% cash too small | 99% cash too small |
|---|---|---|---|
| Trend-following | rule / model | 9.9% / 6.8% | 2.7% / 2.3% |
| Long-only | rule / model | 11.3% / 9.5% | 4.1% / 3.2% |

Neither is good enough: the model's 99% cash fell short in 2 to 3% of months. Read it as a minimum.

## Tried and dropped

These tests were not repeated after the [correction](#corrections) of 25 December 2026, except the skewness that follows the
last shock and Realized EGARCH.

- **A calendar for the whole book.** Estimated on the book's own P&L, a weekend and Grain Stocks have clear effects, but the
  limits of the two books are no better (DM t = 0.2 and -0.7 against the GARCH without it). A book of 27 markets dilutes one
  report; a book of crops would not, see Limitations.
- **US payroll days for gold and silver:** +7 log points together (t = 1.7).
- **Quick tests,** with parameters re-estimated every second year and against a model estimated the same way:
  - Seasons in the variance (two waves a year): -9 log points over 28 markets. They help only in natural gas, lean hogs and
    some crops.
  - News from outside the market: the VIX, or large moves in the same sector or in all other commodities. Close to zero on
    the 19 markets tested.
  - Two components of volatility, one slow and one fast: large gains and losses by market, unstable estimates.
  - A variance that rises with the strength of the trend: +33 log points (t = 1.6), and positions with the trend still fail
    almost as often.
- **Correcting the tail with the market's own past breaches.** Coverage becomes right in every market, the limits less accurate
  (DM t = -3.1 for longs, -2.3 for shorts). In energy futures Zhang, Gong and Xue (2023) find gains from a similar correction.
- **The average of the limits of the EGARCH and the GJR-GARCH** was slightly better than the EGARCH alone (DM t = 3.2 and 3.5,
  before the calendar). Left out to keep one model per market.
- **Skewness that follows the last shock.** In soybeans one parameter raised the in-sample log likelihood by 23 points. Out of
  sample it loses 19 points over 28 markets. It was tested together with the trend, so the trend is the better of two tries.
- **A joint model of the book** from the market models and the past ranks of their shocks. No more accurate than the 60-day
  rule for either book, with histories of 250 to 2000 sessions. Not in the code.
- **An EGARCH on the book.** No better than the simpler GARCH(1,1). Not in the code.
- **Realized EGARCH**, the best variance model for SPY. It gains in energy and loses heavily in grains, where the
  link between range and variance runs into its bound; over 19 markets it is 817 log points behind GARCH-t.
- **The SPY study** this repository started from, with time-varying degrees of freedom, is in the git history (`0e39d07`).

## What this means for a portfolio manager

1. **Look at the report calendar before the size.** A crop position that is within its limit today can use one and a half times
   the limit on the day of a report. The report shows it five weeks ahead.
2. **Do not size a long in a strong rally from volatility alone.** Large drops are twice as frequent there. The model cuts the
   long limit more than the short one; the volatility rule treats both alike.
3. **Use the model for limits, not for sizing.** In
   [commodity-vol-targeting](https://github.com/piotr-malysz/commodity-vol-targeting) fast GARCH forecasts made a trend portfolio worse:
   size with a slow volatility and let these limits cap the position.
4. **Watch the gap to the rule.** Where volatility has just jumped (coffee in July 2026) the model allows about half of what the
   60-day rule does; where it has calmed down (natural gas) 15% more, even for a Monday.
5. **For the book as a whole the 60-day rule on today's positions is a fair first check.** The report prints both.
6. **A book within its limit can hold a position that is not.** The example book uses 54% of its limit of 2%, coffee 111% of
   its own. Before a book grows, every market in it has to have room as well.
7. **Keep more cash than the 99% figure.** It excludes initial margin and fell short more often than it should.

## Limitations

- **The main model was chosen after seeing the comparison.** The calendar and the robust update were picked in December 2026
  from about a dozen ideas. They lead in both halves of the sample with t near 9, but no untouched holdout remains.
- **The report dates need care.** `usda_reports.csv` ends in December 2027; `skewrisk limits` says so when it runs out. The
  USDA [asked for comments](https://public-inspection.federalregister.gov/2026-25483.pdf) in December 2026 on moving the March,
  June and September Grain Stocks to the Crop Production days of April, July and October. If it does, change the file.
- **The bad day of the book does not know the calendar.** A book concentrated in crops loses more on a report day than it says;
  the list of coming reports shows by how much each limit falls.
- **One effect per report for all years.** Surprises differ, and options may know more about the next one.
- **Prices end on 10 July 2026**, and the report is only as current as the closes it is given. WTI, RBOB and ULSD have no return
  on roll days after April 2024, about 12 a year each.
- **Front contracts only.** Deferred contracts usually move less, so limits for them are cautious.
- **Log returns are read as percentage moves.** For a 10% move the difference is about half a point.
- **Limits per market ignore the other positions**; the book section covers them together.
- **Daily price limits** in grains, livestock and cotton spread large moves over several days, which one-day limits miss.
- **Costs, liquidity and exchange margin changes** are not modelled.

## Corrections

**29 December 2026.** The report of `skewrisk limits` rounded its limits to the nearest digit. A limit of 0.906 times today's
size was printed as 0.91, and a book cut to 0.91 would still have been over it. All printed limits are now rounded down. The
saved tables hold the exact numbers and are the same as before.

**26 December 2026.** The report of `skewrisk limits` compared only the bad day of the whole book with its limit. For the
example book it said that all positions could grow by a factor of 1.86, although coffee was already over the limit of its own
market. Now the tighter of the two limits counts, 0.90 in the example, and the report names the market that sets it. The
tables of the study and of the example are the same as before.

**25 December 2026.** The returns of WTI, RBOB and ULSD on roll days, which the price file lacks, were filled in
([Data](#data)). The models of these three markets were estimated again; the other 25 keep their returns and forecasts. The
code before this change still gives the tables published before exactly, so every difference comes from the fill.

| Measure | Before | Now |
|---|---|---|
| Forecasts per model | 148,498 | 149,109 |
| Market model against the 60-day rule, DM t, long / short | 6.5 / 9.2 | 6.6 / 9.1 |
| Gain of the calendar, log points | 650 (t = 7.6) | 638 (t = 7.4) |
| Gain of skewness that follows the trend, log points | 82 (t = 5.0) | 80 (t = 4.9) |
| Large drops after a strong rise against no trend | 2.06 times, more in 26 of 28 markets | 2.05 times, more in 25 of 28 |
| 60-day rule, days beyond the limit, trend-following / long-only book | 3.02% / 3.02% | 3.09% / 3.05% |
| GARCH with skewed t, the same | 2.83% / 2.81% | 2.92% / 2.87% |
| Cut of the WTI limit on the day of the EIA report | 7% | 10% |

No conclusion changed.

## References

- Boos D. (2024), Risky times: seasonality and event risk of commodities, Journal of Futures Markets 44(5), 767-783.
- Chen J., Hong H., Stein J. C. (2001), Forecasting crashes: trading volume, past returns, and conditional skewness in stock
  prices, Journal of Financial Economics 61(3), 345-381.
- Christoffersen P. F. (1998), Evaluating interval forecasts, International Economic Review 39(4), 841-862.
- Diebold F. X., Mariano R. S. (1995), Comparing predictive accuracy, Journal of Business and Economic Statistics 13(3),
  253-263.
- Fernandez-Perez A., Frijns B., Fuertes A.-M., Miffre J. (2018), The skewness of commodity futures returns, Journal of Banking
  and Finance 86, 143-158.
- Fissler T., Ziegel J. F. (2016), Higher order elicitability and Osband's principle, Annals of Statistics 44(4), 1680-1707.
- Garman M. B., Klass M. J. (1980), On the estimation of security price volatilities from historical data, Journal of
  Business 53(1), 67-78.
- Giot P., Laurent S. (2003), Market risk in commodity markets: a VaR approach, Energy Economics 25(5), 435-457.
- Glosten L. R., Jagannathan R., Runkle D. E. (1993), On the relation between the expected value and the volatility of the
  nominal excess return on stocks, Journal of Finance 48(5), 1779-1801.
- Hansen B. E. (1994), Autoregressive conditional density estimation, International Economic Review 35(3), 705-730.
- Hansen P. R., Huang Z. (2016), Exponential GARCH modeling with realized measures of volatility, Journal of Business and
  Economic Statistics 34(2), 269-287.
- Harvey A., Sucarrat G. (2014), EGARCH models with fat tails, skewness and leverage, Computational Statistics and Data
  Analysis 76, 320-338.
- Harvey C. R., Siddique A. (1999), Autoregressive conditional skewness, Journal of Financial and Quantitative Analysis 34(4),
  465-487.
- Kupiec P. H. (1995), Techniques for verifying the accuracy of risk measurement models, Journal of Derivatives 3(2), 73-84.
- Nelson D. B. (1991), Conditional heteroskedasticity in asset returns: a new approach, Econometrica 59(2), 347-370.
- Patton A. J., Ziegel J. F., Chen R. (2019), Dynamic semiparametric models for expected shortfall (and Value-at-Risk), Journal
  of Econometrics 211(2), 388-413.
- Zhang N., Gong Y., Xue X. (2023), Less disagreement, better forecasts: adjusted risk measures in the energy futures market,
  Journal of Futures Markets 43(10), 1332-1372.
