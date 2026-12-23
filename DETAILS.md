# egarch-x-skewt: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [Files](#files) · [Usage](#usage) · [Data](#data) · [Model](#model) · [Results](#results) · [Tried and dropped](#tried-and-dropped) · [What this means for a portfolio manager](#what-this-means-for-a-portfolio-manager) · [Limitations](#limitations) · [References](#references)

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
| `filters.py` | Variance filters: GARCH and GJR, EGARCH-X with moving skewness, Realized EGARCH |
| `models.py` | The list of models with bounds and starting values, and maximum likelihood |
| `data.py` | 28 markets: pinned closes, Yahoo highs and lows, volatility and trend, model inputs |
| `forecasts.py` | Forecasts re-estimated every January, and the 60-day rule |
| `stats.py` | Robust standard errors, Kupiec, Christoffersen, Fissler-Ziegel, Diebold-Mariano |
| `evaluation.py`, `report.py`, `plotting.py` | Scores, tables and charts of the study |
| `limits.py` | The manager's report: limits per market and side, risk of the book, cash for margin calls |
| `backtest.py` | Would the limits of a whole book have held, 2008-2026 |
| `config.py`, `cli.py` | Shared settings; the `skewrisk` command |

## Usage

```bash
pip install -e .             # requirements-lock.txt: the tested versions
skewrisk limits              # about 20 seconds; prints the report and writes two tables to output/
skewrisk compare             # about 20 minutes on two cores; --cached scores saved forecasts again
skewrisk backtest            # about 90 seconds
pip install -e ".[dev]" && pytest && ruff check .
```

Options of `skewrisk limits`:

| Option | Meaning |
|---|---|
| `--book FILE` | columns `market` (code such as CL) and `position` (notional in % of capital, negative = short) |
| `--limit 2` | largest loss of the book on a bad day, % of capital |
| `--budget 0.5` | largest loss of one market on a bad day, % of capital |
| `--prices FILE` | your own roll-adjusted closes: dates in the first column, market codes as headers |
| `--ranges` | adds the daily high-low range from Yahoo in the 19 markets where it is usable, up to the last close |
| `--out FOLDER` | where the two tables go |

Market codes: CL, CO, HO, XB, QS, NG (energy); GC, SI, HG, PL, PA (metals); C, W, KW, MW, S, SM, BO, RS (grains);
LC, FC, LH (livestock); SB, QW, KC, CC, QC, CT (softs).

## Data

- **Closes:** first generic futures, roll-adjusted, from January 1990 (RBOB from October 2005) to 10 July 2026. Unchanged closes
  are treated as stale and dropped.
- **Ranges:** Yahoo's continuous contracts. Their closes jump on roll days, but the range inside one session does not,
  so only the Garman-Klass variance of the session is used. A market needs a high above the low on 80% of sessions since
  2005; 19 pass. Dates were checked: same-day returns of the two sources correlate at 0.65 to 1.00, neighbouring days
  near zero.
- **Trend:** the return of the past 252 sessions over its volatility. Strong means above 1 or below -1, no trend means
  between -1/3 and 1/3.

## Model

Hansen's paper lets the shape of the density move with past information. Here the skewness moves with the trend:
`lam` is the skewness without a trend and `l_trend` the effect of the trend. A negative `l_trend` makes the left tail longer
after a rise and the right tail longer after a fall, so the tail grows against the trend.

The variance is an EGARCH, plus the range (`x_rv`) in the EGARCH-X. Volume, used in the earlier SPY version, is left out: it
added nothing there, and futures volume jumps between contracts. The limit of a position is the expected shortfall of its own
side: the left tail for a long, the right tail for a short.

Estimation is by maximum likelihood on an expanding window from 1990: differential evolution in the first year, then a
local search every January from two starting points.

## Results

### Models against the rule, all 28 markets

148,498 forecasts per model. FZ0 is the joint loss of VaR and expected shortfall (lower is better); DM t compares it with the
60-day rule.

| Model | Beyond the limit, long / short | Loss on breach / promised | Markets rejected | DM t | Log score vs GARCH-t |
|---|---|---|---|---|---|
| 60-day volatility, normal tail | 2.88% / 2.79% | 1.13 / 1.08 | 10 / 8 | | |
| 60-day volatility, own past tail | 2.43% / 2.50% | 1.02 / 1.01 | 0 / 0 | 2.1 / 0.7 | |
| GARCH, t | 2.69% / 2.52% | 1.01 / 0.98 | 9 / 8 | 4.9 / 7.4 | 0 |
| GARCH, skewed t | 2.66% / 2.57% | 1.01 / 0.98 | 4 / 10 | 5.0 / 7.8 | +108 |
| GJR-GARCH, skewed t | 2.67% / 2.57% | 1.01 / 0.98 | 5 / 8 | 5.1 / 7.8 | +160 |
| EGARCH, t | 2.73% / 2.53% | 1.01 / 0.98 | 11 / 8 | 5.0 / 7.5 | +134 |
| EGARCH, skewed t | 2.68% / 2.59% | 1.01 / 0.98 | 7 / 8 | 5.1 / 8.0 | +245 |
| **EGARCH, skewed t, skewness follows the trend** | 2.68% / 2.60% | 1.01 / 0.98 | 5 / 8 | **5.2 / 8.1** | **+328** |

- **The GARCH variance does most of the work.** Any member of the family lowers the loss of the limits by 3 to 4%.
- **Hansen's skewness adds to it.** Against the symmetric t: +111 log points (t = 5.4), FZ0 t = 3.0 for longs and 2.1 for shorts.
- **Following the trend adds more to the density than to the limits:** +82 log points over constant skewness (t = 5.0), but
  the limit loss improves only for longs, and barely (t = 2.0, p = 0.048; shorts p = 0.88).
- **Correct on average is not accurate.** The rule with the market's own past tail is never rejected on coverage, because its
  multiple is set to be right on average. The model still beats it clearly (DM t = 6.1 and 9.2): it knows when.

![Model comparison](figures/model_comparison.png)

### The daily range, 19 markets

EGARCH-X with trend-driven skewness is the best model where ranges exist: +136 log points over the same model without the
range (t = 5.4), lower limit loss for longs (t = 3.4), not significant for shorts (p = 0.12). `skewrisk limits --ranges`
uses it. The default uses closes only, because the gain in the limits is small (0.3%) and depends on Yahoo's bars.

### Tails and the trend

Days per 1000 with a move beyond three 60-day volatilities:

| Sample | Drops: after a rise | no trend | after a fall | Jumps: after a rise | no trend | after a fall |
|---|---|---|---|---|---|---|
| 1991-2026 | **8.8** | 4.3 | 5.8 | 5.1 | 3.8 | **6.9** |
| 1991-2004 | 7.2 | 3.7 | 6.3 | 5.3 | 4.9 | 7.2 |
| 2005-2015 | 9.4 | 4.8 | 4.6 | 3.7 | 2.8 | 6.2 |
| 2016-2026 | 10.5 | 4.5 | 6.6 | 6.5 | 3.5 | 7.1 |
| metals | 15.3 | 5.1 | 6.3 | 5.6 | 3.6 | 7.9 |
| livestock | 4.2 | 3.5 | 12.5 | 1.6 | 2.4 | 6.3 |

`l_trend` is negative in 26 of 28 markets and beyond two robust standard errors in 18, most clearly in gold, soybean oil,
cocoa and soybean meal. For stocks the link from past gains to negative skewness is known (Chen, Hong and Stein 2001).

For a position that follows a strong trend the model's limit still fails on 3.0% of days instead of 2.5%. Strong
trends make both tails heavier, and the model moves only the skewness.

### Whole books, 2008 to July 2026

Two books of 27 markets with equal 60-day volatility per market, rebalanced every five sessions.

| Book | Forecast | Beyond the limit | p coverage | Loss on breach / promised | DM t |
|---|---|---|---|---|---|
| Trend-following | 60-day rule | 3.02% | 0.026 | 1.10 | |
| Trend-following | GARCH, skewed t | 2.83% | 0.156 | 1.05 | 0.8 |
| Long-only | 60-day rule | 3.02% | 0.026 | 1.16 | |
| Long-only | GARCH, skewed t | 2.81% | 0.184 | 1.07 | 2.2 |

In the long-only book the rule's breaches also come in clusters (Christoffersen independence test, p = 0.005); the model's
do not (p = 0.87). In the trend book neither clusters clearly (p = 0.09 and 0.12).

Cash for margin calls: the worst point of the next 21 sessions, 222 windows. The rule here is the usual end-of-month VaR.

| Book | Forecast | 95% cash too small | 99% cash too small |
|---|---|---|---|
| Trend-following | rule / model | 10.4% / 7.2% | 1.8% / 2.3% |
| Long-only | rule / model | 11.3% / 9.5% | 4.1% / 3.2% |

Neither is good enough: the model's 99% cash fell short in 2 to 3% of months. Read it as a minimum.

## Tried and dropped

- **Skewness that follows the last shock.** In soybeans one parameter raised the in-sample log likelihood by 23 points. Out of
  sample it loses 16 points over 28 markets. It was tested together with the trend, so the trend is the better of two tries.
- **A joint model of the book** from the market models and the past ranks of their shocks. No more accurate than the 60-day
  rule for either book, with histories of 250 to 2000 sessions. Not in the code.
- **An EGARCH on the book.** No better than the simpler GARCH(1,1). Not in the code.
- **Realized EGARCH**, the best variance model for SPY. It gains in energy and loses heavily in grains, where the
  link between range and variance runs into its bound; over 19 markets it is 828 log points behind GARCH-t.
- **The SPY study** this repository started from, with time-varying degrees of freedom, is in the git history (`0e39d07`).

## What this means for a portfolio manager

1. **Do not size a long in a strong rally from volatility alone.** Large drops are twice as frequent there. The model cuts the
   long limit more than the short one; the volatility rule treats both alike.
2. **Use the model for limits, not for sizing.** In
   [commodity-vol-targeting](https://github.com/piotr-malysz/commodity-vol-targeting) fast GARCH forecasts made a trend portfolio worse:
   size with a slow volatility and let these limits cap the position.
3. **Watch the gap to the rule.** Where volatility has just jumped (coffee in July 2026) the model allows 40% less than the
   60-day rule; where it has calmed down (natural gas) about a quarter more.
4. **For the book as a whole the 60-day rule on today's positions is a fair first check.** The report prints both.
5. **Keep more cash than the 99% figure.** It excludes initial margin and fell short more often than it should.

## Limitations

- **The main model was chosen after seeing the comparison.** It leads on the log score in both halves of the sample, but no
  untouched holdout remains.
- **Prices end on 10 July 2026**, and the report is only as current as the closes it is given.
- **Front contracts only.** Deferred contracts usually move less, so limits for them are cautious.
- **Log returns are read as percentage moves.** For a 10% move the difference is about half a point.
- **Limits per market ignore the other positions**; the book section covers them together.
- **Daily price limits** in grains, livestock and cotton spread large moves over several days, which one-day limits miss.
- **Costs, liquidity and exchange margin changes** are not modelled.

## References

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
- Harvey C. R., Siddique A. (1999), Autoregressive conditional skewness, Journal of Financial and Quantitative Analysis 34(4),
  465-487.
- Kupiec P. H. (1995), Techniques for verifying the accuracy of risk measurement models, Journal of Derivatives 3(2), 73-84.
- Nelson D. B. (1991), Conditional heteroskedasticity in asset returns: a new approach, Econometrica 59(2), 347-370.
- Patton A. J., Ziegel J. F., Chen R. (2019), Dynamic semiparametric models for expected shortfall (and Value-at-Risk), Journal
  of Econometrics 211(2), 388-413.
