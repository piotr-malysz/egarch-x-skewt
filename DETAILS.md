# egarch-x-skewt: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [Files](#files) · [Usage](#usage) · [Results](#results) · [References](#references)

Volatility models for daily SPY returns, estimated by maximum likelihood on Yahoo Finance data.
The main model is an EGARCH-X with Hansen's (1994) skewed t innovations:

```
r_t     = mu + s_t z_t,   z_t ~ skewed t(nu, lam),  E z = 0, Var z = 1
ln s2_t = omega + beta ln s2_{t-1} + alpha (|z_{t-1}| - E|z|) + gamma z_{t-1}
          + delta_rv x_rv_{t-1} + delta_vol x_vol_{t-1}
```

- `x_rv`: log of the Garman-Klass variance plus the squared overnight gap (centered)
- `x_vol`: log of volume relative to the mean of the previous 22 sessions
- `lam < 0`: the left tail is longer than the right (large drops are more frequent than large rallies)

## Files

| File | Contents |
|---|---|
| `egarch_x_skewt.py` | Main model: estimation (differential evolution), standard errors from the Hessian and quasi-ML sandwich errors (Bollerslev-Wooldridge), LR test of skewness, in-sample VaR backtest with Kupiec and Christoffersen tests, chart |
| `compare_garch.py` | Comparison of GARCH(1,1), GJR-GARCH, TGARCH, EGARCH, GARCH-X, EGARCH-X, Realized GARCH and Realized EGARCH, each with t and skewed t innovations, in sample and out of sample (walk-forward, re-estimated every `REFIT_YEARS`) |
| `egarch_nu_t.py` | Earlier variant: EGARCH-X with time-varying degrees of freedom filtered by a Laplace approximation (used only in the comparison) |

## Usage

```bash
pip install -r requirements.txt
python egarch_x_skewt.py
python compare_garch.py
pytest
```

Prices are downloaded once into `data/` and reused, so reruns see the same data; delete the file to download again.

The main script runs in about 10 seconds. The comparison takes about 2.5 minutes with one estimation
(`REFIT_YEARS = 0`) and roughly eight times as long with the default yearly refits.
Tested with Python 3.14, numpy 2.3, pandas 2.3, scipy 1.18, numba 0.68, matplotlib 3.11, yfinance 0.2.66.

## Results

### Main model, 2019-2020 (505 sessions)

| Parameter | Estimate | t |
|---|---|---|
| beta | 0.748 | 9.30 |
| gamma (leverage) | -0.169 | -3.41 |
| delta_rv | 0.235 | 3.02 |
| delta_vol | 0.135 | 1.99 |
| nu | 7.57 | 3.38 |
| lam (skewness) | -0.350 | -5.35 |

Skewed vs symmetric t: log L -674.17 vs -685.98, LR = 23.6, p = 1.2e-6.

![Main model](egarch_x_skewt.png)

### Out of sample: re-estimated every year on an expanding window from 2005, one-day-ahead forecasts 2019-2025 (1760 sessions)

Realized GARCH (Hansen, Huang and Shek 2012) and Realized EGARCH (Hansen and Huang 2016) model the realized measure
jointly with the returns: a measurement equation links the log realized variance (here Garman-Klass plus the
overnight gap, as in `x_rv`) to the conditional variance. They are the established framework for what EGARCH-X does
with `x_rv` as a regressor, so they are the natural benchmark. Both are estimated on the joint likelihood of returns
and realized measure and scored, like every other model, on the returns alone.

| Variance model (skewed t) | Log score gain over GARCH(1,1)/t | DM t vs EGARCH-X | QLIKE | VaR 1% breaches | VaR 5% breaches |
|---|---|---|---|---|---|
| GARCH(1,1) | +11 | -5.20 | 0.4542 | 1.53% | 6.19% (rejected) |
| GJR-GARCH(1,1) | +46 | -4.63 | 0.4331 | 1.31% | 5.80% |
| TGARCH(1,1) | +63 | -3.39 | 0.4321 | 1.25% | 5.57% |
| EGARCH(1,1) | +54 | -4.72 | 0.4398 | 1.19% | 5.28% |
| GARCH-X | +48 | -3.26 | 0.4286 | 1.02% | 5.40% |
| Realized GARCH | +57 | -2.56 | 0.4229 | 1.14% | 5.57% |
| **EGARCH-X** | **+88** | | 0.4330 | 1.14% | 5.74% |
| **Realized EGARCH** | +87 | -0.34 (p = 0.73) | **0.4035** | 1.14% | 5.97% |
| Realized EGARCH-X (volume) | +84 | -0.79 | 0.4048 | 1.08% | 5.97% |

- **EGARCH-X and Realized EGARCH tie on density forecasts.** The log scores differ by 1.7 points over 1760 days and
  the Diebold-Mariano test cannot tell them apart (p = 0.73). Every other model is significantly worse than
  EGARCH-X (p ≤ 0.01).
- **Realized EGARCH forecasts the variance best.** Its QLIKE is 7% lower than EGARCH-X's and the lowest of all
  models. The measurement equation uses the realized measure more efficiently than a single regressor in the
  variance equation.
- **The log-linear Realized GARCH without a leverage term in the variance equation falls behind** (+57): the
  asymmetry of SPY volatility has to enter the variance equation directly, as in EGARCH-X and Realized EGARCH.
- The skewed t improves every model by 11-20 log-score points, and the LR test rejects `lam = 0` for all of them.
  Volume adds nothing to Realized EGARCH. Time-varying degrees of freedom (`egarch_nu_t.py`) add nothing over a
  constant `nu`.
- The full table, with Student-t versions, Kupiec and Christoffersen tests, is printed by `python compare_garch.py`.

![Comparison](garch_comparison.png)

## References

- Bollerslev T., Wooldridge J. M. (1992), Quasi-maximum likelihood estimation and inference in dynamic models with
  time-varying covariances, Econometric Reviews 11(2), 143-172.
- Christoffersen P. F. (1998), Evaluating interval forecasts, International Economic Review 39(4), 841-862.
- Diebold F. X., Mariano R. S. (1995), Comparing predictive accuracy, Journal of Business and Economic Statistics
  13(3), 253-263.
- Garman M. B., Klass M. J. (1980), On the estimation of security price volatilities from historical data, Journal
  of Business 53(1), 67-78.
- Glosten L. R., Jagannathan R., Runkle D. E. (1993), On the relation between the expected value and the volatility
  of the nominal excess return on stocks, Journal of Finance 48(5), 1779-1801.
- Hansen B. E. (1994), Autoregressive conditional density estimation, International Economic Review 35(3), 705-730.
- Hansen P. R., Huang Z. (2016), Exponential GARCH modeling with realized measures of volatility, Journal of Business
  and Economic Statistics 34(2), 269-287.
- Hansen P. R., Huang Z., Shek H. H. (2012), Realized GARCH: a joint model for returns and realized measures of
  volatility, Journal of Applied Econometrics 27(6), 877-906.
- Kupiec P. H. (1995), Techniques for verifying the accuracy of risk measurement models, Journal of Derivatives 3(2),
  73-84.
- Nelson D. B. (1991), Conditional heteroskedasticity in asset returns: a new approach, Econometrica 59(2), 347-370.
- Patton A. J. (2011), Volatility forecast comparison using imperfect volatility proxies, Journal of Econometrics
  160(1), 246-256.
- Zakoian J.-M. (1994), Threshold heteroskedastic models, Journal of Economic Dynamics and Control 18(5), 931-955.
