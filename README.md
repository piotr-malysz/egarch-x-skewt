# egarch-x-skewt

Does an EGARCH-X with Hansen's (1994) skewed t, fed with a range-based realized measure and volume, forecast daily
SPY volatility better than the standard GARCH family?

**Answer: it ties with Realized EGARCH on density forecasts and beats every other model tested; Realized EGARCH
forecasts the variance itself best.** The skewed t improves every model.

## Key results

Out of sample: re-estimated every year on an expanding window from 2005, one-day-ahead forecasts 2019-2025
(1760 sessions), skewed t innovations.

| Variance model | Log score gain over GARCH(1,1)/t | DM t vs EGARCH-X | QLIKE |
|---|---|---|---|
| GARCH(1,1) | +11 | -5.20 | 0.4542 |
| GJR-GARCH(1,1) | +46 | -4.63 | 0.4331 |
| EGARCH(1,1) | +54 | -4.72 | 0.4398 |
| Realized GARCH | +57 | -2.56 | 0.4229 |
| **EGARCH-X** | **+88** | | 0.4330 |
| **Realized EGARCH** | +87 | -0.34 (p = 0.73) | **0.4035** |

The four other models in the table are significantly worse than EGARCH-X (p ≤ 0.01). The skewed t adds 11-20
log-score points to each model. In sample (2019-2020), skewness is clearly negative (lam = -0.350, t = -5.35;
LR test against the symmetric t: 23.6, p = 1.2e-6). Volume adds nothing to Realized EGARCH, and time-varying
degrees of freedom add nothing over a constant nu.

## How it was done

```
r_t     = mu + s_t z_t,   z_t ~ skewed t(nu, lam)
ln s2_t = omega + beta ln s2_{t-1} + alpha (|z_{t-1}| - E|z|) + gamma z_{t-1} + delta_rv x_rv_{t-1} + delta_vol x_vol_{t-1}
```

- **Regressors:** `x_rv` is the log of Garman-Klass variance plus the squared overnight gap, `x_vol` the log of volume
  relative to the previous 22 sessions.
- **Estimation:** maximum likelihood by differential evolution, Hessian and Bollerslev-Wooldridge sandwich errors,
  VaR backtests with Kupiec and Christoffersen tests.
- **Benchmarks:** GARCH, GJR, TGARCH, EGARCH, GARCH-X, Realized GARCH and Realized EGARCH, each with t and skewed t,
  scored on returns alone.

## More

- [DETAILS.md](DETAILS.md): the files, every estimate, the full comparison with VaR breaches, charts and references

## Quick start

```bash
pip install -r requirements.txt
python egarch_x_skewt.py                       # main model, about 10 s
python compare_garch.py                        # all models in and out of sample, about 20 min with yearly refits
pytest
```

## Data and licence

SPY prices are downloaded from Yahoo Finance once into `data/` and reused. Code: MIT.
