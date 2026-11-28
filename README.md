# EGARCH-X with a skewed t distribution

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

Standard errors are reported twice: from the inverse Hessian and as QML (sandwich) errors, which stay valid
when the skewed t is not the true innovation distribution. VaR forecasts are checked with the Kupiec test of
the breach rate and the Christoffersen (1998) tests of independence and conditional coverage, which also
reject forecasts whose breaches cluster in time.

## Files

| File | Contents |
|---|---|
| `egarch_x_skewt.py` | Main model: estimation (differential evolution), standard errors from the Hessian, LR test of skewness, in-sample VaR backtest, chart |
| `compare_garch.py` | Comparison of GARCH(1,1), GJR-GARCH, TGARCH, EGARCH, GARCH-X and EGARCH-X, each with t and skewed t innovations, in sample and out of sample |
| `egarch_nu_t.py` | Earlier variant: EGARCH-X with time-varying degrees of freedom filtered by a Laplace approximation (used only in the comparison) |
| `tests/` | Checks of the skewed t moments and quantiles against numerical integration, the VaR tests, the filter on simulated data and the QML standard errors |

## Usage

```bash
pip install -r requirements.txt        # or requirements-lock.txt for the exact tested versions
python egarch_x_skewt.py
python compare_garch.py
pytest                                 # needs requirements-dev.txt
```

The main script runs in about 10 seconds, the comparison in about 2.5 minutes.
Tested with Python 3.14, numpy 2.3, pandas 2.3, scipy 1.18, numba 0.68, matplotlib 3.11, yfinance 0.2.66. The results below
were produced with these versions and before the robust standard errors and the Christoffersen columns
were added. `requirements-lock.txt` pins the versions the test suite and CI use.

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

### Out of sample: estimated 2005-2018, one-day-ahead forecasts 2019-2025 (1760 sessions)

| Variance model | Log score gain over GARCH(1,1)/t: t / skewed t | VaR 1% breaches (skewed t) | VaR 5% breaches (skewed t) |
|---|---|---|---|
| GARCH(1,1) | 0 / +11 | 1.48% | 6.08% (rejected) |
| GJR-GARCH(1,1) | +30 / +46 | 1.42% | 5.80% |
| TGARCH(1,1) | +42 / +62 | 1.31% | 5.62% |
| EGARCH(1,1) | +37 / +56 | 1.25% | 5.57% |
| GARCH-X | +34 / +49 | 1.02% | 5.45% |
| **EGARCH-X** | +68 / **+89** | 1.19% | 5.91% |

- The skewed t improves every model by 11-20 log-score points, and the LR test rejects `lam = 0` for all of them.
- With equal distributions, EGARCH-X still has the best density forecasts: the Diebold-Mariano test against every other model gives p ≤ 0.001.
- GARCH-X with skewed t has the most accurate VaR coverage and the lowest QLIKE.
- Time-varying degrees of freedom (`egarch_nu_t.py`) add nothing over a constant `nu`.

![Comparison](garch_comparison.png)
