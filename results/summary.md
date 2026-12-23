# Results

Written by `python compare_garch.py`. Forecasts one session ahead, 2005 to 2026-07-10, parameters re-estimated every
January; 28 markets, 148498 forecasts per model. Limits: expected shortfall 97.5 %.

## Models, all markets

| model | long: breaches % | long: markets rejected | long: loss / ES on breach | long: FZ0 | short: breaches % | short: markets rejected | short: loss / ES on breach | short: FZ0 | long: DM t | short: DM t | log score vs GARCH-t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 60-day volatility, normal tail | 2.88 | 10 | 1.13 | 1.513 | 2.79 | 8 | 1.08 | 1.453 |  |  |  |
| 60-day volatility, own past tail | 2.43 | 0 | 1.02 | 1.500 | 2.50 | 0 | 1.01 | 1.450 | 2.13 | 0.73 |  |
| GARCH / t | 2.69 | 9 | 1.01 | 1.458 | 2.52 | 8 | 0.98 | 1.407 | 4.94 | 7.39 | 0 |
| GARCH / skewed t | 2.66 | 4 | 1.01 | 1.455 | 2.57 | 10 | 0.98 | 1.405 | 5.00 | 7.81 | 108 |
| GJR-GARCH / t | 2.71 | 10 | 1.01 | 1.457 | 2.53 | 8 | 0.98 | 1.407 | 4.99 | 7.31 | 38 |
| GJR-GARCH / skewed t | 2.67 | 5 | 1.01 | 1.454 | 2.57 | 8 | 0.98 | 1.405 | 5.05 | 7.76 | 160 |
| EGARCH / t | 2.73 | 11 | 1.01 | 1.462 | 2.53 | 8 | 0.98 | 1.409 | 5.03 | 7.48 | 134 |
| EGARCH / skewed t | 2.68 | 7 | 1.01 | 1.459 | 2.59 | 8 | 0.98 | 1.408 | 5.07 | 7.96 | 245 |
| EGARCH / skewed t, lam follows the last shock | 2.70 | 7 | 1.01 | 1.455 | 2.65 | 7 | 0.99 | 1.410 | 5.05 | 7.06 | 230 |
| EGARCH / skewed t, lam follows the 12-month trend | 2.68 | 5 | 1.01 | 1.457 | 2.60 | 8 | 0.98 | 1.407 | 5.22 | 8.10 | 328 |

DM t: Diebold-Mariano test of the FZ0 loss against the 60-day rule with a normal tail, positive = the model is better.
Markets rejected: Kupiec test of the breach rate at 5 %.

## Models, the 19 markets with a daily range

| model | long: breaches % | long: markets rejected | long: loss / ES on breach | long: FZ0 | short: breaches % | short: markets rejected | short: loss / ES on breach | short: FZ0 | long: DM t | short: DM t | log score vs GARCH-t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 60-day volatility, normal tail | 2.90 | 7 | 1.11 | 1.491 | 2.79 | 6 | 1.08 | 1.447 |  |  |  |
| 60-day volatility, own past tail | 2.44 | 0 | 1.02 | 1.481 | 2.45 | 0 | 1.01 | 1.444 | 1.77 | 1.08 |  |
| GARCH / t | 2.69 | 7 | 1.01 | 1.436 | 2.56 | 7 | 0.98 | 1.400 | 4.81 | 7.03 | 0 |
| GARCH / skewed t | 2.67 | 4 | 1.00 | 1.434 | 2.58 | 9 | 0.98 | 1.397 | 4.86 | 7.55 | 70 |
| GJR-GARCH / t | 2.69 | 7 | 1.01 | 1.434 | 2.56 | 7 | 0.99 | 1.400 | 4.85 | 6.88 | 32 |
| GJR-GARCH / skewed t | 2.67 | 5 | 1.00 | 1.432 | 2.58 | 7 | 0.99 | 1.398 | 4.88 | 7.40 | 115 |
| EGARCH / t | 2.72 | 8 | 1.01 | 1.440 | 2.57 | 8 | 0.99 | 1.402 | 4.70 | 7.17 | 128 |
| EGARCH / skewed t | 2.67 | 6 | 1.01 | 1.437 | 2.61 | 7 | 0.99 | 1.400 | 4.72 | 7.74 | 203 |
| EGARCH / skewed t, lam follows the last shock | 2.71 | 5 | 1.01 | 1.434 | 2.65 | 6 | 0.99 | 1.402 | 4.71 | 6.94 | 211 |
| EGARCH / skewed t, lam follows the 12-month trend | 2.67 | 5 | 1.01 | 1.435 | 2.62 | 7 | 0.99 | 1.399 | 4.90 | 7.85 | 251 |
| EGARCH-X / t | 2.67 | 6 | 1.01 | 1.434 | 2.54 | 8 | 0.99 | 1.399 | 4.78 | 7.01 | 268 |
| EGARCH-X / skewed t | 2.65 | 6 | 1.01 | 1.432 | 2.56 | 8 | 0.99 | 1.397 | 4.76 | 7.56 | 340 |
| EGARCH-X / skewed t, lam follows the 12-month trend | 2.64 | 5 | 1.01 | 1.431 | 2.57 | 8 | 0.99 | 1.397 | 4.92 | 7.69 | 387 |
| Realized EGARCH / skewed t | 2.13 | 9 | 0.99 | 1.454 | 2.08 | 12 | 0.97 | 1.426 | 2.69 | 2.45 | -828 |

## Tests

| model | against | log score | t | log score 2005-2015 | t 2005-2015 | log score 2016-2026 | t 2016-2026 | long t | long p | short t | short p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EGARCH / skewed t | EGARCH / t | 111 | 5.37 | 32 | 2.43 | 79 | 5.01 | 3.01 | 0.003 | 2.06 | 0.040 |
| EGARCH / skewed t, lam follows the 12-month trend | EGARCH / skewed t | 82 | 5.02 | 59 | 5.10 | 23 | 2.02 | 1.98 | 0.048 | 0.15 | 0.877 |
| EGARCH / skewed t, lam follows the last shock | EGARCH / skewed t | -16 | -0.40 | -3 | -0.10 | -13 | -0.50 | 2.26 | 0.024 | -1.92 | 0.055 |
| EGARCH / skewed t, lam follows the 12-month trend | 60-day volatility, normal tail |  |  |  |  |  |  | 5.22 | 0.000 | 8.10 | 0.000 |
| EGARCH / skewed t, lam follows the 12-month trend | 60-day volatility, own past tail |  |  |  |  |  |  | 6.14 | 0.000 | 9.17 | 0.000 |
| EGARCH-X / skewed t, lam follows the 12-month trend | EGARCH / skewed t, lam follows the 12-month trend | 136 | 5.43 | 46 | 4.47 | 90 | 3.95 | 3.42 | 0.001 | 1.57 | 0.116 |

## Days per 1000 with a move beyond three 60-day volatilities, by the trend of the past year

| sample | drops after a strong rise | drops no trend | drops after a strong fall | jumps after a strong rise | jumps no trend | jumps after a strong fall |
|---|---|---|---|---|---|---|
| 1991-2026 | 8.8 | 4.3 | 5.8 | 5.1 | 3.8 | 6.9 |
| 1991-2004 | 7.2 | 3.7 | 6.3 | 5.3 | 4.9 | 7.2 |
| 2005-2015 | 9.4 | 4.8 | 4.6 | 3.7 | 2.8 | 6.2 |
| 2016-2026 | 10.5 | 4.5 | 6.6 | 6.5 | 3.5 | 7.1 |
| energy | 7.4 | 4.5 | 8.6 | 6.3 | 2.6 | 8.9 |
| metals | 15.3 | 5.1 | 6.3 | 5.6 | 3.6 | 7.9 |
| grains | 8.7 | 4.7 | 3.2 | 5.4 | 5.5 | 6.1 |
| livestock | 4.2 | 3.5 | 12.5 | 1.6 | 2.4 | 6.3 |
| softs | 7.8 | 3.4 | 5.2 | 5.5 | 3.7 | 6.1 |

Large drops after a strong rise against no trend: 2.06 times as many, 90 % interval 1.69 to 2.49 (blocks of four
quarters); more in 26 of 28 markets. `l_trend` is negative in 26 of 28 markets.

## Limits by the direction of the position

| position | model | breaches % | loss / ES on breach |
|---|---|---|---|
| with a strong trend | 60-day volatility, normal tail | 3.51 | 1.155 |
| with a strong trend | 60-day volatility, own past tail | 3.13 | 1.051 |
| with a strong trend | EGARCH / skewed t | 3.21 | 1.020 |
| with a strong trend | EGARCH / skewed t, lam follows the 12-month trend | 3.03 | 1.009 |
| against a strong trend | 60-day volatility, normal tail | 3.15 | 1.099 |
| against a strong trend | 60-day volatility, own past tail | 2.73 | 1.020 |
| against a strong trend | EGARCH / skewed t | 2.63 | 0.979 |
| against a strong trend | EGARCH / skewed t, lam follows the 12-month trend | 2.84 | 0.990 |
| no strong trend | 60-day volatility, normal tail | 2.57 | 1.089 |
| no strong trend | 60-day volatility, own past tail | 2.22 | 1.000 |
| no strong trend | EGARCH / skewed t | 2.48 | 0.994 |
| no strong trend | EGARCH / skewed t, lam follows the 12-month trend | 2.48 | 0.993 |

## Parameters of the market model, whole sample

| market | mu | omega | alpha | beta | gamma | nu | lam | l_trend | robust t of l_trend |
|---|---|---|---|---|---|---|---|---|---|
| WTI crude | 0.008 | 0.020 | 0.149 | 0.986 | -0.028 | 7.075 | -0.093 | -0.015 | -1.120 |
| Brent crude | 0.025 | 0.016 | 0.150 | 0.988 | -0.026 | 6.687 | -0.066 | -0.038 | -2.884 |
| ULSD | 0.026 | 0.017 | 0.156 | 0.987 | -0.009 | 7.438 | -0.037 | -0.006 | -0.396 |
| RBOB gasoline | 0.040 | 0.021 | 0.154 | 0.985 | -0.039 | 9.172 | -0.119 | -0.054 | -2.258 |
| Gasoil | 0.024 | 0.012 | 0.152 | 0.990 | -0.006 | 7.684 | -0.043 | -0.042 | -3.353 |
| Natural gas | -0.044 | 0.033 | 0.182 | 0.985 | 0.022 | 8.696 | 0.004 | -0.038 | -2.549 |
| Gold | 0.007 | -0.000 | 0.106 | 0.994 | 0.036 | 4.429 | -0.030 | -0.082 | -6.111 |
| Silver | -0.001 | 0.006 | 0.098 | 0.995 | 0.033 | 4.127 | -0.066 | -0.060 | -4.070 |
| Copper | 0.012 | 0.006 | 0.093 | 0.993 | -0.005 | 5.887 | -0.000 | -0.032 | -2.332 |
| Platinum | 0.008 | 0.003 | 0.108 | 0.995 | 0.013 | 6.848 | -0.072 | -0.059 | -3.465 |
| Palladium | 0.014 | 0.021 | 0.200 | 0.984 | 0.011 | 5.309 | -0.039 | -0.043 | -3.110 |
| Corn | -0.020 | 0.007 | 0.158 | 0.987 | 0.014 | 8.329 | -0.015 | -0.049 | -2.821 |
| Chicago wheat | -0.034 | 0.009 | 0.103 | 0.991 | 0.027 | 14.550 | 0.087 | -0.004 | -0.192 |
| Kansas wheat | -0.022 | 0.007 | 0.108 | 0.991 | 0.023 | 14.861 | 0.082 | -0.020 | -1.159 |
| Minneapolis wheat | -0.022 | 0.007 | 0.139 | 0.986 | 0.027 | 11.439 | 0.059 | -0.045 | -2.572 |
| Soybeans | 0.012 | 0.005 | 0.132 | 0.988 | 0.026 | 8.016 | -0.026 | -0.058 | -3.305 |
| Soybean meal | 0.018 | 0.010 | 0.127 | 0.986 | 0.040 | 7.656 | 0.082 | -0.084 | -4.583 |
| Soybean oil | -0.005 | 0.006 | 0.104 | 0.990 | 0.007 | 10.767 | 0.060 | -0.074 | -4.971 |
| Canola | 0.008 | 0.002 | 0.195 | 0.982 | 0.006 | 9.263 | -0.054 | -0.047 | -3.200 |
| Live cattle | 0.008 | -0.003 | 0.104 | 0.988 | -0.041 | 12.054 | -0.016 | -0.010 | -0.654 |
| Feeder cattle | 0.020 | -0.011 | 0.181 | 0.978 | -0.049 | 6.424 | -0.022 | -0.038 | -3.574 |
| Lean hogs | 0.004 | 0.006 | 0.091 | 0.991 | -0.028 | 10.033 | -0.055 | 0.019 | 1.779 |
| Sugar No. 11 | 0.000 | 0.007 | 0.074 | 0.995 | -0.004 | 7.354 | 0.019 | -0.011 | -0.681 |
| White sugar | 0.031 | 0.004 | 0.093 | 0.994 | 0.004 | 6.567 | 0.020 | 0.005 | 0.369 |
| Arabica coffee | -0.018 | 0.036 | 0.113 | 0.977 | 0.059 | 6.695 | 0.010 | -0.000 | -0.016 |
| NY cocoa | -0.002 | 0.004 | 0.080 | 0.996 | 0.012 | 7.949 | 0.003 | -0.055 | -3.652 |
| London cocoa | -0.005 | 0.006 | 0.106 | 0.994 | 0.010 | 5.990 | 0.004 | -0.067 | -4.763 |
| Cotton | -0.018 | 0.008 | 0.106 | 0.991 | 0.004 | 8.910 | 0.002 | -0.004 | -0.245 |
