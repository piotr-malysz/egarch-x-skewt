# Results

Written by `skewrisk compare`. Forecasts one session ahead, 2005 to 2026-07-10, parameters re-estimated every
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
| Robust EGARCH / skewed t, lam follows the 12-month trend | 2.65 | 5 | 1.01 | 1.455 | 2.58 | 8 | 0.99 | 1.406 | 5.43 | 8.40 | 429 |
| EGARCH + calendar / skewed t, lam follows the 12-month trend | 2.68 | 7 | 1.01 | 1.442 | 2.59 | 8 | 0.98 | 1.395 | 6.30 | 8.89 | 978 |
| Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 2.65 | 6 | 1.01 | 1.439 | 2.58 | 7 | 0.98 | 1.393 | 6.55 | 9.22 | 1099 |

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
| Robust EGARCH / skewed t, lam follows the 12-month trend | 2.65 | 5 | 1.01 | 1.433 | 2.59 | 7 | 0.99 | 1.398 | 5.12 | 8.01 | 306 |
| EGARCH + calendar / skewed t, lam follows the 12-month trend | 2.69 | 6 | 1.01 | 1.416 | 2.62 | 8 | 0.99 | 1.384 | 6.22 | 8.63 | 827 |
| Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 2.65 | 6 | 1.01 | 1.413 | 2.58 | 6 | 0.99 | 1.382 | 6.48 | 8.85 | 897 |
| EGARCH-X / t | 2.67 | 6 | 1.01 | 1.434 | 2.54 | 8 | 0.99 | 1.399 | 4.79 | 7.01 | 268 |
| EGARCH-X / skewed t | 2.65 | 6 | 1.01 | 1.432 | 2.56 | 8 | 0.99 | 1.397 | 4.76 | 7.55 | 340 |
| EGARCH-X / skewed t, lam follows the 12-month trend | 2.64 | 5 | 1.01 | 1.431 | 2.57 | 8 | 0.99 | 1.397 | 4.92 | 7.69 | 387 |
| Robust EGARCH-X + calendar / skewed t, lam follows the 12-month trend | 2.61 | 6 | 1.01 | 1.408 | 2.57 | 7 | 0.99 | 1.379 | 6.38 | 8.78 | 1025 |
| Realized EGARCH / skewed t | 2.13 | 9 | 0.99 | 1.454 | 2.08 | 12 | 0.97 | 1.426 | 2.70 | 2.45 | -828 |

## Tests

| model | against | log score | t | log score 2005-2015 | t 2005-2015 | log score 2016-2026 | t 2016-2026 | long t | long p | short t | short p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EGARCH / skewed t | EGARCH / t | 111 | 5.37 | 32 | 2.43 | 79 | 5.01 | 3.01 | 0.003 | 2.06 | 0.040 |
| EGARCH / skewed t, lam follows the 12-month trend | EGARCH / skewed t | 82 | 5.02 | 59 | 5.10 | 23 | 2.02 | 1.98 | 0.048 | 0.15 | 0.877 |
| EGARCH / skewed t, lam follows the last shock | EGARCH / skewed t | -16 | -0.40 | -3 | -0.10 | -13 | -0.50 | 2.26 | 0.024 | -1.92 | 0.055 |
| Robust EGARCH / skewed t, lam follows the 12-month trend | EGARCH / skewed t, lam follows the 12-month trend | 102 | 5.20 | 28 | 2.14 | 74 | 5.10 | 2.83 | 0.005 | 2.54 | 0.011 |
| EGARCH + calendar / skewed t, lam follows the 12-month trend | EGARCH / skewed t, lam follows the 12-month trend | 650 | 7.58 | 358 | 5.07 | 292 | 6.00 | 4.59 | 0.000 | 4.21 | 0.000 |
| Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | EGARCH / skewed t, lam follows the 12-month trend | 772 | 8.84 | 398 | 5.61 | 374 | 7.34 | 5.50 | 0.000 | 4.81 | 0.000 |
| Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 60-day volatility, normal tail |  |  |  |  |  |  | 6.55 | 0.000 | 9.22 | 0.000 |
| Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 60-day volatility, own past tail |  |  |  |  |  |  | 7.99 | 0.000 | 10.66 | 0.000 |
| Robust EGARCH-X + calendar / skewed t, lam follows the 12-month trend | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 128 | 5.29 | 44 | 4.53 | 84 | 3.81 | 3.54 | 0.000 | 2.06 | 0.039 |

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

Large drops after a strong rise against no trend: 2.06 times as many, 90 % interval 1.69 to 2.49
(blocks of four quarters); more in 26 of 28 markets. `l_trend` is negative in 26 of them.

## Limits by the direction of the position

| position | model | breaches % | loss / ES on breach |
|---|---|---|---|
| with a strong trend | 60-day volatility, normal tail | 3.51 | 1.155 |
| with a strong trend | 60-day volatility, own past tail | 3.13 | 1.051 |
| with a strong trend | EGARCH / skewed t | 3.21 | 1.020 |
| with a strong trend | EGARCH / skewed t, lam follows the 12-month trend | 3.03 | 1.009 |
| with a strong trend | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 2.93 | 1.011 |
| against a strong trend | 60-day volatility, normal tail | 3.15 | 1.099 |
| against a strong trend | 60-day volatility, own past tail | 2.73 | 1.020 |
| against a strong trend | EGARCH / skewed t | 2.63 | 0.979 |
| against a strong trend | EGARCH / skewed t, lam follows the 12-month trend | 2.84 | 0.990 |
| against a strong trend | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 2.81 | 0.997 |
| no strong trend | 60-day volatility, normal tail | 2.57 | 1.089 |
| no strong trend | 60-day volatility, own past tail | 2.22 | 1.000 |
| no strong trend | EGARCH / skewed t | 2.48 | 0.994 |
| no strong trend | EGARCH / skewed t, lam follows the 12-month trend | 2.48 | 0.993 |
| no strong trend | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 2.48 | 0.995 |

## Limits by kind of day

Long and short positions together; one day of one market counts once in `days`.

| day | model | days | breaches % | loss / ES on breach |
|---|---|---|---|---|
| Grain Stocks | 60-day volatility, normal tail | 783 | 12.64 | 1.225 |
| Grain Stocks | EGARCH / skewed t, lam follows the 12-month trend | 783 | 13.22 | 1.184 |
| Grain Stocks | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 783 | 3.13 | 0.946 |
| WASDE with crop survey, Aug-Nov | 60-day volatility, normal tail | 738 | 6.44 | 1.167 |
| WASDE with crop survey, Aug-Nov | EGARCH / skewed t, lam follows the 12-month trend | 738 | 6.37 | 1.114 |
| WASDE with crop survey, Aug-Nov | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 738 | 1.56 | 0.999 |
| other WASDE | 60-day volatility, normal tail | 1359 | 2.80 | 1.112 |
| other WASDE | EGARCH / skewed t, lam follows the 12-month trend | 1359 | 2.98 | 0.965 |
| other WASDE | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 1359 | 2.80 | 0.969 |
| EIA gas storage | 60-day volatility, normal tail | 1123 | 3.03 | 1.127 |
| EIA gas storage | EGARCH / skewed t, lam follows the 12-month trend | 1123 | 3.12 | 1.011 |
| EIA gas storage | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 1123 | 1.83 | 1.009 |
| EIA petroleum | 60-day volatility, normal tail | 5354 | 2.97 | 1.090 |
| EIA petroleum | EGARCH / skewed t, lam follows the 12-month trend | 5354 | 2.60 | 0.990 |
| EIA petroleum | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 5354 | 2.13 | 0.987 |
| after a weekend or holiday | 60-day volatility, normal tail | 32799 | 3.45 | 1.124 |
| after a weekend or holiday | EGARCH / skewed t, lam follows the 12-month trend | 32799 | 3.26 | 1.010 |
| after a weekend or holiday | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 32799 | 2.54 | 1.005 |
| other days | 60-day volatility, normal tail | 106342 | 2.54 | 1.092 |
| other days | EGARCH / skewed t, lam follows the 12-month trend | 106342 | 2.34 | 0.980 |
| other days | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 106342 | 2.67 | 0.997 |

## Days of Grain Stocks, by market

| market | model | days | breaches % | loss / ES on breach |
|---|---|---|---|---|
| Corn | 60-day volatility, normal tail | 87 | 23.56 | 1.377 |
| Corn | EGARCH / skewed t, lam follows the 12-month trend | 87 | 24.71 | 1.363 |
| Corn | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 87 | 4.60 | 0.968 |
| Soybeans | 60-day volatility, normal tail | 87 | 16.09 | 1.251 |
| Soybeans | EGARCH / skewed t, lam follows the 12-month trend | 87 | 17.82 | 1.131 |
| Soybeans | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 87 | 2.30 | 0.961 |
| Chicago wheat | 60-day volatility, normal tail | 87 | 15.52 | 1.158 |
| Chicago wheat | EGARCH / skewed t, lam follows the 12-month trend | 87 | 14.94 | 1.236 |
| Chicago wheat | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 87 | 5.75 | 0.925 |
| Kansas wheat | 60-day volatility, normal tail | 87 | 14.37 | 1.140 |
| Kansas wheat | EGARCH / skewed t, lam follows the 12-month trend | 87 | 14.94 | 1.167 |
| Kansas wheat | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 87 | 4.02 | 0.945 |
| Soybean meal | 60-day volatility, normal tail | 87 | 13.79 | 1.278 |
| Soybean meal | EGARCH / skewed t, lam follows the 12-month trend | 87 | 15.52 | 1.144 |
| Soybean meal | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 87 | 3.45 | 0.949 |
| Minneapolis wheat | 60-day volatility, normal tail | 87 | 11.49 | 1.143 |
| Minneapolis wheat | EGARCH / skewed t, lam follows the 12-month trend | 87 | 12.07 | 1.179 |
| Minneapolis wheat | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 87 | 4.60 | 0.982 |
| Canola | 60-day volatility, normal tail | 87 | 8.62 | 1.183 |
| Canola | EGARCH / skewed t, lam follows the 12-month trend | 87 | 7.47 | 1.023 |
| Canola | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 87 | 1.72 | 0.879 |
| Soybean oil | 60-day volatility, normal tail | 87 | 7.47 | 1.151 |
| Soybean oil | EGARCH / skewed t, lam follows the 12-month trend | 87 | 8.05 | 1.011 |
| Soybean oil | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 87 | 0.57 | 0.940 |
| Cotton | 60-day volatility, normal tail | 87 | 2.87 | 1.022 |
| Cotton | EGARCH / skewed t, lam follows the 12-month trend | 87 | 3.45 | 0.981 |
| Cotton | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 87 | 1.15 | 0.892 |

## Parameters of the market model, whole sample

`d_`: ln variance added by an entry of the calendar; `d_gap` is multiplied by ln of the days since the last close.

| market | mu | omega | alpha | beta | gamma | nu | lam | l_trend | d_gap | d_wasde | d_crop_survey | d_grain_stocks | d_eia | robust t of l_trend |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WTI crude | 0.006 | 0.019 | 0.085 | 0.987 | -0.023 | 7.698 | -0.097 | -0.026 | 0.175 |  |  |  | 0.149 | -1.851 |
| Brent crude | 0.027 | 0.016 | 0.086 | 0.988 | -0.020 | 7.204 | -0.068 | -0.049 | 0.184 |  |  |  | 0.171 | -3.596 |
| ULSD | 0.028 | 0.017 | 0.086 | 0.987 | -0.006 | 8.087 | -0.036 | -0.019 | 0.192 |  |  |  | 0.256 | -1.149 |
| RBOB gasoline | 0.049 | 0.024 | 0.085 | 0.984 | -0.033 | 10.423 | -0.118 | -0.062 | 0.204 |  |  |  | 0.378 | -2.668 |
| Gasoil | 0.023 | 0.013 | 0.081 | 0.990 | -0.007 | 8.615 | -0.041 | -0.053 | 0.138 |  |  |  | 0.039 | -4.316 |
| Natural gas | -0.029 | 0.032 | 0.096 | 0.985 | 0.018 | 10.524 | 0.023 | -0.042 | 0.495 |  |  |  | 0.409 | -2.751 |
| Gold | 0.005 | -0.001 | 0.061 | 0.994 | 0.019 | 4.603 | -0.030 | -0.094 | 0.097 |  |  |  |  | -6.850 |
| Silver | 0.001 | 0.006 | 0.058 | 0.994 | 0.016 | 4.299 | -0.068 | -0.085 | 0.085 |  |  |  |  | -5.378 |
| Copper | 0.010 | 0.007 | 0.056 | 0.992 | -0.005 | 6.139 | -0.002 | -0.045 | 0.014 |  |  |  |  | -3.122 |
| Platinum | 0.006 | 0.003 | 0.059 | 0.995 | 0.005 | 7.182 | -0.071 | -0.078 | 0.132 |  |  |  |  | -4.502 |
| Palladium | 0.015 | 0.022 | 0.117 | 0.983 | 0.002 | 5.524 | -0.037 | -0.053 | 0.062 |  |  |  |  | -3.845 |
| Corn | -0.022 | 0.007 | 0.083 | 0.985 | 0.004 | 14.569 | -0.005 | -0.064 | 0.296 | 0.174 | 1.143 | 1.819 |  | -3.505 |
| Chicago wheat | -0.032 | 0.011 | 0.052 | 0.989 | 0.018 | 19.196 | 0.099 | -0.029 | 0.245 | 0.157 | 0.311 | 1.195 |  | -1.298 |
| Kansas wheat | -0.016 | 0.009 | 0.054 | 0.989 | 0.018 | 20.575 | 0.098 | -0.033 | 0.252 | 0.179 | 0.358 | 1.112 |  | -1.847 |
| Minneapolis wheat | -0.019 | 0.008 | 0.068 | 0.985 | 0.020 | 15.588 | 0.066 | -0.058 | 0.241 | 0.165 | 0.318 | 1.073 |  | -3.270 |
| Soybeans | 0.011 | 0.004 | 0.068 | 0.986 | 0.014 | 11.254 | -0.035 | -0.061 | 0.335 | 0.023 | 1.298 | 1.453 |  | -3.339 |
| Soybean meal | 0.017 | 0.010 | 0.071 | 0.984 | 0.028 | 9.941 | 0.084 | -0.069 | 0.291 | -0.038 | 1.086 | 1.313 |  | -3.799 |
| Soybean oil | -0.006 | 0.006 | 0.051 | 0.990 | 0.007 | 12.519 | 0.060 | -0.085 | 0.199 | 0.090 | 0.535 | 0.808 |  | -5.375 |
| Canola | 0.003 | 0.001 | 0.100 | 0.980 | -0.003 | 11.598 | -0.069 | -0.055 | 0.266 | 0.084 | 0.551 | 0.737 |  | -3.401 |
| Live cattle | 0.009 | -0.003 | 0.051 | 0.988 | -0.023 | 12.337 | -0.012 | -0.025 | 0.037 |  |  |  |  | -1.585 |
| Feeder cattle | 0.019 | -0.012 | 0.096 | 0.978 | -0.033 | 7.084 | -0.025 | -0.043 | 0.161 |  |  |  |  | -3.950 |
| Lean hogs | 0.004 | 0.007 | 0.048 | 0.990 | -0.020 | 11.264 | -0.052 | 0.001 | 0.064 |  |  |  |  | 0.125 |
| Sugar No. 11 | 0.000 | 0.007 | 0.041 | 0.994 | -0.002 | 7.593 | 0.020 | -0.017 | 0.135 |  |  |  |  | -1.003 |
| White sugar | 0.030 | 0.004 | 0.053 | 0.993 | 0.003 | 6.597 | 0.021 | 0.001 | 0.051 |  |  |  |  | 0.102 |
| Arabica coffee | -0.018 | 0.034 | 0.063 | 0.976 | 0.037 | 7.464 | 0.012 | -0.008 | 0.302 |  |  |  |  | -0.535 |
| NY cocoa | -0.000 | 0.004 | 0.040 | 0.997 | 0.006 | 8.450 | 0.003 | -0.080 | 0.156 |  |  |  |  | -4.430 |
| London cocoa | 0.004 | 0.006 | 0.055 | 0.994 | 0.007 | 6.286 | 0.008 | -0.080 | 0.184 |  |  |  |  | -5.343 |
| Cotton | -0.016 | 0.006 | 0.055 | 0.991 | 0.003 | 9.976 | 0.003 | -0.016 | 0.191 | 0.226 | 0.658 | 0.369 |  | -0.986 |
