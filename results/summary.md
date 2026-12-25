# Results

Written by `skewrisk compare`. Forecasts one session ahead, 2005 to 2026-07-10, parameters re-estimated every
January; 28 markets, 149109 forecasts per model. Limits: expected shortfall 97.5 %.

## Models, all markets

| model | long: breaches % | long: markets rejected | long: loss / ES on breach | long: FZ0 | short: breaches % | short: markets rejected | short: loss / ES on breach | short: FZ0 | long: DM t | short: DM t | log score vs GARCH-t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 60-day volatility, normal tail | 2.88 | 10 | 1.13 | 1.513 | 2.78 | 8 | 1.08 | 1.453 |  |  |  |
| 60-day volatility, own past tail | 2.43 | 0 | 1.02 | 1.501 | 2.50 | 0 | 1.01 | 1.450 | 2.16 | 0.76 |  |
| GARCH / t | 2.69 | 9 | 1.01 | 1.458 | 2.51 | 8 | 0.98 | 1.407 | 4.98 | 7.33 | 0 |
| GARCH / skewed t | 2.66 | 4 | 1.00 | 1.456 | 2.57 | 9 | 0.98 | 1.405 | 5.04 | 7.77 | 108 |
| GJR-GARCH / t | 2.71 | 10 | 1.01 | 1.457 | 2.52 | 8 | 0.98 | 1.407 | 5.04 | 7.27 | 37 |
| GJR-GARCH / skewed t | 2.67 | 5 | 1.01 | 1.455 | 2.56 | 9 | 0.98 | 1.405 | 5.09 | 7.73 | 157 |
| EGARCH / t | 2.73 | 11 | 1.01 | 1.462 | 2.52 | 8 | 0.98 | 1.409 | 5.07 | 7.44 | 127 |
| EGARCH / skewed t | 2.68 | 7 | 1.01 | 1.459 | 2.58 | 8 | 0.98 | 1.408 | 5.10 | 7.95 | 240 |
| EGARCH / skewed t, lam follows the last shock | 2.70 | 7 | 1.01 | 1.456 | 2.64 | 8 | 0.99 | 1.410 | 5.08 | 7.00 | 222 |
| EGARCH / skewed t, lam follows the 12-month trend | 2.68 | 5 | 1.01 | 1.458 | 2.60 | 8 | 0.98 | 1.408 | 5.25 | 8.08 | 321 |
| Robust EGARCH / skewed t, lam follows the 12-month trend | 2.65 | 5 | 1.01 | 1.455 | 2.58 | 8 | 0.99 | 1.406 | 5.46 | 8.35 | 424 |
| EGARCH + calendar / skewed t, lam follows the 12-month trend | 2.68 | 7 | 1.01 | 1.443 | 2.59 | 8 | 0.98 | 1.395 | 6.32 | 8.83 | 959 |
| Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 2.65 | 6 | 1.01 | 1.440 | 2.58 | 8 | 0.98 | 1.393 | 6.57 | 9.14 | 1081 |

DM t: Diebold-Mariano test of the FZ0 loss against the 60-day rule with a normal tail, positive = the model is better.
Markets rejected: Kupiec test of the breach rate at 5 %.

## Models, the 19 markets with a daily range

| model | long: breaches % | long: markets rejected | long: loss / ES on breach | long: FZ0 | short: breaches % | short: markets rejected | short: loss / ES on breach | short: FZ0 | long: DM t | short: DM t | log score vs GARCH-t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 60-day volatility, normal tail | 2.90 | 7 | 1.11 | 1.492 | 2.78 | 6 | 1.08 | 1.447 |  |  |  |
| 60-day volatility, own past tail | 2.44 | 0 | 1.02 | 1.482 | 2.45 | 0 | 1.01 | 1.444 | 1.81 | 1.11 |  |
| GARCH / t | 2.68 | 7 | 1.01 | 1.438 | 2.54 | 7 | 0.98 | 1.400 | 4.86 | 6.95 | 0 |
| GARCH / skewed t | 2.67 | 4 | 1.00 | 1.435 | 2.58 | 8 | 0.98 | 1.397 | 4.90 | 7.49 | 70 |
| GJR-GARCH / t | 2.70 | 7 | 1.01 | 1.435 | 2.55 | 7 | 0.99 | 1.401 | 4.90 | 6.82 | 30 |
| GJR-GARCH / skewed t | 2.67 | 5 | 1.00 | 1.433 | 2.57 | 8 | 0.99 | 1.398 | 4.93 | 7.35 | 112 |
| EGARCH / t | 2.72 | 8 | 1.01 | 1.441 | 2.56 | 8 | 0.99 | 1.402 | 4.74 | 7.11 | 120 |
| EGARCH / skewed t | 2.67 | 6 | 1.01 | 1.438 | 2.60 | 7 | 0.99 | 1.400 | 4.76 | 7.70 | 197 |
| EGARCH / skewed t, lam follows the last shock | 2.71 | 5 | 1.01 | 1.435 | 2.65 | 7 | 0.99 | 1.403 | 4.75 | 6.86 | 203 |
| EGARCH / skewed t, lam follows the 12-month trend | 2.67 | 5 | 1.01 | 1.437 | 2.61 | 7 | 0.99 | 1.400 | 4.94 | 7.80 | 244 |
| Robust EGARCH / skewed t, lam follows the 12-month trend | 2.65 | 5 | 1.01 | 1.434 | 2.59 | 7 | 0.99 | 1.398 | 5.15 | 7.94 | 301 |
| EGARCH + calendar / skewed t, lam follows the 12-month trend | 2.68 | 6 | 1.01 | 1.417 | 2.61 | 8 | 0.99 | 1.385 | 6.25 | 8.53 | 808 |
| Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 2.65 | 6 | 1.01 | 1.414 | 2.58 | 7 | 0.99 | 1.383 | 6.51 | 8.74 | 879 |
| EGARCH-X / t | 2.67 | 6 | 1.01 | 1.436 | 2.53 | 8 | 0.99 | 1.399 | 4.79 | 6.95 | 261 |
| EGARCH-X / skewed t | 2.65 | 6 | 1.01 | 1.434 | 2.56 | 7 | 0.99 | 1.397 | 4.76 | 7.51 | 336 |
| EGARCH-X / skewed t, lam follows the 12-month trend | 2.63 | 5 | 1.01 | 1.433 | 2.56 | 7 | 0.99 | 1.397 | 4.92 | 7.65 | 382 |
| Robust EGARCH-X + calendar / skewed t, lam follows the 12-month trend | 2.61 | 6 | 1.01 | 1.410 | 2.56 | 7 | 0.99 | 1.380 | 6.38 | 8.66 | 1007 |
| Realized EGARCH / skewed t | 2.13 | 9 | 0.99 | 1.455 | 2.08 | 11 | 0.97 | 1.426 | 2.70 | 2.43 | -817 |

## Tests

| model | against | log score | t | log score 2005-2015 | t 2005-2015 | log score 2016-2026 | t 2016-2026 | long t | long p | short t | short p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EGARCH / skewed t | EGARCH / t | 114 | 5.38 | 33 | 2.49 | 80 | 4.95 | 3.02 | 0.003 | 2.16 | 0.030 |
| EGARCH / skewed t, lam follows the 12-month trend | EGARCH / skewed t | 80 | 4.93 | 58 | 5.04 | 22 | 1.95 | 1.96 | 0.050 | 0.09 | 0.926 |
| EGARCH / skewed t, lam follows the last shock | EGARCH / skewed t | -19 | -0.49 | -5 | -0.18 | -13 | -0.54 | 2.29 | 0.022 | -2.03 | 0.043 |
| Robust EGARCH / skewed t, lam follows the 12-month trend | EGARCH / skewed t, lam follows the 12-month trend | 103 | 5.26 | 27 | 2.11 | 76 | 5.20 | 2.94 | 0.003 | 2.58 | 0.010 |
| EGARCH + calendar / skewed t, lam follows the 12-month trend | EGARCH / skewed t, lam follows the 12-month trend | 638 | 7.36 | 352 | 4.92 | 286 | 5.85 | 4.58 | 0.000 | 4.05 | 0.000 |
| Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | EGARCH / skewed t, lam follows the 12-month trend | 760 | 8.62 | 391 | 5.45 | 369 | 7.20 | 5.49 | 0.000 | 4.69 | 0.000 |
| Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 60-day volatility, normal tail |  |  |  |  |  |  | 6.57 | 0.000 | 9.14 | 0.000 |
| Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 60-day volatility, own past tail |  |  |  |  |  |  | 8.02 | 0.000 | 10.54 | 0.000 |
| Robust EGARCH-X + calendar / skewed t, lam follows the 12-month trend | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 129 | 5.17 | 44 | 4.63 | 84 | 3.69 | 3.26 | 0.001 | 2.00 | 0.045 |

## Days per 1000 with a move beyond three 60-day volatilities, by the trend of the past year

| sample | drops after a strong rise | drops no trend | drops after a strong fall | jumps after a strong rise | jumps no trend | jumps after a strong fall |
|---|---|---|---|---|---|---|
| 1991-2026 | 8.7 | 4.3 | 5.8 | 5.1 | 3.8 | 6.8 |
| 1991-2004 | 7.2 | 3.7 | 6.4 | 5.2 | 5.0 | 7.1 |
| 2005-2015 | 9.2 | 4.7 | 4.3 | 3.5 | 2.7 | 6.1 |
| 2016-2026 | 10.3 | 4.5 | 6.6 | 6.5 | 3.5 | 7.0 |
| energy | 7.1 | 4.4 | 8.3 | 6.0 | 2.8 | 8.3 |
| metals | 15.3 | 5.1 | 6.3 | 5.6 | 3.6 | 7.9 |
| grains | 8.7 | 4.7 | 3.2 | 5.4 | 5.5 | 6.1 |
| livestock | 4.2 | 3.5 | 12.5 | 1.6 | 2.4 | 6.3 |
| softs | 7.8 | 3.4 | 5.2 | 5.5 | 3.7 | 6.1 |

Large drops after a strong rise against no trend: 2.05 times as many, 90 % interval 1.68 to 2.48
(blocks of four quarters); more in 25 of 28 markets. `l_trend` is negative in 26 of them.

## Limits by the direction of the position

| position | model | breaches % | loss / ES on breach |
|---|---|---|---|
| with a strong trend | 60-day volatility, normal tail | 3.49 | 1.153 |
| with a strong trend | 60-day volatility, own past tail | 3.10 | 1.050 |
| with a strong trend | EGARCH / skewed t | 3.18 | 1.019 |
| with a strong trend | EGARCH / skewed t, lam follows the 12-month trend | 3.00 | 1.008 |
| with a strong trend | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 2.91 | 1.011 |
| against a strong trend | 60-day volatility, normal tail | 3.14 | 1.095 |
| against a strong trend | 60-day volatility, own past tail | 2.72 | 1.015 |
| against a strong trend | EGARCH / skewed t | 2.61 | 0.976 |
| against a strong trend | EGARCH / skewed t, lam follows the 12-month trend | 2.82 | 0.986 |
| against a strong trend | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 2.79 | 0.994 |
| no strong trend | 60-day volatility, normal tail | 2.57 | 1.090 |
| no strong trend | 60-day volatility, own past tail | 2.22 | 1.002 |
| no strong trend | EGARCH / skewed t | 2.49 | 0.994 |
| no strong trend | EGARCH / skewed t, lam follows the 12-month trend | 2.49 | 0.994 |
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
| EIA petroleum | 60-day volatility, normal tail | 5354 | 2.93 | 1.087 |
| EIA petroleum | EGARCH / skewed t, lam follows the 12-month trend | 5354 | 2.58 | 0.986 |
| EIA petroleum | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 5354 | 2.03 | 0.984 |
| after a weekend or holiday | 60-day volatility, normal tail | 32750 | 3.43 | 1.123 |
| after a weekend or holiday | EGARCH / skewed t, lam follows the 12-month trend | 32750 | 3.24 | 1.011 |
| after a weekend or holiday | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 32750 | 2.52 | 1.005 |
| other days | 60-day volatility, normal tail | 107002 | 2.54 | 1.092 |
| other days | EGARCH / skewed t, lam follows the 12-month trend | 107002 | 2.34 | 0.980 |
| other days | Robust EGARCH + calendar / skewed t, lam follows the 12-month trend | 107002 | 2.68 | 0.997 |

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
| WTI crude | 0.007 | 0.018 | 0.082 | 0.988 | -0.023 | 7.889 | -0.095 | -0.026 | 0.225 |  |  |  | 0.214 | -1.752 |
| Brent crude | 0.027 | 0.016 | 0.086 | 0.988 | -0.020 | 7.204 | -0.068 | -0.049 | 0.184 |  |  |  | 0.171 | -3.596 |
| ULSD | 0.027 | 0.016 | 0.084 | 0.987 | -0.005 | 8.513 | -0.034 | -0.019 | 0.203 |  |  |  | 0.253 | -1.233 |
| RBOB gasoline | 0.041 | 0.023 | 0.082 | 0.985 | -0.030 | 11.103 | -0.122 | -0.059 | 0.148 |  |  |  | 0.337 | -2.738 |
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
