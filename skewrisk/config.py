"""Settings shared by the whole package."""
from pathlib import Path

DATA_DIR = Path("data")  # downloads and saved forecasts, not in git
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
OUTPUT_DIR = Path("output")  # reports on your own book, not in git
EXAMPLE_BOOK = Path("inputs/example_book.csv")
FORECASTS = DATA_DIR / "forecasts.pkl"

START = "1990-01-01"  # first return used in estimation
FIRST_YEAR = 2005  # first forecast year
MIN_OBS = 1000  # returns needed before the first forecast
MIN_RANGES = 250  # fewer sessions with a range before the forecast year: the range is not used that year

ALPHA = 0.025  # tail of the expected shortfall, as in the Basel market risk rules
NORMAL_VAR, NORMAL_ES = 1.960, 2.338  # the same tail of a normal distribution, in volatilities
HALFLIFE = 60  # sessions, EWMA volatility of the rule of thumb
TREND = 252  # sessions, the past year
HORIZON = 21  # sessions, about a month

SIDES = {"long": 1, "short": -1}
