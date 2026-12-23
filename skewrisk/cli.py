"""Command line: ``skewrisk limits``, ``skewrisk compare`` and ``skewrisk backtest``."""
import argparse

import pandas as pd

from . import backtest, data, limits, report
from .config import EXAMPLE_BOOK, FORECASTS, HORIZON, OUTPUT_DIR, RESULTS_DIR


def _positive(text):
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def cmd_limits(args):
    book, returns = limits.load_book(args.book), data.load_returns(args.prices)
    missing = [c for c in book.index if c not in returns]
    if missing:
        raise ValueError(f"no prices for {', '.join(missing)}")
    ranges = data.load_ranges(returns, until=returns.index[-1]) if args.ranges else None
    table, _, parts, text = limits.report(returns, book, args.limit, args.budget, ranges)
    limits.save(table, parts, args.out)
    print(f"{text}\nSaved: {args.out}/limits.csv, {args.out}/book.csv")


def cmd_compare(args):
    returns = data.load_returns()
    if args.cached:
        forecasts, params = pd.read_pickle(FORECASTS)
    else:
        from .forecasts import forecast_all

        forecasts, params = forecast_all(returns, data.load_ranges(), args.workers)
        pd.to_pickle((forecasts, params), FORECASTS)
    print(report.write(forecasts, params, returns)[1])


def cmd_backtest(args):
    day, month = backtest.run(data.load_returns())
    RESULTS_DIR.mkdir(exist_ok=True)
    day.to_csv(RESULTS_DIR / "book_one_day.csv", index=False, float_format="%.4f")
    month.to_csv(RESULTS_DIR / "book_one_month.csv", index=False, float_format="%.4f")
    print("Bad day of the book, one session ahead (targets: 2.5 % breaches, loss / ES = 1)\n")
    print(day.round(3).to_string(index=False))
    print(f"\nCash for margin calls over {HORIZON} sessions (targets: too small in 5 % and 1 % of windows)\n")
    print(month.round(2).to_string(index=False))


def parser():
    ap = argparse.ArgumentParser(
        prog="skewrisk", description="Risk limits for commodity positions from GARCH with Hansen's skewed t.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("limits", help="position limits for every market and the risk of your book")
    p.add_argument("--book", default=str(EXAMPLE_BOOK),
                   help="CSV with the columns market and position (%% of capital, negative = short)")
    p.add_argument("--limit", type=_positive, default=2.0,
                   help="largest loss of the book on a bad day, %% of capital (default 2)")
    p.add_argument("--budget", type=_positive, default=0.5,
                   help="largest loss of one market on a bad day, %% of capital (default 0.5)")
    p.add_argument("--prices", help="your own CSV of roll-adjusted closes instead of the pinned file")
    p.add_argument("--ranges", action="store_true",
                   help="add the daily high and low from Yahoo where they are usable (19 markets)")
    p.add_argument("--out", default=str(OUTPUT_DIR), help="folder for the two tables (default: output, not in git)")
    p.set_defaults(func=cmd_limits)

    p = sub.add_parser("compare", help="walk-forward comparison of all models with the 60-day rule (about 20 minutes)")
    p.add_argument("--cached", action="store_true", help=f"score the forecasts saved in {FORECASTS} again")
    p.add_argument("--workers", type=int, help="processes (default: all cores)")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("backtest", help="would the limits of a whole book have held (about 90 seconds)")
    p.set_defaults(func=cmd_backtest)
    return ap


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    try:
        args.func(args)
    except (FileNotFoundError, ValueError) as err:
        ap.exit(2, f"{ap.prog}: error: {err}\n")
