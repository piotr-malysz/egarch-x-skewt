"""The charts of the study."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import ALPHA  # noqa: E402
from .evaluation import (  # noqa: E402
    AGAINST,
    BREAK,
    FALL,
    FLAT,
    GAS,
    LOG_SCORE,
    NEUTRAL,
    OIL,
    PLAIN,
    RISE,
    RULES,
    STOCKS,
    SURVEY,
    WASDE,
    WITH,
)
from .forecasts import RULE  # noqa: E402
from .models import MARKET_MODEL  # noqa: E402

INK, INK2, SURFACE, GRID, AXIS = "#0b0b0b", "#52514e", "#fcfcfb", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def _style(ax, title, grid):
    ax.set_facecolor(SURFACE)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_title(title, loc="left", color=INK, fontsize=11)


def _save(fig, path):
    fig.patch.set_facecolor(SURFACE)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def _promise(ax, x):
    """The breach rate every limit promises, as a dashed line with a label at ``x``."""
    ax.axhline(100 * ALPHA, color=INK2, linewidth=1.0, linestyle="--")
    ax.text(x, 100 * ALPHA, f"promised:\n{ALPHA:.1%}", color=INK2, fontsize=9, va="center", linespacing=1.3)


def _grouped_bars(ax, series, labels, fmt, width=0.38):
    x = np.arange(len(labels))
    for k, (label, values, color) in enumerate(series):
        pos = x + (k - (len(series) - 1) / 2) * width
        ax.bar(pos, values, width=width, color=color, edgecolor=SURFACE, linewidth=1.5, label=label)
        for p, v in zip(pos, values):
            ax.text(p, v, fmt.format(v), ha="center", va="bottom", fontsize=9, color=INK2,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.6))
    ax.set_xticks(x, labels)
    ax.legend(facecolor=SURFACE, edgecolor="none", framealpha=1.0, fontsize=9, labelcolor=INK2, loc="upper left",
              ncol=2)


def tails_by_trend(tails, limits, path):
    """Left: large moves by the trend of the past year. Right: how often the limit of a position failed."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"wspace": 0.16})
    row, states = tails.loc["1991-2026"], [FALL, FLAT, RISE]
    _grouped_bars(a, [("drop", [row[f"drops {s}"] for s in states], ORANGE),
                      ("jump", [row[f"jumps {s}"] for s in states], BLUE)], states, "{:.1f}")
    a.set_ylim(0, 10.8)
    a.set_xlabel("return of the past 12 months", color=INK2, fontsize=9)
    _style(a, "Days per 1000 with a move beyond 3 volatilities", "y")

    groups = [AGAINST, NEUTRAL, WITH]
    rule, model = ([limits.loc[(s, n), "breaches %"] for s in groups] for n in (RULE, MARKET_MODEL))
    _grouped_bars(b, [("60-day volatility rule", rule, AXIS), ("GARCH with Hansen's skewed t", model, BLUE)],
                  groups, "{:.1f}%")
    _promise(b, 2.48)
    b.set_xlim(-0.5, 2.45)
    b.set_ylim(0, 4.3)
    b.set_xlabel("direction of the position", color=INK2, fontsize=9)
    _style(b, "Days on which a position lost more than its 97.5% limit", "y")
    fig.suptitle("After a strong trend the tail against the trend grows, and the volatility rule does not see it",
                 x=0.125, y=1.02, ha="left", color=INK, fontsize=13)
    _save(fig, path)


def report_days(by_day, by_market, path):
    """How often the limits failed: left by kind of day, right on the days of Grain Stocks by market."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"wspace": 0.16, "width_ratios": [1, 1.25]})
    days = {STOCKS: "Grain\nStocks", SURVEY: "WASDE,\nAug-Nov", WASDE: "other\nWASDE", GAS: "EIA gas\nstorage",
            OIL: "EIA\npetroleum", BREAK: "after a\nweekend", PLAIN: "other\ndays"}
    markets = list(dict.fromkeys(by_market.index.get_level_values("market")))
    panels = [(a, by_day, list(days), list(days.values()), "By kind of day, all markets with the report"),
              (b, by_market, markets, [m.replace(" ", "\n") for m in markets], "Days of Grain Stocks, by market")]
    for ax, table, keys, labels, title in panels:
        rule, model = ([table.loc[(k, n), "breaches %"] for k in keys] for n in (RULE, MARKET_MODEL))
        _grouped_bars(ax, [("60-day volatility rule", rule, AXIS), ("model with the calendar", model, BLUE)],
                      labels, "{:.1f}", width=0.4)
        ax.get_legend().set_loc("upper right")
        ax.set_xlim(-0.6, len(keys) - 0.4)
        ax.set_ylim(0, 1.18 * max(rule + model))
        _promise(ax, len(keys) - 0.37)
        _style(ax, title, "y")
    fig.suptitle("Days on which a position lost more than its limit, in %: the rule does not know the report calendar",
                 x=0.125, y=1.0, ha="left", color=INK, fontsize=13)
    _save(fig, path)


def model_comparison(table, path):
    """Log score and loss of the limits for every model on all markets."""
    t = table.drop(index=list(RULES))
    panels = [(t[LOG_SCORE], "Log score gain over GARCH / t", "{:.0f}")]
    for side in ("long", "short"):
        gain = 100 * (1 - t[f"{side}: FZ0"] / table.loc[RULE, f"{side}: FZ0"])
        panels.append((gain, f"{side.capitalize()}: lower tail loss than the rule, %", "{:.1f}"))
    y = np.arange(len(t))
    colors = [ORANGE if n == MARKET_MODEL else BLUE for n in t.index]
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.6 + 0.5 * len(t)), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (v, title, fmt) in zip(axes, panels):
        ax.barh(y, v, height=0.7, color=colors, edgecolor=SURFACE)
        for k, x in zip(y, v):
            ax.text(max(x, 0), k, " " + fmt.format(x), va="center", fontsize=9, color=INK2)
        ax.axvline(0, color=INK2, linewidth=0.8)
        ax.set_xlim(min(0, v.min() * 1.15), v.max() * 1.18)
        _style(ax, title, "x")
    axes[0].set_yticks(y, t.index)
    axes[0].invert_yaxis()
    _save(fig, path)
