"""Figures of the notebooks."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIGURES, RESULTS = ROOT / "reports" / "figures", ROOT / "reports" / "results"
INK, BLUE, ORANGE, GREY = "#27304F", "#4C5FD5", "#D96C2C", "#9AA1B5"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GREY, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlesize": 12, "legend.frameon": False,
})


def dollars(v: float) -> str:
    return f"{'−' if v < 0 else ''}${abs(v):,.0f}".replace(",", "'")


def _dollar_axis(axis):
    axis.set_major_formatter(lambda v, _: dollars(v))


def save(fig, name: str):
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    return fig


def intervals(t: pd.DataFrame, title: str, name: str, colours=None, xlabel="Effect in US dollars", ax=None, clip=None):
    """Horizontal estimates with intervals. `t` has the columns value, low and high."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(9, 1.2 + 0.62 * len(t)))
    colours = list(colours or [BLUE] * len(t))
    for i, (row, c) in enumerate(zip(list(t.itertuples())[::-1], colours[::-1])):
        low, high = (row.low, row.high) if clip is None else np.clip([row.low, row.high], *clip)
        ax.plot([low, high], [i, i], color=c, lw=2.5, alpha=0.5)
        ax.plot(row.value, i, "o", color=c, ms=8)
        ax.annotate(dollars(row.value), (row.value, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10)
    ax.axvline(0, color=GREY, lw=1, ls="--")
    ax.set_yticks(range(len(t)), list(t.index)[::-1])
    ax.set(ylim=(-0.6, len(t) - 0.3), xlabel=xlabel, title=title)
    _dollar_axis(ax.xaxis)
    return save(fig, name) if own else None


def balance(before: pd.Series, after: pd.Series):
    order = before.abs().sort_values().index
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.scatter(before[order], range(len(order)), color=ORANGE, s=60, label="Raw")
    ax.scatter(after[order], range(len(order)), color=BLUE, s=60, label="Weighted")
    ax.axvline(0, color=GREY, lw=1)
    for x in (-0.1, 0.1):
        ax.axvline(x, color=GREY, lw=1, ls=":")
    ax.set_yticks(range(len(order)), order)
    ax.set(xlabel="Standardised difference, offered minus not offered", title="The offer goes to households that differ, mainly in income")
    ax.legend(loc="lower right")
    return save(fig, "balance")


def overlap(e: np.ndarray, d):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bins = np.linspace(0, 1, 41)
    d = np.asarray(d)
    ax.hist(e[d == 0], bins, color=ORANGE, alpha=0.6, label="Not offered")
    ax.hist(e[d == 1], bins, color=BLUE, alpha=0.6, label="Offered")
    ax.set(xlabel="Predicted probability of an offer", ylabel="Households", title="Both groups exist over the whole range")
    ax.legend()
    return save(fig, "overlap")


def sensitivity(value: float, contour, benchmark: tuple, label: str):
    """Contour of the estimate for a hidden confounder of a given strength."""
    grid = np.linspace(0, 0.25, 51)
    a, b = np.meshgrid(grid, grid)
    z = contour(a, b)
    fig, ax = plt.subplots(figsize=(6.6, 5))
    lines = ax.contour(a, b, z, levels=[-10000, -5000, 0, 2500, 5000, 7500], colors=[GREY, GREY, ORANGE, BLUE, BLUE, BLUE],
                       linewidths=[1, 1, 2.5, 1, 1, 1])
    ax.clabel(lines, fmt=lambda v: dollars(v), fontsize=9)
    ax.plot(*benchmark, "D", color=INK, ms=8)
    ax.annotate(label, benchmark, xytext=(8, 6), textcoords="offset points")
    ax.set(xlabel="Share of the offer explained by the hidden factor", ylabel="Share of wealth explained by the hidden factor",
           title=f"Worst case for the estimate of {dollars(value)}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda v, _: f"{v:.0%}")
    return save(fig, "sensitivity")


def quantiles(t: pd.DataFrame, average: float):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(t.index, t.low, t.high, color=BLUE, alpha=0.2, lw=0)
    ax.plot(t.index, t.value, "o-", color=BLUE)
    ax.axhline(average, color=ORANGE, ls="--")
    ax.annotate(f"average {dollars(average)}", (t.index[0], average), xytext=(0, 5), textcoords="offset points", color=ORANGE)
    ax.set(xlabel="Quantile of net financial assets", ylabel="Effect of the offer", title="Most of the gain appears in the upper half of the distribution")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    _dollar_axis(ax.yaxis)
    return save(fig, "quantile_effects")


def quarter_effects(tables: dict, average: float):
    fig, axes = plt.subplots(1, len(tables), figsize=(5 * len(tables), 4), sharey=True)
    for ax, (name, t), c in zip(axes, tables.items(), [BLUE, ORANGE]):
        t = t.drop("difference")
        ax.errorbar(range(1, 5), t.value, yerr=[t.value - t.low, t.high - t.value], fmt="o", color=c, ms=8, lw=2)
        ax.axhline(average, color=GREY, ls="--", lw=1)
        ax.axhline(0, color=GREY, lw=1)
        ax.set(xlabel="Quarter of households, 1 = ranked first", title=name, xticks=range(1, 5))
    _dollar_axis(axes[0].yaxis)
    axes[0].set_ylabel("Effect of the offer")
    return save(fig, "who_gains")


def individual(effect: np.ndarray, group: dict, shown: int = 80, seed: int = 1):
    """Intervals for single households next to the interval for the average."""
    pick = np.random.default_rng(seed).choice(len(effect), shown, replace=False)
    e = effect[pick]
    e = e[np.argsort(e[:, 1] - e[:, 0])]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.vlines(range(shown), e[:, 0], e[:, 1], color=BLUE, alpha=0.5, lw=2)
    ax.axhspan(group["low"], group["high"], color=ORANGE, alpha=0.7, lw=0)
    ax.axhline(0, color=INK, lw=1)
    ax.annotate("95% interval of the average effect", (1, group["high"]), xytext=(0, 8), textcoords="offset points",
                color=ORANGE, bbox={"fc": "white", "ec": "none", "pad": 2})
    ax.set_yscale("symlog", linthresh=10_000)
    ax.set_yticks([-1e6, -1e5, -1e4, 0, 1e4, 1e5, 1e6])
    _dollar_axis(ax.yaxis)
    ax.set(xlabel=f"{shown} random households", ylabel="Effect of the offer", xticks=[],
           title="Certain on average, uncertain for each household")
    return save(fig, "individual_effects")
