"""Render publication-size vector figures from recomputed exhibits."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
figdir = base.parent / "manuscript/figures"
res = base / "results"
navy = "#153653"
teal = "#00736b"
rust = "#ae4417"
gray = "#465668"
grid = "#d9dfe4"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 8.9,
        "axes.titleweight": "bold",
        "axes.labelcolor": navy,
        "xtick.color": gray,
        "ytick.color": gray,
        "text.color": navy,
        "pdf.fonttype": 42,
        "axes.edgecolor": grid,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
    }
)


def save(fig, n):
    fig.savefig(
        figdir / (n + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.035,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def decor(ax):
    ax.grid(True, axis="y", linewidth=0.55, color=grid, zorder=-2)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=3.2)


def scale():
    df = pd.read_csv(res / "scales.csv").query("rule=='selected'")
    a = df.query("method=='direct'")
    b = df.query("method=='sum'")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.18))
    fig.subplots_adjust(wspace=0.22, left=0.065, right=0.99, bottom=0.22, top=0.8)
    pos = np.arange(6)
    for ax, metric, ttl in zip(
        axes,
        ["gain_change", "value_change"],
        [
            "(a)   Change in error reduction (pp)",
            "(b)   Single-price savings change ($/MWh)",
        ],
    ):
        decor(ax)
        ax.axhline(0, color=gray, lw=0.75)
        ax.set_title(ttl, loc="left", pad=6)
        ax.set_xticks(pos, a["size"].astype(str))
        ax.set_xlabel("Apartments per portfolio", labelpad=3)
        ax.set_xlim(-0.25, 5.3)
        for z, color, marker, offset, ls, label in [
            (b, rust, "s", 0.07, "--", "Sum of group forecasts"),
            (a, teal, "o", -0.07, "-", "Direct forecast"),
        ]:
            y = z[metric].values
            bounds = [
                np.maximum(0, y - z[metric + "_lo"].values),
                np.maximum(0, z[metric + "_hi"].values - y),
            ]
            ax.errorbar(
                pos + offset,
                y,
                yerr=bounds,
                fmt=marker + ls,
                color=color,
                ms=4.3,
                lw=1.3,
                elinewidth=0.85,
                capsize=2,
                capthick=0.8,
                markeredgecolor="white",
                markeredgewidth=0.4,
                label=label,
            )
    axes[0].set_yticks([0, 0.5, 1, 1.5, 2])
    axes[0].set_ylim(-0.1, 2.32)
    axes[1].set_yticks([-0.12, -0.06, 0, 0.06, 0.12])
    axes[1].set_ylim(-0.14, 0.14)
    h, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.105),
        ncol=2,
        frameon=False,
        handlelength=2.6,
        columnspacing=2.6,
    )
    save(fig, "scale")


def tail():
    d = pd.read_csv(res / "daily.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(3.4, 1.95))
    decor(ax)
    x = np.arange(365)
    for col, c, label in [
        ("gain_mwh", teal, "Error reduction"),
        ("saving_usd", rust, "Savings"),
    ]:
        y = d[col].cumsum() / d[col].sum() * 100
        ax.plot(
            x, y, color=c, lw=1.5, label=label, ls="-" if c == teal else (0, (4, 1.3))
        )
    ix = np.where(d.hours == 0)[0]
    for i in ix:
        ax.axvspan(i - 0.5, i + 0.5, color="#dde3e7", lw=0, zorder=-3)
    ax.set_xlim(0, 364)
    ax.set_ylim(-26, 112)
    ax.set_yticks([-25, 0, 25, 50, 75, 100], ["−25", "0", "25", "50", "75", "100%"])
    ax.set_xticks([0, 90, 181, 273, 334], ["Jan", "Apr", "Jul", "Oct", "Dec"])
    ax.annotate(
        "Dec 23–24",
        xy=(357, 81),
        xytext=(212, 19),
        fontsize=7.4,
        color=rust,
        arrowprops=dict(arrowstyle="->", color=rust, linewidth=0.75),
    )
    ax.legend(
        loc="upper left",
        fontsize=7.7,
        handlelength=1.7,
        borderpad=0.25,
        frameon=True,
        facecolor="white",
        edgecolor="white",
        framealpha=0.93,
    )
    save(fig, "calendar")


def system():
    fig, ax = plt.subplots(figsize=(7.05, 2.17))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 7.05)
    ax.set_ylim(-0.29, 1.88)
    ax.axis("off")
    col = [0.02, 1.82, 3.62, 5.42]

    def box(x, y, title, body, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                1.595,
                0.692,
                boxstyle="round,pad=0.012,rounding_size=0.037",
                facecolor=color + "09",
                edgecolor=color + "87",
                lw=0.67,
            )
        )
        ax.text(
            x + 0.074,
            y + 0.541,
            title,
            weight="bold",
            color=color,
            fontsize=8.35,
            va="center",
        )
        ax.text(x + 0.074, y + 0.263, body, fontsize=7.8, va="center", linespacing=1.35)

    for y, c, label, bxs in [
        (
            1.015,
            teal,
            "MEASURED DEMAND   /   MANHATTAN",
            [
                ("Screen registers", "26 groups and total\nFour quarters per hour"),
                ("Fit by portfolio", "History ± issued MOS\nOrders at 04:00 on D−1"),
                ("Hold load fixed", "Separate, summed and\ndirect orders by hour"),
                ("Reprice orders", "Hourly spreads and errors\nResample daily totals"),
            ],
        ),
        (
            0.02,
            navy,
            "SIMULATED RESPONSE   /   NEW YORK CITY",
            [
                ("Separate end uses", "100 dwelling profiles\nWet appliances eligible"),
                ("Buy baseline load", "Weekly model updates\nOrders at 04:00 on D−1"),
                ("Post rates at 16:00", "Hold the order fixed\nReschedule appliances"),
                (
                    "Settle and reconcile",
                    "Hourly cost, monthly cap\nSQLite restart test",
                ),
            ],
        ),
    ]:
        ax.text(0.02, y + 0.763, label, weight="bold", color=c, fontsize=7.7)
        for i, (x, (title, body)) in enumerate(zip(col, bxs)):
            box(x, y, title, body, c)
            if i:
                ax.annotate(
                    "",
                    xy=(x - 0.017, y + 0.345),
                    xytext=(x - 0.19, y + 0.345),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=c,
                        linewidth=0.82,
                        shrinkA=0,
                        shrinkB=0,
                        mutation_scale=7,
                    ),
                )
    ax.text(0.02, -0.206, "LOCAL BENCHMARK", weight="bold", color=navy, fontsize=7.7)
    ax.text(
        1.42,
        -0.206,
        "112.6 million household-hours   →   12 monthly partitions   →   hourly energy totals",
        fontsize=7.8,
    )
    save(fig, "replay")


if __name__ == "__main__":
    scale()
    tail()
    system()
