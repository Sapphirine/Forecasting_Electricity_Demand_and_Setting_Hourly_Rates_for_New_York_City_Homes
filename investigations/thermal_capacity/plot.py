"""Plot the matched heat pump tariff stress test from its saved results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
INK = "#102a41"
COOL = "#065e9e"
AMBER = "#9b4f0b"
GRAY = "#667889"


def main():
    outcomes = pd.read_csv(RESULTS / "summary.csv")
    arms = outcomes.query(
        "scenario=='upgrade12' and case=='backup' and group=='eligible' and wet=='delay'"
    ).set_index("price", verify_integrity=True)
    intervals = pd.read_csv(RESULTS / "intervals.csv")
    intervals = intervals.query("family=='cut_kw' and block_days==28").set_index(
        "contrast", verify_integrity=True
    )
    own = intervals.loc["upgrade12_own"]
    transferred = intervals.loc["upgrade12_transfer"]
    contrast = intervals.loc["upgrade12_transfer_minus_own"]

    labels = ["Flat rates", "Heat pump rates", "Cooling rates"]
    colors = [GRAY, COOL, AMBER]
    fig, (change, maximum) = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.patch.set_facecolor("#f4f7fa")
    fig.subplots_adjust(left=0.16, right=0.97, top=0.70, bottom=0.26, wspace=0.54)
    fig.text(
        0.065,
        0.92,
        "Hourly rates can lower daily peaks and raise the seasonal maximum",
        color=INK,
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.065,
        0.855,
        "Fixed orders and published ratings · 11,230 of 12,854 homes controlled · July–December 2018",
        color=INK,
        fontsize=9.6,
    )

    for ax, xlabel, title in (
        (change, "Reduction from flat (kW)", "Mean daily peak relief"),
        (maximum, "Portfolio demand (MW)", "Six-month maximum"),
    ):
        ax.set_facecolor("white")
        ax.set_title(
            title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=12
        )
        ax.set_yticks([2, 1, 0], labels=labels)
        ax.set_xlabel(xlabel, color=INK, labelpad=9)
        ax.tick_params(colors=INK, length=0, labelsize=9, pad=5)
        ax.grid(axis="x", color="#d7e0e8")
        ax.set_axisbelow(True)
        ax.set_ylim(-0.46, 2.46)
        for spine in ax.spines.values():
            spine.set_visible(False)

    change.scatter([0], [2], color=GRAY, zorder=3)
    for y, item, color in [(1, own, COOL), (0, transferred, AMBER)]:
        mean, lo, hi = item["mean"], item.lo, item.hi
        change.errorbar(
            mean,
            y,
            xerr=[[mean - lo], [hi - mean]],
            fmt="o",
            color=color,
            capsize=4,
            linewidth=1.6,
            zorder=3,
        )
        change.annotate(
            f"{mean:.0f}",
            (mean, y),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=color,
            fontsize=9,
            fontweight="bold",
        )
    change.set_xlim(-30, 470)
    change.set_xticks([0, 100, 200, 300, 400])

    baseline = arms.at["own", "flat_peak_kw"] / 1000
    peaks = [
        baseline,
        arms.at["own", "hourly_peak_kw"] / 1000,
        arms.at["cross", "hourly_peak_kw"] / 1000,
    ]
    maximum.axvline(baseline, color=GRAY, linestyle=":", linewidth=1.2)
    for y, peak, color in zip([2, 1, 0], peaks, colors, strict=True):
        maximum.scatter([peak], [y], color=color, zorder=3)
        maximum.annotate(
            f"{peak:.2f}",
            (peak, y),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=color,
            fontsize=9,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.3},
        )
    maximum.set_xlim(27.15, 29.8)
    maximum.set_xticks([27.5, 28, 28.5, 29, 29.5])

    fig.text(
        0.065,
        0.115,
        f"The paired change in mean relief is {contrast['mean']:+.0f} kW "
        f"(95% 28-day block interval {contrast.lo:.0f} to {contrast.hi:.0f} kW).",
        color=INK,
        fontsize=9,
    )
    fig.text(
        0.065,
        0.068,
        "The maximum under the transferred cooling rates occurs at 05:00 on November 23. "
        "Rates are replayed unchanged.",
        color=INK,
        fontsize=9,
    )
    fig.savefig(HERE / "transfer.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
