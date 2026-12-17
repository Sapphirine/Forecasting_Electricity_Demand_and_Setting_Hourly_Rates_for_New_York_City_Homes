"""Display matched NYC grid accuracy and the financial value of buying the forecast."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/purchase_contest"


def main():
    demand = pd.read_csv(OUT / "forecast_scores.csv")
    comparisons = (
        pd.read_csv(OUT / "combined_comparisons.csv")
        .query("comparator == 'incumbent'")
        .sort_values("year")
    )
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(5.3, 4.2),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [1.6, 1]},
    )
    ax, market = axes
    colors = ["#6d7375", "#ac5237", "#2f83a0", "#175747"]
    for (model, label), color, marker in zip(
        [
            ("incumbent", "Previous regression"),
            ("local_champion", "Local blend"),
            ("operator_only", "NYISO"),
            ("combined", "Local + NYISO"),
        ],
        colors,
        ["x", "s", "^", "o"],
    ):
        score = demand[demand.model == model].sort_values("year")
        ax.plot(
            score.year,
            score.mae_mw,
            color=color,
            label=label,
            marker=marker,
            linewidth=1.7,
            markersize=4,
        )
    ax.set_ylabel("Hourly MAE (MW)")
    ax.legend(ncol=2, loc="lower left", fontsize=8, frameon=False)
    ax.set_ylim(43, 310)
    for pane in axes:
        pane.spines[["top", "right"]].set_visible(False)
        pane.grid(axis="y", color="#d7ddda", linewidth=0.55)
        pane.set_axisbelow(True)
    market.axhline(0, color="#6d7375", linewidth=1)
    x = comparisons.year.values
    y = comparisons.saving_usd_per_mwh.values
    bounds = np.vstack(
        [y - comparisons.saving_ci_low.values, comparisons.saving_ci_high.values - y]
    )
    market.errorbar(x, y, yerr=bounds, fmt="o", color="#175747", capsize=4, ms=4)
    market.set_ylabel("Buying-cost saving\n($/MWh)")
    market.set_xticks(x, ["2022", "2023", "2024", "2025", "Jan–Oct\n2026"])
    fig.savefig(OUT / "accuracy_and_value.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
