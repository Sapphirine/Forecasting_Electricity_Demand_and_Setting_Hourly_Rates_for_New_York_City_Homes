"""Plot the measured-load test's synthetic purchase savings and paired weekly-block intervals."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    df = (
        pd.read_csv(ROOT / "outputs/multiyear/paired_daily_uncertainty.csv")
        .query("study=='zone_j'")
        .sort_values("year")
    )
    midpoint = df.mean_daily_savings_usd.to_numpy() / 1000
    lo = df.mean_daily_savings_lo.to_numpy() / 1000
    hi = df.mean_daily_savings_hi.to_numpy() / 1000
    fig, ax = plt.subplots(figsize=(4.4, 2.2), layout="constrained")
    positions = np.arange(len(df))
    ax.errorbar(
        midpoint,
        positions,
        xerr=[midpoint - lo, hi - midpoint],
        fmt="o",
        color="#156f65",
        capsize=3,
        elinewidth=1.7,
        ms=5,
    )
    ax.axvline(0, color="#505b61", lw=0.9, ls="--", zorder=0)
    ax.set(
        yticks=positions,
        yticklabels=df.year.astype(str),
        xlabel="Mean purchasing saving (thousand USD per day)",
    )
    ax.invert_yaxis()
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    path = ROOT / "report/figures/yearly_savings.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
