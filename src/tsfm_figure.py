"""Plot point errors and empirical interval coverage from the published CSV tables.

The scale table pools errors across portfolios on common holdout hours. The archived
comparison uses matched coverage after reserving its first 28 delivery days as a seed.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def crossover_and_calibration(output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FixedLocator, PercentFormatter

    output = Path(output)
    source = "multiscale_by_scale.csv"
    full = pd.read_csv(output / source, dtype={"scale": str}).query(
        "period == 'full_holdout'"
    )
    la = full.loc[full.domain == "losalamos"].assign(
        meters=lambda d: d.scale.astype(int)
    )
    coverage = full[full.model == "weather"].set_index(["domain", "scale"])
    labels, raw, aci = [], [], []
    archive = output / "archived_primary100_calibration.csv"
    if archive.exists():
        old = pd.read_csv(archive).set_index("method")
        hours = int(old.loc["raw", "matched_evaluation_hours"])
        labels.append(f"Archived 100 homes\n{hours:,} matched hours")
        raw.append(old.loc["raw", "matched_coverage"])
        aci.append(old.loc["aci", "matched_coverage"])
        source += " and archived_primary100_calibration.csv"
    for key, label in [
        (("residential", "100"), "NYC · 100 homes"),
        (("residential", "12854"), "NYC · 12,854 homes"),
        (("mfred", "390"), "Manhattan · 390 apartments"),
        (("zonej", "region"), "NYISO · Zone J"),
    ]:
        row = coverage.loc[key]
        labels.append(label)
        raw.append(row.weather_raw_coverage)
        aci.append(row.weather_aci_coverage)

    with plt.rc_context(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#29383d",
            "axes.edgecolor": "#869296",
            "xtick.color": "#38494d",
            "ytick.color": "#38494d",
            "savefig.facecolor": "white",
        }
    ):
        fig, (point, interval) = plt.subplots(
            1, 2, figsize=(11.5, 4.35), width_ratios=(1.12, 1)
        )
        fig.subplots_adjust(
            left=0.075, right=0.970, top=0.82, bottom=0.205, wspace=0.65
        )
        point.set_title(
            "Hourly error by portfolio size",
            loc="left",
            fontsize=15,
            fontweight="semibold",
            pad=27,
        )
        point.text(
            0,
            1.035,
            "Los Alamos  ·  7,008 common delivery hours",
            transform=point.transAxes,
            fontsize=10,
            color="#56656a",
        )
        for model, label, color, marker, style in [
            ("baseline", "Weather ridge", "#343f48", "s", "--"),
            ("univariate", "Chronos-2 · univariate", "#ac4e26", "^", ":"),
            ("weather", "Chronos-2 · issued weather", "#006d75", "o", "-"),
        ]:
            series = la[la.model == model].sort_values("meters")
            point.plot(
                series.meters,
                series.mae_per_meter_or_apartment_or_home,
                label=label,
                color=color,
                marker=marker,
                lw=1.8,
                ms=6,
                ls=style,
                mfc="white",
                mew=1.4,
            )
        sizes = sorted(la.meters.unique())
        point.set_xscale("log")
        point.set_xticks(sizes, labels=sizes)
        point.xaxis.set_minor_locator(FixedLocator([]))
        point.set_xlabel("Meters in portfolio")
        point.set_ylabel("Hourly MAE (kWh per meter)")
        point.set_ylim(0, 0.355)
        point.grid(axis="y", color="#dfe5e6", lw=0.7)
        point.legend(
            loc="upper right",
            frameon=False,
            fontsize=9,
            handlelength=2.5,
            borderaxespad=0.1,
        )
        interval.set_title(
            "Coverage of the 80% interval",
            loc="left",
            fontsize=15,
            fontweight="semibold",
            pad=27,
        )
        interval.text(
            0,
            1.035,
            "Same delivery hours for each pair",
            transform=interval.transAxes,
            fontsize=10,
            color="#56656a",
        )
        y = np.arange(len(raw))
        interval.axvline(
            0.8, color="#526064", lw=1.2, ls="--", label="80% target", zorder=1
        )
        interval.hlines(
            y, np.minimum(raw, aci), np.maximum(raw, aci), color="#a0afb0", lw=2
        )
        interval.scatter(
            raw,
            y,
            s=50,
            facecolor="white",
            edgecolor="#343f48",
            lw=1.5,
            label="Raw",
            zorder=3,
        )
        interval.scatter(
            aci, y, s=48, marker="D", color="#006d75", label="Adaptive CQR", zorder=4
        )
        interval.set_yticks(y, labels=labels)
        interval.set_ylim(len(y) - 0.4, -0.65)
        interval.tick_params(axis="y", length=0, pad=8)
        interval.spines["left"].set_visible(False)
        interval.set_xlim(0.75, 0.88)
        interval.set_xticks(np.arange(0.76, 0.881, 0.02))
        interval.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        interval.set_xlabel("Share of observed loads inside interval")
        point.spines["bottom"].set_position(("outward", 3))
        interval.spines["bottom"].set_position(("outward", 3))
        marks, names = interval.get_legend_handles_labels()
        interval.legend(
            [marks[i] for i in (1, 2, 0)],
            [names[i] for i in (1, 2, 0)],
            ncol=3,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.23),
            fontsize=9,
            handlelength=1.1,
            columnspacing=0.9,
            frameon=False,
        )
        path = output / "crossover_and_calibration.png"
        fig.savefig(
            path,
            dpi=170,
            metadata={
                "Title": "Chronos-2 portfolio crossover and calibration",
                "Description": f"Calculated from {source}. Archived raw and adaptive CQR cover the same hours.",
            },
        )
        plt.close(fig)
