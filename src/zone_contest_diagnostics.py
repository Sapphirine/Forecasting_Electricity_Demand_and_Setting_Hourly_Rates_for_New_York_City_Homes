"""Measure the effect of thermal inputs, nonlinear fitting, blending and recent-error correction."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import TZ
from .zone_contest import OUT, calibrate_recent, comparison


def check_components(g, period, reset):
    components = []
    for arm in (
        "baseline_weather",
        "history_hourly",
        "weather_hourly",
        "enriched_hourly",
        "observed_hourly",
        "boosted_history",
        "boosted_weather",
        "boosted_enriched",
        "deeper_enriched",
        "boosted_observed",
        "ensemble_50",
        "observed_ensemble",
    ):
        if reset:
            corrected = pd.concat(
                [calibrate_recent(part, arm) for _, part in g.groupby("test_year")]
            )
        else:
            corrected = calibrate_recent(g, arm)
        for year, part in g.groupby("test_year"):
            actual = part.zone_load_mw
            fresh = corrected.loc[part.index]
            components.append(
                dict(
                    period=period,
                    year=year,
                    model=arm,
                    hours=len(part),
                    uncorrected_mae_mw=(part[arm] - actual).abs().mean(),
                    corrected_mae_mw=(fresh - actual).abs().mean(),
                )
            )
    return components


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    args = p.parse_args()
    dev = pd.read_parquet(args.output / "validation_predictions.parquet").set_index(
        "timestamp_utc"
    )
    test = pd.read_parquet(args.output / "predictions.parquet").set_index(
        "timestamp_utc"
    )
    components = check_components(dev, "validation", True) + check_components(
        test, "evaluation", False
    )
    pd.DataFrame(components).to_csv(args.output / "component_checks.csv", index=False)
    contrasts = []
    for name in [
        "baseline_weather",
        "weather_hourly",
        "observed_hourly",
        "boosted_observed",
        "ensemble_50",
    ]:
        matched = test.copy()
        matched["baseline_weather"] = calibrate_recent(test, name)
        contrasts.append(comparison(matched).assign(corrected_comparator=name))
    pd.concat(contrasts, ignore_index=True).to_csv(
        args.output / "component_intervals.csv", index=False
    )
    strat = []
    for year, group in test.groupby("test_year"):
        month = group.index.tz_convert(TZ).month
        masks = {
            "winter": month.isin([12, 1, 2]),
            "spring": month.isin([3, 4, 5]),
            "summer": month.isin([6, 7, 8]),
            "autumn": month.isin([9, 10, 11]),
            "highest_actual_decile": group.zone_load_mw
            >= group.zone_load_mw.quantile(0.90),
        }
        for label, ix in masks.items():
            g = group.loc[ix]
            if not len(g):
                continue
            for arm in ["baseline_weather", "champion"]:
                err = g[arm] - g.zone_load_mw
                strat.append(
                    dict(
                        year=year,
                        stratum=label,
                        model=arm,
                        hours=len(g),
                        mae_mw=err.abs().mean(),
                        mean_error_mw=err.mean(),
                    )
                )
    pd.DataFrame(strat).to_csv(args.output / "stratified.csv", index=False)
    metrics = pd.read_csv(args.output / "metrics.csv")
    years = sorted(test.test_year.unique())
    fig, panels = plt.subplots(
        1,
        2,
        figsize=(9.2, 3.5),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1, 1.2]},
    )
    for label, text, color in [
        ("baseline_weather", "Previous weather ridge", "#9a5328"),
        ("champion", "Selected blend", "#166d65"),
    ]:
        points = metrics.loc[metrics.model == label].sort_values("year")
        panels[0].plot(
            range(len(years)), points.mae_mw, marker="o", color=color, label=text
        )
    panels[0].set(
        xticks=range(len(years)),
        xticklabels=[str(y) for y in years[:-1]] + [str(years[-1]) + "*"],
        ylabel="Hourly MAE (MW)",
        title="Annual comparisons",
    )
    panels[0].legend(fontsize=8, frameon=False)
    final = pd.DataFrame(components)
    final = final[(final.year == years[-1]) & (final.period == "evaluation")].set_index(
        "model"
    )
    arms = [
        "baseline_weather",
        "boosted_observed",
        "observed_hourly",
        "observed_ensemble",
    ]
    names = ["Previous ridge", "Boosted trees", "Hour-specific ridge", "Equal blend"]
    for i, (arm, name) in enumerate(zip(arms, names)):
        value = final.loc[arm, "corrected_mae_mw"]
        panels[1].barh(
            i, value, color="#166d65" if arm == "observed_ensemble" else "#8ca6ad"
        )
        panels[1].text(value + 2, i, f"{value:.1f}", va="center", fontsize=8)
    panels[1].set(
        yticks=range(len(arms)),
        yticklabels=names,
        xlabel="Hourly MAE (MW)",
        title="2026* with identical error correction",
        xlim=(0, 310),
    )
    panels[1].invert_yaxis()
    for ax in panels:
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Forecasting measured New York City zonal load", fontsize=13)
    fig.text(
        0.02,
        -0.04,
        "* January through October. All fitted coefficients frozen before 2022.",
        fontsize=8,
    )
    fig.savefig(args.output / "yearly_accuracy.png", dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(
        "Checked equal correction rule on each base family and evaluated seasons/peak decile."
    )


if __name__ == "__main__":
    main()
