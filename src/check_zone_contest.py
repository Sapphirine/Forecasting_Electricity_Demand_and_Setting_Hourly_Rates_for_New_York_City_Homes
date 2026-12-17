"""Independently check the load contest's decision clocks, selection, errors and cash flows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import TZ
from .weather_forecast import cutoff_for_date
from .zone_contest import (
    DATA,
    FOLDS,
    MODELS,
    OUT,
    calibrate_recent,
    digest,
    read_path,
    spec_digest,
)
from .zone_contest_features import prepare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--context", type=Path, default=DATA / "context.parquet")
    p.add_argument(
        "--observations", type=Path, default=DATA / "asof_observations.parquet"
    )
    a = p.parse_args()
    ctx = read_path(a.context, a.observations)
    lock = json.loads((a.output / "selection.json").read_text())
    assert (
        lock["development_digest"] == digest(ctx)
        and lock["code_digest"] == spec_digest()
    )
    dev = pd.read_parquet(a.output / "validation_predictions.parquet").set_index(
        "timestamp_utc"
    )
    hold = pd.read_parquet(a.output / "predictions.parquet").set_index("timestamp_utc")
    assert (
        sorted(dev.test_year.unique()) == FOLDS
        and len(hold) > 35064
        and (hold.training_end_utc <= hold.decision_utc).all()
    )
    assert (
        len(hold.training_end_utc.unique()) == 1
        and hold.training_end_utc.max().year == 2021
    )
    assert not hold.index.has_duplicates and set(hold.index) == set(
        ctx.index[ctx.index.tz_convert(TZ).year >= 2022]
    )
    np.testing.assert_array_equal(
        hold.zone_load_mw, ctx.loc[hold.index, "zone_load_mw"]
    )
    dev_abs = (
        dev[MODELS].sub(dev.zone_load_mw, axis=0).abs().groupby(dev.test_year).mean()
    )
    assert dev_abs.mean().idxmin() == lock["champion"]
    assert hold[lock["champion"]].equals(hold.champion)
    source_root = Path(__file__).resolve().parents[1]
    previous = (
        pd.read_parquet(source_root / "outputs/multiyear/predictions.parquet")
        .query("study=='zone_j'")
        .set_index("timestamp_utc")
    )
    np.testing.assert_allclose(
        hold.loc[previous.index, "baseline_weather"],
        previous.weather,
        atol=0.000001,
        rtol=1e-10,
    )
    summary = pd.read_csv(a.output / "metrics.csv").set_index(["year", "model"])
    ci = pd.read_csv(a.output / "paired_intervals.csv").set_index("year")
    for year, g in hold.groupby("test_year"):
        for col in [*MODELS, "champion"]:
            r = summary.loc[year, col]
            np.testing.assert_allclose(r.mae_mw, (g[col] - g.zone_load_mw).abs().mean())
            usd = (
                g[col] * g.da_usd_mwh + (g.zone_load_mw - g[col]) * g.rt_usd_mwh
            ).sum()
            np.testing.assert_allclose(r.cost_usd_per_mwh, usd / g.zone_load_mw.sum())
        base, chosen = (summary.loc[year, c] for c in ["baseline_weather", "champion"])
        np.testing.assert_allclose(
            base.mae_mw - chosen.mae_mw, ci.at[year, "mae_gain_mw"]
        )
        np.testing.assert_allclose(
            base.cost_usd_per_mwh - chosen.cost_usd_per_mwh,
            ci.at[year, "cost_saving_usd_per_mwh"],
        )
    # Replace every load and as-yet-unissued weather record after posted cutoffs on DST changes and a normal day.
    for date in ["2022-03-13", "2022-11-06", "2022-07-16"]:
        cutoff = cutoff_for_date(pd.Timestamp(date).date())
        lo = cutoff - pd.Timedelta(days=40)
        hi = cutoff + pd.Timedelta(days=3)
        sample = ctx.loc[lo:hi].copy()
        modified = sample.copy()
        modified.loc[
            modified.index + pd.Timedelta(hours=1) > cutoff, "zone_load_mw"
        ] += 12000
        # Contemporaneous delivery values of forecasts issued by the cutoff remain legitimate.
        future = modified.decision_utc > cutoff
        for col in [c for c in sample if c.endswith(("_c", "_kt", "_fraction"))]:
            modified.loc[future, col] += 50
        score_day = sample.index.tz_convert(TZ).strftime("%Y-%m-%d") == date
        initial = prepare(sample)
        changed = prepare(modified)
        for arm in initial[0]:
            pd.testing.assert_frame_equal(
                initial[0][arm].loc[score_day], changed[0][arm].loc[score_day]
            )
        pd.testing.assert_series_equal(initial[1][score_day], changed[1][score_day])
        selection = hold.loc[sample.index.intersection(hold.index)].copy()
        alt = selection.copy()
        alt.loc[alt.index + pd.Timedelta(hours=1) > cutoff, "zone_load_mw"] += 12000
        current = selection.index.tz_convert(TZ).strftime("%Y-%m-%d") == date
        for col in ("ensemble_50", "observed_ensemble"):
            pd.testing.assert_series_equal(
                calibrate_recent(selection, col)[current],
                calibrate_recent(alt, col)[current],
            )
    print(
        f"Checked {len(dev):,} development predictions per candidate, {len(hold):,} evaluations per model, frozen fit, prior baseline, cash flows, and future mutation invariance."
    )


if __name__ == "__main__":
    main()
