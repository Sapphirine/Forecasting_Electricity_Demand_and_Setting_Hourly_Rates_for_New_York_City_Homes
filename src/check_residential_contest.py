"""Independently verify residential selection, cohort disjointness, clocks and paired savings."""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .residential_contest import (
    CANDIDATES,
    DATA,
    DEPLOYABLE,
    OUT,
    ROOT,
    TZ,
    build_period,
    inputs,
)


def main(folder):
    p = pd.read_parquet(folder / "predictions.parquet")
    v = pd.read_parquet(folder / "validation_predictions.parquet")
    chosen = json.loads((folder / "selection.json").read_text())
    metrics = pd.read_csv(folder / "metrics.csv")
    ci = pd.read_csv(folder / "paired_intervals.csv").set_index("study")
    for frame in (p, v):
        assert not frame.duplicated(["study", "timestamp_utc"]).any()
        assert (frame.fit_last_label_end_utc <= frame.decision_utc).all()
        for c in ["cycle_utc", "jfk_cycle_utc"]:
            assert ((frame[c] + pd.Timedelta(hours=6)) <= frame.decision_utc).all()
    learned = {
        s: g[DEPLOYABLE].sub(g.actual_kwh, axis=0).abs().mean().idxmin()
        for s, g in v.groupby("study")
    }
    assert "new250" not in learned
    learned["new250"] = learned["paired250"]
    assert learned == chosen
    n2018 = 0
    for study, g in p.groupby("study"):
        source = inputs(study)
        expected = source.actual.loc[g.timestamp_utc]
        np.testing.assert_allclose(expected.to_numpy(), g.actual_kwh)
        np.testing.assert_array_equal(g[chosen[study]], g.selected_kwh)
        assert (g.selected_kwh >= 0).all()
        if study in ("paired250", "new250"):
            assert len(g) == 8592 and g.fit_last_label_end_utc.dt.year.eq(2012).all()
            if study == "paired250":
                saved = (
                    pd.read_parquet(ROOT / "outputs/multiyear/predictions.parquet")
                    .query("study=='paired_homes'")
                    .set_index("timestamp_utc")
                    .weather
                )
            else:
                saved = None
        else:
            assert len(g) == 4417 and g.fit_last_label_end_utc.nunique() == 27
            path = (
                "outputs/forecast/predictions.parquet"
                if study == "primary100"
                else "outputs/citywide/refitted_predictions.parquet"
            )
            saved = (
                pd.read_parquet(ROOT / path).set_index("timestamp_utc").ridge_weather
            )
        if saved is not None:
            np.testing.assert_allclose(
                saved.loc[g.timestamp_utc], g.incumbent, atol=1e-7, rtol=0
            )
        for name in CANDIDATES + ["selected_kwh"]:
            summary = metrics.query(
                "study==@study and stage=='test' and model==@name"
            ).iloc[0]
            err = g[name] - g.actual_kwh
            cost = (
                (g[name] * g.da_usd_mwh + (g.actual_kwh - g[name]) * g.rt_usd_mwh)
                / 1000
            ).sum()
            np.testing.assert_allclose(
                [err.abs().mean(), (err**2).mean() ** 0.5, cost],
                [summary.mae_kwh, summary.rmse_kwh, summary.fixed_load_cost_usd],
            )
        gain = (g.incumbent - g.actual_kwh).abs() - (
            g.selected_kwh - g.actual_kwh
        ).abs()
        cash = (
            (g.incumbent - g.selected_kwh) * (g.da_usd_mwh - g.rt_usd_mwh) / 1000
        ).sum()
        np.testing.assert_allclose(
            [gain.mean(), cash],
            [ci.loc[study].mae_gain_kwh, ci.loc[study].procurement_saving_usd],
        )
        n2018 += len(g)
    metadata = pd.read_csv(DATA / "residential_replication/models.csv")
    old = pd.read_csv(DATA / "multiyear/paired_models.csv")
    sources = pd.read_csv(DATA / "residential_replication/sources.csv")
    assert len(metadata) == metadata.bldg_id.nunique() == 250 and not set(
        metadata.bldg_id
    ).intersection(old.bldg_id)
    assert not sources.duplicated(["year", "bldg_id"]).any() and len(sources) == 500
    for _, m in sources.groupby("year"):
        assert set(m.bldg_id) == set(metadata.bldg_id)
    assert sources.quarter_hour_kwh_sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert sources.version_id.notna().all() and sources.etag.notna().all()
    # Withhold every later observation and corrupt later-issued forecasts. All features of
    # the target delivery day must survive, including during the 23- and 25-hour DST days.
    f = inputs("primary100")
    x, anchor = build_period(f, False, strict_cutoff=False)
    for date in ["2018-03-11", "2018-07-11", "2018-11-04"]:
        day = f.index.tz_convert(TZ).strftime("%Y-%m-%d") == date
        cut = f.loc[day, "decision_utc"].iloc[0]
        changed = f.copy()
        later_observed = changed.index + pd.Timedelta(hours=1) > cut
        changed.loc[later_observed, ["actual", "temp_c"]] += 1234567
        for cycle, fields in [
            ("cycle_utc", ["forecast_temp_c", "forecast_dewpoint_c", "lga_wind_kt", "lga_cloud_fraction"]),
            ("jfk_cycle_utc", ["jfk_temp_c", "jfk_dewpoint_c", "jfk_wind_kt", "jfk_cloud_fraction"]),
        ]:
            later_vintage = changed[cycle] + pd.Timedelta(hours=6) > cut
            changed.loc[later_vintage, fields] += 9999
        alt, a = build_period(changed, False, strict_cutoff=False)
        np.testing.assert_equal(a[day].to_numpy(), anchor[day].to_numpy())
        for name, frame in x.items():
            pd.testing.assert_frame_equal(frame.loc[day], alt[name].loc[day])
    print(
        f"Checked {n2018:,} paired residential forecast rows, nine candidate columns, four deployment decisions, clocks, scores and cash flows."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    main(parser.parse_args().output)
