"""Audit independent weather years, as-of inputs, paired scores and cash flows using portable tables."""

import json

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import DATA, TZ
from .multiyear import OUT, covariates
from .multiyear_sources import INPUT
from .weather_forecast import cutoff_for_date


def main():
    context = pd.read_parquet(INPUT / "context.parquet")
    residential = pd.read_parquet(INPUT / "residential.parquet").set_index("timestamp_utc").residential_kwh
    models = pd.read_csv(INPUT / "paired_models.csv")
    assert len(models) == models.bldg_id.nunique() == 250
    assert set(models["in.vacancy_status"]) == {"Occupied"} and models["in.county"].nunique() == 5
    assert residential.index.is_unique and len(residential) == 17520 and (residential >= 0).all()
    counts = residential.groupby(residential.index.tz_convert(TZ).year).size().to_dict()
    assert counts == {2012: 8760, 2018: 8760}
    local = residential.index.tz_convert(TZ)
    assert (local.strftime("%Y-%m-%d") == "2012-02-29").sum() == 24
    assert (local.strftime("%Y-%m-%d") == "2012-12-31").sum() == 0
    core = pd.read_parquet(DATA / "processed/context.parquet").set_index("timestamp_utc")
    for col in ("zone_load_mw", "da_usd_mwh", "rt_usd_mwh"):
        np.testing.assert_array_equal(context.loc[core.index, col], core[col])
    original_weather = pd.read_parquet(DATA / "weather/day_ahead.parquet").set_index("timestamp_utc")
    for col in ("forecast_temp_c", "forecast_dewpoint_c", "cycle_utc", "decision_utc"):
        np.testing.assert_array_equal(context.loc[original_weather.index, col], original_weather[col])
    assert (context.cycle_utc + pd.Timedelta(hours=6) <= context.decision_utc).all()
    preds = pd.read_parquet(OUT / "predictions.parquet").set_index("timestamp_utc")
    metrics = pd.read_csv(OUT / "metrics.csv").set_index(["study", "year", "model"])
    uncertainty = pd.read_csv(OUT / "paired_daily_uncertainty.csv").set_index(["study", "year"])
    params = json.loads((OUT / "parameters.json").read_text())
    for (study, year), g in preds.groupby(["study", "test_year"]):
        is_homes = study == "paired_homes"
        target = residential if is_homes else context.zone_load_mw
        np.testing.assert_array_equal(target.loc[g.index], g.actual)
        expected = 8592 if is_homes else 8784 if year == 2024 else 8760
        assert len(g) == expected and g.index.is_unique
        for arm in ("history", "weather"):
            latest = pd.Timestamp(params[study][arm]["final_fit_latest_label_utc"])
            assert latest <= g.decision_utc.min()
            assert latest.year == (2012 if is_homes else 2021)
        for arm in ("weekly_naive", "history", "weather"):
            row = metrics.loc[(study, year, arm)]
            observed = abs(g.actual - g[arm]).mean()
            np.testing.assert_allclose(row.mae, observed)
            np.testing.assert_allclose(
                row.mae_skill_vs_naive, 1 - observed / abs(g.actual - g.weekly_naive).mean()
            )
            # Alternate expression: realized load at RT plus contracted MWh times the DA–RT spread.
            cost = (g.actual * g.rt_usd_mwh + g[arm] * (g.da_usd_mwh - g.rt_usd_mwh)).sum() * (
                0.001 if is_homes else 1.0
            )
            np.testing.assert_allclose(cost, row.procurement_usd)
        paired = uncertainty.loc[study, year]
        np.testing.assert_allclose(
            paired.total_procurement_savings_usd,
            metrics.loc[(study, year, "history"), "procurement_usd"]
            - metrics.loc[(study, year, "weather"), "procurement_usd"],
        )
    # Perturb every future load at the first and both DST boundaries of an untouched test year.
    example = context.loc["2021-12-01":"2023-01-01"].copy().rename(columns={"zone_load_mw": "actual"})
    for d in ["2022-01-01", "2022-03-13", "2022-11-06"]:
        cutoff = cutoff_for_date(pd.Timestamp(d).date())
        altered = example.copy()
        altered.loc[altered.index + pd.Timedelta(hours=1) > cutoff, "actual"] += 100000
        day = example.index.tz_convert(TZ).strftime("%Y-%m-%d") == d
        actual, modified = covariates(example), covariates(altered)
        for arm in ("history", "weather"):
            pd.testing.assert_frame_equal(actual[arm].loc[day], modified[arm].loc[day])
    print(
        "Verified matched building IDs, leap and DST hours, five held-out study-years, independent 2018 source alignment, cutoff invariance and paired procurement."
    )


if __name__ == "__main__":
    main()
