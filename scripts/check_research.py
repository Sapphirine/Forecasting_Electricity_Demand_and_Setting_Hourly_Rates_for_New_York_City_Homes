"""Reconcile published station, monthly residential and cooling comparisons with their sources."""

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def check_stations():
    pts = pd.read_parquet(OUT / "stations/predictions.parquet")
    reported = pd.read_csv(OUT / "stations/point_scores.csv").set_index("model")
    validation = pd.read_csv(OUT / "stations/validation.csv")
    assert len(pts) == 4417 and pts.index.is_unique
    assert (
        validation.loc[validation.mae.idxmin(), "lga_weight"]
        == json.loads((OUT / "stations/design.json").read_text())["selected_lga_weight"]
    )
    for name in reported.index:
        np.testing.assert_allclose(
            (pts[name] - pts.actual_kwh).abs().mean(), reported.at[name, "mae_kwh"]
        )
    qs = pd.read_parquet(OUT / "stations/quantiles.parquet")
    assert (qs.last_residual_end_utc <= qs.decision_utc).all()
    assert not qs.duplicated(["timestamp_utc", "level", "model"]).any()
    qs = qs.sort_values(["model", "timestamp_utc", "level"])
    assert qs.groupby(["timestamp_utc", "model"]).size().eq(5).all()
    assert (
        qs.groupby(["timestamp_utc", "model"])
        .forecast_kwh.diff()
        .dropna()
        .ge(-1e-9)
        .all()
    )
    np.testing.assert_allclose(pts.actual_kwh.loc[qs.timestamp_utc], qs.actual_kwh)
    err = qs.actual_kwh - qs.forecast_kwh
    loss = err * (qs.level - (err < 0).astype(float))
    np.testing.assert_allclose(qs.pinball_kwh, loss)
    actual = loss.groupby([qs.model, qs.level]).mean()
    reference = pd.read_csv(OUT / "stations/quantile_scores.csv").set_index(
        ["model", "level"]
    )
    assert reference.hours.eq(4057).all() and actual.index.equals(reference.index)
    np.testing.assert_allclose(actual, reference.mean_pinball_kwh)


def check_registry():
    raw = pd.read_parquet(ROOT / "data/registry/reported.parquet")
    valid = raw[(raw.mwh >= 0) & (raw.accounts > 0)]
    assert not valid.duplicated(["year", "month", "zip_code"]).any()
    pred = pd.read_parquet(OUT / "registry/predictions.parquet")
    assert pred.year.isin([2024, 2025]).all() and len(pred) == 4146
    target = valid.merge(
        pred,
        on=["year", "month", "zip_code"],
        validate="one_to_one",
        suffixes=("_from_source", ""),
    )
    assert len(target) == len(pred)
    np.testing.assert_allclose(
        target.kwh_per_account,
        1000 * target.mwh_from_source / target.accounts_from_source,
    )
    fitted = valid[valid.year.between(2016, 2019)].copy()
    fitted["days"] = pd.to_datetime(
        dict(year=fitted.year, month=fitted.month, day=1)
    ).dt.days_in_month
    fitted["rate"] = fitted.mwh * 1000 / (fitted.accounts * fitted.days)
    check = pred.merge(
        fitted.groupby(["zip_code", "month"]).rate.mean().rename("mean_daily"),
        on=["zip_code", "month"],
    )
    check = check.merge(
        fitted[fitted.year.eq(2019)]
        .set_index(["zip_code", "month"])
        .rate.rename("last_year_daily"),
        on=["zip_code", "month"],
    )
    assert len(check) == len(pred)
    np.testing.assert_allclose(
        check.seasonal_prediction, check.mean_daily * check.date.dt.days_in_month
    )
    np.testing.assert_allclose(
        check.latest_year_naive, check.last_year_daily * check.date.dt.days_in_month
    )
    scores = pd.read_csv(OUT / "registry/metrics.csv", dtype={"year": str})
    for r in scores.itertuples():
        rows = pred if r.year == "combined" else pred[pred.year.eq(int(r.year))]
        e = (rows[r.model] - rows.kwh_per_account).abs()
        np.testing.assert_allclose(
            [e.mean(), np.average(e, weights=rows.accounts)],
            [r.mae_kwh_account, r.account_weighted_mae],
        )


def check_thermal():
    flat = pd.read_parquet(OUT / "policy/hourly.parquet").query(
        "forecast=='weather' and policy=='flat' and response=='standard'"
    )
    top = flat.nlargest(45, "actual_kwh").set_index("timestamp_utc")
    audit = pd.read_csv(
        OUT / "thermal/highest_hours.csv", parse_dates=["timestamp_utc"]
    ).set_index("timestamp_utc")
    assert top.index.equals(audit.index)
    cooling = pd.read_parquet(ROOT / "data/thermal/portfolio_cooling.parquet")
    np.testing.assert_allclose(cooling.loc[top.index, "cooling_kwh"], audit.cooling_kwh)
    result = pd.read_csv(OUT / "thermal/exposure.csv").set_index("hours_group")
    np.testing.assert_allclose(
        audit.cooling_kwh.sum() / top.actual_kwh.sum(),
        result.loc["top_one_percent", "cooling_share"],
    )


if __name__ == "__main__":
    check_stations()
    check_registry()
    check_thermal()
    print(
        "Reconciled station weights, 121,710 probabilistic forecasts, 4,146 residential ZIP-months, and coincident cooling exposure."
    )
