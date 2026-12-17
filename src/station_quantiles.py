"""Choose an airport mix on validation and score prospective load quantiles against observations."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .forecast import REFIT_END, TRAIN_END, VALID, TZ, features, model, replay_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stations"
LEVELS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])


def read(path):
    return pd.read_parquet(ROOT / path).set_index("timestamp_utc").sort_index()


def predictive_quantiles(points, actual, cutoff):
    local = points.index.tz_convert(TZ)
    day = local.tz_localize(None).normalize()
    band = local.hour // 6
    records = []
    for date in day.unique():
        last = date - pd.Timedelta(days=1)
        past = (day >= last - pd.Timedelta(days=28)) & (day < last)
        if day[past].nunique() < 14:
            continue
        today = day == date
        known = points.index[past].max() + pd.Timedelta(hours=1)
        if known > cutoff[today].min():
            raise ValueError("Calibration reached past the purchase cutoff.")
        for hour_band in range(4):
            current = today & (band == hour_band)
            previous = past & (band == hour_band)
            for name, forecast in points.items():
                recent_errors = (actual - forecast)[previous]
                offsets = np.quantile(recent_errors, LEVELS)
                values = np.maximum(0, forecast[current].to_numpy()[:, None] + offsets)
                observed = actual[current].to_numpy()[:, None]
                result = pd.DataFrame(
                    {
                        "timestamp_utc": forecast[current].index.repeat(len(LEVELS)),
                        "model": name,
                        "level": np.tile(LEVELS, current.sum()),
                        "forecast_kwh": values.ravel(),
                        "actual_kwh": np.repeat(observed.ravel(), len(LEVELS)),
                        "last_residual_end_utc": known,
                        "decision_utc": cutoff[current].repeat(len(LEVELS)).array,
                    }
                )
                records.append(result)
    return pd.concat(records, ignore_index=True)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    lga = read("data/weather/day_ahead.parquet")
    jfk = read("data/weather/day_ahead_jfk.parquet")
    frame = read("data/processed/context.parquet").join(lga, validate="one_to_one")
    frame["portfolio_kwh"] = (
        read("data/processed/households.parquet").groupby(level=0).baseline_kwh.sum()
    )
    if not lga.index.equals(jfk.index) or not lga.decision_utc.equals(jfk.decision_utc):
        raise ValueError("Airport input clocks differ.")
    if not all((x.assumed_available_utc <= x.decision_utc).all() for x in (lga, jfk)):
        raise ValueError("Weather unavailable at the cutoff.")
    spec = json.loads((ROOT / "outputs/forecast/run.json").read_text())["portfolio_kwh"]
    alpha = spec["frozen_parameter"]["weather"]

    def inputs(lga_weight):
        blend = frame.copy()
        for col in ["forecast_temp_c", "forecast_dewpoint_c"]:
            blend[col] = lga_weight * lga[col] + (1 - lga_weight) * jfk[col]
        blend["temp_c"] = (
            lga_weight * frame.temp_c + (1 - lga_weight) * frame.temp_jfk_c
        )
        return features(blend, "portfolio_kwh", "weather")

    validation = []
    for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
        x = inputs(w)
        train = (x.index < TRAIN_END) & x.notna().all(axis=1)
        val = (x.index >= VALID) & (x.index < REFIT_END)
        est = model("ridge", alpha).fit(x[train], frame.portfolio_kwh[train])
        err = frame.portfolio_kwh[val] - est.predict(x[val]).clip(0)
        validation.append(dict(lga_weight=w, mae=err.abs().mean(), n_val=len(err)))
    scores = pd.DataFrame(validation)
    scores.to_csv(OUT / "validation.csv", index=False)
    best = float(scores.loc[scores.mae.idxmin(), "lga_weight"])
    ref = read("outputs/forecast/predictions.parquet")
    preds = ref[["naive_kwh", "ridge_no_weather", "ridge_weather"]].copy()
    for name, w in [("jfk", 0.0), ("equal_airports", 0.5), ("validation_mix", best)]:
        preds[name] = replay_model(
            frame, "portfolio_kwh", "ridge", alpha, inputs(w)
        ).prediction
    if preds.isna().any().any():
        raise ValueError("Incomplete evaluation hours.")
    err = preds.sub(ref.actual_kwh, axis=0).abs()
    metrics = err.mean().rename("mae_kwh").to_frame()
    metrics["hours"] = len(err)
    metrics["skill_vs_weekly_naive"] = (
        1 - metrics.mae_kwh / metrics.loc["naive_kwh", "mae_kwh"]
    )
    metrics.index.name = "model"
    metrics.to_csv(OUT / "point_scores.csv")
    q = predictive_quantiles(preds, ref.actual_kwh, ref.decision_utc)
    e = q.actual_kwh - q.forecast_kwh
    q["pinball_kwh"] = np.maximum(q.level * e, (q.level - 1) * e)
    q["at_or_below"] = e <= 0
    summary = q.groupby(["model", "level"]).agg(
        hours=("level", "size"),
        mean_pinball_kwh=("pinball_kwh", "mean"),
        fraction_at_or_below=("at_or_below", "mean"),
    )
    summary.to_csv(OUT / "quantile_scores.csv")
    q.to_parquet(OUT / "quantiles.parquet", index=False)
    preds.assign(actual_kwh=ref.actual_kwh).to_parquet(OUT / "predictions.parquet")
    (OUT / "design.json").write_text(
        json.dumps(
            dict(
                selected_lga_weight=best,
                alpha=alpha,
                validation_end_exclusive=str(REFIT_END),
                levels=LEVELS.tolist(),
                history_days=28,
                minimum_days=14,
            ),
            indent=2,
        )
        + "\n"
    )
    print(metrics)
    print(summary.groupby(level=0).mean().mean_pinball_kwh)
    print(scores)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
