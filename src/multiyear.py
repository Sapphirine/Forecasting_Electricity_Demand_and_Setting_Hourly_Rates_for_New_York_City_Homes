"""Fit frozen models across weather years and evaluate measured Zone J forecasting and procurement."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .forecast import features, weekly_naive
from .ingest import TZ
from .multiyear_sources import INPUT
from .weather_forecast import cutoff_for_date

OUT = Path(__file__).resolve().parents[1] / "outputs" / "multiyear"
ARMS = ("history", "weather")
ALPHAS = (1.0, 30.0, 300.0)
STUDIES = {
    "paired_homes": ("residential_kwh", "2012-07-01", "2018-01-01"),
    "zone_j": ("zone_load_mw", "2020-01-01", "2022-01-01"),
}


def covariates(frame):
    hist = features(frame, "actual", "no_weather")
    weather = hist.copy()
    temp = frame.forecast_temp_c
    heating = (15 - temp).clip(lower=0)
    cooling = (temp - 18).clip(lower=0)
    weather["temperature"] = temp
    weather["dewpoint"] = frame.forecast_dewpoint_c
    weather["heating"] = heating
    weather["cooling"] = cooling
    for p in range(4):
        mask = frame.index.tz_convert(TZ).hour // 6 == p
        weather[f"heating_{p}"] = mask * heating
        weather[f"cooling_{p}"] = mask * cooling
    return {"history": hist, "weather": weather}


def fit_prediction(x, y, training, scoring, alpha):
    use = training & x.notna().all(axis=1) & y.notna()
    score = scoring & x.notna().all(axis=1)
    pipeline = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    pipeline.fit(x.loc[use], y.loc[use])
    pred = pd.Series(np.nan, index=x.index)
    pred.loc[score] = np.maximum(pipeline.predict(x.loc[score]), 0)
    return pred, int(use.sum()), x.index[use][-1] + pd.Timedelta(hours=1)


def run(study, data, *, alphas=ALPHAS):
    target, valid_date, test_date = STUDIES[study]
    frame = data.loc[
        data[target].notna(),
        [
            target,
            "cycle_utc",
            "decision_utc",
            "forecast_temp_c",
            "forecast_dewpoint_c",
            "da_usd_mwh",
            "rt_usd_mwh",
        ],
    ].rename(columns={target: "actual"})
    # Never carry lags across the 2012–2018 simulation gap (or any missing measured target).
    parts = [g for _, g in frame.groupby(frame.index.to_series().diff().ne(pd.Timedelta(hours=1)).cumsum())]
    cov = [covariates(g) for g in parts]
    x = {arm: pd.concat([c[arm] for c in cov]) for arm in ARMS}
    naive = pd.concat([weekly_naive(g.actual) for g in parts])
    valid_start = pd.Timestamp(valid_date, tz=TZ)
    test_start = pd.Timestamp(test_date, tz=TZ)
    valid_cutoff = cutoff_for_date(valid_start.date())
    test_cutoff = cutoff_for_date(test_start.date())
    ends = frame.index + pd.Timedelta(hours=1)
    dev = ends <= valid_cutoff
    pretest = ends <= test_cutoff
    valid = (frame.index >= valid_start) & pretest & naive.notna() & x["history"].notna().all(axis=1)
    test = (frame.index >= test_start) & naive.notna() & x["history"].notna().all(axis=1)
    if not ((frame.index[test] - pd.Timedelta(hours=47)) <= frame.decision_utc[test]).all():
        raise ValueError("Latest lag exceeds a purchase cutoff")
    if ((frame.cycle_utc + pd.Timedelta(hours=6)) > frame.decision_utc).any():
        raise ValueError("Weather crosses a purchase cutoff")
    validation = []
    chosen = {}
    valid_preds = {}
    output = frame.loc[
        test, ["actual", "decision_utc", "cycle_utc", "forecast_temp_c", "da_usd_mwh", "rt_usd_mwh"]
    ].copy()
    output["weekly_naive"] = naive[test]
    provenance = {}
    for arm in ARMS:
        for alpha in alphas:
            pred, n, fit_end = fit_prediction(x[arm], frame.actual, dev, valid, alpha)
            v = pred[valid]
            if arm == "weather":
                v = v.fillna(valid_preds["history"])
            mae = float(abs(v - frame.actual[valid]).mean())
            validation.append(
                dict(
                    study=study,
                    arm=arm,
                    alpha=alpha,
                    training_hours=n,
                    last_training_label_available_utc=fit_end,
                    validation_hours=int(valid.sum()),
                    mae=mae,
                )
            )
            if arm not in chosen or mae < chosen[arm][0]:
                chosen[arm] = (mae, alpha)
                valid_preds[arm] = v
        final, n, fit_end = fit_prediction(x[arm], frame.actual, pretest, test, chosen[arm][1])
        output[arm] = final[test]
        if arm == "weather":
            output["weather_fallback"] = output.weather.isna()
            output["weather"] = output.weather.fillna(output.history)
        provenance[arm] = dict(
            chosen_alpha=chosen[arm][1], final_training_hours=n, final_fit_latest_label_utc=str(fit_end)
        )
    output["study"] = study
    output["test_year"] = output.index.tz_convert(TZ).year
    if output[list(ARMS) + ["weekly_naive", "actual"]].isna().any().any():
        raise ValueError("Unpaired scores")
    return output, validation, provenance


def metrics(frame):
    rows = []
    for (study, year), g in frame.groupby(["study", "test_year"]):
        baseline = float(abs(g.weekly_naive - g.actual).mean())
        day = g.index.tz_convert(TZ).date
        for label in ("weekly_naive", *ARMS):
            err = g[label] - g.actual
            mae = float(abs(err).mean())
            price_complete = g[["da_usd_mwh", "rt_usd_mwh"]].notna().all(axis=1)
            if not price_complete.all():
                raise ValueError(f"Missing heldout prices: {study} {year}")
            # The dwelling cohort uses kWh. One integrated load MW for an hour corresponds to one MWh.
            factor = 0.001 if study == "paired_homes" else 1.0
            procurement = factor * (g[label] * g.da_usd_mwh + (g.actual - g[label]) * g.rt_usd_mwh)
            peak = g.actual.groupby(day).max()
            rows.append(
                dict(
                    study=study,
                    year=year,
                    model=label,
                    hours=len(g),
                    unit="kWh" if study == "paired_homes" else "MW",
                    mae=mae,
                    rmse=float(np.sqrt((err**2).mean())),
                    mae_skill_vs_naive=1 - mae / baseline,
                    daily_peak_mae=float(abs(peak - g[label].groupby(day).max()).mean()),
                    procurement_usd=float(procurement.sum()),
                    delivered_mwh=float(factor * g.actual.sum()),
                    procurement_usd_per_mwh=float(procurement.sum() / (factor * g.actual.sum())),
                    weather_fallback_hours=int(g.weather_fallback.sum()),
                )
            )
    return pd.DataFrame(rows)


def paired_uncertainty(frame):
    rows = []
    for (study, year), g in frame.groupby(["study", "test_year"]):
        daily = (
            pd.DataFrame(
                {
                    "mae_reduction": abs(g.history - g.actual) - abs(g.weather - g.actual),
                    "savings": (g.history - g.weather)
                    * (g.da_usd_mwh - g.rt_usd_mwh)
                    * (0.001 if study == "paired_homes" else 1.0),
                    "hours": 1,
                },
                index=g.index,
            )
            .groupby(g.index.tz_convert(TZ).date)
            .sum()
        )
        # Circular 7-day blocks. Sample raw hour counts along with paired losses for DST weighting.
        n = len(daily)
        rng = np.random.default_rng(6893)
        starts = rng.integers(n, size=(2000, (n + 6) // 7))
        ix = ((starts[:, :, None] + np.arange(7)) % n).reshape(len(starts), -1)[:, :n]
        loss = daily.mae_reduction.to_numpy()[ix].sum(axis=1) / daily.hours.to_numpy()[ix].sum(axis=1)
        cost = daily.savings.to_numpy()[ix].mean(axis=1)
        rows.append(
            dict(
                study=study,
                year=year,
                days=n,
                mae_reduction=daily.mae_reduction.sum() / daily.hours.sum(),
                mae_reduction_lo=np.quantile(loss, 0.025),
                mae_reduction_hi=np.quantile(loss, 0.975),
                total_procurement_savings_usd=daily.savings.sum(),
                mean_daily_savings_usd=daily.savings.mean(),
                mean_daily_savings_lo=np.quantile(cost, 0.025),
                mean_daily_savings_hi=np.quantile(cost, 0.975),
            )
        )
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    data = pd.read_parquet(INPUT / "context.parquet").join(
        pd.read_parquet(INPUT / "residential.parquet").set_index("timestamp_utc")
    )
    pieces = []
    validation = []
    params = {}
    with threadpool_limits(limits=2):
        for study in STUDIES:
            predictions, scores, params[study] = run(study, data)
            pieces.append(predictions)
            validation.extend(scores)
    combined = pd.concat(pieces)
    combined.reset_index().to_parquet(OUT / "predictions.parquet", compression="zstd", index=False)
    pd.DataFrame(validation).to_csv(OUT / "validation.csv", index=False)
    summary = metrics(combined)
    summary.to_csv(OUT / "metrics.csv", index=False)
    ci = paired_uncertainty(combined)
    ci.to_csv(OUT / "paired_daily_uncertainty.csv", index=False)
    (OUT / "parameters.json").write_text(json.dumps(params, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(ci.to_string(index=False))


if __name__ == "__main__":
    main()
