"""Replay a temporally held-out day-ahead forecast on individual Los Alamos meters."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .losalamos_inputs import DATA, HOURS, ROOT, transition_days


OUT = ROOT / "outputs/losalamos"
MODELS = ("previous_week", "four_week_mean", "ridge_1", "ridge_100")
LAGS = (48, 72, 168, 336, 504, 672)
BOOTSTRAPS = 1000
TEST_ORIGIN = pd.Timestamp("2017-12-31 04:00")


def read_panel():
    meta = json.loads((DATA / "source.json").read_text())
    panel_path = DATA / "hourly.parquet"
    assert hashlib.sha256(panel_path.read_bytes()).hexdigest() == meta["file_sha256"]
    panel = pd.read_parquet(panel_path)
    audit = pd.read_csv(DATA / "sample_audit.csv")
    eligible = audit.coverage_2014.ge(0.9) & audit.coverage_2015.ge(0.9)
    assert audit.eligible.equals(eligible) and len(audit) == 128
    assert panel.columns.tolist() == audit.loc[eligible, "meter_id"].astype(str).tolist()
    assert panel.index.equals(HOURS) and 0 < meta["included"] == panel.shape[1]
    assert panel.count().sum() == meta["present_meter_hours"]
    assert panel.loc[panel.index.normalize().isin(transition_days())].isna().all().all()
    return panel


def calendar_features(clock):
    daily = 2 * np.pi * clock.hour.to_numpy() / 24
    weekly = 2 * np.pi * clock.dayofweek.to_numpy() / 7
    annual = 2 * np.pi * (clock.dayofyear.to_numpy() - 1) / 365.25
    day = np.column_stack([op(k * daily) for k in (1, 2, 3) for op in (np.sin, np.cos)])
    weekend = (clock.dayofweek.to_numpy() >= 5).astype(float)
    return np.column_stack(
        [
            day,
            weekend,
            day * weekend[:, None],
            np.sin(weekly),
            np.cos(weekly),
            np.sin(annual),
            np.cos(annual),
            day[:, :2] * np.sin(annual)[:, None],
            day[:, :2] * np.cos(annual)[:, None],
        ]
    )


def block_indices(n_days):
    rng = np.random.default_rng(6893)
    starts = rng.integers(0, n_days - 7 + 1, (BOOTSTRAPS, int(np.ceil(n_days / 7))))
    return (starts[:, :, None] + np.arange(7)).reshape(BOOTSTRAPS, -1)[:, :n_days]


def score_stage(panel, first_year, last_year, calendar):
    clock = panel.index
    first_origin = pd.Timestamp(first_year, 1, 1) - pd.Timedelta(hours=20)
    training = clock + pd.Timedelta(hours=1) <= first_origin
    targets = (clock.year >= first_year) & (clock.year <= last_year)
    if last_year == 2017:
        # Hyperparameter selection must also finish before the first test forecast.
        targets &= clock + pd.Timedelta(hours=1) <= TEST_ORIGIN
    dates = pd.date_range(f"{first_year}-01-01", f"{last_year}-12-31", freq="D")
    # Each day holds the four error sums plus their common denominators across meters.
    shape = (len(dates), len(MODELS))
    day_abs, day_sq, day_peak = (np.zeros(shape) for _ in range(3))
    day_count, peak_count = np.zeros(len(dates), int), np.zeros(len(dates), int)
    per_meter, examples = [], []
    for i, (meter, series) in enumerate(panel.items()):
        truth = series.to_numpy(dtype=float)
        history = np.column_stack([series.shift(lag).to_numpy(dtype=float) for lag in LAGS])
        known = np.isfinite(history).all(axis=1) & np.isfinite(truth)
        fit = known & training
        use = known & targets
        if not use.any():
            continue
        if not fit.any():
            raise ValueError(f"No common training hours for meter {meter}")
        features = np.column_stack([history, calendar])
        scale = StandardScaler().fit(features[fit])
        xfit, xuse = scale.transform(features[fit]), scale.transform(features[use])
        pred = [history[use, 2], history[use, 2:].mean(axis=1)]
        for alpha in (1.0, 100.0):
            estimator = Ridge(alpha=alpha, solver="cholesky").fit(xfit, truth[fit])
            pred.append(np.maximum(0.0, estimator.predict(xuse)))
        predictions = np.column_stack(pred)
        actual = truth[use]
        slot = clock[use]
        day = dates.get_indexer(slot.normalize())
        counts = np.bincount(day, minlength=len(dates))
        all_day = counts == 24
        peaks = np.full(len(dates), -np.inf)
        np.maximum.at(peaks, day, actual)
        day_count += counts
        peak_count += all_day
        for j, model in enumerate(MODELS):
            predicted = predictions[:, j]
            err = predicted - actual
            absolute = np.bincount(day, weights=np.abs(err), minlength=len(dates))
            squared = np.bincount(day, weights=err**2, minlength=len(dates))
            pred_peak = np.full(len(dates), -np.inf)
            np.maximum.at(pred_peak, day, predicted)
            peak_error = np.zeros(len(dates))
            peak_error[all_day] = np.abs(pred_peak[all_day] - peaks[all_day])
            day_abs[:, j] += absolute
            day_sq[:, j] += squared
            day_peak[:, j] += peak_error
            for yr in range(first_year, last_year + 1):
                k = dates.year == yr
                per_meter.append(
                    (
                        meter,
                        yr,
                        model,
                        counts[k].sum(),
                        absolute[k].sum(),
                        squared[k].sum(),
                        all_day[k].sum(),
                        peak_error[k].sum(),
                    )
                )
        if i == 0:
            example = pd.DataFrame(predictions, columns=MODELS, index=slot)
            example["actual"] = actual
            example["meter_id"] = meter
            examples.append(example)

    daily = []
    for j, model in enumerate(MODELS):
        daily.append(
            pd.DataFrame(
                dict(
                    day=dates,
                    model=model,
                    meter_hours=day_count,
                    absolute_error_sum=day_abs[:, j],
                    squared_error_sum=day_sq[:, j],
                    complete_meter_days=peak_count,
                    peak_absolute_error_sum=day_peak[:, j],
                )
            )
        )
    columns = [
        "meter_id",
        "year",
        "model",
        "meter_hours",
        "absolute_error_sum",
        "squared_error_sum",
        "complete_meter_days",
        "peak_absolute_error_sum",
    ]
    return (
        pd.concat(daily, ignore_index=True),
        pd.DataFrame(per_meter, columns=columns),
        pd.concat(examples),
    )


def summarize(days, meters, period, year_lo, year_hi):
    rows = []
    sub = days.loc[days.day.dt.year.between(year_lo, year_hi)]
    prev = sub.loc[sub.model.eq(MODELS[0])].sort_values("day")
    reference = prev.absolute_error_sum.to_numpy()
    counts = prev.meter_hours.to_numpy()
    blocks = block_indices(len(prev))
    for model in MODELS:
        rows_m = sub.loc[sub.model.eq(model)].sort_values("day")
        np.testing.assert_array_equal(rows_m.meter_hours, counts)
        diff = reference - rows_m.absolute_error_sum.to_numpy()
        intervals = np.quantile(diff[blocks].sum(1) / counts[blocks].sum(1), [0.025, 0.975])
        peak_count = int(rows_m.complete_meter_days.sum())
        year_meters = meters[meters.year.between(year_lo, year_hi) & (meters.meter_hours > 0)]
        rows.append(
            dict(
                period=period,
                model=model,
                scored_meters=year_meters.meter_id.nunique(),
                meter_hours=int(counts.sum()),
                complete_meter_days=peak_count,
                mae_kwh=rows_m.absolute_error_sum.sum() / counts.sum(),
                rmse_kwh=np.sqrt(rows_m.squared_error_sum.sum() / counts.sum()),
                peak_mae_kwh=rows_m.peak_absolute_error_sum.sum() / peak_count,
                mae_gain_vs_previous_week_kwh=diff.sum() / counts.sum(),
                gain_ci025_kwh=intervals[0],
                gain_ci975_kwh=intervals[1],
            )
        )
    return pd.DataFrame(rows)


def run(out):
    panel = read_panel()
    cal = calendar_features(panel.index)
    with threadpool_limits(limits=1):
        val, vmeters, vexample = score_stage(panel, 2017, 2017, cal)
        val_summary = summarize(val, vmeters, "validation_2017", 2017, 2017)
        winner = val_summary.loc[val_summary.mae_kwh.idxmin(), "model"]
        # Selection finishes before any holdout fitting or scoring starts.
        test, tmeters, texample = score_stage(panel, 2018, 2019, cal)
    daily = pd.concat([val, test], ignore_index=True)
    meters = pd.concat([vmeters, tmeters], ignore_index=True)
    metrics = pd.concat(
        [
            val_summary,
            summarize(test, tmeters, "test_2018", 2018, 2018),
            summarize(test, tmeters, "test_2019", 2019, 2019),
            summarize(test, tmeters, "test_pooled", 2018, 2019),
        ],
        ignore_index=True,
    )
    metrics["validation_selected"] = metrics.model.eq(winner)
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    daily.to_parquet(out / "daily_scores.parquet", index=False, compression="zstd")
    meters.to_csv(out / "meter_scores.csv", index=False)
    pd.concat([vexample, texample]).to_parquet(
        out / "example_forecasts.parquet", compression="zstd"
    )
    info = dict(
        selected_model=winner,
        selection="lowest matched 2017 MAE",
        seed=6893,
        block_days=7,
        bootstrap_draws=BOOTSTRAPS,
        history_lags_hours=LAGS,
        first_validation_origin="2016-12-31 04:00",
        first_test_origin=str(TEST_ORIGIN),
        design_sha256=hashlib.sha256((DATA / "design.json").read_bytes()).hexdigest(),
        panel_sha256=hashlib.sha256((DATA / "hourly.parquet").read_bytes()).hexdigest(),
    )
    (out / "selection.json").write_text(json.dumps(info, indent=2) + "\n")
    print(metrics[metrics.validation_selected].to_string(index=False))


def check(out):
    panel = read_panel()
    days = pd.read_parquet(out / "daily_scores.parquet")
    meters = pd.read_csv(out / "meter_scores.csv")
    metrics = pd.read_csv(out / "metrics.csv")
    selected = json.loads((out / "selection.json").read_text())
    assert (
        selected["design_sha256"] == hashlib.sha256((DATA / "design.json").read_bytes()).hexdigest()
    )
    assert (
        selected["panel_sha256"]
        == hashlib.sha256((DATA / "hourly.parquet").read_bytes()).hexdigest()
    )
    assert metrics.validation_selected.equals(metrics.model.eq(selected["selected_model"]))
    val = metrics.loc[metrics.period.eq("validation_2017")]
    assert val.loc[val.mae_kwh.idxmin(), "model"] == selected["selected_model"]
    for label, lo, hi in [
        ("validation_2017", 2017, 2017),
        ("test_2018", 2018, 2018),
        ("test_2019", 2019, 2019),
        ("test_pooled", 2018, 2019),
    ]:
        part = metrics.loc[metrics.period.eq(label)].reset_index(drop=True)
        recomputed = summarize(days, meters, label, lo, hi)
        pd.testing.assert_frame_equal(part[recomputed.columns], recomputed, atol=1e-9)
        sums = meters[meters.year.between(lo, hi)].groupby("model").sum(numeric_only=True)
        for row in part.itertuples():
            m = sums.loc[row.model]
            np.testing.assert_allclose(
                [
                    row.meter_hours,
                    row.complete_meter_days,
                    row.mae_kwh,
                    row.rmse_kwh,
                    row.peak_mae_kwh,
                ],
                [
                    m.meter_hours,
                    m.complete_meter_days,
                    m.absolute_error_sum / m.meter_hours,
                    np.sqrt(m.squared_error_sum / m.meter_hours),
                    m.peak_absolute_error_sum / m.complete_meter_days,
                ],
                atol=1e-9,
            )
    ex = pd.read_parquet(out / "example_forecasts.parquet")
    assert (ex.index[ex.index.year == 2017] + pd.Timedelta(hours=1) <= TEST_ORIGIN).all()
    last_day = days[(days.model == MODELS[0]) & (days.day == TEST_ORIGIN.normalize())]
    assert len(last_day) == 1 and last_day.meter_hours.iat[0] <= 4 * panel.shape[1]
    series = panel[str(ex.meter_id.iloc[0])].astype(float)
    origin = ex.index.normalize() - pd.Timedelta(hours=20)
    assert ((ex.index - pd.Timedelta(hours=min(LAGS)) + pd.Timedelta(hours=1)) <= origin).all()
    for name, forecast in [
        ("actual", series),
        ("previous_week", series.shift(168)),
        ("four_week_mean", sum(series.shift(k) for k in LAGS[2:]) / 4),
    ]:
        np.testing.assert_allclose(ex[name], forecast.reindex(ex.index), atol=1e-8)
    print(
        f"OK: verified cohort, origin eligibility, empirical forecasts, temporal selection and all {len(metrics)} metric rows"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Audit the saved outputs without refitting"
    )
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if not args.check:
        run(args.output)
    check(args.output)


if __name__ == "__main__":
    main()
