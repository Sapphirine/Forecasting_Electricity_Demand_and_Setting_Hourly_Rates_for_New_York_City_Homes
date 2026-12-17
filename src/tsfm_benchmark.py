"""Run the four-domain Chronos-2 crossover and replay calibration from saved forecasts."""

import argparse
import json
from pathlib import Path

import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .tsfm_windows import DATASETS, ROOT


def verify_forecasts(name, info, df):
    """Recover the full delivery support, truth, weather clock and ridge from source."""
    import numpy as np
    from .tsfm_chronos import chosen_training

    data = DATASETS[name]()
    data.physical_ridge()
    train = chosen_training(
        data, info["context_length"], full=info["adaptation"] == "full_fit"
    )
    assert info["train_origin_count"] == len(train)
    assert info["train_hours"] == sum(len(j.delivery) for j in train)
    first_label = min(data.index[j.delivery[0]] for j in train)
    last_label = max(data.index[j.delivery[-1]] for j in train) + pd.Timedelta(hours=1)
    assert first_label == pd.Timestamp(info["training_first_label"])
    assert last_label == pd.Timestamp(info["training_last_label_end"])
    assert set(df.series_id) == set(data.ids)
    if info["adaptation"] == "full_fit":
        tuned = df[["adapted_q10", "adapted", "adapted_q90"]].to_numpy()
        assert np.isfinite(tuned).all() and (tuned >= 0).all()
    # Perturb labels that have not settled and weather vintages released after
    # the order. None may alter the tensors supplied to predict_df or embed.
    probe = data.jobs["test"][len(data.jobs["test"]) // 2]
    original = data.window(probe, info["context_length"])[:3]
    end = min(probe.start + info["forecast_horizon"], len(data.index))
    future = np.arange(probe.start, end)
    too_late = future[data.available[future] >= probe.cutoff.value]
    saved_y = data.demand[future, probe.series].copy()
    saved_weather = data.weather[too_late].copy()
    data.demand[future, probe.series] = 1e8
    data.weather[too_late] = 1e8
    changed = data.window(probe, info["context_length"])[:3]
    for a, b in zip(original, changed):
        np.testing.assert_equal(a, b)
    data.demand[future, probe.series] = saved_y
    data.weather[too_late] = saved_weather
    for i, sid in enumerate(data.ids):
        rows = df[df.series_id == sid].sort_values("timestamp_utc")
        for phase in ("validation", "test"):
            part = rows[rows.period == phase]
            jobs = [j for j in data.jobs[phase] if j.series == i]
            pos = np.concatenate([j.delivery for j in jobs])
            assert pd.DatetimeIndex(part.timestamp_utc).equals(data.index[pos])
            np.testing.assert_array_equal(part.actual, data.demand[pos, i])
            np.testing.assert_allclose(
                part.baseline, data.reference[pos, i], atol=1e-5, rtol=1e-6
            )
            np.testing.assert_array_equal(
                part[["da_usd_mwh", "rt_usd_mwh"]].to_numpy(), data.price[pos]
            )
            assert pd.DatetimeIndex(part.weather_available_utc).equals(
                pd.to_datetime(data.available[pos], utc=True)
            )
            size = [len(j.delivery) for j in jobs]
            assert pd.DatetimeIndex(part.cutoff_utc).equals(
                pd.DatetimeIndex([j.cutoff for j in jobs]).repeat(size)
            )
            assert pd.DatetimeIndex(part.last_meter_end_utc).equals(
                data.index[[j.start for j in jobs]].repeat(size)
            )
            assert part.scale.eq(data.scales[i]).all() and part.unit.eq(data.unit).all()


def check_archived_forecasts(out):
    """Historical Colab outputs predate the new selection protocol; replay saved point forecasts."""
    import numpy as np

    for file, obs, metric in [
        ("mfred", "actual_kwh", "mae_kwh"),
        ("zonej", "zone_load_mw", "mae_mw"),
        ("primary100", "actual_kwh", "mae"),
    ]:
        path = out / f"{file}_predictions.parquet"
        if not path.exists():
            continue
        trace = pd.read_parquet(path)
        if file == "primary100":
            ref = pd.read_parquet(
                ROOT / "outputs/forecast/predictions.parquet"
            ).set_index("timestamp_utc")
            trace[obs] = ref.actual_kwh
        scores = pd.read_csv(out / f"{file}_tsfm.csv")
        if file == "zonej":
            trace = trace[trace.period == "test"]
            scores = scores[scores.period == "2022_2026"]
        for row in scores.itertuples():
            if row.model in trace:
                np.testing.assert_allclose(
                    (trace[row.model] - trace[obs]).abs().mean(),
                    getattr(row, metric),
                    rtol=1e-6,
                    atol=1e-5,
                )


def check(out):
    from .tsfm_calibration import check as check_calibration
    from .tsfm_chronos import MODEL, REVISION

    for name in DATASETS:
        info = json.loads((out / f"{name}_chronos2_run.json").read_text())
        assert info["model"] == MODEL and info["revision"] == REVISION
        assert pd.Timestamp(info["training_last_label_end"]) < pd.Timestamp(
            info["first_validation_cutoff"]
        )
        df = pd.read_parquet(out / "multiscale_predictions" / f"{name}.parquet")
        assert (df.last_meter_end_utc < df.cutoff_utc).all()
        assert (df.weather_available_utc < df.cutoff_utc).all()
        verify_forecasts(name, info, df)
        t = df[df.period == "test"]
        if name == "losalamos":
            assert (
                set(t.scale) == {1, 5, 15, 30, 60, 119}
                and t.groupby("series_id").size().eq(7008).all()
            )
        if name == "mfred":
            assert (
                set(t.scale) == {15, 30, 60, 120, 195, 390}
                and t.query("scale==15").series_id.nunique() == 26
            )
            assert t.groupby("series_id").size().eq(7712).all()
        if name == "residential":
            assert (
                set(t.scale) == {100, 12854}
                and t.groupby("series_id").size().eq(4417).all()
            )
        if name == "zonej":
            from .tsfm_operator import scores

            op = pd.read_parquet(ROOT / "data/forecast_upgrade/operator.parquet").loc[
                df.timestamp_utc
            ]
            pd.testing.assert_series_equal(
                df.operator_only.reset_index(drop=True),
                op.operator_mw.reset_index(drop=True),
                check_names=False,
            )
            assert pd.DatetimeIndex(df.operator_available_utc).equals(
                pd.DatetimeIndex(op.operator_available_utc)
            )

            pd.testing.assert_frame_equal(
                scores(df),
                pd.read_csv(out / "zonej_operator_comparison.csv"),
                check_dtype=False,
                check_exact=False,
                rtol=1e-9,
                atol=1e-6,
            )
            assert set(
                t.timestamp_utc.dt.tz_convert(
                    info.get("timezone", "America/New_York")
                ).dt.year
            ) == set(range(2022, 2027))
    check_archived_forecasts(out)
    check_calibration(out)
    from .tsfm_fit_receipts import fitted_model_receipts

    fitted_model_receipts(out, check=True)
    if (out / "chronos2_mint").is_dir():
        from .mfred_hierarchy import OUT, reconcile_chronos

        reconcile_chronos(
            out / "multiscale_predictions/mfred.parquet",
            OUT,
            out / "chronos2_mint",
            check=True,
        )


def main():
    from .tsfm_calibration import publish
    from .tsfm_chronos import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/tsfm")
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--recompute-scores",
        action="store_true",
        help="Rebuild scores from saved validation and holdout predictions",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--model-path",
        type=Path,
        help="Local copy of the pinned amazon/chronos-2 snapshot",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--context-length", type=int, default=192)
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=list(DATASETS),
        help="Run selected domains only without publishing aggregate tables",
    )
    a = parser.parse_args()
    if not (a.recompute_scores or a.check):
        run(
            a.output,
            device=a.device,
            batch_size=a.batch_size,
            context_length=a.context_length,
            model_path=a.model_path,
            domains=a.domains,
        )
    if not a.domains and (a.recompute_scores or not a.check):
        publish(a.output)
    if a.check:
        check(a.output)
        for companion in (
            a.output / "full_finetune",
            a.output / "a100_auto",
            a.output / "l4_auto",
        ):
            if companion.is_dir():
                check(companion)


if __name__ == "__main__":
    main()
