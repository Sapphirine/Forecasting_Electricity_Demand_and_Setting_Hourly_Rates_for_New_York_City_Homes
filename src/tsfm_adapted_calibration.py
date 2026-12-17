"""Score fine-tuned Chronos intervals on forward validation and the complete test period."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .tsfm_calibration import (
    KEYS,
    SETTLEMENT_DELAY,
    _normalize,
    _score_inputs,
    _score_intervals,
    _utc_index,
    _verify_embargo,
    prediction_files,
)

QUANTILES = {"adapted_q10", "adapted_q90"}
SUMMARY = "adapted_conformal_calibration.csv"
INTERVALS = "adapted_conformal_intervals.parquet"


def _full_fit_trace(frame):
    if (
        not QUANTILES.issubset(frame)
        or not np.isfinite(frame[list(QUANTILES)].to_numpy()).all()
    ):
        raise ValueError(
            "Fine-tuned validation and test forecasts need both adapted_q10 and adapted_q90"
        )
    # All interval and procurement routines now receive the same fine-tuned
    # model for the lower quantile, median purchase and upper quantile.
    return _normalize(
        frame.assign(
            q10=frame.adapted_q10, q90=frame.adapted_q90, weather=frame.adapted
        )
    )


def _score_splits(trace):
    trace = trace.sort_values("timestamp_utc").reset_index(drop=True)
    val = trace.loc[trace.period == "validation"].copy()
    orders = pd.DatetimeIndex(val.cutoff_utc.unique())
    first_validation_score = orders[len(orders) // 4]
    val.loc[val.cutoff_utc >= first_validation_score, "period"] = "test"
    # Validation is a model-selection diagnostic. Its risk mix can use only
    # the initial validation quarter; the holdout risk mix can use all
    # validation outcomes available by the first test order.
    for label, data in (("validation", val), ("test", trace)):
        prepared, scored, meta, common, _, day, complete = _score_inputs(data)
        metrics, receipt = _score_intervals(
            prepared, scored, meta, common, day, complete
        )
        metrics["period"] = label
        metrics["model"] = "full_finetune"
        metrics["checkpoint_selection_period"] = label == "validation"
        metrics["calibration_prefix_hours"] = (data.period == "validation").sum()
        metrics["median_mae"] = np.mean(
            np.abs(scored.weather.to_numpy() - scored.actual.to_numpy())
        )
        receipt["period"] = label
        receipt["median_purchase"] = scored.weather.to_numpy(dtype=float)
        yield metrics, receipt, data


def _assert_receipt(metrics, receipt, trace, sentinel):
    embargo = receipt.last_calibration_label_end_utc + SETTLEMENT_DELAY
    assert (embargo <= receipt.cutoff_utc).all()
    assert (
        receipt.split_cqr_last_label_end_utc + SETTLEMENT_DELAY <= receipt.cutoff_utc
    ).all()
    test = trace.loc[trace.period == "test"]
    np.testing.assert_array_equal(receipt.median_purchase, test.adapted)
    for col, field in (("raw_lower", np.minimum), ("raw_upper", np.maximum)):
        np.testing.assert_array_equal(
            receipt[col], field(test.adapted_q10, test.adapted_q90)
        )
    risk = metrics[metrics.method == "aci"].iloc[0]
    if risk.domain == "losalamos":
        assert receipt.validated_purchase.isna().all()
    else:
        assert (
            risk.last_risk_label_end_utc + SETTLEMENT_DELAY <= receipt.cutoff_utc.min()
        )
        assert (
            risk.validation_daily_cvar95_usd
            <= risk.validation_median_daily_cvar95_usd + 1e-5
        )
        applied = risk.validation_endpoint_weight
        bound = np.maximum(receipt["aci_" + risk.validation_endpoint], 0)
        np.testing.assert_allclose(
            receipt.validated_purchase,
            (1 - applied) * receipt.median_purchase + applied * bound,
        )
    if sentinel:
        _verify_embargo(trace, receipt)


def run_if_finetuned(out, paths=None, check=False):
    out = Path(out)
    paths = prediction_files(out) if paths is None else list(paths)
    flags = []
    for path in paths:
        schema = pq.ParquetFile(path).schema_arrow.names
        meta = out / f"{Path(path).stem}_chronos2_run.json"
        expected = (
            meta.exists() and json.loads(meta.read_text())["adaptation"] == "full_fit"
        )
        if QUANTILES.intersection(schema) or expected:
            if not QUANTILES.issubset(schema):
                raise ValueError(
                    f"{path} lacks both fine-tuned interval endpoints; regenerate its tuned forecasts"
                )
            flags.append(True)
        else:
            flags.append(False)
    if not any(flags):
        if (out / SUMMARY).exists() or (out / INTERVALS).exists():
            raise ValueError(
                "Fine-tuned interval results conflict with the selected point-only source ledgers"
            )
        return
    if not all(flags):
        raise ValueError(
            "A single adaptation study must have tuned intervals for every selected domain"
        )
    _run(out, paths, check)


def _run(out, paths, check):
    rows = []
    groups = 0
    reported = 0
    with ExitStack() as stack:
        if check:
            archive = pq.ParquetFile(out / INTERVALS)
            totals = pd.read_csv(out / SUMMARY, dtype={"scale": str})
        else:
            staging = Path(stack.enter_context(TemporaryDirectory(dir=out)))
            writer = None
        for path in paths:
            frame = _full_fit_trace(pd.read_parquet(path))
            for member, (_, series) in enumerate(
                frame.groupby(KEYS, sort=True, observed=True)
            ):
                for metrics, receipt, trace in _score_splits(series):
                    if check:
                        _assert_receipt(metrics, receipt, trace, sentinel=member == 0)
                        recorded = archive.read_row_group(groups).to_pandas()
                        pd.testing.assert_frame_equal(
                            recorded, receipt, check_exact=True
                        )
                    else:
                        partition = pa.Table.from_pandas(receipt, preserve_index=False)
                        if writer is None:
                            writer = pq.ParquetWriter(
                                staging / INTERVALS,
                                partition.schema,
                                compression="zstd",
                            )
                            stack.callback(writer.close)
                        writer.write_table(partition)
                    rows.append(metrics)
                    reported += len(receipt)
                    groups += 1
        result = pd.concat(rows, ignore_index=True)
        if check:
            assert groups == archive.num_row_groups
            for col in result:
                if isinstance(result[col].dtype, pd.DatetimeTZDtype):
                    totals[col] = _utc_index(totals[col])
            pd.testing.assert_frame_equal(
                result, totals, check_dtype=False, rtol=1e-9, atol=1e-7
            )
        else:
            writer.close()
            result.to_csv(staging / SUMMARY, index=False)
            # Install the complete generation only after all portfolios pass.
            (staging / INTERVALS).replace(out / INTERVALS)
            (staging / SUMMARY).replace(out / SUMMARY)
    print(
        f"{'Verified' if check else 'Published'} {reported:,} fine-tuned validation/test intervals across {groups} portfolio splits."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs/tsfm/full_finetune",
    )
    parser.add_argument(
        "--check", action="store_true", help="Replay existing outputs without rewriting"
    )
    args = parser.parse_args()
    run_if_finetuned(args.output, check=args.check)


if __name__ == "__main__":
    main()
