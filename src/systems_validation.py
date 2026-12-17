"""Rebuild every cloud aggregate fingerprint offline from the released meter ledgers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .panel_audit import ROOT, TZ, reference
from .market_clock import OUT

REAL = 12854


def oracle(homes):
    base = reference("citywide12854")
    if homes == REAL:
        return base
    prefix = {
        250000: "gcp_cloud/prefix_250000.parquet",
        100000: "engine_prefix_reference.parquet",
    }[homes]
    part = pd.read_parquet(ROOT / "outputs/gpu_benchmark" / prefix)
    if not part.homes.eq(homes % REAL).all():
        raise ValueError("Unexpected partial tile")
    return base * (homes // REAL) + part


def digest(frame):
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Expected unique increasing physical hours")
    values = np.column_stack(
        (frame.index.as_unit("ns").asi8, frame[["baseline_wh", "flexible_wh", "homes"]])
    )
    return sha256(values.astype("<i8").tobytes()).hexdigest()


def check_trials(trials):
    for homes, group in trials.groupby("homes"):
        expected = oracle(homes)
        if not expected.homes.eq(homes).all() or len(expected) != 8760:
            raise ValueError("Incomplete annual reference")
        for query, frame in group.groupby("query"):
            ref = (
                expected
                if query == "all_months"
                else expected[expected.index.tz_convert(TZ).month == 7]
            )
            if (
                not frame.sha256.eq(digest(ref)).all()
                or not frame.rows.eq(homes * len(ref)).all()
                or not frame.hours.eq(len(ref)).all()
                or not frame.seconds.gt(0).all()
            ):
                raise ValueError(
                    f"Incorrect timing, ledger or coverage for {homes} {query}"
                )


def spark_results(folder, mode):
    data = json.loads((folder / (mode + ".json")).read_text())
    if (
        data["filter_pushdown"] != "true"
        or not data["complete"]
        or data["mode"] != mode
    ):
        raise ValueError("Pushdown or completion marker missing")
    partial = mode == "pilot"
    trials = pd.DataFrame(data["trials"])
    keys = ["homes", "phase", "query"]
    index = pd.MultiIndex.from_product(
        [
            [REAL] if partial else [REAL, 250000],
            ["gcs", "hdfs"],
            (
                ["july_partition", "july_timestamp"]
                if partial
                else ["all_months", "july_partition", "july_timestamp"]
            ),
            range(2 if partial else 4),
        ],
        names=keys + ["repeat"],
    )
    pd.testing.assert_index_equal(
        index.sort_values(), trials.set_index(keys + ["repeat"]).index.sort_values()
    )
    check_trials(trials)
    first = trials[trials.repeat == 0].set_index(keys).seconds.rename("first_s")
    warm = trials[trials.repeat > 0].groupby(keys).seconds.agg(["median", "min", "max"])
    return warm.join(first).reset_index()


def matched_results(folder, pilot=False):
    run = json.loads((folder / "run.json").read_text())
    if (
        "A100" not in run["hardware"]
        or run["arrow_threads"] != 8
        or run["io_threads"] != 8
        or run["repeats"] != (1 if pilot else 4)
        or run["stage_seconds"] <= 0
    ):
        raise ValueError("Invalid matched benchmark receipt")
    ref = pd.read_parquet(
        ROOT / "outputs/gpu_benchmark/gcp_cloud/prefix_250000.parquet"
    )
    pd.testing.assert_frame_equal(
        ref,
        pd.read_parquet(folder / "engine_prefix_reference.parquet"),
        check_exact=True,
    )
    trials = pd.read_csv(folder / "scans.csv")
    keys = ["engine", "homes", "query"]
    index = pd.MultiIndex.from_product(
        [
            ["arrow", "cuda"],
            [REAL] if pilot else [REAL, 250000],
            ["july_partition", "july_timestamp"]
            if pilot
            else ["all_months", "july_partition", "july_timestamp"],
            range(run["repeats"]),
        ],
        names=keys + ["repeat"],
    )
    pd.testing.assert_index_equal(
        index.sort_values(), trials.set_index(keys + ["repeat"]).index.sort_values()
    )
    check_trials(trials)
    tariffs = pd.read_csv(folder / "tariffs.csv")
    index = pd.MultiIndex.from_product(
        [["numpy", "cuda"], [1536, REAL], range(run["repeats"])],
        names=["engine", "batch", "repeat"],
    )
    pd.testing.assert_index_equal(
        index.sort_values(), tariffs.set_index(index.names).index.sort_values()
    )
    days, hours = (2, 48) if pilot else (184, 4417)
    if (
        not tariffs.schedules.eq(REAL * 105 * days).all()
        or not tariffs.rows.eq(REAL * 105 * hours).all()
        or not (tariffs.seconds >= tariffs.setup_s + tariffs.process_s).all()
        or not (tariffs.max_kwh_error <= 1e-7).all()
    ):
        raise ValueError("Invalid tariff comparison")
    published = pd.read_parquet(
        ROOT / "outputs/gpu_benchmark/tariff_numpy_cpu_12854.parquet"
    )
    ledger = pd.read_parquet(folder / "tariff_ledger.parquet")
    pd.testing.assert_frame_equal(
        ledger, published.head(105 * hours), check_exact=False, rtol=1e-12, atol=1e-7
    )
    if pilot:
        return
    ts = tariffs.query("repeat>0").groupby(["engine", "batch"])
    cost = ts[["setup_s", "kernel_s", "h2d_s", "seconds", "schedules", "rows"]].median()
    cost["min_s"], cost["max_s"] = ts.seconds.min(), ts.seconds.max()
    cost["end_to_end_million_schedules_s"] = cost.schedules / cost.seconds / 1e6
    cost["compute_million_schedules_s"] = cost.schedules / cost.kernel_s / 1e6
    first = trials[trials.repeat == 0].set_index(keys).seconds.rename("first_s")
    warm = trials[trials.repeat > 0].groupby(keys).seconds.agg(["median", "min", "max"])
    return warm.join(first).reset_index(), cost.reset_index()


def verify_spark_receipts(folder):
    cluster = json.loads((folder / "cluster.json").read_text())
    name = (folder / "name.txt").read_text().strip()
    if (
        not name.startswith("e6893-nyc-spark-")
        or name != cluster["clusterName"]
        or cluster["clusterUuid"] != (folder / "uuid.txt").read_text().strip()
        or cluster["labels"]["run"] != name
        or name not in (folder / "stopped.txt").read_text()
        or "autoDeleteTime" not in cluster["config"]["lifecycleConfig"]
    ):
        raise ValueError("Incomplete Spark termination evidence")
    for mode in ("pilot", "full"):
        job = json.loads((folder / (mode + "-job.json")).read_text())
        if (
            job["status"]["state"] != "DONE"
            or job["labels"]["run"] != name
            or job["placement"]["clusterUuid"] != cluster["clusterUuid"]
        ):
            raise ValueError("Incomplete Spark job")
    if (
        sha256((ROOT / "scripts/dataproc_spark_worker.py").read_bytes()).hexdigest()
        != (folder / "worker.sha256").read_text().split()[0]
    ):
        raise ValueError("Spark worker changed since execution")


def matched(folder, write=False):
    matched_results(folder / "pilot", True)
    scans, tariffs = matched_results(folder / "full")
    for name, frame in [("scans", scans), ("tariffs", tariffs)]:
        path = folder / (name + ".csv")
        if write:
            frame.to_csv(path, index=False)
        pd.testing.assert_frame_equal(pd.read_csv(path), frame)
        print(frame.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spark", type=Path, default=OUT / "spark")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--matched", type=Path, help="Also check the CPU and GPU runs")
    parser.add_argument(
        "--trial",
        type=Path,
        help="Check a new, single Vertex scan and scheduling result locally",
    )
    args = parser.parse_args()
    if args.trial:
        if args.matched or args.write:
            parser.error("Choose --trial alone or with --pilot")
        matched_results(args.trial, args.pilot)
        print(
            "Verified the Vertex trial, hourly ledgers and both scheduling batch sizes."
        )
        return
    if args.matched:
        matched(args.matched, args.write)
        verify_spark_receipts(args.spark)
    spark_results(args.spark, "pilot")
    if not args.pilot:
        summary = spark_results(args.spark, "full")
        if args.write:
            summary.to_csv(args.spark / "summary.csv", index=False)
        pd.testing.assert_frame_equal(summary, pd.read_csv(args.spark / "summary.csv"))
        print(summary.to_string(index=False))
    print("All Spark repetitions match independent hourly Wh totals and counts.")


if __name__ == "__main__":
    main()
