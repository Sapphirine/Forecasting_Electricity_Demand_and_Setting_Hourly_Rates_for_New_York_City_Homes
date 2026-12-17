"""Time equivalent monthly and full-panel aggregations on the actual local housing data."""

import argparse
import json
import os
from pathlib import Path
from platform import platform
import subprocess
import sys
import tempfile
from time import perf_counter, sleep

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .panel_audit import (
    OUT,
    PANEL,
    ROOT,
    TZ,
    VALUES,
    arrow_hourly,
    reference,
    settlement,
)

CITY = ROOT / "data/citywide"
CACHE = ROOT / "data/raw/resstock/citywide-hourly"
QUERIES = ("all_months", "july_timestamp", "july_partition")
ENGINES = ("pandas_arrow", "spark2", "spark4", "spark8")


def city_batches(ids, hours, annual):
    if annual:
        if (CITY / "embargo_day.npz").exists():
            from .annual_panel import batches
            yield from batches(ids, hours)
            return
        for start in range(0, len(ids), 256):
            group = ids[start : start + 256]
            wh = np.empty((len(group), 2, len(hours)), dtype="uint32")
            for i, home in enumerate(group):
                with np.load(CACHE / f"{home}.npz", allow_pickle=False) as f:
                    wh[i] = f["values"]
            yield group, wh[:, 0, :], wh[:, 1, :]
    else:
        for path in sorted(CITY.glob("households-*.npz")):
            with np.load(path, allow_pickle=False) as f:
                yield f["household_id"], f["baseline_wh"], f["flexible_wh"]


def stage_city(path, annual):
    """Stage once outside query timers. Input values are the published, rounded hourly Wh."""
    ids = pd.read_csv(CITY / "cohort.csv").household_id.to_numpy()
    ref = reference("citywide12854")
    hours = ref.index
    if not annual:
        hours = hours[hours.tz_convert(TZ).month >= 7]
    months = hours.tz_convert(TZ).month
    writers, seen = {}, []
    baseline = np.zeros(len(hours), dtype="int64")
    flexible = np.zeros_like(baseline)
    try:
        for group, base, flex in city_batches(ids, hours, annual):
            seen.extend(group)
            baseline += base.sum(axis=0, dtype="int64")
            flexible += flex.sum(axis=0, dtype="int64")
            for month in months.unique():
                sel = months == month
                step = hours.asi8[sel]
                # Keep timestamps physically aligned across both engines.
                table = pa.table(
                    {
                        "timestamp_utc": pa.array(
                            np.tile(step, len(group)), type=pa.timestamp("ns", tz="UTC")
                        ),
                        "household_id": np.repeat(group.astype("int32"), len(step)),
                        "baseline_kwh": base[:, sel].astype("float64").ravel() / 1000,
                        "flexible_kwh": flex[:, sel].astype("float64").ravel() / 1000,
                    }
                )
                if month not in writers:
                    directory = path / f"month={month:02d}"
                    directory.mkdir(parents=True)
                    writers[month] = pq.ParquetWriter(
                        directory / "part.parquet", table.schema, compression="zstd"
                    )
                writers[month].write_table(table)
    finally:
        for writer in writers.values():
            writer.close()
    np.testing.assert_array_equal(seen, ids)
    np.testing.assert_array_equal(baseline, ref.loc[hours].baseline_wh)
    np.testing.assert_array_equal(flexible, ref.loc[hours].flexible_wh)
    return {
        "city_rows": len(ids) * len(hours),
        "city_hours": len(hours),
        "city_parquet_bytes": sum(p.stat().st_size for p in path.rglob("*.parquet")),
        "city_partitions": len(writers),
        "city_input": ("portable_annual_wh" if (CITY / "embargo_day.npz").exists() else "annual_local_hourly_cache")
        if annual
        else "portable_test_hourly_chunks",
    }


def session(threads):
    from pyspark.sql import SparkSession

    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    return (
        SparkSession.builder.master(f"local[{threads}]")
        .appName("NYC historical settlement")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.adaptive.enabled", "false")
        .config("spark.sql.legacy.parquet.nanosAsLong", "true")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.sql.files.maxPartitionBytes", str(8 * 2**20))
        .getOrCreate()
    )


def scan_metrics(node):
    if node.nodeName().startswith("Scan parquet"):
        metrics = node.metrics()
        return {
            key: int(metrics.apply(key).value()) for key in ("numFiles", "filesSize")
        }
    it = node.children().iterator()
    while it.hasNext():
        value = scan_metrics(it.next())
        if value:
            return value
    return {}


def spark_query(spark, path, query):
    from pyspark.sql import functions as fn

    d = spark.read.parquet(str(path))
    if query != "all_months":
        july = pd.Timestamp("2018-07-01", tz=TZ).value
        august = pd.Timestamp("2018-08-01", tz=TZ).value
        d = d.filter(
            (fn.col("timestamp_utc") >= july) & (fn.col("timestamp_utc") < august)
        )
        if query == "july_partition":
            d = d.filter(fn.col("month") == 7)
    cols = [
        fn.sum(fn.round(fn.col(key) * 1000).cast("long")).alias(out)
        for key, out in zip(("baseline_kwh", "flexible_kwh"), VALUES)
    ]
    q = d.groupBy("timestamp_utc").agg(*cols, fn.count("*").alias("homes"))
    result = pd.DataFrame.from_records(q.collect(), columns=q.columns)
    evidence = scan_metrics(q._jdf.queryExecution().executedPlan())
    result.timestamp_utc = pd.to_datetime(result.timestamp_utc, unit="ns", utc=True)
    return result.set_index("timestamp_utc").sort_index(), evidence


def worker(args, folder):
    engine = args.worker
    started = perf_counter()
    spark = None if engine == "pandas_arrow" else session(int(engine[5:]))
    startup = perf_counter() - started
    references = {k: reference(k) for k in ("primary100", "citywide12854")}
    rows = []
    for trial in range(args.repeats + 1):
        # Alternate the query order to reduce cache-order effects. Trial zero is warm-up.
        tasks = [(s, q) for s in references for q in QUERIES]
        if trial % 2:
            tasks.reverse()
        for study, query in tasks:
            path = PANEL if study == "primary100" else folder / "city"
            ref = references[study]
            chosen = sorted(path.rglob("*.parquet"))
            if query == "july_partition":
                chosen = [p for p in chosen if "month=07" in p.parts]
            if study == "citywide12854" and not args.annual_cache:
                ref = ref.loc[ref.index.tz_convert(TZ).month >= 7]
            if query != "all_months":
                ref = ref.loc[ref.index.tz_convert(TZ).month == 7]
            started = perf_counter()
            if spark:
                computed, evidence = spark_query(spark, path, query)
            else:
                computed = arrow_hourly(
                    path,
                    7 if query != "all_months" else None,
                    query == "july_partition",
                )
                evidence = {}
            seconds = perf_counter() - started
            pd.testing.assert_frame_equal(
                computed, ref, check_dtype=False, check_freq=False
            )
            compressed = sum(p.stat().st_size for p in chosen)
            if spark and evidence != {"numFiles": len(chosen), "filesSize": compressed}:
                raise ValueError(
                    f"Unexpected physical scan: {evidence}, expected {len(chosen)} files / {compressed} bytes"
                )
            if query == "all_months" and not trial and engine == "pandas_arrow":
                settlement(computed, study).to_csv(
                    folder / f"{study}-settlement.csv", index=False
                )
            rows.append(
                dict(
                    study=study,
                    engine=engine,
                    query=query,
                    trial=trial,
                    seconds=seconds,
                    eligible_files=len(chosen),
                    candidate_file_bytes=compressed,
                    household_hours=int(computed.homes.sum()),
                    output_hours=len(computed),
                )
            )
    if spark:
        spark.stop()
    pd.DataFrame(rows).to_csv(folder / f"{engine}.csv", index=False)
    return startup


def measured(args, engine, directory):
    import psutil

    cmd = [
        sys.executable,
        "-m",
        "src.partition_benchmark",
        "--worker",
        engine,
        "--scratch",
        str(directory),
        "--repeats",
        str(args.repeats),
    ]
    if args.annual_cache:
        cmd.append("--annual-cache")
    with subprocess.Popen(
        cmd,
        cwd=ROOT,
        env={
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
    ) as child:
        process = psutil.Process(child.pid)
        peak = 0
        while child.poll() is None:
            try:
                peak = max(
                    peak,
                    sum(
                        p.memory_info().rss
                        for p in [process, *process.children(recursive=True)]
                    ),
                )
            except (psutil.NoSuchProcess, ProcessLookupError):
                pass
            sleep(0.1)
        if child.returncode:
            raise RuntimeError(
                f"{engine} query worker failed with exit code {child.returncode}"
            )
    return peak / 2**20


def benchmark(args):
    import psutil
    import pyspark

    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        folder = Path(tmp)
        started = perf_counter()
        info = stage_city(folder / "city", args.annual_cache)
        info["stage_seconds"] = perf_counter() - started
        frames, workers = [], []
        for engine in ENGINES:
            mib = measured(args, engine, folder)
            workers.append(
                dict(
                    engine=engine,
                    startup_seconds=float((folder / f"{engine}.time").read_text()),
                    session_peak_tree_rss_mib=mib,
                )
            )
            frame = pd.read_csv(folder / f"{engine}.csv")
            frames.append(frame)
            print(
                engine,
                frame.query("study=='citywide12854' and trial>0")
                .groupby("query")
                .seconds.median()
                .round(3)
                .to_dict(),
                flush=True,
            )
        timings = pd.concat(frames, ignore_index=True)
        timings.to_csv(args.output / "trials.csv", index=False)
        timing_cols = [
            "study",
            "engine",
            "query",
            "eligible_files",
            "candidate_file_bytes",
            "household_hours",
            "output_hours",
        ]
        timings.loc[timings.trial.gt(0)].groupby(timing_cols).seconds.agg(
            ["median", "min", "max"]
        ).reset_index().to_csv(args.output / "summary.csv", index=False)
        pd.DataFrame(workers).to_csv(args.output / "sessions.csv", index=False)
        for study, dest in [
            ("primary100", "primary_settlement"),
            ("citywide12854", "citywide_settlement"),
        ]:
            (args.output / f"{dest}.csv").write_bytes(
                (folder / f"{study}-settlement.csv").read_bytes()
            )
        info.update(
            host=platform(),
            available_logical_cpus=len(os.sched_getaffinity(0)),
            memory_gib=round(psutil.virtual_memory().total / 2**30, 2),
            spark=pyspark.__version__,
            pandas=pd.__version__,
            pyarrow=pa.__version__,
            timed_trials=args.repeats,
            warmups=1,
        )
        (args.output / "run.json").write_text(json.dumps(info, indent=2) + "\n")


def check(args):
    from .panel_audit import primary

    inputs = json.loads((args.output / "run.json").read_text())
    for study, values in [
        ("primary", primary()),
        ("citywide", settlement(reference("citywide12854"), "citywide12854")),
    ]:
        pd.testing.assert_frame_equal(
            pd.read_csv(args.output / f"{study}_settlement.csv"),
            values,
            rtol=1e-11,
            atol=1e-7,
        )
    rows = pd.read_csv(args.output / "trials.csv")
    measured_rows = rows.loc[rows.trial > 0]
    expected = measured_rows.groupby(["study", "engine", "query"]).seconds.median()
    summary = pd.read_csv(args.output / "summary.csv").set_index(
        ["study", "engine", "query"]
    )
    pd.testing.assert_series_equal(
        expected, summary["median"].sort_index(), check_names=False
    )
    trial_keys = ["study", "engine", "query", "trial"]
    matrix = pd.MultiIndex.from_product(
        [
            ("primary100", "citywide12854"),
            ENGINES,
            QUERIES,
            range(inputs["timed_trials"] + 1),
        ],
        names=trial_keys,
    )
    recorded = rows.set_index(trial_keys).index
    if not recorded.is_unique or not recorded.sort_values().equals(
        matrix.sort_values()
    ):
        raise ValueError("Incomplete benchmark matrix")
    for study, n, months, hours in [
        ("primary100", 100, 12, 8760),
        ("citywide12854", 12854, inputs["city_partitions"], inputs["city_hours"]),
    ]:
        for query in QUERIES:
            scope = rows[(rows.study == study) & (rows["query"] == query)]
            expected_hours = 744 if query != "all_months" else hours
            expected_files = 1 if query == "july_partition" else months
            if not (
                (scope.household_hours == n * expected_hours).all()
                and (scope.eligible_files == expected_files).all()
                and (scope.output_hours == expected_hours).all()
                and (scope.seconds > 0).all()
            ):
                raise ValueError(f"Scope/count mismatch for {study} / {query}")
    print(
        "Verified partition counts, median timings, primary hourly energy and both fixed-load settlement comparisons."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify portable artifacts without Java or a raw cache.",
    )
    parser.add_argument(
        "--annual-cache",
        action="store_true",
        help="Use the full portable 8,760-hour Wh panel, including the embargo day.",
    )
    parser.add_argument(
        "--scratch",
        type=Path,
        default=None,
        help="Parent directory for temporary Parquet files.",
    )
    parser.add_argument(
        "--output", type=Path, default=OUT, help="Directory for measurements or checks."
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", choices=ENGINES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.check:
        check(args)
    elif args.worker:
        startup = worker(args, args.scratch)
        (args.scratch / f"{args.worker}.time").write_text(str(startup))
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
