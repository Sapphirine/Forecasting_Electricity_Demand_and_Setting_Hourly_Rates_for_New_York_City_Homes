"""Compare pandas and local Spark SQL on the same physical annual ResStock files."""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "forecast"
RAW = ROOT / "data" / "raw" / "resstock" / "profiles"
CONTEXT = ROOT / "data" / "processed" / "context.parquet"
ENERGY = "out.electricity.total.energy_consumption"
NS_HOUR = 3_600_000_000_000


def profiles(n):
    table = ROOT / "data" / ("processed" if n <= 100 else "scaling") / "cohort.csv"
    ids = pd.read_csv(table).household_id.head(n)
    paths = [RAW / f"{i}-0.parquet" for i in ids]
    if len(paths) != n or any(not p.is_file() for p in paths):
        raise FileNotFoundError(f"Fetch the {n} original profile files before benchmarking.")
    return paths


def local_pandas(paths):
    portfolio = None
    for path in paths:
        raw = pd.read_parquet(path, columns=["timestamp", ENERGY])
        # Source interval-end timestamps are local standard time throughout the year.
        utc_hour = (raw.timestamp.astype("int64") + 5 * NS_HOUR - NS_HOUR // 4) // NS_HOUR
        agg = raw[ENERGY].groupby(utc_hour).agg(["sum", "size"])
        portfolio = agg if portfolio is None else portfolio.add(agg)
    context = pd.read_parquet(CONTEXT, columns=["timestamp_utc", "da_usd_mwh"])
    context.index = context.timestamp_utc.astype("int64") // NS_HOUR
    joined = portfolio.join(context, validate="one_to_one")
    return pd.DataFrame({"hour": joined.index, "kwh": joined["sum"], "n": joined["size"],
                         "da_value": joined["sum"] * joined.da_usd_mwh / 1000.0}).reset_index(drop=True)


def local_spark(paths, spark):
    raw = spark.read.parquet(*map(str, paths))
    raw.selectExpr("timestamp", f"`{ENERGY}` AS kwh").createOrReplaceTempView("intervals")
    spark.read.parquet(str(CONTEXT)).select("timestamp_utc", "da_usd_mwh").createOrReplaceTempView("context")
    # The int64 nanosecond compatibility setting preserves exact timestamps; join
    # keys are integer physical hours since the epoch in both input tables.
    query = f"""
        WITH hourly AS (
            SELECT (timestamp + {5 * NS_HOUR - NS_HOUR // 4}) DIV {NS_HOUR} AS hour,
                   SUM(kwh) AS kwh, COUNT(*) AS n
            FROM intervals
            GROUP BY (timestamp + {5 * NS_HOUR - NS_HOUR // 4}) DIV {NS_HOUR}
        )
        SELECT h.hour, h.kwh, h.n, h.kwh * c.da_usd_mwh / 1000.0 AS da_value
        FROM hourly h JOIN context c ON h.hour = c.timestamp_utc DIV {NS_HOUR}
        ORDER BY h.hour
    """
    return spark.sql(query).toPandas()


def worker(engine, n, dest):
    paths = profiles(n)
    started = time.perf_counter()
    if engine == "spark":
        from pyspark.sql import SparkSession
        os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
        spark = (SparkSession.builder.master("local[2]").appName("EECS6893 profile scaling")
                 .config("spark.ui.enabled", "false").config("spark.sql.session.timeZone", "UTC")
                 .config("spark.sql.legacy.parquet.nanosAsLong", "true")
                 .config("spark.sql.shuffle.partitions", "4")
                 .config("spark.sql.sources.parallelPartitionDiscovery.parallelism", "4")
                 .config("spark.ui.showConsoleProgress", "false").getOrCreate())
        version = spark.version
        setup_done = time.perf_counter()
        result = local_spark(paths, spark)
    else:
        version = pd.__version__
        setup_done = time.perf_counter()
        result = local_pandas(paths)
    finished = time.perf_counter()
    if len(result) != 8760 or not (result.n == n * 4).all() or result.isna().any().any():
        raise ValueError("Benchmark output lost intervals or failed the context join.")
    result.to_parquet(dest / f"{engine}.parquet", index=False)
    record = dict(engine=engine, version=version, households=n, raw_intervals=int(result.n.sum()),
                  raw_parquet_bytes=sum(p.stat().st_size for p in paths),
                  startup_seconds=setup_done - started, transform_seconds=finished - setup_done,
                  total_kwh=float(result.kwh.sum()), total_da_value_usd=float(result.da_value.sum()))
    (dest / f"{engine}.json").write_text(json.dumps(record))
    if engine == "spark":
        spark.stop()


def measured(engine, n, directory):
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", engine,
               "--sizes", str(n), "--temp", str(directory)]
    with subprocess.Popen(command, cwd=directory) as child:
        root = psutil.Process(child.pid)
        peak = 0
        while child.poll() is None:
            try:
                family = [root] + root.children(recursive=True)
                rss = sum(p.memory_info().rss for p in family if p.is_running())
                peak = max(peak, rss)
            except (psutil.NoSuchProcess, ProcessLookupError):
                pass
            time.sleep(0.10)
        if child.returncode:
            raise RuntimeError(f"{engine} benchmark worker exited with {child.returncode}.")
    row = json.loads((directory / f"{engine}.json").read_text())
    row["peak_process_tree_rss_mib"] = round(peak / 2**20, 1)
    return row


def benchmark(sizes, repeats):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for n in sizes:
            for rep in range(repeats):
                # Alternate the engine order. Each trial gets a fresh process/JVM.
                engines = ["pandas", "spark"] if rep % 2 == 0 else ["spark", "pandas"]
                for engine in engines:
                    row = measured(engine, n, directory)
                    print(f"{n} households / {engine}: {row['transform_seconds']:.2f}s", flush=True)
                    rows.append(dict(repeat=rep + 1, **row))
                p = pd.read_parquet(directory / "pandas.parquet").sort_values("hour")
                s = pd.read_parquet(directory / "spark.parquet").sort_values("hour")
                np.testing.assert_array_equal(p[["hour", "n"]], s[["hour", "n"]])
                np.testing.assert_allclose(p[["kwh", "da_value"]], s[["kwh", "da_value"]],
                                           rtol=1e-11, atol=1e-9)
                if n == 100:
                    core = pd.read_parquet(ROOT / "data/processed/households.parquet")
                    total = core.groupby("timestamp_utc").baseline_kwh.sum()
                    np.testing.assert_array_equal(total.index.asi8 // NS_HOUR, p.hour)
                    np.testing.assert_allclose(total, p.kwh, rtol=1e-11, atol=1e-9)
    pd.DataFrame(rows).to_csv(OUT / "scaling.csv", index=False)
    (OUT / "scaling_environment.json").write_text(json.dumps({
        "platform": platform.platform(), "logical_cpus": os.cpu_count(),
        "ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
        "spark_master": "local[2]", "shuffle_partitions": 4,
        "storage": "local filesystem, OS page cache left enabled",
        "measurement": "fresh worker per trial, JVM start reported separately, process-tree RSS sampled every 100ms",
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[10, 100, 1000])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--worker", choices=["pandas", "spark"], help=argparse.SUPPRESS)
    parser.add_argument("--temp", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.sizes[0], args.temp)
    else:
        benchmark(args.sizes, args.repeats)
