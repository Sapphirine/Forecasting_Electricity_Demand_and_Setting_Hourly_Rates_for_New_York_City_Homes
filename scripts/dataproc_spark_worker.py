"""Repeat identical Spark queries on existing immutable GCS objects and a job-local HDFS replica."""
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
import struct
import sys
from time import perf_counter

from pyspark.sql import SparkSession, functions as F

BUCKET = "REPLACE_GCP_PROJECT-e6893-us-central1"
REAL, TILED = 12_854, 250_000
JULY_NS = 1_530_417_600_000_000_000  # 2018-07-01 04:00:00Z
AUGUST_NS = 1_533_096_000_000_000_000  # 2018-08-01 04:00:00Z


def materialize():
    import pyarrow.fs as fs
    import pyarrow.parquet as pq

    gcs = fs.GcsFileSystem()
    if gcs.get_file_info(f"{BUCKET}/inputs/tiled/_SUCCESS").type != fs.FileType.NotFound:
        raise FileExistsError("An existing staged tile must not be replaced")
    copies, remaining = divmod(TILED, REAL)

    def write_tile(task):
        month, tile = task
        source = f"{BUCKET}/inputs/annual/month={month:02d}/part.parquet"
        dest = f"{BUCKET}/inputs/tiled/month={month:02d}/tile={tile}/part.parquet"
        if tile < copies:
            gcs.copy_file(source, dest)
        else:
            with gcs.open_input_file(source) as content:
                parquet = pq.ParquetFile(content)
                per_home, spare = divmod(parquet.metadata.num_rows, REAL)
                if spare:
                    raise ValueError(f"Incomplete dwelling records in {source}")
                left = remaining * per_home
                with gcs.open_output_stream(dest) as stream:
                    with pq.ParquetWriter(stream, parquet.schema_arrow, compression="zstd") as writer:
                        for group in range(parquet.num_row_groups):
                            if not left:
                                break
                            table = parquet.read_row_group(group)
                            count = min(left, len(table))
                            writer.write_table(table.slice(0, count))
                            left -= count
                if left:
                    raise ValueError(f"Incomplete partial tile {dest}")

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(write_tile, (
            (month, tile) for month in range(1, 13) for tile in range(copies + 1)
        )))
    with gcs.open_output_stream(f"{BUCKET}/inputs/tiled/_SUCCESS") as ready:
        ready.write(b"")


def plan(spark, path, query):
    frame = spark.read.parquet(path)
    if query != "all_months":
        frame = frame.filter(F.col("timestamp_utc").between(JULY_NS, AUGUST_NS - 1))
    if query == "july_partition":
        frame = frame.filter(F.col("month") == 7)
    return frame.groupBy("timestamp_utc").agg(
        F.sum(F.round(F.col("baseline_kwh") * 1000).cast("long")).alias("baseline_wh"),
        F.sum(F.round(F.col("flexible_kwh") * 1000).cast("long")).alias("flexible_wh"),
        F.count("*").alias("row_count"),
    )

def signature(rows, homes, query):
    expected = 8760 if query == "all_months" else 744
    if len(rows) != expected or any(row.row_count != homes for row in rows):
        raise ValueError("Incomplete Spark ledger")
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda r: r.timestamp_utc):
        digest.update(struct.pack("<4q", row.timestamp_utc, row.baseline_wh, row.flexible_wh, row.row_count))
    return digest.hexdigest()


def stage_hdfs(spark, source, target):
    jvm = spark.sparkContext._jvm
    conf = spark.sparkContext._jsc.hadoopConfiguration()
    src, dest = (jvm.org.apache.hadoop.fs.Path(path) for path in (source, target))
    if not jvm.org.apache.hadoop.fs.FileUtil.copy(src.getFileSystem(conf), src, dest.getFileSystem(conf),
                                                  dest, False, conf):
        raise RuntimeError("Unable to stage the immutable HDFS copy")


def run_query(spark, path, query):
    return plan(spark, path, query).collect()


def main(result_uri, mode):
    from pyarrow import fs

    if mode not in ("pilot", "full") or not result_uri.startswith(f"gs://{BUCKET}/results/e6893-nyc-spark-"):
        raise ValueError("Choose a project validation prefix and run mode")
    start = perf_counter()
    spark = (SparkSession.builder.appName("E6893 NYC price ledger " + mode)
             .config("spark.sql.legacy.parquet.nanosAsLong", "true")
             .config("spark.sql.parquet.filterPushdown", "true")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", 28)
             .getOrCreate())
    gcs = fs.GcsFileSystem()
    results, plans, stages = [], {}, {}
    document = dict(mode=mode, version=spark.version, application_id=spark.sparkContext.applicationId,
                    filter_pushdown=spark.conf.get("spark.sql.parquet.filterPushdown"),
                    session_s=perf_counter()-start, stage_s=stages, plans=plans, trials=results)
    target = result_uri.removeprefix("gs://") + "/" + mode + ".json"
    if gcs.get_file_info(target).type != fs.FileType.NotFound:
        raise FileExistsError(target)
    def record():
        with gcs.open_output_stream(target) as stream:
            stream.write(json.dumps(document, sort_keys=True, indent=2).encode())
    try:
        for homes, folder in ((REAL, "annual"), (TILED, "tiled")):
            if mode == "pilot" and homes == TILED:
                break
            source = f"gs://{BUCKET}/inputs/{folder}"
            local = f"/tmp/e6893-{spark.sparkContext.applicationId}/{folder}"
            for phase, path in (("gcs", source), ("hdfs", local)):
                if phase == "hdfs":
                    t = perf_counter()
                    stage_hdfs(spark, source, path)
                    stages[folder] = perf_counter() - t
                queries = ["all_months", "july_partition", "july_timestamp"]
                if mode == "pilot":
                    queries = queries[1:]
                for repeat in range(2 if mode == "pilot" else 4):
                    # Rotate which plan runs first in successive rounds.
                    offset = repeat % len(queries)
                    for query in queries[offset:] + queries[:offset]:
                        t = perf_counter()
                        frame = plan(spark, path, query)
                        hours = frame.collect()
                        elapsed = perf_counter() - t
                        digest = signature(hours, homes, query)
                        results.append(dict(homes=homes, query=query, phase=phase, repeat=repeat,
                                            hours=len(hours), rows=homes*len(hours), seconds=elapsed, sha256=digest))
                        if repeat == 0:
                            scan = [line.strip() for line in frame._jdf.queryExecution().executedPlan().toString()
                                    .splitlines() if "PushedFilters" in line]
                            plans[f"{folder}/{phase}/{query}"] = scan[:1]
                        print(homes, phase, query, repeat, round(elapsed, 3), digest, flush=True)
                    record()
        document["complete"] = True
        record()
    finally:
        spark.stop()


if __name__ == "__main__":
    main(*sys.argv[1:])
