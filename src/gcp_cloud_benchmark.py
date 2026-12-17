"""Measure native BigQuery and Dataproc against the independent annual integer ledger."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import signal
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from .gcp_project import BILLING_SHA256, BUCKET, PROJECT, REGION, gcloud, session, verify_project
from .gpu_system_engines import REAL, arrow_result, check_source_prefix, reference
from .panel_audit import ROOT, TZ

OUT = ROOT / "outputs/gpu_benchmark/gcp_cloud"
TILED = 250_000
SIZES = (REAL, TILED)
PRICE_TIB = 6.25
MAX_QUERY_BYTES = 100 * 2**30
BUDGET_BYTES = int(4 / PRICE_TIB * 2**40)

QUERIES = ("all_months", "july_partition", "july_unpartitioned")
FIELDS = ["baseline_wh", "flexible_wh", "row_count"]
SPARK_HARDWARE = dict(master="n2-standard-4", workers=3, worker="n2-standard-8",
                      master_vcpus=4, worker_vcpus=8, disk_type="pd-balanced", master_disk_gb=100)
SPARK_RATES = dict(master_hourly=0.194236, worker_hourly=0.388472, management_vcpu_hourly=0.01,
                   disk_gb_monthly=0.10, hours_per_month=730)

JULY = "timestamp_utc >= TIMESTAMP '2018-07-01 04:00:00+00' AND timestamp_utc < TIMESTAMP '2018-08-01 04:00:00+00'"


def hourly_spark_cost(hardware, pricing):
    workers = hardware["workers"]
    cpu = hardware["master_vcpus"] + workers * hardware["worker_vcpus"]
    disks = hardware["master_disk_gb"] + workers * hardware["worker_disk_gb"]
    return (pricing["master_hourly"] + workers * pricing["worker_hourly"]
            + cpu * pricing["management_vcpu_hourly"]
            + disks * pricing["disk_gb_monthly"] / pricing["hours_per_month"])


def stage_manifest(staged, path):
    files = [{"month": month, "sha256": sha256(staged / f"month={month:02d}/part.parquet")}
             for month in range(1, 13)]
    layouts = {}
    for homes in (100_000, TILED):
        copies, prefix = divmod(homes, REAL)
        layouts[str(homes)] = dict(rows=homes * 8760, full_tiles=copies,
                                   partial_tile=prefix, logical_files=12 * (copies + 1),
                                   prefix_sha256=sha256(staged / f"prefix_{homes}.parquet"))
    save_json(path, dict(real_homes=REAL, hours=8760, files=files, layouts=layouts,
                         partial_rule="first homes in the frozen cohort roster"))

def check_materialized_tile(out, prefix):
    """Download only the twelve partial objects and scan their integer ledger."""
    verify_project()
    tile = TILED // REAL
    with TemporaryDirectory() as temporary:
        temporary = Path(temporary)

        def fetch(month):
            name = f"month={month:02d}/tile={tile}/part.parquet"
            local = temporary / name
            local.parent.mkdir(parents=True)
            object_name = f"gs://{BUCKET}/inputs/tiled/{name}"
            gcloud("storage", "cp", object_name, str(local))
            return dict(object=object_name, bytes=local.stat().st_size, sha256=sha256(local))

        with ThreadPoolExecutor(max_workers=4) as pool:
            objects = list(pool.map(fetch, range(1, 13)))
        actual, _ = arrow_result(temporary, "all_months", prefix.index)
        pd.testing.assert_frame_equal(actual, prefix, check_exact=True, check_freq=False)
        actual.to_parquet(out / "materialized_prefix_250000.parquet")
        save_json(out / "materialized_prefix_objects.json", objects)


def verify_teardown(out):
    """Confirm the study project has released its regional training and Spark resources."""
    with session() as client:
        parent = f"https://{REGION}-aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/{REGION}"

        def vertex_records(kind):
            page = None
            while True:
                options = {"pageSize": 50}
                if page:
                    options["pageToken"] = page
                response = client.get(f"{parent}/{kind}", params=options, timeout=30)
                response.raise_for_status()
                data = response.json()
                yield from data.get(kind, [])
                page = data.get("nextPageToken")
                if not page:
                    return

        terminal = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}
        counts = dict(
            compute_instances=len(json.loads(gcloud("compute", "instances", "list", "--format=json"))),
            dataproc_clusters=len(json.loads(gcloud("dataproc", "clusters", "list",
                                                  f"--region={REGION}", "--format=json"))),
            vertex_endpoints=sum(1 for _ in vertex_records("endpoints")),
            active_vertex_jobs=sum(job["state"] not in terminal for job in vertex_records("customJobs")),
        )
    if any(counts.values()):
        raise RuntimeError(f"Study resources still present: {counts}")
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "teardown.json", dict(project=PROJECT, region=REGION,
                                         verified_utc=datetime.now(timezone.utc).isoformat(), **counts))
    print(f"Verified teardown in {PROJECT}: {counts}", flush=True)


def sql_receipt(job):
    return dict(job_id=job.job_id, bytes_processed=job.total_bytes_processed,
                bytes_billed=job.total_bytes_billed, slot_ms=job.slot_millis,
                cache_hit=bool(job.cache_hit))


def bigquery_run(prefix, out, dataset_id):
    from google.cloud import bigquery

    out.mkdir(parents=True, exist_ok=True)
    with session() as authorized:
        client = bigquery.Client(project=PROJECT, credentials=authorized.credentials, location=REGION)
        dataset = bigquery.Dataset(f"{PROJECT}.{dataset_id}")
        dataset.location = REGION
        dataset.default_table_expiration_ms = 86_400_000
        client.create_dataset(dataset)
        stage_jobs = []
        jobs = []
        billed = 0
        try:
            def query(sql, cache=False, *, name=None):
                nonlocal billed
                config = bigquery.QueryJobConfig(
                    use_query_cache=cache, maximum_bytes_billed=min(MAX_QUERY_BYTES, BUDGET_BYTES - billed)
                )
                started = perf_counter()
                job = client.query(sql, job_config=config)
                try:
                    rows = list(job.result(timeout=1500))
                except BaseException:
                    if job.running():
                        job.cancel()
                    raise
                record = sql_receipt(job)
                billed += record["bytes_billed"] or 0
                record["seconds"] = perf_counter() - started
                if name:
                    record["purpose"] = name
                    stage_jobs.append(record)
                return rows, record

            def table(name):
                return f"{PROJECT}.{dataset_id}.{name}"

            def load(sources, dest, config):
                job = client.load_table_from_uri(sources, table(dest), job_config=config)
                job.result(timeout=480)
                stage_jobs.append(dict(job_id=job.job_id, purpose=f"load {dest}", output_rows=job.output_rows))

            for n, layout in ((REAL, "real"), (TILED, "tiled")):
                base = f"gs://{BUCKET}/inputs/bq_{layout}/"
                hive = bigquery.HivePartitioningOptions()
                hive.mode = "AUTO"
                hive.source_uri_prefix = base
                for name, partitioned in ((f"meter_{n}", True), (f"flat_{n}", False)):
                    config = bigquery.LoadJobConfig(
                        source_format="PARQUET", write_disposition="WRITE_TRUNCATE",
                        clustering_fields=["household_id", "tile"], hive_partitioning=hive,
                    )
                    if partitioned:
                        config.time_partitioning = bigquery.TimePartitioning(
                            type_=bigquery.TimePartitioningType.MONTH, field="month"
                        )
                    load([f"{base}*"], name, config)
                    if client.get_table(table(name)).num_rows != n * 8760:
                        raise ValueError(f"Wrong native BigQuery row count for {name}")

            for n in SIZES:
                expected = scope_reference(prefix, n)
                for q in QUERIES:
                    name = f"flat_{n}" if q == "july_unpartitioned" else f"meter_{n}"
                    where = ""
                    if q != "all_months":
                        where = f"WHERE {JULY}"
                    if q == "july_partition":
                        where += " AND month = DATE '2018-07-01'"
                    sql = f"""SELECT UNIX_MICROS(timestamp_utc) * 1000 AS timestamp_utc,
                        SUM(CAST(ROUND(baseline_kwh * 1000) AS INT64)) AS baseline_wh,
                        SUM(CAST(ROUND(flexible_kwh * 1000) AS INT64)) AS flexible_wh,
                        COUNT(*) AS row_count FROM `{table(name)}` {where} GROUP BY timestamp_utc"""
                    # The first BI call populates result caching. Only the second is
                    # measured as a warm BI query, with the actual cache-hit bit retained.
                    for phase, caching in (("uncached", False), ("cache_fill", True), ("bi_repeat", True)):
                        hourly, row = query(sql, caching)
                        hours = [dict(item) for item in hourly]
                        compare_hours(hours, expected, q)
                        row.update(engine="bigquery_serverless", homes=n, query=q, phase=phase, hours=hours)
                        jobs.append(row)
                        print(n, q, phase, row["job_id"], f"{row['seconds']:.3f}s", flush=True)
                        save_json(out / "bigquery_trials.json", jobs)
            save_json(out / "bigquery_setup.json", stage_jobs)
        except BaseException:
            save_json(out / "bigquery_setup.json", stage_jobs)
            raise
        finally:
            client.delete_dataset(dataset, delete_contents=True, not_found_ok=True)


def scope_reference(prefix, homes):
    real = reference("citywide12854").rename(columns={"homes": "row_count"})
    if homes == REAL:
        return real
    if homes != TILED:
        raise ValueError(f"Unexpected portfolio {homes}")
    return real * (TILED // REAL) + prefix.rename(columns={"homes": "row_count"})


def compare_hours(hours, expected, query):
    if query != "all_months":
        expected = expected.loc[expected.index.tz_convert(TZ).month == 7]
    actual = pd.DataFrame(hours)[["timestamp_utc", *FIELDS]]
    actual["timestamp_utc"] = pd.to_datetime(actual.timestamp_utc, unit="ns", utc=True)
    actual = actual.set_index("timestamp_utc").sort_index()
    pd.testing.assert_frame_equal(actual, expected[FIELDS], check_exact=True, check_freq=False)
    return actual


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    temp.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(trials, prefix, spark_hourly_usd=None):
    rows = []
    for record in trials:
        homes, query = record["homes"], record["query"]
        actual = compare_hours(record["hours"], scope_reference(prefix, homes), query)
        if not np.isfinite(record["seconds"]) or record["seconds"] <= 0:
            raise ValueError("Invalid wall time")
        rows_out = int(actual.row_count.sum())
        cost = ((record["bytes_billed"] or 0) / 2**40 * PRICE_TIB
                if record["engine"] == "bigquery_serverless" else record["seconds"] / 3600 * spark_hourly_usd)
        del_cols = {"hours"}
        rows.append({**{key: val for key, val in record.items() if key not in del_cols},
                     "rows": rows_out, "output_hours": len(actual),
                     "rows_per_second": rows_out / record["seconds"], "cost_usd": cost,
                     "usd_per_billion_rows": 1e9 * cost / rows_out,
                     "hourly_sha256": hashlib.sha256(actual.to_csv().encode()).hexdigest()})
    result = pd.DataFrame(rows)
    keys = ["engine", "homes", "query", "phase"]
    if result.duplicated(keys).any():
        raise ValueError("Duplicate cloud timing scopes")
    return result.sort_values(keys).reset_index(drop=True)


def report(out, prefix_path, worker_disk_gb=150, spark_job_id=None):
    prefix = pd.read_parquet(prefix_path)
    check_source_prefix(prefix, TILED)
    prefix.to_parquet(out / "prefix_250000.parquet")
    receipts = ["bigquery_trials.json", "bigquery_setup.json"]
    receipts = [file for file in receipts if (out / file).is_file()]
    records = json.loads((out / "bigquery_trials.json").read_text()) if "bigquery_trials.json" in receipts else []
    hardware = None
    spark_hourly_usd = None
    if (out / "spark.json").is_file():
        if not spark_job_id:
            raise ValueError("Dataproc job ID is required for the distributed trials")
        hardware = dict(SPARK_HARDWARE, worker_disk_gb=worker_disk_gb)
        spark_hourly_usd = hourly_spark_cost(hardware, SPARK_RATES)
        receipts.append("spark.json")
        records.extend({**r, "engine": "dataproc_spark_28vcpu", "job_id": spark_job_id}
                       for r in json.loads((out / "spark.json").read_text()))
    save_json(out / "cloud_trials.json", records)
    receipts += ["cloud_trials.json", "prefix_250000.parquet"]
    receipts += [name for name in ("tile_manifest.json", "dataproc_job.json", "dataproc_cluster.json", "teardown.json",
                                     "materialized_prefix_250000.parquet", "materialized_prefix_objects.json")
                 if (out / name).is_file()]
    summarize(records, prefix, spark_hourly_usd).to_csv(out / "cloud_engine_summary.csv", index=False)
    receipt = dict(project=PROJECT, billing_sha256=BILLING_SHA256, region=REGION, bigquery_price_per_tib=PRICE_TIB,
                   spark_hourly_usd=spark_hourly_usd, spark_job_id=spark_job_id,
                   spark_hardware=hardware, spark_list_rates=SPARK_RATES,
                   sha256={file: sha256(out / file) for file in receipts})
    save_json(out / "run_receipt.json", receipt)
    check(out)


def check(out):
    receipt = json.loads((out / "run_receipt.json").read_text())
    if "billing" in receipt or (
        receipt["project"], receipt["billing_sha256"], receipt["region"], receipt["bigquery_price_per_tib"]
    ) != (PROJECT, BILLING_SHA256, REGION, PRICE_TIB):
        raise ValueError("Mismatched cloud project, billing digest, region or price")
    for file, digest in receipt["sha256"].items():
        if sha256(out / file) != digest:
            raise ValueError(f"Cloud receipt mismatch in {file}")
    prefix = pd.read_parquet(out / "prefix_250000.parquet")
    check_source_prefix(prefix, TILED)
    if "materialized_prefix_250000.parquet" in receipt["sha256"]:
        actual_prefix = pd.read_parquet(out / "materialized_prefix_250000.parquet")
        pd.testing.assert_frame_equal(actual_prefix, prefix, check_exact=True, check_freq=False)
        objects = json.loads((out / "materialized_prefix_objects.json").read_text())
        assert len(objects) == 12 and len({item["object"] for item in objects}) == 12
    if not prefix.index.equals(reference("citywide12854").index) or not prefix.homes.eq(TILED % REAL).all():
        raise ValueError("Incomplete partial-tile ledger")
    trials = json.loads((out / "cloud_trials.json").read_text())
    hardware = receipt["spark_hardware"]
    if hardware:
        assert receipt["spark_list_rates"] == SPARK_RATES
        assert {key: hardware[key] for key in SPARK_HARDWARE} == SPARK_HARDWARE
        assert receipt["spark_hourly_usd"] == hourly_spark_cost(hardware, SPARK_RATES)
        assert all(r["job_id"] == receipt["spark_job_id"] for r in trials if r["engine"] == "dataproc_spark_28vcpu")
    if hardware and "dataproc_cluster.json" in receipt["sha256"]:
        cluster = json.loads((out / "dataproc_cluster.json").read_text())["config"]
        for node, count in (("master", 1), ("worker", hardware["workers"])):
            config = cluster[f"{node}Config"]
            assert config["numInstances"] == count
            assert config["machineTypeUri"].endswith("/" + hardware[node])
            assert config["diskConfig"]["bootDiskSizeGb"] == hardware[f"{node}_disk_gb"]
            assert config["diskConfig"]["bootDiskType"] == hardware["disk_type"]
    if "bigquery_setup.json" in receipt["sha256"]:
        setup = json.loads((out / "bigquery_setup.json").read_text())
        assert {r["purpose"]: r["output_rows"] for r in setup} == {
            f"load {layout}_{n}": n * 8760 for n in SIZES for layout in ("meter", "flat")
        }
    if "teardown.json" in receipt["sha256"]:
        teardown = json.loads((out / "teardown.json").read_text())
        assert (teardown["project"], teardown["region"]) == (PROJECT, REGION)
        assert all(teardown[key] == 0 for key in
                   ("compute_instances", "dataproc_clusters", "vertex_endpoints", "active_vertex_jobs"))
    result = summarize(trials, prefix, receipt["spark_hourly_usd"])
    pd.testing.assert_frame_equal(result, pd.read_csv(out / "cloud_engine_summary.csv"),
                                  check_dtype=False, rtol=1e-12, atol=1e-12)
    for engine, phases in (("bigquery_serverless", ("uncached", "cache_fill", "bi_repeat")),
                           ("dataproc_spark_28vcpu", ("gcs", "hdfs"))):
        rows = result[result.engine == engine]
        if rows.empty:
            continue
        if engine == "bigquery_serverless":
            uncached = rows.loc[rows.phase == "uncached"]
            repeated = rows.loc[rows.phase == "bi_repeat"]
            assert uncached.bytes_processed.gt(0).all() and uncached.cache_hit.eq(False).all()
            assert repeated.cache_hit.eq(True).all() and repeated.cost_usd.eq(0).all()
        grid = {(n, q, phase) for n in SIZES for q in QUERIES for phase in phases}
        assert set(zip(rows.homes, rows["query"], rows.phase)) == grid
    assert len(result) > 0
    print(f"Verified {len(result)} cloud trials and all hourly ledgers.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--dataset", default="e6893_cloud_benchmark")
    parser.add_argument("--bigquery", action="store_true")
    parser.add_argument("--worker-disk-gb", type=int, default=150)
    parser.add_argument("--manifest", type=Path, help="Write the 100k and 250k tile definitions from staged Parquet")
    parser.add_argument("--spark-job-id")
    parser.add_argument("--verify-spark-prefix", action="store_true")
    parser.add_argument("--teardown", action="store_true", help="Check for any remaining cloud resources")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(args.output)
        return
    if args.teardown:
        verify_teardown(args.output)
        return
    if args.prefix is None:
        parser.error("--prefix is required to verify the source tile")
    if args.manifest:
        stage_manifest(args.prefix.parent, args.manifest)
        if not args.bigquery:
            return
    if args.bigquery:
        def interrupted(signum, frame):
            raise SystemExit(128 + signum)
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, interrupted)
        bigquery_run(pd.read_parquet(args.prefix), args.output, args.dataset)
    if args.verify_spark_prefix:
        check_materialized_tile(args.output, pd.read_parquet(args.prefix))
    report(args.output, args.prefix, args.worker_disk_gb, args.spark_job_id)


if __name__ == "__main__":
    main()
