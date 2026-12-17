"""Annual ResStock query benchmark with single-thread Arrow, Spark SQL and streamed CUDA."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .panel_audit import COLUMNS, ROOT, TZ, VALUES, reference
from .partition_benchmark import (
    CACHE,
    CITY,
    QUERIES,
    city_batches,
    session,
    spark_query,
    stage_city,
)

REAL = 12_854
TILED = 100_000
ENGINES = ("cuda_tensor_engine", "pyarrow_cpu_1t", "spark_local_8t")
BATCH = 262_144
HOUR_NS = 3_600_000_000_000
OUT = ROOT / "outputs/gpu_benchmark"


def subset_reference(hours, tiled_homes=TILED):
    """Independent reference for the final, partial tile from the original meter arrays."""
    ids = pd.read_csv(CITY / "cohort.csv").household_id.to_numpy()[: tiled_homes % REAL]
    result = np.zeros((len(hours), 2), dtype=np.int64)
    for _, base, flex in city_batches(ids, hours, annual=True):
        result[:, 0] += base.sum(axis=0, dtype=np.int64)
        result[:, 1] += flex.sum(axis=0, dtype=np.int64)
    frame = pd.DataFrame(result, index=hours, columns=VALUES[:2])
    frame["homes"] = len(ids)
    return frame


def check_source_prefix(prefix, tiled_homes=TILED):
    """Regenerate the tiled remainder from the full cache or verify the released intervals."""
    roster = pd.read_csv(CITY / "cohort.csv").household_id.to_numpy()[: tiled_homes % REAL]
    if (CITY / "embargo_day.npz").is_file() or all((CACHE / f"{home}.npz").is_file() for home in roster):
        pd.testing.assert_frame_equal(
            prefix, subset_reference(prefix.index, tiled_homes), check_exact=True, check_freq=False
        )
        return
    # June 30 is the 24-hour embargo between the bundled development and test blocks.
    # Its partial-tile sum remains covered by the digest of the annual reference.
    local = prefix.index.tz_convert(TZ)
    for directory, chosen in (
        (CITY / "development", local < pd.Timestamp("2018-06-30", tz=TZ)),
        (CITY, local >= pd.Timestamp("2018-07-01", tz=TZ)),
    ):
        manifest = json.loads((directory / "manifest.json").read_text())
        expected = prefix.loc[chosen, VALUES[:2]].to_numpy()
        totals = np.zeros_like(expected)
        offset = 0
        for path in sorted(directory.glob("households-*.npz")):
            if file_sha(path) != manifest["hashes"][path.name]:
                raise ValueError(f"Meter block checksum changed in {path}")
            with np.load(path, allow_pickle=False) as block:
                take = min(len(block["household_id"]), len(roster) - offset)
                np.testing.assert_array_equal(
                    block["household_id"][:take], roster[offset : offset + take]
                )
                for j, field in enumerate(VALUES[:2]):
                    totals[:, j] += block[field][:take].sum(axis=0, dtype=np.int64)
            offset += take
            if offset == len(roster):
                break
        if offset != len(roster):
            raise ValueError(
                "Missing bundled household histories for the synthetic remainder"
            )
        np.testing.assert_array_equal(totals, expected)


def stage(folder, out, tiled_homes=TILED, staged=None):
    city = folder / "city"
    if staged is None:
        stage_city(city, annual=True)
        prefix = subset_reference(reference("citywide12854").index, tiled_homes)
    else:
        import shutil
        inputs = [staged / f"month={month:02d}" / "part.parquet" for month in range(1, 13)]
        for source in inputs:
            destination = city / source.parent.name / source.name
            destination.parent.mkdir(parents=True)
            shutil.copyfile(source, destination)
        prefix = pd.read_parquet(staged / f"prefix_{tiled_homes}.parquet")
    prefix.to_parquet(out / "engine_prefix_reference.parquet")
    copies, remaining = divmod(tiled_homes, REAL)
    for source in sorted(city.glob("month=*/part.parquet")):
        # Tile is part of the synthetic dwelling key (tile, household_id). Hard links
        # share disk blocks; engines open and decode every logical row, including copies.
        month = folder / "tiled" / source.parent.name
        for tile in range(copies):
            destination = month / f"tile={tile}" / "part.parquet"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                os.link(source, destination)
        destination = month / f"tile={copies}" / "part.parquet"
        destination.parent.mkdir(parents=True, exist_ok=True)
        parquet = pq.ParquetFile(source)
        per_home, spare = divmod(parquet.metadata.num_rows, REAL)
        if spare:
            raise ValueError(f"Incomplete month in {source}")
        left = remaining * per_home
        with pq.ParquetWriter(
            destination, parquet.schema_arrow, compression="zstd"
        ) as writer:
            for group in range(parquet.num_row_groups):
                if left == 0:
                    break
                table = parquet.read_row_group(group)
                count = min(left, len(table))
                writer.write_table(table.slice(0, count))
                left -= count
        if left:
            raise ValueError("Partial tile is missing dwelling histories")


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_batch(batch, hours):
    """Validate all addresses before CPU or GPU scatter. Inputs are hourly UTC nanoseconds."""
    if len(hours) == 0 or not (np.diff(hours.as_unit("ns").asi8) == HOUR_NS).all():
        raise ValueError("Expected continuous hourly output support")
    if batch.column(0).type != pa.timestamp("ns", tz="UTC") or any(c.null_count for c in batch.columns):
        raise ValueError("Expected complete UTC nanosecond and meter columns")
    stamps = batch.column(0).to_numpy().view("int64")
    if (stamps.min() < hours[0].value or stamps.max() > hours[-1].value
            or np.any((stamps - hours[0].value) % HOUR_NS)):
        raise ValueError("Out-of-range or off-grid meter timestamp")
    base, flex = (batch.column(i).to_numpy() for i in (1, 2))
    if (not np.isfinite(base).all() or not np.isfinite(flex).all() or (flex < 0).any()
            or (base < flex).any() or (base > 1e7).any()):
        raise ValueError("Expected finite, nonnegative household kWh with flexible load contained")


def scan_batches(path, query, threaded=False):
    if query not in QUERIES:
        raise ValueError("Unknown panel query")
    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    part = ds.field("month") == 7 if query == "july_partition" else None
    pred = None
    if query != "all_months":
        start = pd.Timestamp("2018-07-01", tz=TZ).tz_convert("UTC")
        end = pd.Timestamp("2018-08-01", tz=TZ).tz_convert("UTC")
        stamp = ds.field("timestamp_utc")
        pred = (stamp >= pa.scalar(start, pa.timestamp("ns", tz="UTC"))) & (
            stamp < pa.scalar(end, pa.timestamp("ns", tz="UTC"))
        )
    if threaded:
        yield from (b for b in dataset.to_batches(columns=COLUMNS, filter=pred if part is None else part & pred,
                    batch_size=BATCH, use_threads=True, batch_readahead=4, fragment_readahead=4) if b.num_rows)
        return
    for fragment in dataset.get_fragments(filter=part):
        for batch in fragment.to_batches(
            columns=COLUMNS,
            filter=pred,
            batch_size=BATCH,
            use_threads=False,
            batch_readahead=0,
            fragment_readahead=0,
        ):
            if batch.num_rows:
                yield batch


def arrow_result(path, query, hours, *, threaded=False):
    totals = np.zeros((len(hours), 3), dtype=np.int64)
    for batch in scan_batches(path, query, threaded):
        validate_batch(batch, hours)
        columns = {"ts": batch.column(0)}
        for j in range(1, 3):
            columns[VALUES[j - 1]] = pc.cast(
                pc.round(pc.multiply(batch.column(j), 1000)), pa.int64()
            )
        reduced = (
            pa.table(columns)
            .group_by("ts", use_threads=threaded)
            .aggregate(
                [
                    ("baseline_wh", "sum"),
                    ("flexible_wh", "sum"),
                    ("baseline_wh", "count"),
                ]
            )
        )
        stamps = reduced.column(0).to_numpy().astype("int64", copy=False)
        idx = (stamps - hours[0].value) // HOUR_NS
        for j in range(3):
            totals[idx, j] += reduced.column(j + 1).to_numpy()
    return hourly_frame(totals, hours), {}


def hourly_frame(totals, hours):
    present = totals[:, 2] > 0
    return pd.DataFrame(totals[present], columns=VALUES, index=hours[present])


def cuda_result(path, query, hours, *, threaded=False, audit_float=True):
    """Double-buffer Arrow batches in pinned memory, overlap H2D with segmented sums."""
    import torch

    transfer = torch.cuda.Stream()
    compute = torch.cuda.current_stream()
    torch.cuda.reset_peak_memory_stats()
    totals = torch.zeros((len(hours), 3), device="cuda", dtype=torch.int64)
    # Independent floating-point kWh reduction alongside the settlement-grade Wh ledger.
    float_total = torch.zeros((len(hours), 2), device="cuda", dtype=torch.float32)
    float_partial = torch.zeros_like(float_total)
    ones = torch.ones(BATCH, device="cuda", dtype=torch.int64)
    cpu_ts = [torch.empty(BATCH, dtype=torch.int64, pin_memory=True) for _ in range(2)]
    cpu_kwh = [
        torch.empty((BATCH, 2), dtype=torch.float64, pin_memory=True) for _ in range(2)
    ]
    gpu_ts = [torch.empty_like(x, device="cuda") for x in cpu_ts]
    gpu_kwh = [torch.empty_like(x, device="cuda") for x in cpu_kwh]
    time_views = [x.numpy() for x in cpu_ts]
    kwh_views = [x.numpy() for x in cpu_kwh]
    done = [None, None]
    # Reuse eight CUDA events regardless of the number of streamed batches.
    timers = [[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(2)]
    transfer_ms = compute_ms = 0.
    for i, batch in enumerate(scan_batches(path, query, threaded)):
        validate_batch(batch, hours)
        slot = i % 2
        if done[slot] is not None:
            done[slot].synchronize()
            a,b,c,d = timers[slot]
            transfer_ms += a.elapsed_time(b)
            compute_ms += c.elapsed_time(d)
        n = len(batch)
        time_views[slot][:n] = batch.column(0).to_numpy().view("int64")
        for j in range(2):
            kwh_views[slot][:n, j] = batch.column(j + 1).to_numpy()
        before, copied, start, end = timers[slot]
        with torch.cuda.stream(transfer):
            before.record()
            gpu_ts[slot][:n].copy_(cpu_ts[slot][:n], non_blocking=True)
            gpu_kwh[slot][:n].copy_(cpu_kwh[slot][:n], non_blocking=True)
            copied.record()
        compute.wait_event(copied)
        start.record()
        idx = (gpu_ts[slot][:n] - hours[0].value).div(HOUR_NS, rounding_mode="floor")
        val = gpu_kwh[slot][:n]
        wh = (val * 1000).round().to(torch.int64)
        totals[:, :2].index_add_(0, idx, wh)
        totals[:, 2].index_add_(0, idx, ones[:n])
        if audit_float:
            float_partial.zero_()
            float_partial.index_add_(0, idx, val.float())
            float_total.add_(float_partial)
        end.record()
        done[slot] = end
    torch.cuda.synchronize()
    for slot, (a,b,c,d) in enumerate(timers):
        if done[slot] is not None:
            transfer_ms += a.elapsed_time(b)
            compute_ms += c.elapsed_time(d)
    values = totals.cpu().numpy()
    if audit_float:
        float_error = np.abs(float_total.cpu().numpy() - values[:, :2] / 1000)
        np.testing.assert_allclose(float_total.cpu().numpy(), values[:, :2] / 1000, atol=0.01, rtol=2e-5)
    details = dict(
        transfer_seconds=transfer_ms / 1000,
        kernel_seconds=compute_ms / 1000,
        peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20,
        float32_max_error_kwh=float(float_error.max()) if audit_float else None,
    )
    return hourly_frame(values, hours), details


@contextmanager
def rss_sample():
    """Sample this Python process and its descendants, including Spark's JVM."""
    process = psutil.Process()
    record = [0]
    stop = threading.Event()

    def sample():
        while True:
            usage = 0
            for p in [process, *process.children(recursive=True)]:
                try:
                    usage += p.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            record[0] = max(record[0], usage / 2**20)
            if stop.wait(0.05):
                return

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    try:
        yield record
    finally:
        stop.set()
        monitor.join()


def worker(folder, out, engine, warm_repeats, tiled_homes=TILED):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    started = perf_counter()
    spark = None
    version = pa.__version__
    device = "CPU, single Arrow compute thread"
    if engine == "spark_local_8t":
        spark = session(8)
        version = spark.version
        device = spark.sparkContext.master
        if not version.startswith("4.2.") or device != "local[8]":
            raise ValueError(f"Requested Spark 4.2 local[8], got {version} {device}")
    elif engine == "cuda_tensor_engine":
        import torch

        torch.cuda.init()
        torch.set_num_threads(1)
        version = torch.__version__
        device = torch.cuda.get_device_name()
    startup = perf_counter() - started
    real = reference("citywide12854")
    tiled = real * (tiled_homes // REAL) + pd.read_parquet(
        out / "engine_prefix_reference.parquet"
    )
    rows, evidence = [], []
    try:
        for homes, dirname, source in ((REAL, "city", real), (tiled_homes, "tiled", tiled)):
            path = folder / dirname
            for trial in range(warm_repeats + 1):
                for query in reversed(QUERIES) if trial % 2 else QUERIES:
                    expected = (
                        source
                        if query == "all_months"
                        else source[source.index.tz_convert(TZ).month == 7]
                    )
                    files = (
                        list(path.rglob("*.parquet"))
                        if query != "july_partition"
                        else list((path / "month=07").rglob("*.parquet"))
                    )
                    nbytes = sum(p.stat().st_size for p in files)
                    with rss_sample() as peak:
                        tick = perf_counter()
                        if spark:
                            result, metrics = spark_query(spark, path, query)
                            if metrics != {"numFiles": len(files), "filesSize": nbytes}:
                                raise AssertionError(f"Unexpected SQL files: {metrics}")
                            details = {}
                        elif engine == "cuda_tensor_engine":
                            result, details = cuda_result(path, query, real.index)
                        else:
                            result, details = arrow_result(path, query, real.index)
                        seconds = perf_counter() - tick
                    pd.testing.assert_frame_equal(
                        result, expected, check_freq=False, check_exact=True
                    )
                    rows.append(
                        dict(
                            workload="panel_aggregation",
                            homes=homes,
                            engine=engine,
                            version=version,
                            device=device,
                            query=query,
                            trial=trial,
                            rows=int(result.homes.sum()),
                            output_hours=len(result),
                            files=len(files),
                            candidate_bytes=nbytes,
                            seconds=seconds,
                            startup_seconds=startup,
                            peak_rss_mib=peak[0],
                            **details,
                        )
                    )
                    if trial == 0:
                        evidence.append(
                            result.assign(
                                panel_homes=homes, engine=engine, query=query
                            ).reset_index()
                        )
                    print(
                        f"{engine} {homes} {query} trial {trial}: {seconds:.3f}s",
                        flush=True,
                    )
    finally:
        if spark:
            spark.stop()
    pd.DataFrame(rows).to_csv(folder / f"trials_{engine}.csv", index=False)
    pd.concat(evidence, ignore_index=True).to_parquet(
        folder / f"hourly_{engine}.parquet", index=False
    )


def summarize(trials):
    columns = [
        "workload",
        "homes",
        "engine",
        "version",
        "device",
        "query",
        "rows",
        "output_hours",
        "files",
        "candidate_bytes",
    ]
    rows = []
    for key, group in trials.groupby(columns, sort=True):
        cold = group[group.trial.eq(0)].iloc[0]
        warm = group[group.trial.gt(0)]
        seconds = warm.seconds.median()
        rows.append(
            dict(zip(columns, key))
            | dict(
                cold_seconds=cold.seconds,
                warm_seconds=seconds,
                rows_per_second=cold.rows / seconds,
                cold_transfer_seconds=cold.transfer_seconds,
                warm_kernel_seconds=warm.kernel_seconds.dropna().median()
                if warm.kernel_seconds.notna().any()
                else np.nan,
                peak_rss_mib=group.peak_rss_mib.max(),
                peak_vram_mib=group.peak_vram_mib.max(),
                source_quarter_hour_equivalents=4 * cold.rows,
            )
        )
    return pd.DataFrame(rows)


def collect(folder, out, warm_repeats, tiled_homes=TILED, engines=ENGINES):
    frames = [pd.read_csv(folder / f"trials_{engine}.csv") for engine in engines]
    trials = pd.concat(frames, ignore_index=True)
    trials.to_csv(out / "engine_trials.csv", index=False)
    summary = summarize(trials)
    summary.to_csv(out / "engine_summary.csv", index=False)
    hourly = pd.concat(
        [pd.read_parquet(folder / f"hourly_{engine}.parquet") for engine in engines],
        ignore_index=True,
    )
    hourly.to_parquet(out / "engine_hourly.parquet", index=False)
    meta = dict(
        warm_repeats=warm_repeats,
        engines=list(engines),
        batch_rows=BATCH,
        prefix_reference_sha256=file_sha(out / "engine_prefix_reference.parquet"),
        reference_source_sha256=file_sha(CITY / "annual_hourly.parquet"),
        roster_sha256=file_sha(CITY / "cohort.csv"),
        source="Annual 2018 upgrade 0 NYC ResStock household-hour meter pairs, integer Wh.",
        tiled_homes=tiled_homes,
        tiling=f"{tiled_homes // REAL} full logical file copies and the first {tiled_homes % REAL:,} households in cohort order. Key is (tile, household_id). Full files share storage via hard links. Engines scan every logical copy.",
        timing="Cold is first query execution within the engine process. OS page cache retained. Warm is median subsequent wall time, startup and staging excluded. CUDA transfer and kernel durations sum separate stream events and may overlap host decoding. VRAM is peak allocated PyTorch CUDA memory, RSS includes the process tree.",
    )
    (out / "engine_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return check_engines(out)


def run_engines(out=OUT, warm_repeats=1, tiled_homes=TILED, staged=None, *, engines=ENGINES):
    """Isolate engines and stage the annual and synthetic Parquet layouts once."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if tuple(engines) not in (ENGINES, ("cuda_tensor_engine",)):
        raise ValueError("Expected all panel engines or a CUDA-only panel run")
    if warm_repeats < 1:
        raise ValueError("At least one timed warm repetition is required")
    with tempfile.TemporaryDirectory(prefix="gpu-panel-") as tmp:
        folder = Path(tmp)
        stage(folder, out, tiled_homes, staged)
        for engine in engines:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.gpu_system_engines",
                    "--tiled-homes", str(tiled_homes),
                    "--worker",
                    engine,
                    "--scratch",
                    str(folder),
                    "--output",
                    str(out),
                    "--warm-repeats",
                    str(warm_repeats),
                ],
                check=True,
                cwd=ROOT,
                env={
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
            )
        return collect(folder, out, warm_repeats, tiled_homes, engines)


def check_engines(out=OUT):
    """Replay every hourly integer ledger using CPU-only comparisons."""
    out = Path(out)
    meta = json.loads((out / "engine_metadata.json").read_text())
    real = reference("citywide12854")
    prefix = pd.read_parquet(out / "engine_prefix_reference.parquet")
    if (
        file_sha(out / "engine_prefix_reference.parquet")
        != meta["prefix_reference_sha256"]
        or file_sha(CITY / "annual_hourly.parquet") != meta["reference_source_sha256"]
        or file_sha(CITY / "cohort.csv") != meta["roster_sha256"]
    ):
        raise ValueError("Engine replay input digest changed")
    tiled_homes = meta.get("tiled_homes", TILED)
    engines = tuple(meta.get("engines", ENGINES))
    if engines not in (ENGINES, ("cuda_tensor_engine",)):
        raise ValueError("Unexpected engines in the panel receipt")
    if not prefix.index.equals(real.index) or not prefix.homes.eq(tiled_homes % REAL).all():
        raise ValueError("Incomplete partial-tile verification ledger")
    check_source_prefix(prefix, tiled_homes)
    tiled = real * (tiled_homes // REAL) + prefix
    data = pd.read_parquet(out / "engine_hourly.parquet")
    trials = pd.read_csv(out / "engine_trials.csv")
    summary = pd.read_csv(out / "engine_summary.csv")
    pd.testing.assert_frame_equal(
        summary, summarize(trials), check_exact=False, rtol=1e-12, atol=1e-12
    )
    keys = ["homes", "engine", "query", "trial"]
    grid = pd.MultiIndex.from_product(
        [[REAL, tiled_homes], engines, QUERIES, range(meta["warm_repeats"] + 1)], names=keys
    )
    if not grid.sort_values().equals(trials.set_index(keys).index.sort_values()):
        raise ValueError("Missing panel engine trial or scope")
    cuda = trials.engine.eq("cuda_tensor_engine")
    if (
        not trials.seconds.gt(0).all()
        or not trials.peak_rss_mib.gt(0).all()
        or not (
            trials.loc[cuda, ["transfer_seconds", "kernel_seconds", "peak_vram_mib"]]
            > 0
        )
        .all()
        .all()
        or not trials.loc[cuda, "float32_max_error_kwh"].ge(0).all()
    ):
        raise ValueError("Invalid measured query telemetry")
    if len(data) != len(engines) * 2 * (8760 + 2 * 744):
        raise ValueError("Missing hourly output rows")
    for row in summary.itertuples(index=False):
        expected = real if row.homes == REAL else tiled
        if row.query != "all_months":
            expected = expected[expected.index.tz_convert(TZ).month == 7]
        if row.engine == "cuda_tensor_engine":
            scope_trials = trials[
                cuda & trials.homes.eq(row.homes) & trials["query"].eq(row.query)
            ]
            float_bound = 0.01 + 2e-5 * expected[VALUES[:2]].to_numpy().max() / 1000
            if scope_trials.float32_max_error_kwh.max() > float_bound:
                raise ValueError("Auxiliary float32 ledger exceeds its precision bound")
        num_files = (1 if row.query == "july_partition" else 12) * (
            1 if row.homes == REAL else (tiled_homes + REAL - 1) // REAL
        )
        if (
            row.files != num_files
            or row.rows != row.homes * len(expected)
            or row.output_hours != len(expected)
        ):
            raise ValueError(
                f"Incorrect scan cardinality for {row.engine} {row.query} {row.homes}"
            )
        actual = data.loc[
            data.panel_homes.eq(row.homes)
            & data.engine.eq(row.engine)
            & data["query"].eq(row.query)
        ]
        actual = actual.set_index("timestamp_utc")[VALUES].sort_index()
        pd.testing.assert_frame_equal(
            actual, expected, check_exact=True, check_freq=False
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--worker", choices=ENGINES)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--warm-repeats", type=int, default=1)
    parser.add_argument("--tiled-homes", type=int, choices=(100000, 250000), default=TILED)
    args = parser.parse_args()
    if args.worker:
        worker(args.scratch, args.output, args.worker, args.warm_repeats, args.tiled_homes)
    elif args.check:
        print(check_engines(args.output).to_string(index=False))
    else:
        print(run_engines(args.output, args.warm_repeats, args.tiled_homes).to_string(index=False))
