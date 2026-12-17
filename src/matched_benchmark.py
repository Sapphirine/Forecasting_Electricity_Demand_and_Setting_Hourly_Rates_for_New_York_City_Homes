"""Matched-batch CPU/CUDA postings and integer Wh scans on a single A100 host.

Every tariff pass includes loading the compact input blocks, generating the 105
price candidates, compiling the reservation plans, data movement and collecting
the household witness and portfolio ledger. Query time begins after the single
verified staging pass. GPU event intervals are nested diagnostics.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import torch

from .gpu_system_engines import (
    REAL,
    BATCH,
    QUERIES,
    stage,
    reference,
    file_sha,
    arrow_result,
    cuda_result,
)
from .gpu_tariff_benchmark import inputs, process_size, CANDIDATES
from .panel_audit import ROOT, TZ

SYNTHETIC = 250000
LAYOUT = ROOT / "outputs/gpu_benchmark/gcp_cloud/tile_manifest.json"


def scan(folder, annual, out, pilot, repeats):
    start = perf_counter()
    manifest = json.loads(LAYOUT.read_text())
    stage(folder, out, SYNTHETIC, staged=annual)
    for row in manifest["files"]:
        if (
            file_sha(folder / f"city/month={row['month']:02d}/part.parquet")
            != row["sha256"]
        ):
            raise ValueError("Annual source no longer matches the reference manifest")
    if (
        file_sha(annual / f"prefix_{SYNTHETIC}.parquet")
        != manifest["layouts"][str(SYNTHETIC)]["prefix_sha256"]
    ):
        raise ValueError("Unverified partial tile")
    base = reference("citywide12854")
    tail = pd.read_parquet(annual / f"prefix_{SYNTHETIC}.parquet")
    staged = perf_counter() - start
    trials = []
    for homes, directory in [(REAL, "city"), (SYNTHETIC, "tiled")]:
        if pilot and homes != REAL:
            break
        full = base if homes == REAL else base * (SYNTHETIC // REAL) + tail
        for query in ["july_partition", "july_timestamp"] if pilot else QUERIES:
            expected = (
                full
                if query == "all_months"
                else full[full.index.tz_convert(TZ).month == 7]
            )
            for repeat in range(repeats):
                for engine in (
                    ["arrow", "cuda"] if repeat % 2 == 0 else ["cuda", "arrow"]
                ):
                    t = perf_counter()
                    if engine == "arrow":
                        actual, info = arrow_result(
                            folder / directory, query, base.index, threaded=True
                        )
                    else:
                        actual, info = cuda_result(
                            folder / directory,
                            query,
                            base.index,
                            threaded=True,
                            audit_float=False,
                        )
                    elapsed = perf_counter() - t
                    pd.testing.assert_frame_equal(
                        actual, expected, check_exact=True, check_freq=False
                    )
                    table = np.column_stack(
                        (
                            actual.index.as_unit("ns").asi8,
                            actual[["baseline_wh", "flexible_wh", "homes"]],
                        )
                    )
                    digest = hashlib.sha256(table.astype("<i8").tobytes()).hexdigest()
                    trials.append(
                        dict(
                            engine=engine,
                            homes=homes,
                            query=query,
                            repeat=repeat,
                            hours=len(expected),
                            rows=homes * len(expected),
                            sha256=digest,
                            seconds=elapsed,
                            **info,
                        )
                    )
                    print(
                        "annual",
                        homes,
                        query,
                        repeat,
                        engine,
                        round(elapsed, 3),
                        flush=True,
                    )
                    pd.DataFrame(trials).to_csv(out / "scans.csv", index=False)
    return staged


def tariffs(out, pilot, repeats):
    records, oracle = [], None
    for repeat in range(repeats):
        steps = [("numpy", 1536), ("cuda", 1536), ("numpy", REAL), ("cuda", REAL)]
        for engine, batch in steps[repeat:] + steps[:repeat]:
            gc.collect()
            if engine == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            data = inputs()
            if pilot:
                data = (*data[:5], data[5][:2])
            setup = perf_counter() - start
            result, table = process_size(data, REAL, engine == "cuda", batch)
            if engine == "cuda":
                torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if oracle is None:
                oracle = table
                oracle.to_parquet(
                    out / "tariff_ledger.parquet", index=False, compression="zstd"
                )
            pd.testing.assert_frame_equal(
                oracle, table, check_exact=False, atol=1e-7, rtol=1e-12
            )
            error = float((oracle.delivered_kwh - table.delivered_kwh).abs().max())
            if result["schedules"] != REAL * CANDIDATES * (2 if pilot else 184):
                raise ValueError("Missing tariff schedules")
            records.append(
                dict(
                    engine=engine,
                    batch=batch,
                    repeat=repeat,
                    setup_s=setup,
                    process_s=result["cold_seconds"],
                    kernel_s=result["warm_kernel_seconds"],
                    h2d_s=result["h2d_event_seconds"],
                    seconds=elapsed,
                    max_kwh_error=error,
                    schedules=result["schedules"],
                    rows=result["rows"],
                    peak_vram_mib=result["peak_vram_mib"],
                    peak_rss_mib=result["peak_rss_mib"],
                )
            )
            print("tariffs", engine, batch, repeat, round(elapsed, 3), flush=True)
            pd.DataFrame(records).to_csv(out / "tariffs.csv", index=False)
            del table, data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annual", type=Path, required=True)
    p.add_argument("--mode", choices=("bench-pilot", "bench-full"), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("Requires an A100 for the matched worker trial")
    args.output.mkdir(exist_ok=True, parents=True)
    pilot = args.mode == "bench-pilot"
    repeats = 1 if pilot else 4
    pa.set_cpu_count(8)
    pa.set_io_thread_count(8)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as scratch:
        staging = scan(Path(scratch), args.annual, args.output, pilot, repeats)
    tariffs(args.output, pilot, repeats)
    meta = dict(
        hardware=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        pyarrow=pa.__version__,
        pandas=pd.__version__,
        arrow_threads=pa.cpu_count(),
        io_threads=pa.io_thread_count(),
        cpu_count=os.cpu_count(),
        stage_seconds=staging,
        mode=args.mode,
        repeats=repeats,
        scan_batch=BATCH,
        base_sha256=os.getenv("BASE_SHA256"),
        source_tar_sha256=os.getenv("REVISION_SHA256"),
        worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
