"""Regenerate all controls in a disposable work area. Never overwrite project ledgers."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def compare(reference, calculated):
    import pandas as pd
    from prepare import require

    # Extra trajectories are regenerated in scratch even with a compact reference package.
    paths = sorted(
        p.relative_to(reference) for p in reference.rglob("*") if p.suffix in {".parquet", ".csv"}
    )
    for relative in paths:
        method = pd.read_csv if relative.suffix == ".csv" else pd.read_parquet
        old, new = method(reference / relative), method(calculated / relative)
        pd.testing.assert_frame_equal(
            old,
            new,
            check_exact=False,
            atol=1e-6,
            rtol=1e-10,
            check_dtype=False,
            obj=relative.as_posix(),
        )
    require(len(paths) >= 14, "Incomplete reference")
    print(f"Matched {len(paths)} reference files.")


def replay(work: Path, jobs: int):
    from load_inputs import HERE, SCENARIOS, inputs
    from score import main as score
    from simulate import PRICE_ARMS, run

    start = perf_counter()
    cache = work / "cache"
    output = work / "results"
    for s in SCENARIOS:
        inputs(s, cache / s)
    steps = [(s, price, cache / s, output / s) for s in SCENARIOS for price in PRICE_ARMS]
    if jobs == 1:
        for task in steps:
            run(*task)
    else:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as workers:
            futures = [workers.submit(run, *task) for task in steps]
            for task in futures:
                task.result()
    score(cache, output)
    compare(HERE / "results", output)
    print(
        f"Verified all six fixed-price trajectories in {perf_counter() - start:.1f} CPU replay wall seconds."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, choices=range(1, 7), default=2)
    p.add_argument("--work", type=Path, help="Create and retain a separate work directory")
    args = p.parse_args()
    if args.work:
        args.work.mkdir(parents=True, exist_ok=False)
        replay(args.work, args.jobs)
    else:
        with tempfile.TemporaryDirectory(prefix="nyc-thermal-") as directory:
            replay(Path(directory), args.jobs)
