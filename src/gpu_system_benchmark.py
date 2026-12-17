"""Time citywide Arrow, Spark, CUDA and daily household tariff execution. Replay on CPU."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .gpu_system_engines import ENGINES, OUT, check_engines, run_engines
from .gpu_tariff_benchmark import check_tariff_runs, check_tariffs, run_tariffs


def trial_directories(path):
    """Include all four archived trials when checking the delivered benchmark."""
    path = Path(path).resolve()
    if path != OUT.resolve():
        return [path]
    trials = [path, path / "a100", path / "a100/matched100k", path / "l4"]
    for trial in trials:
        for name in ("engine_metadata.json", "summary.csv"):
            if not (trial / name).is_file():
                raise ValueError(f"Missing benchmark file {trial / name}")
    receipts = {*path.rglob("engine_metadata.json"), *path.rglob("summary.csv")}
    return trials + sorted({p.parent for p in receipts}.difference(trials))


def summary(out):
    panel = pd.read_csv(out / "engine_summary.csv")
    tariffs = pd.concat(
        [
            pd.read_csv(out / f"tariff_{e}.csv")
            for e in ["numpy_cpu", "cuda_tensor_engine"]
        ],
        ignore_index=True,
    )
    result = pd.concat([panel, tariffs], ignore_index=True)
    result["end_to_end_rows_per_second"] = np.where(
        result.workload.eq("panel_aggregation"),
        result.rows / result.warm_seconds,
        result.rows / result.cold_seconds,
    )
    return result.sort_values(["workload", "homes", "query", "engine"]).reset_index(
        drop=True
    )


def main(default_output=OUT, default_stage=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Replay energy, tariff volumes and schedules on CPU from the saved trial receipts",
    )
    parser.add_argument(
        "--warm-repeats", type=int, default=1, help="Warm full passes per panel query"
    )
    parser.add_argument(
        "--household-batch",
        type=int,
        default=1536,
        help="Maximum households in a materialized response tensor",
    )
    parser.add_argument("--tiled-homes", type=int, choices=[100000, 250000], default=100000)
    parser.add_argument("--cuda-panel-only", action="store_true",
                        help="Reuse external CPU panel baselines and time CUDA panel scans only")
    parser.add_argument("--staged", type=Path, default=default_stage)
    args = parser.parse_args()
    if args.warm_repeats < 1 or args.household_batch < 1:
        parser.error("Set a positive repeat count and household batch size")
    if args.check:
        directories = trial_directories(args.output)
        # The measured runs used the same 184 daily grids. Rebuild them once.
        check_tariff_runs(directories)
        verified = 0
        for folder in directories:
            check_engines(folder)
            frame = summary(folder)
            pd.testing.assert_frame_equal(
                frame, pd.read_csv(folder / "summary.csv"), check_dtype=False, rtol=1e-12, atol=1e-9
            )
            verified += len(frame)
        print(f"Verified {verified} panel and tariff measurements in {len(directories)} hardware runs.", flush=True)
        return
    else:
        import torch

        if not torch.cuda.is_available():
            parser.error(
                "A CUDA device is required for new timings. Use --check to replay on CPU."
            )
        engines = ("cuda_tensor_engine",) if args.cuda_panel_only else ENGINES
        run_engines(args.output, args.warm_repeats, args.tiled_homes, args.staged, engines=engines)
        run_tariffs(args.output, chunk=args.household_batch)
        frame = summary(args.output)
        frame.to_csv(args.output / "summary.csv", index=False)
        check_engines(args.output)
        check_tariffs(args.output)
    print(f"Verified {len(frame)} panel and tariff measurements.", flush=True)


if __name__ == "__main__":
    main()
