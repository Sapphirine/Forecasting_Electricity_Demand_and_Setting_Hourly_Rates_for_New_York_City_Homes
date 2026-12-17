"""Time the already selected model refit on CPU and compare it to the saved GPU predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .household_neural_inputs import load
from .household_neural import OUT, fit, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--output", type=Path, default=OUT, help="Saved CUDA study directory"
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("CPU thread count must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    study = load()
    frame, valid, *_ = study
    train, test = next(folds(frame, valid, "test"))
    selection = json.loads((args.output / "selection.json").read_text())
    if selection["device"] != "cuda":
        raise ValueError(
            "Run the CUDA study in this output directory before comparing devices"
        )
    spec = selection["selected"]
    if not spec["neural_weight"]:
        raise ValueError("Selected blend has zero neural weight")
    with threadpool_limits(limits=args.threads):
        outputs, seconds, _ = fit(
            spec["kind"], (spec["epochs"],), study, train, test, torch.device("cpu")
        )
    p = pd.read_parquet(args.output / "predictions.parquet").query("scope=='full'")
    w = spec["neural_weight"]
    point = (1 - w) * p.ridge_kwh.to_numpy() + w * outputs[spec["epochs"]].sum(
        axis=1, dtype="float64"
    )
    gpu = pd.read_csv(args.output / "timings.csv")
    gpu_ref = gpu.loc[
        (gpu.stage == "test")
        & (gpu.epochs == spec["epochs"])
        & (gpu.kind == spec["kind"])
    ].iloc[0]
    record = dict(
        cpu_threads=args.threads,
        torch=torch.__version__,
        model_spec=spec,
        cpu_fit_predict_seconds=seconds,
        gpu_fit_predict_and_cpu_parity_seconds=float(gpu_ref.seconds),
        cpu_refit_mae_kwh=float(np.abs(point - p.actual_kwh.to_numpy()).mean()),
        gpu_refit_mae_kwh=float((p.selected_kwh - p.actual_kwh).abs().mean()),
        mean_abs_refit_prediction_difference_kwh=float(
            np.abs(point - p.selected_kwh).mean()
        ),
    )
    (args.output / "cpu_refit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
