"""Run selected project experiments on an attached Colab L4, with optional full Chronos tuning."""

import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXPERIMENTS = dict(
    A="expA_chronos2_covariates.py",
    B="expB_multizone_stgat.py",
    C="expC_physical_2r2c_mpc.py",
    D="expD_citywide_12854_bilevel.py",
    E="expE_bge_qwen7b_verifier.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS)
    )
    parser.add_argument(
        "--full-finetune",
        action="store_true",
        help="Experiment A updates all Chronos-2 parameters in bfloat16 with validation early stopping",
    )
    parser.add_argument(
        "--chronos-output", type=Path, help="Override the experiment A output directory"
    )
    parser.add_argument("--fit-steps", type=int, default=500)
    parser.add_argument("--fit-batch-size", type=int, default=48)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.full_finetune and "A" not in args.experiments:
        parser.error("--full-finetune requires experiment A")
    if args.fit_steps < 1 or args.fit_batch_size < 1:
        parser.error("Training steps and batch size must be positive")
    import torch

    if not torch.cuda.is_available():
        parser.error("Select a GPU runtime in Colab")
    print(
        torch.cuda.get_device_name(0),
        f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB",
        flush=True,
    )
    if args.full_finetune and not torch.cuda.is_bf16_supported():
        parser.error("Choose an L4 or another bfloat16-capable GPU for full tuning")
    for experiment in args.experiments:
        cmd = [sys.executable, str(HERE / EXPERIMENTS[experiment]), "--device", "cuda"]
        if args.smoke:
            cmd += ["--smoke"]
        if experiment == "A" and args.chronos_output is not None:
            cmd += ["--output", str(args.chronos_output.resolve())]
        if experiment == "A" and args.full_finetune:
            cmd += [
                "--adaptation",
                "full",
                "--fit-steps",
                str(args.fit_steps),
                "--fit-batch-size",
                str(args.fit_batch_size),
            ]
        subprocess.run(cmd, cwd=HERE.parent, check=True)


if __name__ == "__main__":
    main()
