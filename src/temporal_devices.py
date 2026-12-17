"""Fresh-process hardware replay for the first weather-informed weekly fit."""

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import psutil
import torch

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .temporal import (
    OUT,
    TEST,
    fit_arrays,
    load_inputs,
    prepare,
    sync,
    weekly_windows,
    configure_torch,
)


def peak_rss_mib():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def worker(device, epochs, temp):
    configure_torch()
    f, x, good, windows, past = load_inputs()
    cutoff, week = next(weekly_windows(f.index))
    train = good & (f.index < cutoff)
    data = prepare(f, x["weather"], windows, past, train, week)
    full = prepare(f, x["weather"], windows, past, train, f.index >= TEST)
    cpu_forecast, _, cpu_net, _ = fit_arrays(data, "cpu", epochs)
    # Reuse the CPU weights to isolate backend inference error on all 4,417 rows.
    model = copy.deepcopy(cpu_net).to(device).eval()
    batch = full[2].to(device)
    with torch.inference_mode():
        cpu_result = cpu_net(full[2]).numpy()
        accelerated = model(batch).cpu().numpy()
    error = abs(cpu_result - accelerated) * full[4]
    np.testing.assert_allclose(cpu_result, accelerated, atol=0.00002, rtol=0.000002)
    rss_before = psutil.Process().memory_info().rss / 2**20
    fit_arrays(data, device, epochs)
    trials = []
    for repeat in range(1, 4):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        pred, _, _, timing = fit_arrays(data, device, epochs)
        diff = np.max(abs(pred - cpu_forecast))
        np.testing.assert_allclose(pred, cpu_forecast, atol=0.001, rtol=1e-6)
        trials.append(
            dict(
                device=device,
                repeat=repeat,
                **timing,
                cuda_peak_tensor_mib=torch.cuda.max_memory_allocated() / 2**20
                if device == "cuda"
                else 0,
                cuda_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20
                if device == "cuda"
                else 0,
                process_rss_before_warmup_mib=rss_before,
                process_peak_rss_mib=peak_rss_mib(),
                independent_training_max_abs_diff_kwh=diff,
            )
        )
    batches = []
    for count in [24, 168, len(batch)]:
        for mode in ["resident", "host_roundtrip"]:
            with torch.inference_mode():

                def calculate():
                    if mode == "resident":
                        return model(batch[:count])
                    return model(full[2][:count].to(device)).cpu()

                for _ in range(5):
                    calculate()
                for repeat in range(1, 6):
                    sync(device)
                    start = time.perf_counter()
                    for _ in range(25):
                        calculate()
                    sync(device)
                    elapsed = (time.perf_counter() - start) / 25
                    batches.append(
                        dict(
                            device=device,
                            mode=mode,
                            batch_rows=count,
                            repeat=repeat,
                            milliseconds=elapsed * 1000,
                            rows_per_second=count / elapsed,
                        )
                    )
    pd.DataFrame(trials).to_csv(temp / f"fit_{device}.csv", index=False)
    pd.DataFrame(batches).to_csv(temp / f"batch_{device}.csv", index=False)
    return dict(
        device=device, rows=len(batch), same_weight_max_abs_diff_kwh=float(error.max())
    )


def profile(output, epochs, devices):
    with tempfile.TemporaryDirectory() as tempname:
        temp = Path(tempname)
        parity = []
        for device in devices:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    device,
                    "--epochs",
                    str(epochs),
                    "--temp",
                    str(temp),
                ],
                check=True,
            )
            parity.append(json.loads((temp / f"parity_{device}.json").read_text()))
        for name, filename in [
            ("fit", "device_trials.csv"),
            ("batch", "batch_inference.csv"),
        ]:
            pd.concat(
                [pd.read_csv(temp / f"{name}_{device}.csv") for device in devices],
                ignore_index=True,
            ).to_csv(output / filename, index=False)
    (output / "device_parity.json").write_text(json.dumps(parity, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--worker", choices=["cpu", "cuda"], help=argparse.SUPPRESS)
    parser.add_argument("--epochs", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--temp", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        result = worker(args.worker, args.epochs, args.temp)
        (args.temp / f"parity_{args.worker}.json").write_text(json.dumps(result))
    else:
        run = json.loads((args.output / "run.json").read_text())
        profile(args.output, run["epochs"], run["device"])
