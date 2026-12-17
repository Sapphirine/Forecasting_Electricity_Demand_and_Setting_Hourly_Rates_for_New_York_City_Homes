"""Weekly neural demand forecasts, as-of prediction intervals, and CPU/CUDA timings."""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

# Deterministic CUDA BLAS configuration must precede importing torch.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .forecast import (
    OUT as CORE,
    PROCESSED,
    REFIT_END,
    SEED,
    TEST,
    TRAIN_END,
    TZ,
    VALID,
    features,
    score,
    weekly_windows,
)
from .weather_forecast import ROOT

OUT = ROOT / "outputs" / "temporal"
ARMS = ["no_weather", "weather"]
WINDOW = 4
HIDDEN = 16
BATCH = 256
EPOCH_GRID = [3, 6, 9]
ALPHA = 0.20


class TemporalNet(nn.Module):
    """A learned four-hour kernel corrects weekly persistence for each target."""

    def __init__(self, channels):
        super().__init__()
        self.kernel = nn.Conv1d(channels, HIDDEN, kernel_size=WINDOW)
        self.head = nn.Sequential(
            nn.SiLU(), nn.Linear(HIDDEN, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, 1)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, windows):
        return self.head(self.kernel(windows).squeeze(-1)).squeeze(-1)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def window_indices(index):
    # Hours at the start of a day replicate its first forecast row. Every row in a
    # window was constructed from the same day's eligible weather cycle and cutoff.
    local_days = pd.Series(index.tz_convert(TZ).date, index=index)
    row = np.arange(len(index))
    offset = local_days.groupby(local_days, sort=False).cumcount().to_numpy()
    return np.maximum(
        row[:, None] - np.arange(WINDOW - 1, -1, -1), (row - offset)[:, None]
    )


def load_inputs():
    w = pd.read_parquet(ROOT / "data/weather/day_ahead.parquet").set_index(
        "timestamp_utc"
    )
    c = pd.read_parquet(PROCESSED / "context.parquet").set_index("timestamp_utc")
    f = c.join(w, validate="one_to_one")
    hh = pd.read_parquet(PROCESSED / "households.parquet")
    f["portfolio_kwh"] = hh.groupby("timestamp_utc").baseline_kwh.sum()
    assert (f.assumed_available_utc <= f.decision_utc).all()
    assert ((f.index - pd.Timedelta(hours=47)) <= f.decision_utc).all()
    windows = window_indices(f.index)
    # Both arms train on precisely the same rows. The first seven days lack a weekly lag.
    x = {arm: features(f, "portfolio_kwh", arm).to_numpy() for arm in ARMS}
    good = np.isfinite(x["weather"]).all(axis=1)[windows].all(axis=1)
    past = f.portfolio_kwh.shift(168).to_numpy()
    return f, x, good, windows, past


def prepare(f, x, windows, past, train, evaluate):
    # Compute statistics across the training *hours*, before expanding the four-hour windows.
    center, scale = x[train].mean(axis=0), x[train].std(axis=0)
    scale[scale < 1e-8] = 1
    residual = f.portfolio_kwh.to_numpy() - past
    average, spread = residual[train].mean(), residual[train].std()

    def rows(mask):
        raw = x[windows[mask]]
        values = ((raw - center) / scale).transpose(0, 2, 1)
        return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))

    labels = torch.tensor((residual[train] - average) / spread, dtype=torch.float32)
    return rows(train), labels, rows(evaluate), past[evaluate] + average, spread


def fit_arrays(data, device, epochs, checkpoints=()):
    x, y, hold, base, spread = data
    # Each fit starts at the same CPU-generated initialization and receives the
    # same CPU-shuffled minibatch order on either backend.
    torch.manual_seed(SEED)
    net = TemporalNet(x.shape[1])
    sync(device)
    started = time.perf_counter()
    net = net.to(device)
    x, y, hold = x.to(device), y.to(device), hold.to(device)
    sync(device)
    copied = time.perf_counter()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.003, weight_decay=0.01, foreach=False
    )
    shuffle = torch.Generator(device="cpu").manual_seed(SEED)
    validation = {}

    def predictions():
        with torch.inference_mode():
            return np.maximum(0, base + spread * net(hold).cpu().numpy())

    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(x), generator=shuffle).to(device)
        for ix in order.split(BATCH):
            estimate = net(x[ix])
            loss = nn.functional.smooth_l1_loss(estimate, y[ix], beta=0.5)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch in checkpoints:
            validation[epoch] = predictions()
    sync(device)
    fitted = time.perf_counter()
    pred = predictions()
    sync(device)
    ended = time.perf_counter()
    timing = dict(
        transfer_seconds=copied - started,
        train_seconds=fitted - copied,
        predict_seconds=ended - fitted,
        train_hours=len(x),
        forecast_hours=len(hold),
    )
    return pred, validation, net, timing


def tune(f, inputs, good, windows, past):
    train = good & (f.index < TRAIN_END)
    validation = good & (f.index >= VALID) & (f.index < REFIT_END)
    rows = []
    for arm in ARMS:
        data = prepare(f, inputs[arm], windows, past, train, validation)
        _, candidates, _, _ = fit_arrays(data, "cpu", max(EPOCH_GRID), EPOCH_GRID)
        for epoch, prediction in candidates.items():
            mae = np.mean(np.abs(f.portfolio_kwh[validation] - prediction))
            rows.append(dict(arm=arm, epochs=epoch, validation_mae_kwh=mae))
    scores = pd.DataFrame(rows)
    epoch = int(scores.groupby("epochs").validation_mae_kwh.mean().idxmin())
    return epoch, scores


def replay(f, inputs, good, windows, past, epochs, devices):
    pred = pd.read_parquet(CORE / "predictions.parquet").set_index("timestamp_utc")
    pred = pred[
        [
            "actual_kwh",
            "decision_utc",
            "fit_history_end_utc",
            "no_weather_kwh",
            "weather_kwh",
            "naive_kwh",
            "temp_c",
        ]
    ].rename(
        columns={
            "no_weather_kwh": "ridge_no_weather",
            "weather_kwh": "ridge_weather",
            "naive_kwh": "weekly_naive",
        }
    )
    runtimes = []
    for num, (end, week) in enumerate(weekly_windows(f.index)):
        assert end < f.decision_utc[week].min() and good[week].all()
        assert (
            pred.fit_history_end_utc.loc[f.index[week]].eq(end.tz_convert("UTC")).all()
        )
        train = good & (f.index < end)
        for arm in ARMS:
            data = prepare(f, inputs[arm], windows, past, train, week)
            for device in devices:
                forecasts, _, _, times = fit_arrays(data, device, epochs)
                pred.loc[f.index[week], f"temporal_{arm}_{device}"] = forecasts
                runtimes.append(
                    dict(
                        origin=num + 1,
                        fit_history_end_utc=end.tz_convert("UTC"),
                        device=device,
                        arm=arm,
                        **times,
                    )
                )
    return pred, pd.DataFrame(runtimes)


def calibrated(pred, columns):
    # Whole past local day labels are available after their interval ends. At
    # 04:00 yesterday, the most recent *complete* eligible day is two days ago.
    local = pred.index.tz_convert(TZ)
    days = local.tz_localize(None).normalize()
    rows = []
    for date in days.unique():
        end_day = date - pd.Timedelta(days=1)
        start_day = end_day - pd.Timedelta(days=28)
        older = (days >= start_day) & (days < end_day)
        if days[older].nunique() < 14:
            continue
        day = days == date
        calibration_end = pred.index[older].max() + pd.Timedelta(hours=1)
        assert calibration_end <= pred.decision_utc[day].min()
        n = int(older.sum())
        rank = min(n - 1, math.ceil((n + 1) * (1 - ALPHA)) - 1)
        for col in columns:
            residual = (pred[col][older] - pred.actual_kwh[older]).abs().to_numpy()
            radius = np.partition(residual, rank)[rank]
            points = pred[col][day].to_numpy()
            actual = pred.actual_kwh[day].to_numpy()
            lo, hi = np.maximum(0, points - radius), points + radius
            outside = np.maximum(lo - actual, 0) + np.maximum(actual - hi, 0)
            rows.append(
                pd.DataFrame(
                    dict(
                        timestamp_utc=pred.index[day],
                        model=col,
                        actual_kwh=actual,
                        point_kwh=points,
                        lower_kwh=lo,
                        upper_kwh=hi,
                        previous_residuals=n,
                        last_calibration_end_utc=calibration_end,
                        decision_utc=pred.decision_utc[day].to_numpy(),
                        covered=(actual >= lo) & (actual <= hi),
                        width_kwh=hi - lo,
                        interval_score_kwh=hi - lo + (2 / ALPHA) * outside,
                    )
                )
            )
    return pd.concat(rows, ignore_index=True)


def figure(intervals, results, output):
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.8), layout="constrained")
    cols = [
        "weekly_naive",
        "ridge_no_weather",
        "ridge_weather",
        "temporal_no_weather_cpu",
        "temporal_weather_cpu",
    ]
    labels = [
        "Weekly",
        "Ridge\nhistory",
        "Ridge\nweather",
        "Temporal\nhistory",
        "Temporal\nweather",
    ]
    sc = results.set_index("model")
    axes[0].bar(
        labels,
        sc.loc[cols, "mae"],
        color=["#78878a", "#b35a34", "#00776f", "#b35a34", "#00776f"],
    )
    axes[0].set_ylabel("MAE (kWh per hour)")
    axes[0].set_title("Forecast errors across the 184 held-out days", loc="left")
    show = intervals[intervals.model == "temporal_weather_cpu"].set_index(
        "timestamp_utc"
    )
    show.index = show.index.tz_convert(TZ)
    show = show.loc["2018-07-16":"2018-07-19"]
    axes[1].fill_between(
        show.index,
        show.lower_kwh,
        show.upper_kwh,
        color="#a6d4c9",
        label="80% interval",
    )
    axes[1].plot(
        show.index, show.point_kwh, color="#00776f", label="Temporal + weather", lw=1.3
    )
    axes[1].plot(
        show.index, show.actual_kwh, color="#1b3744", label="Baseline load", lw=1.2
    )
    axes[1].set(
        ylabel="Portfolio demand (kW)",
        title="First four delivery days with eligible calibration history",
    )
    axes[1].legend(ncol=3, frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "temporal_forecasts.png", dpi=175)
    plt.close(fig)


def configure_torch():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "both"],
        default="auto",
        help="auto compares both devices if CUDA is available; cpu is fully local",
    )
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    configure_torch()
    if args.device == "both" and not torch.cuda.is_available():
        raise SystemExit(
            "CPU and CUDA were requested, but this PyTorch installation cannot run CUDA."
        )
    devices = (
        ["cpu", "cuda"]
        if args.device != "cpu" and torch.cuda.is_available()
        else ["cpu"]
    )
    f, x, good, w, past = load_inputs()
    epochs, tuning = tune(f, x, good, w, past)
    print(
        f"Selected {epochs} epochs on validation; replaying all weekly origins on {devices}.",
        flush=True,
    )
    pred, runs = replay(f, x, good, w, past, epochs, devices)
    columns = [
        "weekly_naive",
        "ridge_no_weather",
        "ridge_weather",
        "temporal_no_weather_cpu",
        "temporal_weather_cpu",
    ]
    if "cuda" in devices:
        columns += ["temporal_no_weather_cuda", "temporal_weather_cuda"]
    intervals = calibrated(pred, columns)
    prob = intervals.groupby("model").agg(
        interval_hours=("covered", "size"),
        coverage=("covered", "mean"),
        mean_width_kwh=("width_kwh", "mean"),
        mean_interval_score_kwh=("interval_score_kwh", "mean"),
    )
    results = pd.DataFrame(
        [dict(model=c, **score(pred.actual_kwh, pred[c])) for c in columns]
    ).join(prob, on="model")
    pred.reset_index().to_parquet(
        out / "predictions.parquet", index=False, compression="zstd"
    )
    intervals.to_parquet(out / "intervals.parquet", index=False, compression="zstd")
    for table, name in [
        (tuning, "validation"),
        (results, "metrics"),
        (runs, "weekly_runtime"),
    ]:
        table.to_csv(out / f"{name}.csv", index=False)
    meta = dict(
        seed=SEED,
        epochs=epochs,
        device=devices,
        torch=torch.__version__,
        cuda_runtime=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name() if "cuda" in devices else None,
        gpu_total_mib=torch.cuda.get_device_properties(0).total_memory / 2**20
        if "cuda" in devices
        else None,
        cpu_threads=torch.get_num_threads(),
        platform=platform.platform(),
        python=sys.version.split()[0],
        interval_start=str(intervals.timestamp_utc.min()),
        interval_end=str(intervals.timestamp_utc.max()),
    )
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    figure(intervals, results, out)
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("temporal_devices.py")),
            "--output",
            str(out),
        ],
        check=True,
    )
    print(results.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
