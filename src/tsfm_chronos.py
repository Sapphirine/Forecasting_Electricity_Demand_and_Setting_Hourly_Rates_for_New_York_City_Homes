"""Causal, batched Chronos-2 forecasts and domain-specific embedding residual heads."""

import hashlib
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .tsfm_windows import DATASETS, HORIZON, HOUR, WEATHER

MODEL = "amazon/chronos-2"
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
MODEL_SHA = "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42"
CONFIG_SHA = "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031"
MAX_TRAIN_ORIGINS = 64


def pipeline(device, model_path=None):
    import torch
    from chronos import Chronos2Pipeline

    options = {
        "device_map": device,
        "dtype": torch.bfloat16 if device == "cuda" else torch.float32,
    }
    from huggingface_hub import snapshot_download, try_to_load_from_cache

    expected = {"config.json": CONFIG_SHA, "model.safetensors": MODEL_SHA}
    if model_path is None:
        cached = [
            try_to_load_from_cache(MODEL, name, revision=REVISION) for name in expected
        ]
        if all(isinstance(path, str) for path in cached):
            model_path = Path(cached[0]).parent
        else:
            model_path = Path(
                snapshot_download(
                    MODEL, revision=REVISION, allow_patterns=list(expected)
                )
            )
    for name, digest in expected.items():
        with (Path(model_path) / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"{name} differs from the pinned Chronos-2 release")
    return Chronos2Pipeline.from_pretrained(
        str(model_path), local_files_only=True, **options
    )


def frames(y, past, future):
    n, history_length = y.shape
    # Every row represents a consecutive elapsed UTC hour. Position zero is
    # aligned to a common dummy epoch, avoiding pandas timezone conversions.
    # IDs isolate time origins even if two windows share the same delivery date.
    timeline = pd.date_range("2000-01-01", periods=history_length + HORIZON, freq="h")
    df = pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), history_length),
            "timestamp": np.tile(timeline[:history_length], n),
            "target": y.ravel(),
        }
    )
    f = pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), HORIZON),
            "timestamp": np.tile(timeline[history_length:], n),
        }
    )
    for j, c in enumerate(WEATHER):
        df[c] = past[:, :, j].ravel()
        f[c] = future[:, :, j].ravel()
    return df, f


def predict(pipe, context, future, batch_size, quantiles):
    df = pipe.predict_df(
        context,
        future_df=future,
        id_column="id",
        timestamp_column="timestamp",
        target="target",
        prediction_length=HORIZON,
        quantile_levels=quantiles,
        batch_size=batch_size,
        context_length=len(context) // context.id.nunique(),
        freq="h",
        validate_inputs=False,
        cross_learning=False,
    )
    gids = df.id.to_numpy().reshape(-1, HORIZON)
    assert (gids == np.arange(len(gids))[:, None]).all()
    return np.maximum(
        df[[str(q) for q in quantiles]].to_numpy().reshape(len(gids), HORIZON, -1), 0
    )


def head_design(pipe, y, future, median, batch_size):
    import torch

    embs, _ = pipe.embed(
        torch.from_numpy(y)[:, None, :],
        batch_size=batch_size,
        context_length=y.shape[1],
    )
    reg = torch.stack([e[0, -2, :].float() for e in embs])
    # Fixed block pooling of the 768-dimensional [REG] token, shared over leads.
    pooled = reg.reshape(len(y), 24, -1).mean(2).numpy()
    embedding = np.broadcast_to(pooled[:, None, :], (len(y), HORIZON, 24))
    denom = np.maximum(np.nan_to_num(np.nanmean(y, axis=1)), 0.01)
    lead = np.arange(HORIZON) * np.pi / 12
    temp = np.nan_to_num(future[:, :, 0])
    dew = np.nan_to_num(future[:, :, 1])
    terms = [
        median / denom[:, None],
        temp,
        dew,
        np.maximum(temp - 18, 0),
        np.maximum(18 - temp, 0),
        np.broadcast_to(np.sin(lead), median.shape),
        np.broadcast_to(np.cos(lead), median.shape),
    ]
    return np.concatenate([embedding, np.stack(terms, axis=-1)], axis=-1), denom


def fit_modes(requested, training_windows):
    if requested == "auto":
        # Compete on small portfolios; on large panels spend the budget on full training.
        return ("lora", "full") if training_windows <= 2000 else ("full",)
    if requested not in ("full", "lora"):
        raise ValueError(f"Unknown fine-tuning mode {requested}")
    return (requested,)


def chosen_training(dataset, context_length, *, full=False):
    by_series = {i: [] for i in range(len(dataset.ids))}
    for j in dataset.jobs["train"]:
        if j.start >= context_length and len(j.delivery) >= 12:
            by_series[j.series].append(j)
    selected = []
    for candidates in by_series.values():
        picks = (
            range(len(candidates))
            if full
            else np.linspace(
                0,
                len(candidates) - 1,
                min(MAX_TRAIN_ORIGINS, len(candidates)),
                dtype=int,
            )
        )
        for i in picks:
            job = candidates[i]
            observed = dataset.demand[
                job.start - context_length : job.start, job.series
            ]
            if np.isfinite(observed).any():
                selected.append(job)
    return sorted(selected, key=lambda j: (j.start, j.series))


def fit_head(x, y, device):
    import torch

    x = torch.as_tensor(x, device=device, dtype=torch.float64)
    y = torch.as_tensor(y, device=device, dtype=torch.float64)
    mean = x.mean(0)
    std = x.std(0, correction=0).clamp_min(1e-7)
    x = (x - mean) / std
    bias = y.mean()
    penalty = 100 * torch.eye(x.shape[1], device=device, dtype=x.dtype)
    coef = torch.linalg.solve(x.T @ x + penalty, x.T @ (y - bias))
    return [a.cpu().numpy() for a in [mean, std, coef, bias]]


def run_dataset(
    pipe, data, destination, device, batch_size, context_length, callback=None
):
    import torch

    data.physical_ridge()
    train = chosen_training(data, context_length, full=callback is not None)
    assert (
        train
        and max(data.index[j.delivery[-1]] + HOUR for j in train)
        < data.jobs["validation"][0].cutoff
    )
    start = time.monotonic()
    adaptation = "full_fit" if callback else "embedding_residual_head"
    fitted = (
        callback(pipe, data, train, data.jobs["validation"], batch_size, context_length)
        if callback
        else None
    )
    head = None
    stats = []
    for stage, jobs in [
        ("train", train),
        ("validation", data.jobs["validation"]),
        ("test", data.jobs["test"]),
    ]:
        xs, ys = [], []
        if callback and stage == "train":
            continue
        for pos in range(0, len(jobs), batch_size):
            batch = jobs[pos : pos + batch_size]
            windows = [data.window(j, context_length) for j in batch]
            y, past, future = [np.stack(x) for x in zip(*(w[:3] for w in windows))]
            ctx, fwd = frames(y, past, future)
            with torch.inference_mode():
                cov = predict(pipe, ctx, fwd, batch_size, [0.1, 0.5, 0.9])
                median = cov[:, :, 1]
                if stage != "train":
                    uni = predict(
                        pipe,
                        ctx[["id", "timestamp", "target"]],
                        None,
                        batch_size,
                        [0.5],
                    )[:, :, 0]
                if callback:
                    adapted_quantiles = predict(
                        fitted, ctx, fwd, batch_size, [0.1, 0.5, 0.9]
                    )
                    adapted = adapted_quantiles[:, :, 1]
                else:
                    design, denom = head_design(pipe, y, future, median, batch_size)
                    if stage != "train":
                        mu, sigma, coef, bias = head
                        adapted = np.maximum(
                            0,
                            median
                            + denom[:, None] * (((design - mu) / sigma) @ coef + bias),
                        )
            if stage == "train":
                for i, (_, _, _, truth, q) in enumerate(windows):
                    xs.append(design[i, q])
                    ys.append((truth[q] - median[i, q]) / denom[i])
            else:
                # One batch frame avoids constructing a pandas object per forecast day.
                sizes = [len(j.delivery) for j in batch]
                b = np.repeat(np.arange(len(batch)), sizes)
                q = np.concatenate([w[-1] for w in windows])
                deliveries = np.concatenate([j.delivery for j in batch])
                ids = np.repeat([j.series for j in batch], sizes)
                frame = pd.DataFrame(
                    {
                        "domain": data.name,
                        "series_id": np.array(data.ids)[ids],
                        "scale": np.array(data.scales)[ids],
                        "unit": data.unit,
                        "timezone": data.timezone,
                        "timestamp_utc": data.index[deliveries],
                        "cutoff_utc": pd.DatetimeIndex(
                            [j.cutoff for j in batch]
                        ).repeat(sizes),
                        "last_meter_end_utc": data.index[
                            [j.start for j in batch]
                        ].repeat(sizes),
                        "weather_available_utc": pd.to_datetime(
                            data.available[deliveries], utc=True
                        ),
                        "period": stage,
                        "actual": data.demand[deliveries, ids],
                        "baseline": data.reference[deliveries, ids],
                        "univariate": uni[b, q],
                        "weather": median[b, q],
                        "adapted": adapted[b, q],
                        "q10": cov[b, q, 0],
                        "q90": cov[b, q, 2],
                        "da_usd_mwh": data.price[deliveries, 0],
                        "rt_usd_mwh": data.price[deliveries, 1],
                    }
                )
                if callback:
                    frame["adapted_q10"] = adapted_quantiles[b, q, 0]
                    frame["adapted_q90"] = adapted_quantiles[b, q, 2]
                stats.append(frame)
            if pos and (pos // batch_size) % 25 == 0:
                print(f"{data.name} {stage}: {pos}/{len(jobs)} origins", flush=True)
        if stage == "train":
            head = fit_head(np.concatenate(xs), np.concatenate(ys), device)
            np.savez(
                destination / f"{data.name}_residual_head.npz",
                mean=head[0],
                scale=head[1],
                coef=head[2],
                bias=head[3],
            )
        print(f"{data.name}: finished {stage} ({len(jobs)} origins)", flush=True)
    ledger = pd.concat(stats, ignore_index=True).sort_values(
        ["series_id", "timestamp_utc"]
    )
    if data.name == "zonej":
        from .tsfm_operator import add_operator, scores

        add_operator(pipe, data, ledger, batch_size, context_length)
        scores(ledger).to_csv(
            destination / "zonej_operator_comparison.csv", index=False
        )
    path = destination / "multiscale_predictions" / f"{data.name}.parquet"
    tmp = path.with_suffix(".parquet.partial")
    ledger.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)
    rosters = pd.DataFrame(
        dict(
            domain=data.name,
            series_id=data.ids,
            scale=data.scales,
            members=data.members,
        )
    )
    rosters.to_csv(destination / f"{data.name}_crossover_rosters.csv", index=False)
    meta = dict(
        domain=data.name,
        adaptation=adaptation,
        physical_model="direct issued-weather and settled-lag ridge, alpha=100",
        train_origin_count=len(train),
        train_hours=sum(len(j.delivery) for j in train),
        training_first_label=data.index[min(j.delivery[0] for j in train)].isoformat(),
        training_last_label_end=(
            data.index[max(j.delivery[-1] for j in train)] + HOUR
        ).isoformat(),
        first_validation_cutoff=min(
            j.cutoff for j in data.jobs["validation"]
        ).isoformat(),
        validation_origins=len(data.jobs["validation"]),
        test_origins=len(data.jobs["test"]),
        series_count=len(data.ids),
        seconds=time.monotonic() - start,
    )
    return meta


def run(
    output,
    device="cuda",
    batch_size=128,
    context_length=192,
    adaptation="head",
    full_fit_callback=None,
    model_path=None,
    domains=None,
    finetune_mode=None,
    fit_steps=500,
    fit_batch_size=48,
    early_stopping_patience=3,
    checkpoint_dir=None,
):
    import torch

    if finetune_mode is not None:
        from colab_plus.expA_chronos2_covariates import full_fitter

        if full_fit_callback is not None:
            raise ValueError("Specify a fine-tuning mode or a custom fitter")
        adaptation = "full"
        full_fit_callback = full_fitter(
            output,
            fit_steps,
            fit_batch_size,
            early_stopping_patience,
            checkpoint_dir,
            finetune_mode,
        )

    if adaptation not in ("head", "full") or (adaptation == "full") != (
        full_fit_callback is not None
    ):
        raise ValueError("Full adaptation requires a training callback")
    if device == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("The selected CUDA device must support bfloat16")
    output = Path(output)
    (output / "multiscale_predictions").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(6893)
    torch.set_num_threads(2)
    gpu = torch.cuda.get_device_name() if device == "cuda" else None
    print(
        f"Loading {MODEL} on {device}, GPU={gpu}, batch_size={batch_size}", flush=True
    )
    pipe = pipeline(device, model_path)
    for name in domains or list(DATASETS):
        data = DATASETS[name]()
        print(f"Preparing {name}, {len(data.ids)} series", flush=True)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        # The earliest histories may be short. Windows left-pad with NaN, and
        # each series must have at least one admissible full-length training origin.
        max_history = [
            max(
                j.start
                for j in data.jobs["train"]
                if j.series == i and len(j.delivery) >= 12
            )
            for i in range(len(data.ids))
        ]
        effective_context = min(context_length, min(max_history))
        meta = run_dataset(
            pipe, data, output, device, batch_size, effective_context, full_fit_callback
        )
        meta.update(
            model=MODEL,
            revision=REVISION,
            weight_sha256=MODEL_SHA,
            device=device,
            gpu=gpu,
            torch=str(torch.__version__),
            chronos=version("chronos-forecasting"),
            dtype="bfloat16" if device == "cuda" else "float32",
            batch_size=batch_size,
            requested_context_length=context_length,
            context_length=effective_context,
            forecast_horizon=HORIZON,
            cross_learning=False,
            peak_device_bytes=torch.cuda.max_memory_allocated()
            if device == "cuda"
            else 0,
        )
        (output / f"{name}_chronos2_run.json").write_text(
            json.dumps(meta, indent=2) + "\n"
        )


if __name__ == "__main__":
    from colab_plus.expA_chronos2_covariates import main

    main()
