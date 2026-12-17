"""Fit a shared nonlinear load forecast across homes with optional end-use supervision."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .household_neural_inputs import TABLE, load
from .residential_contest import ROOT, TZ, boundaries, design, ridge_pred

OUT = ROOT / "outputs/household_neural"
NTRAIN = 200
EPOCHS = (12, 24, 48)
TYPES = ("total", "end_use")
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEED = 6893
SCOPES = {
    "training_ids": slice(0, NTRAIN),
    "unseen_ids": slice(NTRAIN, None),
    "full": slice(None),
}


class SharedForecast(nn.Module):
    """Time context and the same set of weights for every home, without a building-ID embedding."""

    def __init__(self, n_time, n_home, n_static):
        super().__init__()
        width = 48
        self.context = nn.Sequential(
            nn.Linear(n_time, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.home = nn.Linear(n_home, width)
        self.static = nn.Linear(n_static, width, bias=False)
        self.readout = nn.Sequential(
            nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3)
        )

    def forward(self, weather, history, attributes):
        hidden = (
            self.context(weather)[:, None]
            + self.home(history)
            + self.static(attributes)[None]
        )
        output = self.readout(hidden)
        return output[:, :, 0] + history[:, :, -1], output[:, :, 1:]


def infer(net, arrays, pos, device):
    weather, hist, attrs, scale = arrays
    results = []
    with torch.inference_mode():
        for start in range(0, len(pos), 128):
            t = pos[start : start + 128]
            output, _ = net(weather[t], hist[t], attrs)
            results.append((output.clamp_min(0.0) * scale).cpu().numpy())
    return np.concatenate(results)


def fit(kind, epochs, dataset, train, test, device, parity=False):
    _, _, y, thermal, static, shared, history = dataset
    torch.manual_seed(SEED)
    scale = np.maximum(y[: 28 * 24].mean(axis=0), 0.10)
    # The January onboarding consumption is known before the first forecast. No held-out
    # home's label enters model selection or gradient updates.
    attrs = np.column_stack([static, np.log(scale)]).astype("float32")
    center = shared[train].mean(axis=0)
    spread = np.maximum(shared[train].std(axis=0), 0.20)
    arrays = [(shared - center) / spread, history / scale[None, :, None], attrs, scale]

    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device=device)

    weather, hist, attrs, scale_t = [tensor(v) for v in arrays]
    model = SharedForecast(weather.shape[1], hist.shape[2], attrs.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0002)
    # Only the 200 development IDs in 2012 can appear in loss tensors.
    target = tensor(y[:8760, :NTRAIN] / scale[None, :NTRAIN])
    aux = tensor(thermal[:, :NTRAIN] / scale[None, :NTRAIN, None])
    attrs_dev = attrs[:NTRAIN]
    weight = scale_t[:NTRAIN] / scale_t[:NTRAIN].mean()
    rng = np.random.default_rng(SEED)
    outputs = {}
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(1, max(epochs) + 1):
        model.train()
        for batch in np.array_split(
            rng.permutation(train), int(np.ceil(len(train) / 128))
        ):
            batch = torch.as_tensor(batch, device=device)
            pred, enduse = model(weather[batch], hist[batch, :NTRAIN], attrs_dev)
            err = pred - target[batch]
            # Match individual squared error and the actual hourly energy of the portfolio.
            loss = err.square().mean() + 8 * (err * weight).mean(1).square().mean()
            if kind == "end_use":
                loss = loss + 0.8 * torch.nn.functional.mse_loss(enduse, aux[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        if epoch in epochs:
            model.eval()
            outputs[epoch] = infer(model, (weather, hist, attrs, scale_t), test, device)
    delta = None
    if parity and device.type == "cuda":
        other = deepcopy(model).to("cpu")
        cpu = infer(
            other, [torch.from_numpy(a) for a in arrays], test, torch.device("cpu")
        )
        delta = float(np.max(np.abs(cpu - outputs[max(epochs)])))
        if delta > 2e-4:
            raise ValueError(f"CPU/GPU common-weight predictions differ by {delta} kWh")
    return outputs, time.perf_counter() - start, delta


def ridge_designs(data):
    frame, _, y, *_ = data
    designs = {}
    for name, group in SCOPES.items():
        f = frame.copy()
        f["actual"] = y[:, group].sum(axis=1, dtype="float64")
        matrices, anc, valid = design(f, True, strict_cutoff=False)
        designs[name] = matrices["sky"], anc.to_numpy(), f.actual.to_numpy()
        np.testing.assert_array_equal(valid, data[1])
    return designs


def ridge_references(designs, train, test, count):
    tr = np.zeros(count, dtype=bool)
    tr[train] = True
    te = np.zeros(count, dtype=bool)
    te[test] = True
    return {
        name: ridge_pred(x, tr, te, y, anc)[1].clip(0)
        for name, (x, anc, y) in designs.items()
    }


def folds(frame, valid, stage):
    for cut, start, end in boundaries(frame, "paired250", stage):
        train = np.flatnonzero(valid & (frame.index + pd.Timedelta(hours=1) <= cut))
        test = np.flatnonzero(valid & (frame.index >= start) & (frame.index < end))
        if (
            train[-1] >= 8760
            or frame.index[train[-1]] + pd.Timedelta(hours=1)
            > frame.decision_utc.iloc[test].min()
        ):
            raise ValueError(
                "Training crossed the declared issue clock or 2012 archive"
            )
        yield train, test


def dev(data, designs, device):
    frame, valid, y, *_ = data
    rows, timing = [], []
    for train, test in folds(frame, valid, "validation"):
        refs = ridge_references(
            {"training_ids": designs["training_ids"]}, train, test, len(frame)
        )
        true = y[test, :NTRAIN].sum(axis=1, dtype="float64")
        for kind in TYPES:
            pred, seconds, _ = fit(kind, EPOCHS, data, train, test, device)
            timing.append(
                {
                    "stage": "validation",
                    "first_hour": str(frame.index[test[0]]),
                    "kind": kind,
                    "seconds": seconds,
                }
            )
            for ep, estimated in pred.items():
                agg = estimated[:, :NTRAIN].sum(axis=1, dtype="float64")
                for w in WEIGHTS:
                    total = (1 - w) * refs["training_ids"] + w * agg
                    rows.append(
                        dict(
                            kind=kind,
                            epoch=ep,
                            weight=w,
                            hours=len(test),
                            abs_error=np.abs(total - true).sum(),
                        )
                    )
            print("Dev", frame.index[test[0]], kind, round(seconds, 2), flush=True)
    d = (
        pd.DataFrame(rows)
        .groupby(["kind", "epoch", "weight"], as_index=False)[["hours", "abs_error"]]
        .sum()
    )
    d["mae_kwh"] = d.abs_error / d.hours
    # Stable deterministic tie preferences: simpler (lower neural weight/epoch, then direct model).
    choice = d.sort_values(
        ["mae_kwh", "weight", "epoch", "kind"], ascending=[True, True, True, False]
    ).iloc[0]
    pure = (
        d.query("weight==1")
        .sort_values(["mae_kwh", "epoch", "kind"], ascending=[True, True, False])
        .iloc[0]
    )
    return d, choice, pure, timing


def metrics(preds):
    result = []
    for scope, d in preds.groupby("scope", sort=False):
        date = d.timestamp_utc.dt.tz_convert(TZ).dt.date
        baseline = d.ridge_kwh
        day_count = d.groupby(date).size().to_numpy()
        n = len(day_count)
        starts = np.random.default_rng(SEED).integers(n, size=(4000, (n + 6) // 7))
        ix = ((starts[:, :, None] + np.arange(7)) % n).reshape(4000, -1)[:, :n]
        for field in ("ridge_kwh", "neural_kwh", "selected_kwh"):
            err = d[field] - d.actual_kwh
            gain = (
                ((baseline - d.actual_kwh).abs() - err.abs())
                .groupby(date)
                .sum()
                .to_numpy()
            )
            ci = gain[ix].sum(axis=1) / day_count[ix].sum(axis=1)
            saving = (
                ((baseline - d[field]) * (d.da_usd_mwh - d.rt_usd_mwh) / 1000)
                .groupby(date)
                .sum()
                .to_numpy()
            )
            result.append(
                dict(
                    scope=scope,
                    model=field,
                    hours=len(d),
                    days=n,
                    mae_kwh=err.abs().mean(),
                    rmse_kwh=np.sqrt((err**2).mean()),
                    daily_peak_mae_kw=(
                        d[field].groupby(date).max() - d.actual_kwh.groupby(date).max()
                    )
                    .abs()
                    .mean(),
                    gain_kwh=gain.sum() / len(d),
                    gain_p025=np.quantile(ci, 0.025),
                    gain_p975=np.quantile(ci, 0.975),
                    wholesale_saving_usd=saving.sum(),
                    daily_saving_p025=np.quantile(saving[ix].mean(1), 0.025),
                    daily_saving_p975=np.quantile(saving[ix].mean(1), 0.975),
                )
            )
    return pd.DataFrame(result)


def chosen(row):
    return dict(kind=row.kind, epochs=int(row.epoch), neural_weight=float(row.weight))


def run(out, device):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    data = load()
    frame, valid, y, *_ = data
    designs = ridge_designs(data)
    d, choice, pure, timing = dev(data, designs, device)
    out.mkdir(exist_ok=True, parents=True)
    d.to_csv(out / "development.csv", index=False)
    # Persist selection before scoring 2018. It includes the sparse fallback w=0.
    lock = dict(
        selected=chosen(choice),
        best_standalone=chosen(pure),
        training_ids=NTRAIN,
        unseen_ids=y.shape[1] - NTRAIN,
        device=str(device),
        torch=torch.__version__,
        seed=SEED,
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    )
    (out / "selection.json").write_text(json.dumps(lock, indent=2) + "\n")
    print("2012 selection", lock, flush=True)
    train, test = next(folds(frame, valid, "test"))
    ref = ridge_references(designs, train, test, len(frame))
    archived = (
        pd.read_parquet(ROOT / "outputs/residential_contest/predictions.parquet")
        .query("study=='paired250'")
        .set_index("timestamp_utc")
    )
    np.testing.assert_array_equal(frame.index[test].asi8, archived.index.asi8)
    np.testing.assert_allclose(ref["full"], archived.sky, atol=0.0001, rtol=1e-7)
    cache = {}
    for row in [choice, pure]:
        key = (row.kind, int(row.epoch))
        if key not in cache:
            estimates, seconds, delta = fit(
                key[0], (key[1],), data, train, test, device, parity=True
            )
            cache[key] = estimates[key[1]]
            timing.append(
                dict(
                    stage="test",
                    first_hour=str(frame.index[test[0]]),
                    kind=key[0],
                    seconds=seconds,
                    epochs=key[1],
                    cpu_gpu_max_home_kwh=delta,
                )
            )
    parts = []
    for scope, group in SCOPES.items():
        part = frame.iloc[test][["decision_utc", "da_usd_mwh", "rt_usd_mwh"]].copy()
        part["scope"], part["actual_kwh"], part["ridge_kwh"] = (
            scope,
            y[test, group].sum(axis=1, dtype="float64"),
            ref[scope],
        )
        part["neural_kwh"] = cache[pure.kind, int(pure.epoch)][:, group].sum(
            axis=1, dtype="float64"
        )
        selected = cache[choice.kind, int(choice.epoch)][:, group].sum(
            axis=1, dtype="float64"
        )
        part["selected_kwh"] = (1 - choice.weight) * ref[
            scope
        ] + choice.weight * selected
        part["fit_end_utc"] = frame.index[train[-1]] + pd.Timedelta(hours=1)
        parts.append(part.reset_index())
    p = pd.concat(parts, ignore_index=True)
    p.to_parquet(out / "predictions.parquet", index=False, compression="zstd")
    m = metrics(p)
    m.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(timing).to_csv(out / "timings.csv", index=False)
    print(m.to_string(index=False), flush=True)


def check(out):
    p = pd.read_parquet(out / "predictions.parquet")
    pd.testing.assert_frame_equal(
        metrics(p), pd.read_csv(out / "metrics.csv"), rtol=1e-10, atol=1e-10
    )
    development = pd.read_csv(out / "development.csv")
    lock = json.loads((out / "selection.json").read_text())
    ranking = development.sort_values(
        ["mae_kwh", "weight", "epoch", "kind"], ascending=[True, True, True, False]
    )
    if lock["selected"] != chosen(ranking.iloc[0]) or lock["best_standalone"] != chosen(
        ranking.query("weight==1").iloc[0]
    ):
        raise ValueError("Stored choices do not follow the 2012 development scores")
    with np.load(
        TABLE,
        allow_pickle=False,
    ) as data:
        expected = data["total2018"][168:]
        if expected.shape != (8592, 250) or len(np.unique(data["ids"])) != 250:
            raise ValueError("Unexpected dwelling count or eligible test hours")
        for scope, group in SCOPES.items():
            reported = p.loc[p.scope.eq(scope), "actual_kwh"]
            np.testing.assert_allclose(
                reported, expected[:, group].sum(axis=1, dtype="float64"), atol=1e-5
            )
    control = pd.read_parquet(
        ROOT / "outputs/residential_contest/predictions.parquet"
    ).query("study=='paired250'")
    published = p.loc[p.scope.eq("full")]
    np.testing.assert_array_equal(published.timestamp_utc, control.timestamp_utc)
    np.testing.assert_allclose(
        published.ridge_kwh, control.selected_kwh, atol=0.0001, rtol=1e-7
    )
    if (
        p.duplicated(["scope", "timestamp_utc"]).any()
        or not (p.fit_end_utc < p.decision_utc).all()
    ):
        raise ValueError("Duplicated or ineligible hourly predictions")
    for _, d in p.groupby("scope"):
        if len(d) != 8592 or d.timestamp_utc.dt.tz_convert(TZ).dt.year.nunique() != 1:
            raise ValueError("Mismatched evaluation coverage")
    actual = p.pivot(index="timestamp_utc", columns="scope", values="actual_kwh")
    np.testing.assert_allclose(actual.full, actual.training_ids + actual.unseen_ids)
    print(
        "Verified all three portfolios, 8,592 physical test hours per portfolio and seven-day paired inference."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(args.output)
        return
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    with threadpool_limits(limits=2):
        run(args.output, device)
    check(args.output)


if __name__ == "__main__":
    main()
