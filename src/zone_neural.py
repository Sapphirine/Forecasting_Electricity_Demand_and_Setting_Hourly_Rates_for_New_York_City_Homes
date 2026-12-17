"""Post-hoc CPU/GPU comparison of fixed neural alternatives on the original Zone J folds."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

# A deterministic CUDA matrix product uses a fixed cuBLAS workspace.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch import nn

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .zone_contest import DATA, FOLDS, FINAL_START, OUT as BENCHMARK
from .zone_contest import calibrate_recent, comparison, read_path, year_metrics
from .zone_contest_features import prepare
from .weather_forecast import cutoff_for_date
from .forecast import TZ


OUT = BENCHMARK.parent / "zone_neural"
ARCHITECTURES = {"mlp48": (48,), "mlp64_32": (64, 32)}
CHECKPOINTS = (6, 12, 24)
BATCH = 1024
SEED = 6893
MIXES = [f"local_plus_{name}" for name in ARCHITECTURES]
CANDIDATES = ["local", *ARCHITECTURES, *MIXES]


def tensor(values, device):
    return torch.as_tensor(
        np.asarray(values, dtype="float32", order="C"), device=device
    )


def scaled(train, score, x, residual, device):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    z = imputer.fit_transform(x[train])
    scaler = StandardScaler().fit(z)
    mean, sd = residual[train].mean(), residual[train].std()
    return (
        tensor(scaler.transform(z).clip(-8, 8), device),
        tensor((residual[train] - mean) / sd, device),
        tensor(scaler.transform(imputer.transform(x[score])).clip(-8, 8), device),
        float(mean),
        float(sd),
    )


def train_network(pack, widths, epochs, valid_residual, device):
    xt, yt, xv, center, scale = pack
    torch.manual_seed(SEED)
    order_gen = torch.Generator(device="cpu").manual_seed(SEED)
    layers = []
    previous = xt.shape[1]
    for width in widths:
        layers.extend([nn.Linear(previous, width), nn.SiLU()])
        previous = width
    layers.append(nn.Linear(previous, 1))
    net = nn.Sequential(*layers).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.003, weight_decay=0.001, foreach=False
    )
    objective = nn.SmoothL1Loss(beta=0.5)
    best, best_epoch = np.inf, None
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(xt), generator=order_gen).to(device)
        for sample in order.split(BATCH):
            error = objective(net(xt[sample]).flatten(), yt[sample])
            opt.zero_grad(set_to_none=True)
            error.backward()
            opt.step()
        if valid_residual is not None and epoch in CHECKPOINTS:
            with torch.inference_mode():
                pred = net(xv).flatten().cpu().numpy() * scale + center
            score = np.mean(np.abs(pred - valid_residual))
            if score < best:
                best, best_epoch = score, epoch
    if valid_residual is not None:
        return best_epoch
    with torch.inference_mode():
        return net(xv).flatten().cpu().numpy() * scale + center


def evaluate_fold(ctx, x, anchor, naive, year, benchmark, device):
    start = pd.Timestamp(f"{year}-01-01", tz=TZ)
    cutoff = cutoff_for_date(start.date())
    end = ctx.index + pd.Timedelta(hours=1)
    y = ctx.zone_load_mw
    eligible = y.notna() & anchor.notna()
    outer_train = eligible & (end <= cutoff)
    outer_score = eligible & naive.notna() & (ctx.index >= start)
    if year < FINAL_START:
        next_cut = cutoff_for_date(pd.Timestamp(f"{year+1}-01-01").date())
        outer_score &= end <= next_cut
    index = ctx.index[outer_score]
    ref = benchmark.reindex(index)
    assert ref.champion.notna().all() and ref.index.equals(index)
    np.testing.assert_array_equal(ref.zone_load_mw, y.loc[index])
    np.testing.assert_array_equal(ref.decision_utc, ctx.decision_utc.loc[index])
    assert ref.training_end_utc.eq(end[outer_train].max()).all()
    inner_start = start - pd.DateOffset(days=84)
    inner_cutoff = cutoff_for_date(inner_start.date())
    inner_train = outer_train & (end <= inner_cutoff)
    inner_val = outer_train & (ctx.index >= inner_start)
    assert end[inner_train].max() <= ctx.decision_utc[inner_val].min()
    assert end[outer_train].max() <= ctx.decision_utc[outer_score].min()
    resid = (y - anchor).to_numpy()
    xt = x.to_numpy()
    inner = scaled(inner_train, inner_val, xt, resid, device)
    outer = scaled(outer_train, outer_score, xt, resid, device)
    out = ref[
        [
            "zone_load_mw",
            "decision_utc",
            "test_year",
            "training_end_utc",
            "da_usd_mwh",
            "rt_usd_mwh",
            "baseline_weather",
        ]
    ].copy()
    out["local"] = ref.champion
    details = []
    for label, widths in ARCHITECTURES.items():
        timer = perf_counter()
        n = train_network(inner, widths, max(CHECKPOINTS), resid[inner_val], device)
        prediction = train_network(outer, widths, n, None, device) + anchor.loc[index]
        out[f"{label}_raw"] = prediction.clip(lower=0)
        out[label] = calibrate_recent(out, f"{label}_raw")
        out[f"local_plus_{label}"] = (out.local + out[label]) / 2
        elapsed = perf_counter() - timer
        details.append(
            dict(
                first_evaluation_year=year,
                network=label,
                chosen_epochs=n,
                inner_fit_hours=int(inner_train.sum()),
                inner_validation_hours=int(inner_val.sum()),
                inner_last_fit_label_utc=end[inner_train].max(),
                inner_first_validation_decision_utc=ctx.decision_utc[inner_val].min(),
                final_fit_hours=int(outer_train.sum()),
                final_last_fit_label_utc=end[outer_train].max(),
                first_decision_utc=out.decision_utc.min(),
                scored_hours=len(out),
                seconds_for_epoch_choice_refit_and_predict=elapsed,
                input_columns=x.shape[1],
                device=str(device),
            )
        )
        print(f"{year} {label} · {n} epochs · {elapsed:.1f}s", flush=True)
    return out, details


def main(device_name, output):
    begin = perf_counter()
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but absent from this PyTorch installation.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    output.mkdir(parents=True, exist_ok=True)
    summaries, clocks = [], []
    for stage, years, path, refname in [
        ("validation", FOLDS, "development.parquet", "validation_predictions.parquet"),
        ("test", [FINAL_START], "context.parquet", "predictions.parquet"),
    ]:
        ctx = read_path(DATA / path, DATA / "asof_observations.parquet")
        reference = pd.read_parquet(BENCHMARK / refname).set_index("timestamp_utc")
        designs, anchor, naive = prepare(ctx)
        x = designs["observed"]
        # Local hour already enters the reference forecasts. One-hot hour lets each network
        # learn a clock effect without imposing a discontinuity between 23:00 and midnight.
        x = x.join(pd.get_dummies(x.hour.astype(int), prefix="clock", dtype=float))
        predictions = []
        for year in years:
            pred, timing = evaluate_fold(ctx, x, anchor, naive, year, reference, device)
            predictions.append(pred)
            clocks.extend(timing)
        predictions = pd.concat(predictions)
        assert predictions.index.equals(reference.index)
        metrics = year_metrics(predictions, ["baseline_weather", *CANDIDATES])
        if stage == "validation":
            ranks = metrics.groupby("model").mae_mw.mean()
            neural = ranks[list(ARCHITECTURES)].idxmin()
            choice = ranks[CANDIDATES].idxmin()
            lock = dict(
                architectures=ARCHITECTURES,
                epoch_choices=CHECKPOINTS,
                criterion="unweighted mean of four yearly validation MAEs",
                chosen_network=neural,
                chosen_overall=choice,
                validation_years=FOLDS,
                validation_hours=len(predictions),
                validation_scores={k: float(v) for k, v in ranks.items()},
                exploratory=True,
                local_deployment_unchanged=True,
                seed=SEED,
            )
            (output / "selection.json").write_text(json.dumps(lock, indent=2) + "\n")
        predictions["neural_choice"] = predictions[neural]
        predictions["overall_choice"] = predictions[choice]
        predictions.rename_axis("timestamp_utc").reset_index().to_parquet(
            output / refname, index=False, compression="zstd"
        )
        metrics["stage"] = stage
        summaries.append(metrics)
        if stage == "test":
            for candidate, name in [(neural, "network"), (choice, "overall")]:
                comparison_frame = predictions.assign(
                    baseline_weather=predictions.local, champion=predictions[candidate]
                )
                comparison(comparison_frame).assign(model=candidate).to_csv(
                    output / f"{name}_versus_local.csv", index=False
                )
    pd.concat(summaries).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(clocks).to_csv(output / "folds.csv", index=False)
    performance = dict(
        seconds_total=perf_counter() - begin,
        torch_version=str(torch.__version__),
        device=device_name,
        thread_count=torch.get_num_threads(),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    )
    (output / "timings.json").write_text(json.dumps(performance, indent=2) + "\n")
    print(performance, flush=True)
    operator_substitution(output)


def operator_substitution(output):
    reference_dir = BENCHMARK.parent / "purchase_contest"
    selected = json.loads((reference_dir / "choices.json").read_text())["forecast"]
    if selected != "operator_corrected_0.5":
        raise ValueError("This comparison requires the original 50/50 operator rule.")
    market = pd.read_parquet(reference_dir / "predictions.parquet")
    if "timestamp_utc" in market:
        market = market.set_index("timestamp_utc")
    summaries, intervals, panels = [], [], []
    for stage, path in [
        ("validation", "validation_predictions.parquet"),
        ("test", "predictions.parquet"),
    ]:
        neural = pd.read_parquet(output / path).set_index("timestamp_utc")
        m = market.reindex(neural.index)
        assert m.index.is_unique and m.combined.notna().all()
        np.testing.assert_array_equal(m.local_champion, neural.local)
        np.testing.assert_array_equal(m.decision_utc, neural.decision_utc)
        np.testing.assert_array_equal(m.zone_load_mw, neural.zone_load_mw)
        frame = neural[
            [
                "zone_load_mw",
                "da_usd_mwh",
                "rt_usd_mwh",
                "decision_utc",
                "test_year",
                "baseline_weather",
            ]
        ].copy()
        frame["original_combined"] = m.combined
        frame["operator_only"] = m.operator_only
        frame["corrected_operator"] = 2 * m.combined - m.local_champion
        frame["neural_local"] = neural.overall_choice
        frame["neural_combined"] = (frame.corrected_operator + frame.neural_local) / 2
        frame["stage"] = stage
        for baseline in ["original_combined", "operator_only"]:
            comp = frame.assign(
                baseline_weather=frame[baseline], champion=frame.neural_combined
            )
            intervals.append(comparison(comp).assign(stage=stage, reference=baseline))
        summaries.append(
            year_metrics(
                frame,
                [
                    "original_combined",
                    "operator_only",
                    "neural_local",
                    "neural_combined",
                ],
            ).assign(stage=stage)
        )
        panels.append(
            frame[
                [
                    "stage",
                    "decision_utc",
                    "corrected_operator",
                    "operator_only",
                    "original_combined",
                    "neural_local",
                    "neural_combined",
                ]
            ]
        )
    pd.concat(summaries).to_csv(output / "operator_check.csv", index=False)
    pd.concat(intervals).to_csv(output / "operator_paired_intervals.csv", index=False)
    pd.concat(panels).reset_index().to_parquet(
        output / "operator_check_predictions.parquet", index=False, compression="zstd"
    )


def verify(output):
    lock = json.loads((output / "selection.json").read_text())
    metrics = pd.read_csv(output / "metrics.csv")
    ranks = metrics.query("stage=='validation'").groupby("model").mae_mw.mean()
    assert ranks[list(ARCHITECTURES)].idxmin() == lock["chosen_network"]
    assert ranks[CANDIDATES].idxmin() == lock["chosen_overall"]
    for stage, name in [
        ("validation", "validation_predictions.parquet"),
        ("test", "predictions.parquet"),
    ]:
        df = pd.read_parquet(output / name).set_index("timestamp_utc")
        ref = pd.read_parquet(BENCHMARK / name).set_index("timestamp_utc")
        assert df.index.equals(ref.index) and df.index.is_unique
        np.testing.assert_array_equal(df.local, ref.champion)
        np.testing.assert_array_equal(df.neural_choice, df[lock["chosen_network"]])
        np.testing.assert_array_equal(df.overall_choice, df[lock["chosen_overall"]])
        scores = metrics[metrics.stage == stage].set_index(["year", "model"])
        for year, frame in df.groupby("test_year"):
            for label in CANDIDATES:
                np.testing.assert_allclose(
                    (frame[label] - frame.zone_load_mw).abs().mean(),
                    scores.at[(year, label), "mae_mw"],
                )
        # The correction restarts at each validation year, then runs continuously after 2022.
        blocks = (
            [g for _, g in df.groupby("test_year")] if stage == "validation" else [df]
        )
        for block in blocks:
            target = block.index.tz_convert(TZ).normalize()
            hh = block.index.tz_convert(TZ).hour // 6
            for label in ARCHITECTURES:
                raw = block[label + "_raw"]
                # Check date-by-date using only D-15,...,D-2 and matching six-hour band.
                # Sample winter, early spring and summer with independently grouped histories.
                for date in [target[24 * 45], target[24 * 70], target[24 * 210]]:
                    present = target == date
                    sample = (target <= date - pd.DateOffset(days=2)) & (
                        target >= date - pd.DateOffset(days=15)
                    )
                    tmp = pd.DataFrame(
                        {
                            "error": (block.zone_load_mw - raw)[sample],
                            "date": target[sample],
                            "band": hh[sample],
                        }
                    )
                    history = tmp.groupby(["date", "band"]).error.mean().groupby("band")
                    delta = (
                        history.mean().where(history.count() >= 3, 0).clip(-400, 400)
                        * 0.5
                    )
                    adj = delta.reindex(hh[present], fill_value=0).to_numpy()
                    np.testing.assert_allclose(
                        (raw[present] + adj).clip(lower=0), block[label][present]
                    )
    operator = pd.read_parquet(output / "operator_check_predictions.parquet")
    np.testing.assert_allclose(
        operator.neural_combined,
        (operator.corrected_operator + operator.neural_local) / 2,
    )
    paired = pd.read_csv(output / "operator_paired_intervals.csv")
    for name, col in [
        ("original_combined", "original_combined"),
        ("operator_only", "operator_only"),
    ]:
        for stage, path in [
            ("validation", "validation_predictions.parquet"),
            ("test", "predictions.parquet"),
        ]:
            original = pd.read_parquet(output / path).set_index("timestamp_utc")
            joined = operator[operator.stage.eq(stage)].set_index("timestamp_utc")
            assert joined.index.equals(original.index)
            np.testing.assert_array_equal(joined.neural_local, original.overall_choice)
            a = (joined[col] - original.zone_load_mw).abs() - (
                joined.neural_combined - original.zone_load_mw
            ).abs()
            expected = (
                paired.query("reference==@name and stage==@stage")
                .set_index("year")
                .mae_gain_mw
            )
            np.testing.assert_allclose(a.groupby(original.test_year).mean(), expected)
    folds = pd.read_csv(output / "folds.csv")
    for a, b in [
        ("inner_last_fit_label_utc", "inner_first_validation_decision_utc"),
        ("final_last_fit_label_utc", "first_decision_utc"),
    ]:
        assert (
            pd.to_datetime(folds[a], utc=True) <= pd.to_datetime(folds[b], utc=True)
        ).all()
    assert set(folds.chosen_epochs).issubset(CHECKPOINTS)
    print(
        "Verified model choices, references, chronological fits, hourly scores and historical bias corrections."
    )


def compare_devices(cpu, cuda):
    rows = []
    for folder, expected in [(cpu, "cpu"), (cuda, "cuda")]:
        timing = json.loads((folder / "timings.json").read_text())
        assert timing["device"] == expected
        rows.append(timing)
    pd.DataFrame(rows).to_csv(cpu / "hardware.csv", index=False)
    ix = ["stage", "year", "model"]
    c = pd.read_csv(cpu / "metrics.csv").set_index(ix)
    g = pd.read_csv(cuda / "metrics.csv").set_index(ix)
    assert c.index.equals(g.index)
    for key in ["chosen_network", "chosen_overall"]:
        assert (
            json.loads((cpu / "selection.json").read_text())[key]
            == json.loads((cuda / "selection.json").read_text())[key]
        )
    report = pd.DataFrame(
        {
            "cpu_mae_mw": c.mae_mw,
            "gpu_mae_mw": g.mae_mw,
            "absolute_mae_difference_mw": (c.mae_mw - g.mae_mw).abs(),
        }
    )
    report.to_csv(cpu / "hardware_agreement.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument(
        "--check",
        action="store_true",
        help="Verify stored predictions and split chronology without fitting.",
    )
    p.add_argument(
        "--operator-only",
        action="store_true",
        help="Reapply the frozen operator mix to saved neural estimates.",
    )
    p.add_argument(
        "--compare-with-cuda",
        type=Path,
        help="Summarize the reproducibility of a separate measured CUDA run.",
    )
    args = p.parse_args()
    output = args.output or (OUT if args.device == "cpu" else OUT / "cuda")
    if args.compare_with_cuda:
        compare_devices(output, args.compare_with_cuda)
    elif args.operator_only:
        operator_substitution(output)
    elif args.check:
        verify(output)
    else:
        main(args.device, output)
