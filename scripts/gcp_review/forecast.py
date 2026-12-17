"""Frozen Zone J forecasts, withholding all load files absent at 04:00 D-1.

Run from the project root, with the fresh parquet overlay installed and the pinned
Chronos-2 model in model/. The last month is a one-pass prospective extension.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path.cwd()))
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from src import tsfm_chronos as tc
from src import zone_contest as z
from src import zone_neural as n
from src.tsfm_windows import HORIZON, HOUR, WEATHER, Dataset, Job
from src.weather_forecast import TZ

VAL = pd.Timestamp("2018-01-01", tz=TZ)
TEST = pd.Timestamp("2022-01-01", tz=TZ)
FRESH = pd.Timestamp("2026-11-01", tz=TZ)
CTX = 512
SEED = 6893
PANEL = Path("data/multizone_nyiso/nyiso_11zone_hourly.parquet")
WEIGHTS = dict(corrected_operator=0.40, neural_local=0.30, chronos2=0.30)


def release_times(ctx):
    old = pd.read_parquet("data/gcp_review/vintages.parquet")
    v = dict(zip(old.index.date, old.palIntegrated))
    p = pd.read_parquet(
        PANEL, columns=["timestamp_utc", "load_file_available_utc"]
    ).set_index("timestamp_utc")
    assert (
        p.load_file_available_utc.groupby(p.index.tz_convert(TZ).date).nunique().max()
        == 1
    )
    v.update(dict(zip(p.index.tz_convert(TZ).date, p.load_file_available_utc)))
    release = pd.Series(v)
    release.index = pd.to_datetime(release.index)
    dd = ctx.index.tz_convert(TZ).tz_localize(None).normalize()
    observed = release.reindex(dd).set_axis(ctx.index)
    if observed.isna().any():
        raise ValueError(
            f"Missing daily release times on {observed[observed.isna()].index[:5]}"
        )
    # A file timestamp alone cannot make the energy of an unfinished hour known.
    ready = pd.concat(
        [observed, (ctx.index + HOUR).to_series(index=ctx.index)], axis=1
    ).max(axis=1)
    return ready


def load():
    ctx = z.read_path(z.DATA / "context.parquet", z.DATA / "asof_observations.parquet")
    op = pd.read_parquet(z.DATA / "operator.parquet").reindex(ctx.index)
    assert ctx.index.is_unique and ctx.index.is_monotonic_increasing
    assert (ctx.index.to_series().diff().dropna() == HOUR).all()
    assert (ctx.decision_utc.dt.tz_convert(TZ).dt.hour == 4).all()
    d = ctx.index.tz_convert(TZ).tz_localize(None).normalize()
    cutoff = (d - pd.Timedelta(days=1) + 4 * HOUR).tz_localize(TZ).tz_convert("UTC")
    assert (ctx.decision_utc == cutoff).all()
    assert (ctx.cycle_utc + 6 * HOUR < ctx.decision_utc).all()
    assert (ctx.jfk_cycle_utc + 6 * HOUR < ctx.decision_utc).all()
    assert (ctx.last_observation_utc < ctx.decision_utc).all()
    assert (
        op.operator_available_utc < ctx.decision_utc
    ).all() and op.operator_mw.notna().all()
    assert (
        ctx.loc[ctx.index >= VAL, ["zone_load_mw", *WEATHER, *z.MARKET]]
        .notna()
        .all()
        .all()
    )
    return ctx, op, release_times(ctx)


def local_models(ctx, op, ready, device, out):
    dates = ctx.index.tz_convert(TZ).tz_localize(None).normalize()
    hours = ctx.index.tz_convert(TZ).hour
    cutoff = ctx.decision_utc
    y = ctx.zone_load_mw
    releases = ready.groupby(dates).max()
    known = {}
    for lag in range(2, 30):
        times = releases.reindex(dates - pd.Timedelta(days=lag)).set_axis(ctx.index)
        known[lag] = (times < cutoff).to_numpy()
    x = z.prepare(ctx)[0]["observed"].copy()
    x.drop(columns="early_load", inplace=True)
    for lag in (2, 3, 7, 14, 21, 28):
        cols = [f"wall_load_{lag}d"]
        if lag in (2, 3, 7):
            cols.extend(f"day_{stat}_{lag}d" for stat in ("mean", "min", "max"))
        x.loc[~known[lag], cols] = np.nan
    x.loc[~(known[2] & known[9]), "weekly_changes"] = np.nan
    for k in ("mean", "peak"):
        arr = getattr(y.groupby(dates), k if k == "mean" else "max")()
        tmp = np.column_stack(
            [
                np.where(
                    known[lag],
                    arr.reindex(dates - pd.Timedelta(days=lag)).to_numpy(),
                    np.nan,
                )
                for lag in range(2, 9)
            ]
        )
        x["recent_daily_" + k] = (
            pd.DataFrame(tmp)
            .mean(axis=1)
            .where(np.isfinite(tmp).sum(axis=1) >= 3)
            .to_numpy()
        )
    anchor = x[[f"wall_load_{d}d" for d in (7, 14, 21, 28)]].median(axis=1)
    x["recent_weekly_profile"] = anchor
    assert anchor[ctx.index >= VAL].notna().all()

    def residual(base, bins, window, minobs):
        res = (y - base).groupby([dates, bins]).mean()
        cells = np.column_stack(
            [
                np.where(
                    known[lag],
                    res.reindex(
                        pd.MultiIndex.from_arrays(
                            [dates - pd.Timedelta(days=lag), bins]
                        )
                    ).to_numpy(),
                    np.nan,
                )
                for lag in range(2, window + 2)
            ]
        )
        mat = pd.DataFrame(cells)
        return pd.Series(
            mat.mean(axis=1).where(mat.count(axis=1) >= minobs).fillna(0).to_numpy(),
            index=ctx.index,
        )

    folds = []
    xx = x.join(
        pd.get_dummies(x.hour.astype(int), prefix="clock", dtype=float)
    ).to_numpy()
    r = (y - anchor).to_numpy()
    saved = z.SPECS
    z.SPECS = {
        k: v for k, v in saved.items() if k in ["observed_hourly", "boosted_observed"]
    }
    # Forward validation predictions. One final fit for all dates from 2022 onward.
    try:
        for year in range(2018, 2023):
            mask = (dates.year == year) if year < 2022 else (dates.year >= year)
            score = pd.Series(mask, index=ctx.index)
            issue = cutoff.loc[score].min()
            fit = (ready < issue) & (ctx.index + HOUR < issue)
            use = fit & anchor.notna() & y.notna()
            assert not (use & score).any() and ready[use].max() < issue
            frame = z.model_predictions(
                {"observed": x}, ctx, anchor, fit, score, year, []
            )
            frame = frame.rename(
                columns={"observed_hourly": "ridge", "boosted_observed": "tree"}
            )
            pack = n.scaled(use, mask, xx, r, device)
            frame["mlp_raw"] = (
                n.train_network(pack, (64, 32), 12, None, device) + anchor[mask]
            )
            frame["local_raw"] = (frame.ridge + frame.tree) / 2
            # Recent errors use only predictions made during this fitted fold.
            for key in ("local", "mlp"):
                raw = frame[key + "_raw"]
                frame[key] = (
                    raw
                    + 0.5
                    * residual(raw, hours // 6, 14, 3).clip(-400, 400).loc[raw.index]
                )
            frame["neural_local"] = (frame.local + frame.mlp) / 2
            frame["fit_release_max_utc"] = ready[use].max()
            frame["fit_first_decision_utc"] = issue
            frame["fit_hours"] = int(use.sum())
            print(
                f"Local fit {year}: {use.sum()} train, {mask.sum()} scored", flush=True
            )
            folds.append(frame)
    finally:
        z.SPECS = saved
    frames = pd.concat(folds)
    frames["operator_mw"] = op.operator_mw
    frames["corrected_operator"] = op.operator_mw + residual(
        op.operator_mw, hours, 28, 9
    ).clip(-0.05 * op.operator_mw, 0.05 * op.operator_mw)
    frames["neural_combined"] = (frames.neural_local + frames.corrected_operator) / 2
    frames["ridge_tree_combined"] = (frames.local + frames.corrected_operator) / 2
    frames["operator_available_utc"] = op.operator_available_utc
    frames["d2_masked"] = ~known[2][ctx.index >= VAL]
    assert frames.notna().all().all()
    frames.to_parquet(out / "local.parquet", compression="zstd")
    return frames


class StrictRegion:
    """Keep original lead offsets. Hide unavailable load observations as NaN."""

    def __init__(self, ctx, ready):
        self.name = "zonej"
        self.ids = ["nyiso_zone_j"]
        self.index = ctx.index
        self.demand = ctx.zone_load_mw.to_numpy(dtype="float32")[:, None]
        self.weather = ctx[WEATHER].to_numpy(dtype="float32")
        self.available = pd.DatetimeIndex(ctx.cycle_utc + 6 * HOUR).as_unit("ns").asi8
        self.release = pd.DatetimeIndex(ready).as_unit("ns").asi8
        self.jobs = {stage: [] for stage in ("train", "validation", "test")}
        first = ctx.decision_utc[ctx.index >= VAL].min()
        self.first = first
        self.checks = []
        for cutoff, ids in ctx.groupby("decision_utc", sort=True).indices.items():
            start = int(self.index.searchsorted(cutoff - 3 * HOUR))
            if start < CTX:
                continue
            stage = (
                "train"
                if self.index[ids[0]] < VAL
                else ("validation" if self.index[ids[0]] < TEST else "test")
            )
            delivery = ids[np.isfinite(self.demand[ids, 0])]
            if stage == "train":
                delivery = delivery[self.release[delivery] < first.value]
                if len(delivery) < 12:
                    continue
            assert (
                len(delivery)
                and 0 <= delivery.min() - start
                and delivery.max() - start < HORIZON
            )
            assert (self.available[delivery] < cutoff.value).all()
            past = np.arange(start - CTX, start)
            finite = np.isfinite(self.demand[past, 0])
            allowed = past[finite & (self.release[past] < cutoff.value)]
            assert len(allowed) > 0 and self.index[allowed[-1]] + HOUR < cutoff
            max_release = ready.iloc[allowed].max()
            assert max_release < cutoff
            self.jobs[stage].append(Job(0, start, delivery, cutoff, stage))
            self.checks.append(
                dict(
                    period=stage,
                    decision_utc=cutoff,
                    hours=len(delivery),
                    delayed_inputs=int(finite.sum() - len(allowed)),
                    latest_retained_interval_end_utc=self.index[allowed[-1]] + HOUR,
                    latest_retained_release_utc=max_release,
                    latest_label_release_utc=ready.iloc[delivery].max(),
                )
            )
        assert (
            max(
                r["latest_label_release_utc"]
                for r in self.checks
                if r["period"] == "train"
            )
            < first
        )

    def window(self, job, context_length):
        y, past, future, truth, q = Dataset.window(self, job, context_length)
        release = self.release[job.start - context_length : job.start]
        y[release >= job.cutoff.value] = np.nan
        assert np.all(release[np.isfinite(y)] < job.cutoff.value)
        return y, past, future, truth, q


def sha(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def chronos(data, device, model, out, smoke=False):
    from transformers import TrainerCallback

    from colab_plus.expA_chronos2_covariates import OriginWindows

    target_steps = 1 if smoke else 200

    class FixedStop(TrainerCallback):
        """Keep the prior 1500-step linear learning-rate schedule through step 200."""

        count = 0

        def on_step_end(self, args, state, control, **kwargs):
            self.count = state.global_step
            if self.count >= target_steps:
                control.should_training_stop = True
            return control

    torch.manual_seed(SEED)
    stop = FixedStop()
    pipe = tc.pipeline(device, model)
    train = OriginWindows(data, data.jobs["train"], CTX)
    with tempfile.TemporaryDirectory(prefix="chronos-zone-") as work:
        tuned = pipe.fit(
            train,
            prediction_length=HORIZON,
            finetune_mode="full",
            learning_rate=1e-5,
            context_length=CTX,
            min_past=CTX,
            num_steps=1500,
            batch_size=(3 if smoke else 64),
            output_dir=Path(work),
            bf16=(device == "cuda"),
            tf32=False,
            callbacks=[stop],
            seed=SEED,
            data_seed=SEED,
            report_to="none",
            disable_tqdm=True,
            logging_steps=50,
        )
        assert stop.count == target_steps, stop.count
        fitted = sha(Path(work) / "finetuned-ckpt" / "model.safetensors")
    print(f"Fitted Chronos-2, {stop.count} steps, sha256={fitted}", flush=True)
    results = []
    jobs = data.jobs["validation"] + data.jobs["test"]
    if smoke:
        jobs = [jobs[0], jobs[-1]]
    for i in range(0, len(jobs), 128):
        batch = jobs[i : i + 128]
        windows = [data.window(j, CTX) for j in batch]
        y, past, future = [np.stack(v) for v in zip(*(w[:3] for w in windows))]
        history, forward = tc.frames(y, past, future)
        with torch.inference_mode():
            pred = tc.predict(tuned, history, forward, 128, [0.1, 0.5, 0.9])
        ids = np.concatenate([j.delivery for j in batch])
        b = np.repeat(np.arange(len(batch)), [len(j.delivery) for j in batch])
        offsets = np.concatenate([w[-1] for w in windows])
        results.append(
            pd.DataFrame(
                pred[b, offsets],
                index=data.index[ids],
                columns=["chronos2_q10", "chronos2", "chronos2_q90"],
            )
        )
        if i % 512 == 0:
            print(
                f"Chronos predicted {min(len(jobs), i + 128)}/{len(jobs)} dates",
                flush=True,
            )
    frame = pd.concat(results)
    assert frame.index.is_unique and np.isfinite(frame.to_numpy()).all()
    frame.to_parquet(out / "chronos2.parquet", compression="zstd")
    return frame, fitted


def score(ledger, out):
    rows = []
    groups = {
        "validation_2018_2021": ledger[ledger.period.eq("validation")],
        "historical_2022_2026_10": ledger[ledger.period.eq("test") & ~ledger.is_fresh],
        "historical_2026_01_10": ledger[
            (ledger.index.tz_convert(TZ).year == 2026) & ~ledger.is_fresh
        ],
        "fresh_2026_11": ledger[ledger.is_fresh],
    }
    for period, g in groups.items():
        if g.empty:
            continue
        dates = g.index.tz_convert(TZ).date
        days = np.unique(dates)
        m = len(days)
        # Seven-day circular blocks preserve 23/25 hour local days.
        starts = np.random.default_rng(SEED).integers(m, size=(4000, (m + 6) // 7))
        ix = ((starts[:, :, None] + np.arange(7)) % m).reshape(4000, -1)[:, :m]
        models = [
            "operator_mw",
            "corrected_operator",
            "ridge",
            "tree",
            "mlp",
            "local",
            "neural_local",
            "ridge_tree_combined",
            "neural_combined",
            "chronos2",
            "blend",
        ]

        def cost(q):
            return q * g.da_usd_mwh + (g.zone_load_mw - q) * g.rt_usd_mwh

        for model in models:
            ae = (g[model] - g.zone_load_mw).abs()
            daycost = cost(g[model]).groupby(dates).sum()
            tail = 0.05 * m
            k = int(tail)
            worst = np.sort(daycost.to_numpy())[::-1]
            cvar = (worst[:k].sum() + (tail - k) * worst[k]) / tail
            for ref in ["operator_mw", "neural_combined"]:
                paired = (
                    pd.DataFrame(
                        dict(
                            hours=1,
                            volume=g.zone_load_mw,
                            gain=(g[ref] - g.zone_load_mw).abs() - ae,
                            save=cost(g[ref]) - cost(g[model]),
                        )
                    )
                    .groupby(dates)
                    .sum()
                )

                def ci(num, den):
                    a, b = paired[num].to_numpy(), paired[den].to_numpy()
                    return np.quantile(a[ix].sum(1) / b[ix].sum(1), [0.025, 0.975])

                lo, hi = ci("gain", "hours")
                slo, shi = ci("save", "volume")
                rows.append(
                    dict(
                        period=period,
                        model=model,
                        reference=ref,
                        days=m,
                        hours=len(g),
                        mae_mw=ae.mean(),
                        gain_mw=paired.gain.sum() / len(g),
                        gain_lo=lo,
                        gain_hi=hi,
                        procurement_usd=daycost.sum(),
                        worst5pct_daily_cost_usd=cvar,
                        saving_usd=paired.save.sum(),
                        saving_per_mwh=paired.save.sum() / paired.volume.sum(),
                        saving_lo=slo,
                        saving_hi=shi,
                    )
                )
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/forecasts"))
    ap.add_argument("--model", type=Path, default=Path("model"))
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="One optimizer step and two dates, no scores",
    )
    args = ap.parse_args()
    started = time.monotonic()
    out = args.out / "smoke" if args.smoke else args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda":
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    ctx, op, ready = load()
    data = StrictRegion(ctx, ready)
    checks = pd.DataFrame(data.checks)
    checks.to_csv(out / "clock_qa.csv", index=False)
    print(
        "Forecast origin counts", checks.groupby("period").size().to_dict(), flush=True
    )
    with threadpool_limits(limits=2):
        ch, fitted = chronos(data, args.device, args.model, out, args.smoke)
        if args.smoke:
            print("Chronos-2 smoke passed", len(ch), flush=True)
            return
        local = local_models(ctx, op, ready, args.device, out)
    cols = [
        "decision_utc",
        "zone_load_mw",
        "da_usd_mwh",
        "rt_usd_mwh",
        "last_observation_utc",
    ]
    ledger = ctx.loc[ctx.index >= VAL, cols].copy()
    assert ledger.index.equals(local.index) and ledger.index.equals(ch.index)
    ledger = ledger.join(local, validate="one_to_one").join(ch, validate="one_to_one")
    ledger["blend"] = sum(w * ledger[k] for k, w in WEIGHTS.items())
    ledger["load_file_available_utc"] = ready
    ledger["weather_available_utc"] = (
        ctx[["cycle_utc", "jfk_cycle_utc"]].max(axis=1) + 6 * HOUR
    )
    ledger["period"] = np.where(ledger.index < TEST, "validation", "test")
    ledger["is_fresh"] = ledger.index >= FRESH
    assert ledger.notna().all().all() and (ledger.blend > 0).all()
    for key in [
        "operator_available_utc",
        "fit_release_max_utc",
        "last_observation_utc",
        "weather_available_utc",
    ]:
        assert (ledger[key] < ledger.decision_utc).all(), key
    ledger.to_parquet(out / "ledger.parquet", compression="zstd")
    score(ledger, out)
    meta = dict(
        device=args.device,
        gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
        versions={
            p: version(p)
            for p in (
                "numpy",
                "pandas",
                "torch",
                "scikit-learn",
                "transformers",
                "chronos-forecasting",
            )
        },
        train_steps=200,
        linear_decay_steps=1500,
        training_origins=len(data.jobs["train"]),
        chronos_training_last_label_available=str(
            checks.loc[checks.period.eq("train"), "latest_label_release_utc"].max()
        ),
        first_validation_order=str(data.first),
        fixed_blend=WEIGHTS,
        seed=SEED,
        data_scope="Archived ZIP file times are availability proxies. Chronos pretraining overlap is unknown.",
        context=CTX,
        horizon=HORIZON,
        inference_batch=128,
        training_batch=64,
        chronos_revision=tc.REVISION,
        model_sha256=tc.MODEL_SHA,
        fitted_sha256=fitted,
        ledger_sha256=sha(out / "ledger.parquet"),
        script_sha256=sha(__file__),
        first_hour=str(ledger.index.min()),
        last_hour=str(ledger.index.max()),
        fresh_hours=int(ledger.is_fresh.sum()),
        seconds=time.monotonic() - started,
    )
    (out / "receipt.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        "Verified forecast ledger",
        len(ledger),
        "rows,",
        meta["fresh_hours"],
        "fresh",
        flush=True,
    )


if __name__ == "__main__":
    main()
