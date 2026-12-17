"""Check archived price vintages in the single-zone purchase experiment.

From the EECS 6893 project root run

    python scripts/gcp_review/audit_zone_dfl.py

The original CPU replay is checked against the saved GPU forecasts. The second
run adds the timestamps in the 11-zone panel (2017 onward). A third run uses
2015 and 2016 ZIP member timestamps for the full training period.
File modification times proxy availability of the final archive version.
A late timestamp alone cannot establish that a published price changed.

Only the single-zone DFL model's direct price features and training labels
vary. The archived combined load forecast, weather, earlier load-imputation
rules, network, model candidates, validation periods, and settlement rules
stay fixed. This isolates one source of timing sensitivity.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.dfl_procurement import (
    SEED,
    TZ,
    ZONE_CAP,
    ZONE_FRICTION,
    ZeroSumAllocatorNet,
    build_spread_features,
    cutoff_for_date,
    full_local_days,
    hour_history,
    run_zone_j_zerosum,
    score_zone_j,
)


ROOT = Path(__file__).resolve().parents[2]


def dates(index):
    return index.tz_convert(TZ).tz_localize(None).normalize()


def release_panel():
    """Get each hourly settlement's availability and the last release per date."""
    archive = (
        pd.read_parquet(
            ROOT / "data/multizone_nyiso/nyiso_11zone_hourly.parquet",
            columns=["timestamp_utc", "spread_label_available_utc"],
        )
        .set_index("timestamp_utc")
        .spread_label_available_utc
    )
    if not archive.index.is_unique or archive.isna().any():
        raise ValueError("Missing or duplicate archived release times.")
    return archive


def extend_history(archive):
    """Use the same fixed EST convention for older day-ahead and real-time prices."""
    old = pd.read_parquet(ROOT / "data/gcp_review/vintages.parquet")
    indices = pd.date_range(
        "2015-01-01", "2017-01-01", tz=TZ, freq="h", inclusive="left"
    ).tz_convert("UTC")
    sources = [pd.Series(indices + pd.Timedelta(hours=1), index=indices)]
    for name in ("damlbmp", "rtlbmp"):
        vintage = dict(zip(old.index.date, old[name]))
        source = pd.Series(indices.tz_convert(TZ).date, index=indices).map(vintage)
        if source.isna().any():
            raise ValueError(f"Missing vintage in {name} archives.")
        sources.append(source)
    full = pd.concat([pd.concat(sources, axis=1).max(axis=1), archive])
    if not full.index.is_unique or full.isna().any():
        raise ValueError("Invalid combined chronology.")
    return full


def exposure(archive, orders):
    """Count affected decisions once per local date. Count both fall-back hours."""
    days = dates(orders.index)
    cutoff = orders.decision_utc.groupby(days).min()
    if not orders.decision_utc.groupby(days).nunique().eq(1).all():
        raise ValueError("Expected one cutoff per delivery date.")
    expected = (
        (cutoff.index - pd.Timedelta(days=1) + pd.Timedelta(hours=4))
        .tz_localize(TZ)
        .tz_convert("UTC")
    )
    if not (expected == cutoff).all():
        raise ValueError("Cutoff disagrees with 04:00 New York on D−1.")
    release = archive.groupby(dates(archive.index)).max()
    rows = pd.DataFrame({"cutoff_utc": cutoff, "hours": orders.groupby(days).size()})
    for lag in range(2, 86):
        vintage = release.reindex(cutoff.index - pd.Timedelta(days=lag)).set_axis(
            cutoff.index
        )
        if vintage.isna().any():
            raise ValueError("Missing vintage during scoring.")
        if lag == 2:
            rows["d2_release_utc"] = vintage
            rows["late_d2"] = vintage >= cutoff
            rows["late_in_84d"] = False
        rows["late_in_84d"] |= vintage >= cutoff
    rows["hours_on_late_d2_days"] = rows.hours * rows.late_d2
    rows["hours_on_late_84d_days"] = rows.hours * rows.late_in_84d
    rows.index.name = "date"
    return rows


def apply_clock(x, context, release):
    """Recompute affected statistics using only available days in each window."""
    t = dates(context.index)
    hour = context.index.tz_convert(TZ).hour
    spread = context.rt_usd_mwh - context.da_usd_mwh
    averages = spread.groupby([t, hour]).mean().unstack()
    spikes = (spread > 25).astype(float).groupby([t, hour]).mean().unstack()
    cal = averages.index
    if not cal.equals(pd.date_range(cal[0], cal[-1], freq="D")):
        raise ValueError("Price history has missing calendar dates.")
    cutoff = context.decision_utc.groupby(t).min()
    released = release.groupby(dates(release.index)).max().reindex(cal)
    if released.loc[dates(release.index)[0] :].isna().any():
        raise ValueError("Missing release date in archive.")
    # Before the start of the available archive, preserve original timing.
    for i, day in enumerate(cal):
        if i < 2:
            continue
        first = max(0, i - 85)
        unavailable = (released.iloc[first : i - 1] >= cutoff.iloc[i]).to_numpy()
        if not unavailable.any():
            continue
        selected = t == day
        # The original model fills absent numerical features with zero.
        if unavailable[-1]:
            x.loc[selected, ["d2_mean_spread", "d2_max_rt"]] = 0
        for window, grid, column in [
            (28, averages, "spread_mean_28d"),
            (84, averages, "spread_mean_84d"),
            (28, averages, "spread_q90_28d"),
            (56, spikes, "spike_freq_56d"),
        ]:
            omit = unavailable[-window:]
            if not omit.any():
                continue
            sample = grid.iloc[max(0, i - window - 1) : i - 1].loc[~omit]
            if (released.loc[sample.index] >= cutoff.iloc[i]).any():
                raise AssertionError("Rolling feature contains an unreleased date.")
            value = (
                sample.quantile(0.9) if column == "spread_q90_28d" else sample.mean()
            )
            value[sample.count() < max(5, window // 3)] = 0
            x.loc[selected, column] = value[hour[selected]].to_numpy()
    return x


# The following solver mirrors src/dfl_procurement.py's run_zone_j_zerosum.
# The two modifications are tagged below and affect only features and labels.
def replay_with_release_filter(device, release):
    t0 = time.perf_counter()
    ctx = pd.read_parquet(ROOT / "data/forecast_upgrade/context.parquet")
    if "timestamp_utc" in ctx:
        ctx = ctx.set_index("timestamp_utc")
    pc = pd.read_parquet(ROOT / "outputs/purchase_contest/predictions.parquet")
    if "timestamp_utc" in pc:
        pc = pc.set_index("timestamp_utc")

    local_all = ctx.index.tz_convert(TZ)
    sub_all = ctx.loc[local_all.year >= 2015].copy()
    days_all = sub_all.index.tz_convert(TZ).tz_localize(None).normalize()
    hrs_all = sub_all.index.tz_convert(TZ).hour
    base_proxy = hour_history(
        sub_all.zone_load_mw, days_all, hrs_all, 28, delay=2
    ).bfill()
    base_proxy.loc[pc.index] = pc["combined"]

    feat_all = build_spread_features(
        sub_all.index,
        sub_all.da_usd_mwh.to_numpy(),
        sub_all.rt_usd_mwh.to_numpy(),
        sub_all.forecast_temp_c.fillna(15.0).to_numpy(),
        sub_all.forecast_dewpoint_c.fillna(8.0).to_numpy(),
        base_proxy.to_numpy(),
        sub_all.decision_utc,
    )

    # Rebuild lagged features as of each order.
    feat_all = apply_clock(feat_all, sub_all, release)
    complete_mask = full_local_days(sub_all.index)
    sub_c = sub_all.loc[complete_mask]
    feat_c = feat_all.loc[complete_mask]
    base_c = base_proxy.loc[complete_mask]
    days_c = sub_c.index.tz_convert(TZ).tz_localize(None).normalize()

    # Float64 keeps the pooled multi-million-dollar ledger reproducible across devices.
    def train_zerosum(train_mask, reg_weight=2.0, cvar_weight=0.2, epochs=45):
        torch.manual_seed(SEED)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(SEED)
        x_tr = feat_c.loc[train_mask].to_numpy()
        scaler = StandardScaler().fit(x_tr)
        xt = torch.tensor(
            scaler.transform(x_tr).clip(-8, 8), dtype=torch.float64, device=device
        )
        bt = torch.tensor(
            base_c.loc[train_mask].to_numpy(), dtype=torch.float64, device=device
        )
        dat = torch.tensor(
            sub_c.loc[train_mask, "da_usd_mwh"].to_numpy(),
            dtype=torch.float64,
            device=device,
        )
        rtt = torch.tensor(
            sub_c.loc[train_mask, "rt_usd_mwh"].to_numpy(),
            dtype=torch.float64,
            device=device,
        )
        d_codes = pd.Categorical(days_c[train_mask]).codes
        _, counts = np.unique(d_codes, return_counts=True)
        starts = np.concatenate([[0], np.cumsum(counts[:-1])])
        groups = {}
        for st, ln in zip(starts, counts):
            groups.setdefault(int(ln), []).append(slice(int(st), int(st + ln)))
        packed = {
            ln: torch.tensor(
                np.stack([np.arange(s.start, s.stop) for s in sls]),
                dtype=torch.long,
                device=device,
            )
            for ln, sls in groups.items()
        }

        model = ZeroSumAllocatorNet(x_tr.shape[1], cap=ZONE_CAP, hidden=32).to(
            device=device, dtype=torch.float64
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-3)
        softplus = nn.Softplus(beta=5.0)
        for _ in range(epochs):
            raw = model.net(xt).squeeze(-1)
            u = model.cap * torch.tanh(raw)
            day_losses = []
            for idx_mat in packed.values():
                b_g = bt[idx_mat]
                u_g = u[idx_mat]
                da_g = dat[idx_mat]
                rt_g = rtt[idx_mat]
                delta = b_g * u_g
                cap_g = model.cap * b_g
                for _ in range(4):
                    delta = delta - b_g * (
                        delta.sum(dim=1, keepdim=True)
                        / b_g.sum(dim=1, keepdim=True).clamp(min=1e-6)
                    )
                    delta = torch.clamp(delta, -cap_g, cap_g)
                delta = delta - b_g * (
                    delta.sum(dim=1, keepdim=True)
                    / b_g.sum(dim=1, keepdim=True).clamp(min=1e-6)
                )
                moved = delta.abs().sum(dim=1) * 0.5
                net_extra_cost = (
                    (delta * (da_g - rt_g)).sum(dim=1) + ZONE_FRICTION * moved
                ) / 10000.0
                day_losses.append(net_extra_cost)
            all_day_extra = torch.cat(day_losses, dim=0)
            cvar_term = model.tau + softplus(all_day_extra - model.tau).mean() / 0.05
            loss = (
                all_day_extra.mean()
                + cvar_weight * cvar_term
                + reg_weight * (u**2).mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return model, scaler

    def infer_zerosum(model, scaler, eval_mask):
        x_ev = feat_c.loc[eval_mask].to_numpy()
        b_ev = base_c.loc[eval_mask]
        d_ev = days_c[eval_mask]
        with torch.inference_mode():
            xe = torch.tensor(
                scaler.transform(x_ev).clip(-8, 8), dtype=torch.float64, device=device
            )
            raw = model.net(xe).squeeze(-1).cpu().numpy()
        u = ZONE_CAP * np.tanh(raw)
        out_delta = np.zeros(len(b_ev), dtype=float)
        b_np = b_ev.to_numpy()
        for _, idx_grp in pd.Series(np.arange(len(b_ev)), index=d_ev).groupby(level=0):
            ix = idx_grp.to_numpy()
            bg = b_np[ix]
            dl = bg * u[ix]
            cg = ZONE_CAP * bg
            for _ in range(6):
                dl = dl - bg * (dl.sum() / max(bg.sum(), 1e-6))
                dl = np.clip(dl, -cg, cg)
            dl = dl - bg * (dl.sum() / max(bg.sum(), 1e-6))
            out_delta[ix] = dl
        if not np.all(np.abs(out_delta) <= ZONE_CAP * b_np + 1e-6):
            raise AssertionError("Hourly +/-5% cap violated")
        return pd.Series(b_np + out_delta, index=b_ev.index)

    pc_complete = pc.loc[full_local_days(pc.index)].copy()
    ends = sub_c.index + pd.Timedelta(hours=1)
    yr_c = sub_c.index.tz_convert(TZ).year

    dfl_configs = [
        ("dfl_zerosum_mod", 1.5, 0.15),
        ("dfl_zerosum_strict", 5.0, 0.25),
    ]
    plans = {
        name: pd.Series(np.nan, index=pc_complete.index) for name, _, _ in dfl_configs
    }
    for y in [2018, 2019, 2020, 2021, 2022]:
        cutoff = cutoff_for_date(pd.Timestamp(f"{y}-01-01").date())
        tr_m = (ends <= cutoff) & sub_c.da_usd_mwh.notna() & sub_c.rt_usd_mwh.notna()
        # Exclude training labels whose archived version is still unavailable.
        released = release.reindex(sub_c.index)
        tr_m &= released.isna() | (released < cutoff)
        ev_m = sub_c.index.isin(pc_complete.index) & (
            yr_c == y if y < 2022 else yr_c >= 2022
        )
        if not ends[tr_m].max() <= sub_c.loc[ev_m, "decision_utc"].min():
            raise AssertionError("Zone J DFL training window crosses cutoff")
        for name, rw, cw in dfl_configs:
            mod, sc = train_zerosum(tr_m, reg_weight=rw, cvar_weight=cw)
            q_pred = infer_zerosum(mod, sc, ev_m)
            plans[name].loc[q_pred.index] = q_pred

    elapsed = time.perf_counter() - t0
    plans["point"] = pc_complete["combined"]
    plans["spread_60d"] = pc_complete["selected_purchase_mwh"]
    plans_df = pd.DataFrame(plans, index=pc_complete.index)
    test_df, val_df = score_zone_j(plans_df, str(device), elapsed)
    return test_df, val_df, plans_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "build/gcp_review/sensitivity"
    )
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    device = torch.device("cpu")
    archive = release_panel()
    old = extend_history(archive)
    orders = pd.read_parquet(ROOT / "data/forecast_upgrade/context.parquet")
    if "timestamp_utc" in orders:
        orders = orders.set_index("timestamp_utc")
    saved = pd.read_parquet(ROOT / "outputs/dfl/zonej_purchases.parquet")
    score_dates = saved.index[saved.index.tz_convert(TZ).year >= 2022]
    audit = exposure(archive, orders.loc[score_dates])
    audit[audit.late_in_84d].to_csv(out / "flagged_order_dates.csv")
    counts = audit.groupby(audit.index.year).agg(
        days=("hours", "size"),
        hours=("hours", "sum"),
        late_d2_days=("late_d2", "sum"),
        late_84d_days=("late_in_84d", "sum"),
        hours_on_late_d2_days=("hours_on_late_d2_days", "sum"),
        hours_on_late_84d_days=("hours_on_late_84d_days", "sum"),
    )
    counts.loc["pooled"] = counts.sum()
    counts.to_csv(out / "order_counts.csv", index_label="year")
    print(counts.to_string())
    scores = []
    validations = []
    runs = [("original", None), ("archive_2017", archive)]
    runs.append(("archive_2015", old))
    for name, r in runs:
        if r is None:
            score, val, plans = run_zone_j_zerosum(device)
            np.testing.assert_allclose(
                plans[saved.columns].reindex(saved.index), saved, rtol=0, atol=1e-6
            )
            print("Original purchases match the GPU ledger within 0.000001 MWh.")
        else:
            score, val, plans = replay_with_release_filter(device, r)
        validation = val.loc[val.rule.str.startswith("dfl_")].copy()
        winner = validation.loc[validation.eligible].iloc[0].rule
        validation["selected"] = validation.rule.eq(winner)
        validations.append(validation.assign(run=name))
        selected = (
            score.loc[score.rule.eq(winner)]
            .drop(columns=["device", "seconds"])
            .assign(run=name)
        )
        scores.append(selected)
        print(name)
        print(
            selected[
                [
                    "year",
                    "rule",
                    "net_saving_usd",
                    "mean_daily_saving_ci_low",
                    "mean_daily_saving_ci_high",
                ]
            ].to_string(index=False)
        )
    pd.concat(scores).to_csv(out / "zone_dfl_sensitivity.csv", index=False)
    pd.concat(validations).to_csv(out / "zone_dfl_validation.csv", index=False)


if __name__ == "__main__":
    main()
