"""Common-clock refits for Zone J. All candidate orders are settled against the same delivered load."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

sys.path.insert(0, str(Path.cwd()))
from src import multizone_cvar as g
from src.dfl_procurement import (
    SEED,
    ZONE_CAP,
    ZONE_FRICTION,
    ZeroSumAllocatorNet,
    build_spread_features,
    expected_shortfall,
)
from src.multizone_nyiso import TZ, load_inputs, project_daily
from src.purchase_contest import daily_outcomes, full_local_days, interval


# Calendar and timing reconstruction from grid_pricing_review/audit_zone_dfl.py.
def dates(index):
    return index.tz_convert(TZ).tz_localize(None).normalize()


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


def single_zone(data, fit, test_index, out, device):
    sub_c = pd.read_parquet("data/forecast_upgrade/context.parquet").loc[
        data.ledger.index
    ]
    base_c = data.ledger.operator_mw
    days_c = dates(sub_c.index)
    train_mask = days_c.isin(fit.index.tz_localize(None))
    assert train_mask.sum() == (fit.end - fit.start).sum()
    feat_c = build_spread_features(
        sub_c.index,
        sub_c.da_usd_mwh.to_numpy(),
        sub_c.rt_usd_mwh.to_numpy(),
        sub_c.forecast_temp_c.fillna(15.0).to_numpy(),
        sub_c.forecast_dewpoint_c.fillna(8.0).to_numpy(),
        base_c.to_numpy(),
        sub_c.decision_utc,
    )
    release = data.ledger.spread_label_available_utc
    assert release.index.equals(sub_c.index) and release.notna().all()
    feat_c = apply_clock(feat_c, sub_c, release)
    assert np.isfinite(feat_c).all().all()

    # Same training objective and optimization as src/dfl_procurement.py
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

    model, scaler = train_zerosum(
        train_mask, reg_weight=1.5, cvar_weight=0.15, epochs=45
    )
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "single.pt")
    np.savez(
        out / "scaler.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
        features=np.array(list(feat_c.columns)),
    )
    model.eval()
    with torch.inference_mode():
        v = scaler.transform(feat_c.loc[test_index].to_numpy()).clip(-8, 8)
        raw = (
            model.net(torch.as_tensor(v, device=device, dtype=torch.float64))
            .flatten()
            .cpu()
            .numpy()
        )
    return ZONE_CAP * np.tanh(raw)


def train(out, smoke=False):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    device = torch.device("cpu" if smoke else "cuda")
    data = load_inputs()
    ledger = data.ledger
    days = g.local_days(data)
    fit, cal, test, fit_cut, select_cut = g.fold_days(data, days, 2022, smoke)
    assert fit.release.max() < fit_cut and cal.release.max() < select_cut
    assert (len(fit), len(test)) == ((28, 7) if smoke else (1095, 1795))
    pd.concat(
        [
            fit.assign(role="fit"),
            cal.assign(role="calibration"),
            test.assign(role="test"),
        ]
    ).to_csv(out / "dates.csv")
    tensors = tuple(
        torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        for x in (
            data.market,
            data.shared,
            ledger.rt_usd_mwh - ledger.da_usd_mwh,
            ledger.zone_load_mw / ledger.operator_mw - 1,
            ledger.operator_mw,
            ledger.da_usd_mwh,
            ledger.rt_usd_mwh,
            ledger.zone_load_mw,
        )
    )
    pred, rows = g.train_fold(data, days, tensors, 2022, out, smoke)
    pd.DataFrame(rows).to_csv(out / "training.csv", index=False)
    pred["single_fraction"] = single_zone(data, fit, pred.index, out, device)
    assert np.isfinite(pred).all().all()
    pred.to_parquet(out / "signals.parquet")
    print(
        "Saved both policies",
        len(pred),
        "hours,",
        len(test),
        "complete days",
        flush=True,
    )


def periods(index):
    if len(index) == 7:
        yield "smoke", np.ones(len(index), dtype=bool)
        return
    yield "historical", index < "2026-11-01"
    for y in range(2022, 2026):
        yield str(y), index.year == y
    yield "2026-Jan-Oct", (index.year == 2026) & (index < "2026-11-01")
    yield "2026-Nov", index >= "2026-11-01"


def settle(out, forecasts, smoke=False):
    pred = pd.read_parquet(out / "signals.parquet")
    idx = pred.index
    ledger = load_inputs().ledger.loc[idx]
    assert full_local_days(idx).all() and idx.is_unique and idx.is_monotonic_increasing
    if smoke:
        ledger["blend"] = ledger.operator_mw * 1.01
    else:
        f = pd.read_parquet(forecasts)
        f = f.loc[f.period.eq("test")]
        assert idx.equals(f.index) and len(idx) == 43080
        for k in ["operator_mw", "da_usd_mwh", "rt_usd_mwh", "zone_load_mw"]:
            np.testing.assert_allclose(ledger[k], f[k], rtol=0, atol=1e-8)
        np.testing.assert_allclose(
            f.blend,
            0.4 * f.corrected_operator + 0.3 * f.neural_local + 0.3 * f.chronos2,
        )
        ledger["blend"] = f.blend
    orders = ledger[
        ["operator_mw", "blend", "zone_load_mw", "da_usd_mwh", "rt_usd_mwh"]
    ].copy()
    all_days = []
    results = []
    paired = []
    assert ZONE_FRICTION == 1.0 and ZONE_CAP == 0.05 and g.ACTION_CAP == 0.15
    for anchor in ["operator_mw", "blend"]:
        base = ledger[anchor]
        assert (base > 0).all()
        arms = {}
        for name, frac, cap in [
            ("flat", None, 0.0),
            ("single5", pred.single_fraction, 0.05),
            ("graph5", pred.raw_fraction, 0.05),
            ("graph15", pred.raw_fraction, 0.15),
        ]:
            if frac is None:
                q = base.copy()
            else:
                q = pd.Series(
                    project_daily(
                        idx, base.to_numpy(), frac.to_numpy(dtype=float), cap
                    ),
                    index=idx,
                )
            assert (
                np.isfinite(q).all() and ((q - base).abs() <= cap * base + 1e-8).all()
            )
            assert (q - base).groupby(dates(idx)).sum().abs().max() < 1e-7
            orders[anchor + "_" + name] = q
            daily = daily_outcomes(
                ledger.assign(combined=base), q, ledger.da_usd_mwh, ledger.rt_usd_mwh
            )
            if anchor == "operator_mw" and name == "flat":
                operator_cost = daily.net_procurement
            daily["total_saving_vs_p7"] = operator_cost - daily.net_procurement
            arms[name] = daily
            np.testing.assert_allclose(
                arms["flat"].net_procurement - daily.net_procurement,
                daily.net_saving,
                atol=1e-7,
            )
            all_days.append(daily.assign(anchor=anchor, policy=name))
            for period, mask in periods(daily.index):
                h = daily.loc[mask]
                lo, hi = interval(h.net_saving) * len(h)
                plo, phi = interval(h.total_saving_vs_p7) * len(h)
                results.append(
                    dict(
                        anchor=anchor,
                        policy=name,
                        period=period,
                        days=len(h),
                        hours=h.hours.sum(),
                        net_saving=h.net_saving.sum(),
                        ci_lo=lo,
                        ci_hi=hi,
                        fee=h.transaction_cost.sum(),
                        gross=h.gross_saving.sum(),
                        total_vs_p7=h.total_saving_vs_p7.sum(),
                        p7_lo=plo,
                        p7_hi=phi,
                        cost=h.net_procurement.sum(),
                        daily_cvar95=expected_shortfall(h.net_procurement),
                        incremental_cvar95=expected_shortfall(-h.net_saving),
                        worst_day=-h.net_saving.min(),
                        days_positive=(h.net_saving > 0).sum(),
                    )
                )
        for period, mask in periods(daily.index):
            delta = (arms["graph5"].net_saving - arms["single5"].net_saving).loc[mask]
            lo, hi = interval(delta) * len(delta)
            paired.append(
                dict(
                    anchor=anchor,
                    period=period,
                    graph5_minus_single5_usd=delta.sum(),
                    ci_lo=lo,
                    ci_hi=hi,
                )
            )
    orders.to_parquet(out / "orders.parquet", compression="zstd")
    pd.concat(all_days).rename_axis("day").reset_index().to_csv(
        out / "daily.csv", index=False
    )
    pd.DataFrame(results).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    print("Settlement and cap checks passed", len(orders), "hours", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/policy"))
    ap.add_argument(
        "--forecasts", type=Path, default=Path("results/forecasts/ledger.parquet")
    )
    ap.add_argument("--stage", choices=["train", "settle", "both"], default="both")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t = time.monotonic()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage != "settle":
        train(args.out, args.smoke)
    if args.stage != "train":
        settle(args.out, args.forecasts, args.smoke)
    print("Elapsed seconds:", time.monotonic() - t)
