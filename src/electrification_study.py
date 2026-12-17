"""NYC building electrification (ResStock 2024.2 upgrade=12), non-preemptible appliance cycles, and differentiable Stackelberg tariffs."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from src.forecast import REFIT_END, TZ, VALID, features as primary_features, model as forecast_builder
from src.ingest import HOURS
from src.pricing import STANDARD, geometry, protected_bill, schedule, settlement
from src.simulate import LAMBDA, load_scenarios
from src.tariff_contest import posted, stats_for_period

ROOT = Path(__file__).resolve().parents[1]
SEED = 6893
UPGRADE_ID = 12


def block_ci(delta, draws=4000, seed=SEED):
    v = np.asarray(delta, dtype=float)
    n = len(v)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, (n + 6) // 7))
    ix = ((starts[:, :, None] + np.arange(7)) % n).reshape(draws, -1)[:, :n]
    return [float(x) for x in np.quantile(v[ix].mean(axis=1), [0.025, 0.975])]


def load_upgrade12_inputs():
    data_dir = ROOT / "data/electrification"
    npz = np.load(data_dir / "upgrade12_households_wh.npz")
    bldg_ids = [int(x) for x in npz["household_id"]]
    tot12 = pd.DataFrame(npz["total_wh"].astype(np.float64) / 1000.0, index=HOURS, columns=bldg_ids)
    wet12 = pd.DataFrame(npz["wet_wh"].astype(np.float64) / 1000.0, index=HOURS, columns=bldg_ids)
    dhw12 = pd.DataFrame(npz["dhw_wh"].astype(np.float64) / 1000.0, index=HOURS, columns=bldg_ids)
    port = pd.read_parquet(data_dir / "upgrade12_portfolio_hourly.parquet").set_index("timestamp_utc")
    np.testing.assert_allclose(tot12.sum(axis=1).to_numpy(), port["total_kwh"].to_numpy(), atol=0.06)
    np.testing.assert_allclose(wet12.sum(axis=1).to_numpy(), port["wet_kwh"].to_numpy(), atol=0.06)
    np.testing.assert_allclose(dhw12.sum(axis=1).to_numpy(), port["dhw_kwh"].to_numpy(), atol=0.06)
    return bldg_ids, tot12, wet12, dhw12, port


def schedule_discrete_cycles(baseline, eligible, rates, participants, headroom, behavior=STANDARD):
    """Exact non-preemptible contiguous multi-hour cycle scheduler."""
    eligible = np.minimum(eligible, baseline)
    movable_pool = eligible * (behavior.eligible_share * participants[:, None])
    result = baseline.copy()
    outbound = np.zeros_like(result)
    n_homes, n_hours = baseline.shape
    if np.ptp(rates) <= 1e-12 or not movable_pool.any():
        return result, outbound

    w = behavior.window
    for i in range(n_homes):
        if not participants[i]:
            continue
        ev = movable_pool[i]
        if ev.sum() <= 1e-9:
            continue
        cap_rem = np.full(n_hours, headroom[i], dtype=float)
        active = ev > 0.005
        blocks = []
        h = 0
        while h < n_hours:
            if not active[h]:
                h += 1
                continue
            end = h + 1
            while end < n_hours and active[end] and (end - h) < 3:
                end += 1
            blocks.append((h, end, ev[h:end].copy()))
            h = end

        blocks.sort(key=lambda b: -float((b[2] * rates[b[0]:b[1]]).sum()))
        for st, en, prof in blocks:
            best_gain = 1e-12
            best_shift = 0
            orig_cost = float((prof * rates[st:en]).sum())
            for shift in range(-w, w + 1):
                if shift == 0:
                    continue
                nst, nen = st + shift, en + shift
                if nst < 0 or nen > n_hours:
                    continue
                if np.all(cap_rem[nst:nen] >= prof - 1e-12):
                    new_cost = float((prof * rates[nst:nen]).sum() + behavior.inconvenience * abs(shift) * prof.sum())
                    gain = orig_cost - new_cost
                    if gain > best_gain:
                        best_gain = gain
                        best_shift = shift
            if best_shift != 0:
                nst, nen = st + best_shift, en + best_shift
                cap_rem[nst:nen] -= prof
                result[i, st:en] -= prof
                result[i, nst:nen] += prof
                outbound[i, st:en] += prof
    return result, outbound


def solve_stackelberg_day(q_day, da_day, exp_rt_day, flat_rate, base_est, flex_est, participants, room,
                          lam_peak=LAMBDA, temp_softmax=0.002, steps=55, lr=0.015, device=torch.device("cpu")):
    """Differentiable Stackelberg leader-follower continuous hourly tariff optimizer."""
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    n_h = len(q_day)
    low, high = 0.35 * flat_rate, 2.25 * flat_rate
    mid, span = 0.5 * (low + high), 0.5 * (high - low)

    distance, allowed, divisor = geometry(n_h, STANDARD.window)
    allow_stay = allowed | np.eye(n_h, dtype=bool)

    b_t = torch.tensor(base_est, dtype=torch.float32, device=device)
    rem_np = np.minimum(flex_est, base_est) * (STANDARD.eligible_share * participants[:, None])
    rem_t = torch.tensor(rem_np, dtype=torch.float32, device=device)
    fixed_t = b_t - rem_t
    cap_mat = torch.tensor(
        np.where(allowed, room[:, None, None] / divisor[None, None, :], np.inf),
        dtype=torch.float32, device=device,
    )
    dist_t = torch.tensor(distance, dtype=torch.float32, device=device)
    mask_t = torch.tensor(allow_stay, dtype=torch.bool, device=device)
    da_t = torch.tensor(da_day, dtype=torch.float32, device=device)
    ert_t = torch.tensor(exp_rt_day, dtype=torch.float32, device=device)
    q_t = torch.tensor(q_day, dtype=torch.float32, device=device)
    target_rev = float(base_est.sum() * flat_rate)

    r_init = posted("risk1_price", q_day, da_day, flat_rate, base_est, flex_est, participants, room)
    z_init = np.clip((r_init - mid) / max(span, 1e-6), -0.98, 0.98)
    theta = nn.Parameter(torch.tensor(np.arctanh(z_init), dtype=torch.float32, device=device))
    r_init_t = torch.tensor(r_init, dtype=torch.float32, device=device)
    off_diag = ~torch.eye(n_h, dtype=torch.bool, device=device)[None, :, :]
    neg_inf = torch.tensor(-1e9, dtype=torch.float32, device=device)
    opt = torch.optim.Adam([theta], lr=lr)

    for step in range(steps):
        tau = temp_softmax * (0.5 ** (step / max(steps - 1, 1)))
        rates = mid + span * torch.tanh(theta)
        arc_cost = rates[None, :] + STANDARD.inconvenience * dist_t
        logits = torch.where(mask_t, -arc_cost / tau, neg_inf)
        probs = torch.softmax(logits, dim=-1)
        desired_flow = rem_t[:, :, None] * probs[None, :, :]
        capped_off = torch.minimum(desired_flow, cap_mat) * off_diag
        stayed = rem_t - capped_off.sum(dim=-1)
        pred_homes = fixed_t + stayed + capped_off.sum(dim=1)
        port_load = pred_homes.sum(dim=0)

        exp_cost = (da_t * q_t + ert_t * (port_load - q_t)).sum()
        smooth_peak = 0.5 * torch.logsumexp(2.0 * port_load, dim=0)
        gross_homes = (pred_homes * rates[None, :]).sum(dim=1)
        ref_homes = b_t.sum(dim=1) * flat_rate
        net_homes = gross_homes - torch.relu(gross_homes - 1.02 * ref_homes)
        rev_pen = 25.0 * ((net_homes.sum() - target_rev) ** 2) / max(target_rev, 1.0)
        smooth_reg = 0.05 * ((rates - r_init_t) ** 2).sum()

        loss = exp_cost + lam_peak * smooth_peak + rev_pen + smooth_reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    with torch.inference_mode():
        r_star = (mid + span * torch.tanh(theta)).cpu().numpy()
    off = r_star - r_star.mean()
    a, b = low - off.max(), high - off.min()
    base_bills = base_est.sum(axis=1) * flat_rate
    for _ in range(15):
        ic = 0.5 * (a + b)
        cand_r = np.clip(ic + off, low, high)
        resp, _ = schedule(base_est, flex_est, cand_r, participants, room)
        rec = protected_bill(resp @ cand_r, base_bills, 0.02)[0].sum()
        if rec < target_rev:
            a = ic
        else:
            b = ic
    return np.clip(0.5 * (a + b) + off, low, high)


def replay_weekly_weather_forecast(tot_df, ctx, wx):
    panel = ctx.join(wx)
    panel["portfolio_kwh"] = tot_df.sum(axis=1).reindex(panel.index)
    local = panel.index.tz_convert(TZ)
    preds = {}
    for arm in ("no_weather", "weather"):
        x = primary_features(panel, "portfolio_kwh", arm)
        t_idx = panel.index[local >= REFIT_END]
        t_days = t_idx.tz_convert(TZ).tz_localize(None).normalize()
        u_days = pd.DatetimeIndex(sorted(t_days.unique()))
        out_s = pd.Series(np.nan, index=t_idx)
        for i in range(0, len(u_days), 7):
            wd = u_days[i:i + 7]
            wts = t_idx[t_days.isin(wd)]
            cut = wx.loc[wts, "decision_utc"].min()
            tr = (x.notna().all(axis=1)) & ((panel.index + pd.Timedelta(hours=1)) <= cut)
            if not (panel.index[tr].max() + pd.Timedelta(hours=1)) <= cut:
                raise AssertionError("Electrification forecast training window crosses cutoff")
            est = forecast_builder("ridge", 300).fit(x[tr], panel.portfolio_kwh[tr])
            out_s.loc[wts] = np.maximum(0.0, est.predict(x.loc[wts]))
        preds[arm] = out_s
    return preds


def evaluate_portfolio_policies(label, base_df, flex_df, ctx, wx, participants, device,
                                include_discrete_and_stackelberg=True, cached_rates=None):
    preds = replay_weekly_weather_forecast(base_df, ctx, wx)
    local_all = base_df.index.tz_convert(TZ)
    dev_mask = (local_all >= VALID) & (local_all < REFIT_END)
    flat_rate = float(1.20 * np.average(ctx.loc[dev_mask, "da_usd_mwh"] / 1000.0, weights=base_df.sum(axis=1)[dev_mask]))

    pre_mask = local_all < REFIT_END
    med_spread = (ctx.loc[pre_mask, "rt_usd_mwh"] - ctx.loc[pre_mask, "da_usd_mwh"]).groupby(local_all[pre_mask].hour).median() / 1000.0
    shares, flex_shares, room = stats_for_period(base_df, flex_df, local_all, REFIT_END)

    q_wx = preds["weather"]
    q_hist = preds["no_weather"]
    test_idx = q_wx.index
    y_true = base_df.sum(axis=1).loc[test_idx]

    da_all = ctx.loc[test_idx, "da_usd_mwh"] / 1000.0
    rt_all = ctx.loc[test_idx, "rt_usd_mwh"] / 1000.0
    mae_wx = float((q_wx - y_true).abs().mean())
    mae_hist = float((q_hist - y_true).abs().mean())
    cost_flat_wx = float(settlement(q_wx, y_true, da_all, rt_all).sum())
    cost_flat_hist = float(settlement(q_hist, y_true, da_all, rt_all).sum())

    policies = ["flat", "risk1_price"]
    if include_discrete_and_stackelberg:
        policies.extend(["risk1_price_discrete_cycles", "stackelberg_gpu", "stackelberg_gpu_discrete"])

    t_stk = 0.0
    daily_records = []
    bill_records = []
    rate_records = []
    clock_test = test_idx.tz_convert(TZ)
    cached_sub = None
    if cached_rates is not None and label in set(cached_rates["portfolio"]):
        cached_sub = cached_rates[cached_rates["portfolio"] == label].set_index("timestamp_utc")

    for date, q_day_ser in q_wx.groupby(clock_test.date):
        idx = q_day_ser.index
        q_d = q_day_ser.to_numpy()
        civ = idx.tz_convert(TZ)
        keys = pd.MultiIndex.from_arrays([(civ.weekday >= 5).astype(int), civ.hour])
        est_b = shares.loc[keys].values.T * q_d
        est_f = flex_shares.loc[keys].values.T * q_d
        real_b = base_df.loc[idx].values.T
        real_f = flex_df.loc[idx].values.T
        da_d = ctx.loc[idx, "da_usd_mwh"].to_numpy() / 1000.0
        rt_d = ctx.loc[idx, "rt_usd_mwh"].to_numpy() / 1000.0
        ert_d = da_d + med_spread.reindex(civ.hour).to_numpy()

        r_cache = {
            "flat": np.full(len(q_d), flat_rate),
            "risk1_price": posted("risk1_price", q_d, da_d, flat_rate, est_b, est_f, participants, room),
        }
        if include_discrete_and_stackelberg:
            if cached_sub is not None:
                r_cache["stackelberg_gpu"] = cached_sub.loc[idx, "stackelberg_gpu"].to_numpy()
            else:
                ts0 = time.perf_counter()
                r_cache["stackelberg_gpu"] = solve_stackelberg_day(
                    q_d, da_d, ert_d, flat_rate, est_b, est_f, participants, room, device=device
                )
                t_stk += time.perf_counter() - ts0
            for ts_h, r_r1, r_stk in zip(idx, r_cache["risk1_price"], r_cache["stackelberg_gpu"]):
                rate_records.append((label, ts_h, float(flat_rate), float(r_r1), float(r_stk)))

        for pol in policies:
            if pol == "risk1_price_discrete_cycles":
                rates = r_cache["risk1_price"]
                moved, shift = schedule_discrete_cycles(real_b, real_f, rates, participants, room)
            elif pol == "stackelberg_gpu_discrete":
                rates = r_cache["stackelberg_gpu"]
                moved, shift = schedule_discrete_cycles(real_b, real_f, rates, participants, room)
            else:
                rates = r_cache[pol]
                moved, shift = schedule(real_b, real_f, rates, participants, room)

            load = moved.sum(axis=0)
            np.testing.assert_allclose(moved.sum(axis=1), real_b.sum(axis=1), atol=1e-8)
            c_hr = settlement(q_d, load, da_d, rt_d)
            daily_records.append(dict(
                portfolio=label, policy=pol, date=str(date),
                peak_kw=float(load.max()),
                ramp_kw=float(np.abs(np.diff(load)).mean()),
                cost_usd=float(c_hr.sum()),
                shifted_kwh=float(shift.sum()),
            ))
            bill_records.append(pd.DataFrame(dict(
                portfolio=label, policy=pol, household_id=base_df.columns,
                month=date.strftime("%Y-%m"),
                gross=moved @ rates,
                reference=real_b.sum(axis=1) * flat_rate,
            )))

    ddf = pd.DataFrame(daily_records)
    bdf = pd.concat(bill_records, ignore_index=True).groupby(
        ["portfolio", "policy", "month", "household_id"], as_index=False
    )[["gross", "reference"]].sum()
    bdf["net"], bdf["rebate"] = protected_bill(bdf.gross, bdf.reference, 0.02)
    if not (bdf.net <= 1.02 * bdf.reference + 1e-7).all():
        raise AssertionError("2% monthly bill protection cap violated")

    flat_daily_pk = ddf[ddf.policy == "flat"].set_index("date").peak_kw
    summary_rows = []
    for pol, g in ddf.groupby("policy", sort=False):
        bg = bdf[bdf.policy == pol]
        pk_red = (flat_daily_pk - g.set_index("date").peak_kw).to_numpy()
        lo_pk, hi_pk = block_ci(pk_red) if pol != "flat" else (0.0, 0.0)
        summary_rows.append(dict(
            portfolio=label,
            policy=pol,
            days=len(g),
            mae_weather_kwh=mae_wx,
            mae_history_kwh=mae_hist,
            weather_flat_saving_usd=cost_flat_hist - cost_flat_wx,
            flat_rate_cents_kwh=100 * flat_rate,
            max_peak_kw=float(g.peak_kw.max()),
            mean_daily_peak_kw=float(g.peak_kw.mean()),
            mean_daily_peak_reduction_vs_flat_kw=float(pk_red.mean()),
            peak_red_ci95_lo=lo_pk,
            peak_red_ci95_hi=hi_pk,
            mean_ramp_kw=float(g.ramp_kw.mean()),
            shifted_kwh=float(g.shifted_kwh.sum()),
            cost_usd=float(g.cost_usd.sum()),
            net_receipts_usd=float(bg.net.sum()),
            rebate_usd=float(bg.rebate.sum()),
            margin_usd=float(bg.net.sum() - g.cost_usd.sum()),
            stackelberg_gpu_seconds=t_stk,
        ))
    rates_df = pd.DataFrame(rate_records, columns=["portfolio", "timestamp_utc", "flat_rate", "risk1_price", "stackelberg_gpu"])
    return pd.DataFrame(summary_rows), ddf, rates_df


def build_overview(cohort, base0, flex0, tot12, wet12, dhw12, port12):
    local_hr = HOURS.tz_convert(TZ)
    winter = local_hr.month.isin([1, 2, 12])
    summer = local_hr.month.isin([6, 7, 8])
    p0_ann = base0.sum(axis=1)
    p12_ann = tot12.sum(axis=1)
    flex12_wet_dhw = np.minimum(tot12, wet12 + 0.65 * dhw12)
    return {
        "upgrade_id": UPGRADE_ID,
        "upgrade_name": "High efficiency cold-climate heat pump + Light Touch Envelope + Full Appliance Electrification",
        "buildings_total": len(cohort),
        "buildings_with_upgrade_file": len(cohort),
        "baseline_fossil_heated_homes": int((~cohort.heating_fuel.isin(["Electricity", "None"])).sum()),
        "baseline_annual_mwh": float(p0_ann.sum() / 1000.0),
        "electrified_annual_mwh": float(p12_ann.sum() / 1000.0),
        "baseline_summer_peak_kw": float(p0_ann[summer].max()),
        "baseline_winter_peak_kw": float(p0_ann[winter].max()),
        "electrified_summer_peak_kw": float(p12_ann[summer].max()),
        "electrified_winter_peak_kw": float(p12_ann[winter].max()),
        "baseline_wet_flex_share_pct": float(100.0 * flex0.sum().sum() / base0.sum().sum()),
        "electrified_wet_flex_share_pct": float(100.0 * wet12.sum().sum() / tot12.sum().sum()),
        "electrified_wet_plus_dhw_flex_share_pct": float(100.0 * flex12_wet_dhw.sum().sum() / tot12.sum().sum()),
        "electrified_heating_mwh": float(port12["heating_kwh"].sum() / 1000.0),
        "electrified_dhw_mwh": float(port12["dhw_kwh"].sum() / 1000.0),
    }


def run_all(device, out_dir, cached_rates=None):
    cohort = pd.read_csv(ROOT / "data/processed/cohort.csv")
    bldg_ids = cohort.household_id.tolist()
    ctx = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index("timestamp_utc")
    wx = pd.read_parquet(ROOT / "data/weather/day_ahead.parquet").set_index("timestamp_utc")
    hh0 = pd.read_parquet(ROOT / "data/processed/households.parquet")
    base0 = hh0.pivot(index="timestamp_utc", columns="household_id", values="baseline_kwh")[bldg_ids]
    flex0 = hh0.pivot(index="timestamp_utc", columns="household_id", values="flexible_kwh")[bldg_ids]
    participants, _ = load_scenarios(base0.columns, np.zeros(len(base0.columns), dtype=bool))["standard"]

    ids12, tot12, wet12, dhw12, port12 = load_upgrade12_inputs()
    assert ids12 == bldg_ids
    overview = build_overview(cohort, base0, flex0, tot12, wet12, dhw12, port12)

    s0, d0, r0 = evaluate_portfolio_policies(
        "baseline_upgrade0_wet", base0, flex0, ctx, wx, participants, device,
        include_discrete_and_stackelberg=True, cached_rates=cached_rates,
    )
    flex12_wet_dhw = np.minimum(tot12, wet12 + 0.65 * dhw12)
    s12_wet, d12_wet, _ = evaluate_portfolio_policies(
        "electrified_upgrade12_wet_only", tot12, wet12, ctx, wx, participants, device,
        include_discrete_and_stackelberg=False, cached_rates=cached_rates,
    )
    s12_dhw, d12_dhw, r12 = evaluate_portfolio_policies(
        "electrified_upgrade12_wet_plus_hpwh", tot12, flex12_wet_dhw, ctx, wx, participants, device,
        include_discrete_and_stackelberg=True, cached_rates=cached_rates,
    )

    summary_df = pd.concat([s0, s12_wet, s12_dhw], ignore_index=True)
    daily_df = pd.concat([d0, d12_wet, d12_dhw], ignore_index=True)
    rates_df = pd.concat([r0, r12], ignore_index=True)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "electrification_overview.json").write_text(json.dumps(overview, indent=2) + "\n")
        summary_df.to_csv(out_dir / "summary.csv", index=False)
        daily_df.to_csv(out_dir / "daily.csv", index=False)
        rates_df.to_parquet(out_dir / "posted_rates.parquet", compression="zstd", index=False)
    return overview, summary_df, daily_df


def check(out_dir):
    rates_df = pd.read_parquet(out_dir / "posted_rates.parquet")
    re_ov, re_sum, re_daily = run_all(torch.device("cpu"), out_dir=None, cached_rates=rates_df)
    saved_ov = json.loads((out_dir / "electrification_overview.json").read_text())
    saved_sum = pd.read_csv(out_dir / "summary.csv")
    saved_daily = pd.read_csv(out_dir / "daily.csv")
    for k, v in re_ov.items():
        if isinstance(v, float):
            np.testing.assert_allclose(v, saved_ov[k], rtol=1e-6, atol=1e-4)
        else:
            assert v == saved_ov[k], k
    pd.testing.assert_frame_equal(
        re_sum.drop(columns=["stackelberg_gpu_seconds"]),
        saved_sum.drop(columns=["stackelberg_gpu_seconds"]),
        check_exact=False, rtol=1e-7, atol=1e-5,
    )
    pd.testing.assert_frame_equal(re_daily, saved_daily, check_exact=False, rtol=1e-7, atol=1e-5)
    hpwh_disc = saved_sum.query("portfolio == 'electrified_upgrade12_wet_plus_hpwh' and policy == 'risk1_price_discrete_cycles'").iloc[0]
    print(
        f"Verified NYC ResStock upgrade=12 electrification, discrete cycles & Stackelberg tariffs "
        f"(winter peak {saved_ov['baseline_winter_peak_kw']:.2f} -> {saved_ov['electrified_winter_peak_kw']:.2f} kW; "
        f"discrete HPWH daily peak cut {hpwh_disc.mean_daily_peak_reduction_vs_flat_kw:.3f} kW)."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/electrification")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.check:
        check(args.output)
        return

    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run_all(torch.device(args.device), args.output)
    check(args.output)


if __name__ == "__main__":
    main()
