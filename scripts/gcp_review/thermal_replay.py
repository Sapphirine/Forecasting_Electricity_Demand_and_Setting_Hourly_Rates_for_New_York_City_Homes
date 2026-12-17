"""Paired, fixed-purchase evaluation of controller, price response and midnight ramps.

Run from the original final_project directory with PYTHONPATH=. and its environment.
No price fitting or external data access. All outputs are aggregate.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.thermal_bilevel import (
    BAND,
    DTYPE,
    actuator_coefficients,
    block_ci,
    exact_schedule,
    load_scenarios,
    meter_panel,
    operational_market,
    historical_thermal_day as thermal_day,
)

OUT = Path("build/gcp_review/extras")
OUT.mkdir(parents=True, exist_ok=True)
TZ = "America/New_York"


@torch.no_grad()
def simulate(scenario, device):
    folder = Path("outputs/thermal_bilevel") / scenario
    history = pd.read_parquet(folder / "hourly.parquet")
    rates = pd.read_parquet(folder / "posts.parquet")

    def get(frame, name):
        return frame[frame.policy == name].set_index("timestamp_utc").sort_index()

    base = get(history, "flat_deadband")
    posted = get(rates, "joint_ramp")
    fixed = get(rates, "flat_deadband")
    assert (
        len(base) == 4417 and base.index.is_unique and base.index.equals(posted.index)
    )
    assert base.index.equals(fixed.index) and (posted.q_kwh == fixed.q_kwh).all()
    assert (posted.forecast_c == fixed.forecast_c).all()
    assert (posted.weather_released_utc < posted.purchase_locked_utc).all()
    assert (posted.purchase_locked_utc < posted.da_released_utc).all()
    assert (posted.da_released_utc < posted.posted_utc).all()
    market = operational_market().loc[base.index]
    panel = meter_panel(scenario)
    assert len(panel.homes) == 12854 and panel.background.shape == (12854, 4417)
    p = actuator_coefficients(panel.thermal, device)

    def tensor(a):
        return torch.as_tensor(np.asarray(a), dtype=DTYPE, device=device)

    part, _ = load_scenarios(panel.homes.index, np.zeros(len(panel.homes), bool))[
        "standard"
    ]
    part = torch.as_tensor(part, device=device, dtype=torch.bool)
    room = tensor(panel.room)
    names = ["flat_deadband", "flat_mpc", "wet_response", "hvac_response", "joint_ramp"]
    z = p.new_zeros(len(panel.homes))
    states = {k: (z, z) for k in ["flat_deadband", "flat_mpc", "joint_ramp"]}
    hour = {k: [] for k in names}
    costs = {k: p.new_zeros((len(panel.homes), 6)) for k in names}
    checks = {k: [] for k in states}
    local = base.index.tz_convert(TZ)
    i = 0
    for day, rec in posted.groupby(local.date):
        s = slice(i, i + len(rec))
        r0, r1 = tensor(fixed.rate.iloc[s]), tensor(rec.rate)
        weather, actual = tensor(rec.forecast_c), tensor(base.actual_outdoor_c.iloc[s])
        background, wet = (
            tensor(panel.background[:, s] / 1000),
            tensor(panel.wet[:, s] / 1000),
        )
        shifted, _ = exact_schedule(background, wet, r1, part, room)
        torch.testing.assert_close(shifted.sum(1), background.sum(1), atol=1e-8, rtol=0)
        hvac = {}
        for k in states:
            rate = r1 if k == "joint_ramp" else r0
            states[k], hvac[k], diag, _, _ = thermal_day(
                p,
                states[k],
                weather,
                rate,
                panel.sign,
                actual=actual,
                flat=k == "flat_deadband",
                audit=True,
            )
            checks[k].append(torch.stack(diag).amax(0))
        # Only the two responding end uses change. All three dynamic arms see the
        # same posted prices. The inactive end use follows its flat MPC schedule.
        loads = dict(
            flat_deadband=background + hvac["flat_deadband"],
            flat_mpc=background + hvac["flat_mpc"],
            wet_response=shifted + hvac["flat_mpc"],
            hvac_response=background + hvac["joint_ramp"],
            joint_ramp=shifted + hvac["joint_ramp"],
        )
        for k, total in loads.items():
            hour[k].append(total.sum(0).cpu().numpy())
            costs[k][:, day.month - 7] += (
                total * (r0 if k.startswith("flat") else r1)
            ).sum(1)
        i += len(rec)
    assert i == len(base)
    loads = pd.DataFrame(
        {k: np.concatenate(x) for k, x in hour.items()}, index=base.index
    )
    payments = {k: v.cpu().numpy() for k, v in costs.items()}
    diag = {k: torch.stack(v).amax(0).cpu().numpy() for k, v in checks.items()}
    assert max(max(d) for d in diag.values()) < BAND + 1e-8
    saved = pd.read_parquet(folder / "bills.parquet")
    bill_cols = [f"gross_2018_{m:02d}_usd" for m in range(7, 13)]
    # Check the two original policies against every hourly total and every bill.
    for k in ("joint_ramp", "flat_deadband"):
        observed = (
            saved[saved.policy == k].set_index("household_id").loc[panel.homes.index]
        )
        np.testing.assert_allclose(payments[k], observed[bill_cols], atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            loads[k], get(history, k).load_kwh, atol=1e-6, rtol=0
        )
    for k in ("joint", "wet_only_intra_day"):
        loads[k] = get(history, k).load_kwh
        payments[k] = (
            saved[saved.policy == k]
            .set_index("household_id")
            .loc[panel.homes.index, bill_cols]
            .to_numpy()
        )
        diag[k] = get(history, k)[["max_interior_c", "max_robust_c"]].max().to_numpy()
    diag["wet_response"], diag["hvac_response"] = diag["flat_mpc"], diag["joint_ramp"]
    days = local.date
    daily_peak = loads.groupby(days).max()
    peak_times = loads.flat_deadband.groupby(days).idxmax()
    eligible = (
        loads.index.to_series()
        - pd.Series(peak_times.reindex(days).array, index=loads.index)
    ).abs() > pd.Timedelta(hours=1)
    q = posted.q_kwh
    ledger = (
        loads.sub(q, axis=0)
        .mul(market.rt_usd_mwh, axis=0)
        .add(q * market.da_usd_mwh, axis=0)
        / 1000
    )
    for k in ("joint_ramp", "flat_deadband"):
        np.testing.assert_allclose(
            ledger[k], get(history, k).wholesale_usd, atol=1e-6, rtol=0
        )
    daily_cost = ledger.groupby(days).sum()
    rows = []
    for k in loads:
        reduction = daily_peak.flat_mpc - daily_peak[k]
        lo, hi = block_ci(reduction)
        savings = daily_cost.flat_mpc - daily_cost[k]
        sl, sh = block_ci(savings)
        jump = (loads[k] - loads.flat_deadband).diff().where(eligible)
        with_midnight = jump.groupby(days).max()
        without = jump.where(local.hour != 0).groupby(days).max()
        gross, flat = payments[k], payments["flat_deadband"]
        rebates = np.maximum(gross.sum(1) - 1.02 * flat.sum(1), 0).sum()
        rows.append(
            dict(
                scenario=scenario,
                arm=k,
                mean_peak_kw=daily_peak[k].mean(),
                peak_reduction_vs_deadband_kw=(
                    daily_peak.flat_deadband - daily_peak[k]
                ).mean(),
                peak_reduction_vs_flat_mpc_kw=reduction.mean(),
                ci_low_kw=lo,
                ci_high_kw=hi,
                season_peak_kw=loads[k].max(),
                energy_kwh=loads[k].sum(),
                procurement_usd=ledger[k].sum(),
                saving_vs_flat_mpc_usd=savings.sum(),
                saving_per_day_usd=savings.mean(),
                daily_ci_low_usd=sl,
                daily_ci_high_usd=sh,
                rebound_without_midnight_kw_h=without.mean(),
                rebound_incl_midnight_kw_h=with_midnight.mean(),
                days_midnight_exceeds_other_hours=int(
                    (with_midnight > without + 1e-7).sum()
                ),
                retail_gross_usd=gross.sum(),
                seasonal_rebate_usd=rebates,
                seasonal_margin_usd=gross.sum() - rebates - ledger[k].sum(),
                nov_dec_months_over_102pct=int(
                    (gross[:, -2:] > 1.02 * flat[:, -2:] + 1e-7).sum()
                ),
                max_interior_c=diag[k][0],
                max_robust_c=diag[k][1],
            )
        )
    # Symmetrically average both orders for the two interacting response channels.
    wet = 0.5 * (
        (daily_peak.flat_mpc - daily_peak.wet_response)
        + (daily_peak.hvac_response - daily_peak.joint_ramp)
    )
    hvac = 0.5 * (
        (daily_peak.flat_mpc - daily_peak.hvac_response)
        + (daily_peak.wet_response - daily_peak.joint_ramp)
    )
    effects = dict(
        controller=daily_peak.flat_deadband - daily_peak.flat_mpc,
        wet=wet,
        hvac=hvac,
        dynamic_both=daily_peak.flat_mpc - daily_peak.joint_ramp,
        total=daily_peak.flat_deadband - daily_peak.joint_ramp,
    )
    np.testing.assert_allclose(
        effects["controller"] + wet + hvac, effects["total"], atol=1e-6
    )
    parts = []
    for k, series in effects.items():
        lo, hi = block_ci(series)
        parts.append(
            dict(
                scenario=scenario,
                component=k,
                mean_peak_cut_kw=series.mean(),
                low_kw=lo,
                high_kw=hi,
            )
        )
    daily_peak.add_suffix("_peak_kw").join(daily_cost.add_suffix("_cost_usd")).to_csv(
        OUT / f"{scenario}_daily.csv", index_label="local_day"
    )
    print(pd.DataFrame(parts).round(3).to_string(index=False), flush=True)
    return rows, parts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    print(
        torch.__version__,
        torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        flush=True,
    )
    results, components = [], []
    for case in ("cooling", "upgrade12"):
        r, c = simulate(case, device)
        results.extend(r)
        components.extend(c)
    pd.DataFrame(results).to_csv(OUT / "thermal.csv", index=False)
    pd.DataFrame(components).to_csv(OUT / "peak_components.csv", index=False)
    print(
        "Hourly load, wholesale settlement and household bills agree with both archived arms.",
        flush=True,
    )
