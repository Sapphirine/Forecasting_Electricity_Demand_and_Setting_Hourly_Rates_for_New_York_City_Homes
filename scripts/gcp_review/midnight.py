"""Causal midnight-aware tariff stress test, based on src.thermal_bilevel.

Only the ramp term is extended, to include the first forecast load relative
to the previous night's as-of-16:00 forecast. Day one is the parity control.
Run with PYTHONPATH=. from the project root. Use --check for CPU replay.
"""

import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.getcwd())
import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq

from src.thermal_bilevel import (
    BAND,
    CAPACITY,
    COP_SLOPE,
    DTYPE,
    FORECAST_ERROR_DESIGN_C,
    OUT_AIR,
    RAMP_WEIGHT,
    ROOT,
    SEED,
    TEST,
    TZ,
    ForecastRollout,
    actuator_coefficients,
    block_ci,
    bounded_command,
    checkpoint_identity,
    cop,
    day_gains,
    electricity,
    exact_schedule,
    free_step,
    interior_air_excursion,
    load_scenarios,
    meter_panel,
    operational_market,
    physical_step,
    response_curves,
    historical_step as riccati_step,
    save_checkpoint,
    scenario_days,
    selected_config,
    stage_one,
    historical_thermal_day as thermal_day,
    wet_responses,
)

POLICIES = ("flat_deadband", "midnight")
BASE = ROOT / "outputs/thermal_bilevel"


def realized_thermal_day(
    p,
    state,
    forecast,
    rates,
    sign,
    *,
    actual=None,
    flat=False,
    snapshot=None,
    audit=False,
):
    """Forecast and issued control use identical action equations and separate weather tapes."""
    air, mass = state
    signals = torch.stack((forecast, forecast, rates), dim=1)
    gains = [None] * len(rates) if flat else day_gains(signals, p, sign, riccati_step)
    weather = forecast if actual is None else actual
    used, limits, states = [], [], []
    active = p[CAPACITY] > 0
    projected = last_hvac = None
    for j, (f, realized, gain) in enumerate(zip(forecast, weather, gains)):
        if j == snapshot:
            # Tomorrow's leader sees today's 16:00 state and today's already
            # posted rates, with the rest of the weather from the archive.
            projected, ahead, *_ = thermal_day(
                p, (air, mass), forecast[j:], rates[j:], sign, flat=flat
            )
            # Neither realized weather nor metered decisions from 16:00 onward enter this sum.
            last_hvac = ahead[:, -1].sum()
        free_air, _ = free_step(air, mass, f, p)
        if flat:
            command = bounded_command(free_air, 0.0, p, sign)
        else:
            planned = gain[0] * air + gain[1] * mass + gain[2]
            low = bounded_command(free_air, -BAND - 0.18, p, sign)
            high = bounded_command(free_air, BAND + 0.18, p, sign)
            command = planned.clamp(min=low, max=high)
        next_air, next_mass = physical_step(air, mass, command, realized, p)
        used.append(electricity(command, realized, p, sign))
        if audit:
            expected, _ = physical_step(air, mass, command, f, p)
            robust = expected.abs() + FORECAST_ERROR_DESIGN_C * p[OUT_AIR]
            excursion = interior_air_excursion(
                air, mass, next_air, command, realized, p
            )
            limits.append(
                torch.stack(((excursion * active).amax(), (robust * active).amax()))
            )
            states.append(
                torch.stack((air.sum(), mass.sum(), next_air.sum(), next_mass.sum()))
            )
        air, mass = next_air, next_mass
    return (air, mass), torch.stack(used, dim=1), limits, states, projected, last_hvac


def joint_tariff(
    p,
    state,
    temperature,
    sign,
    q,
    da,
    spreads,
    errors,
    background,
    flex,
    participants,
    room,
    flat,
    target,
    config,
    ramp,
    rollouts,
    previous_23,
):
    """Optimize the common supplier rate and clear exact forecast bill neutrality."""
    device = p.device
    label = torch.zeros(len(background), device=device, dtype=torch.long)
    base, curves = response_curves(background, flex, room, participants, label, 1)
    soft_wet, exact_wet = wet_responses(base, curves)
    low, high = 0.35 * flat, 2.25 * flat
    theta = ((da - da.mean()) / flat).clamp(-1, 1).detach().requires_grad_()
    optimizer = torch.optim.Adam([theta], lr=float(config["lr"]))
    target = target.detach()
    rt = da[None, :] + spreads
    mass = len(errors) * 0.05
    count = int(mass)

    def thermal(rate, pass_index=0):
        return rollouts[pass_index](state, temperature, rate)

    for step in range(int(config["steps"])):
        optimizer.zero_grad(set_to_none=True)
        centered = 0.8 * flat * theta.tanh()
        initial = (flat + centered).clamp(low, high)
        tau = 0.0025 * 0.35 ** (step / max(1, int(config["steps"]) - 1))
        predicted = soft_wet(initial[None], tau)[0] + thermal(initial)
        offset = (target - (initial * predicted).sum()) / predicted.sum().clamp_min(
            1e-12
        )
        rate = (initial + offset).clamp(low, high)
        load = soft_wet(rate[None], tau)[0] + thermal(rate, 1)
        cost = (q * da + rt * ((load[None] + errors).clamp_min(0) - q)).sum(1)
        worst = cost.sort(descending=True).values
        risk = (worst[:count].sum() + (mass - count) * worst[count]) / mass
        residual = (rate * load).sum() - target
        # Same validated coefficient as within-day ramps. No training on test days.
        change = (
            load.diff()
            if previous_23 is None
            else torch.diff(load, prepend=previous_23.reshape(1))
        )
        loss = (
            cost.mean()
            + float(config["cvar_weight"]) * risk
            + float(config["peak_weight"]) * load.max()
            + ramp * change.relu().square().sum()
            + residual.square() / target.clamp_min(1.0)
        )
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        shape = (0.8 * flat * theta.tanh()).round(decimals=9)
        shape -= shape.mean()
        # The offset changes HVAC operation and leaves wet-appliance price differences fixed.
        # Reduce the shape only when no bounded intercept can satisfy forecast revenue.
        for _ in range(14):
            shifted = exact_wet(shape[None])[0]
            left, right = low - float(shape.min()), high - float(shape.max())

            def imbalance(intercept):
                rates = shape + intercept
                return float((rates * (shifted + thermal(rates))).sum() - target)

            if left <= right and imbalance(left) <= 0 <= imbalance(right):
                intercept = brentq(imbalance, left, right, xtol=1e-14)
                final = shape + intercept
                # Check the actual posted vector after FP64 translation.
                revenue = (final * (exact_wet(final[None])[0] + thermal(final))).sum()
                if abs(float(revenue - target)) <= 1e-6:
                    return final
            shape *= 0.5
    raise ValueError("No bounded revenue-neutral joint tariff")


def load_checkpoint(folder, identity, device, state, projected, bills, posts, hourly):
    files = sorted(folder.glob("day-*.zip"))
    if not files:
        return 0
    with ZipFile(files[-1]) as archive:
        metadata = json.loads(archive.read("metadata.json"))
        if any(metadata.get(k) != v for k, v in identity.items()):
            raise ValueError(
                "Checkpoint identity differs from this scenario or source code"
            )
        with np.load(BytesIO(archive.read("arrays.npz")), allow_pickle=False) as arrays:
            for policy in POLICIES:
                bills[policy][:] = arrays[policy]
                for kind, ledger in (("actual", state), ("projected", projected)):
                    ledger[policy] = tuple(
                        torch.as_tensor(
                            arrays[f"{kind}_{policy}"], device=device, dtype=DTYPE
                        ).unbind()
                    )
        for name, frames in (("posts", posts), ("hourly", hourly)):
            frames.append(pd.read_parquet(BytesIO(archive.read(f"{name}.parquet"))))
    print(f"Resuming after {metadata['days']} completed days.", flush=True)
    return metadata["days"]


def run(scenario, device, *, posted=None, smoke=False, checkpoint_dir=None):
    panel = meter_panel(scenario)
    p = actuator_coefficients(panel.thermal, device)
    market = operational_market().loc[lambda frame: frame.index >= TEST]
    purchase, history = stage_one(panel.gross)
    pd.testing.assert_index_equal(market.index, purchase.index)
    spreads, errors = scenario_days(history)
    config = selected_config()
    flat = json.loads((ROOT / "outputs/tariff_contest/choice.json").read_text())[
        "test_flat"
    ]
    part, _ = load_scenarios(panel.homes.index, np.zeros(len(panel.homes), dtype=bool))[
        "standard"
    ]

    def tensor(values):
        return torch.as_tensor(values, dtype=DTYPE, device=device)

    part = torch.as_tensor(part, dtype=torch.bool, device=device)
    room = tensor(panel.room)
    state = {
        policy: (p.new_zeros(p.size(1)), p.new_zeros(p.size(1))) for policy in POLICIES
    }
    projected = state.copy()
    # The calibration and objective graphs have separate autograd storage.
    rollouts = (ForecastRollout(p, panel.sign, historical=True), ForecastRollout(p, panel.sign, historical=True))
    hourly, posts = [], []
    bills = {policy: np.zeros((len(panel.homes), 6)) for policy in POLICIES}

    days = market.groupby(market.index.tz_convert(TZ).date, sort=True)
    offset = 0
    identity = checkpoint_identity(scenario)
    identity["experiment_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    completed = (
        0
        if checkpoint_dir is None
        else load_checkpoint(
            checkpoint_dir, identity, device, state, projected, bills, posts, hourly
        )
    )
    last = None
    if completed:
        previous = posts[-1].query("policy=='midnight'").iloc[-1]
        last = tensor(previous.next_anchor_23_kw)
    for day_i, (date, day) in enumerate(days):
        if day_i < completed:
            offset += len(day)
            continue
        if smoke and day_i == 3:
            break
        hours = day.index
        i = slice(offset, offset + len(day))
        local = hours.tz_convert(TZ)
        clock = local.hour.to_numpy()
        cell = clock + 24 * int(local[0].weekday() >= 5)
        day_purchase = purchase.loc[hours]
        point = day_purchase.ridge_weather_kwh.to_numpy()
        q_np = day_purchase.quanto_purchase_kwh.to_numpy()
        da_np, rt_np = [day[c].to_numpy() / 1000 for c in ("da_usd_mwh", "rt_usd_mwh")]
        forecast = tensor(day.forecast_temp_c.to_numpy())
        actual = tensor(day.temp_c.to_numpy())
        flat_rates = forecast.new_full(forecast.shape, flat)
        details = {}
        active = p[CAPACITY] > 0
        effective_cop = (
            cop(actual[:, None], p[COP_SLOPE][None, active], panel.sign)
            .mean(1)
            .cpu()
            .numpy()
        )
        ids = np.random.default_rng(SEED + date.toordinal()).integers(
            0, len(spreads), 128
        )
        day_spreads, day_errors = (
            spreads[ids][:, clock],
            errors[ids][:, clock] * point[None],
        )
        background_hat = tensor(panel.expected_background[:, cell] * point)
        wet_hat = tensor(panel.expected_wet[:, cell] * point)
        assert (day.assumed_available_utc < day.decision_utc).all()
        assert (
            (day.decision_utc < day.da_available_by_utc)
            & (day.da_available_by_utc < day.posted_utc)
        ).all()
        assert day.posted_utc.nunique() == day.decision_utc.nunique() == 1
        with torch.no_grad():
            ref_hvac = thermal_day(
                p,
                projected["flat_deadband"],
                forecast,
                flat_rates,
                panel.sign,
                flat=True,
            )[1]
            target = (background_hat.sum() + ref_hvac.sum()) * flat
        for policy in POLICIES:
            if posted is not None:
                rates = tensor(posted.loc[(policy, hours), "rate"].to_numpy())
            elif policy == "flat_deadband":
                rates = flat_rates
            else:
                rates = joint_tariff(
                    p,
                    projected[policy],
                    forecast,
                    panel.sign,
                    tensor(q_np),
                    tensor(da_np),
                    tensor(day_spreads),
                    tensor(day_errors),
                    background_hat,
                    wet_hat,
                    part,
                    room,
                    flat,
                    target,
                    config,
                    RAMP_WEIGHT,
                    rollouts,
                    last,
                )
            assert (
                torch.isfinite(rates).all()
                and (rates >= 0.35 * flat - 1e-12).all()
                and (rates <= 2.25 * flat + 1e-12).all()
            )
            deadband = policy == "flat_deadband"
            real_background, real_wet = (
                tensor(panel.background[:, i] / 1000),
                tensor(panel.wet[:, i] / 1000),
            )
            with torch.no_grad():
                input_anchor = (
                    float(last) if (last is not None and not deadband) else np.nan
                )
                if not deadband:
                    expected_hvac = thermal_day(
                        p, projected[policy], forecast, rates, panel.sign
                    )[1]
                    expected_load, _ = exact_schedule(
                        background_hat, wet_hat, rates, part, room
                    )
                    revenue = (rates * (expected_load + expected_hvac)).sum()
                    torch.testing.assert_close(revenue, target, atol=1e-6, rtol=0)
                else:
                    revenue = target.new_tensor(float("nan"))
                # Realized weather advances the state after each command.
                (
                    state[policy],
                    hvac,
                    diagnostics,
                    carry,
                    projected[policy],
                    last_hvac,
                ) = realized_thermal_day(
                    p,
                    state[policy],
                    forecast,
                    rates,
                    panel.sign,
                    actual=actual,
                    flat=deadband,
                    snapshot=int(np.flatnonzero(clock == 16).item()),
                    audit=True,
                )
                if not deadband:
                    # Background uses the expected wet-shift schedule, never realized appliance loads.
                    last = last_hvac + expected_load[:, -1].sum()
                    assert clock[-1] == 23 and float(last) > 0
                temperatures = torch.stack(diagnostics).cpu().numpy()
                if temperatures.max() > BAND + 1e-10:
                    raise RuntimeError(
                        f"Comfort bound failed on {date} for {scenario}/{policy}: {temperatures.max()}"
                    )
                shifted, moved = exact_schedule(
                    real_background, real_wet, rates, part, room
                )
                total = shifted + hvac
                bills[policy][:, date.month - 7] += (rates * total).sum(1).cpu().numpy()
                details[policy] = total.sum(0).cpu().numpy()
                ledger = torch.stack(carry).cpu().numpy()
                hourly.append(
                    pd.DataFrame(
                        dict(
                            scenario=scenario,
                            policy=policy,
                            timestamp_utc=hours,
                            load_kwh=details[policy],
                            hvac_kwh=hvac.sum(0).cpu().numpy(),
                            actual_outdoor_c=day.temp_c.to_numpy(),
                            mean_primary_mode_cop=effective_cop,
                            wet_shifted_kwh=moved.sum(0).cpu().numpy(),
                            wholesale_usd=q_np * da_np
                            + (details[policy] - q_np) * rt_np,
                            max_interior_c=temperatures[:, 0],
                            max_robust_c=temperatures[:, 1],
                            air_start_sum=ledger[:, 0],
                            mass_start_sum=ledger[:, 1],
                            air_end_sum=ledger[:, 2],
                            mass_end_sum=ledger[:, 3],
                        )
                    )
                )
                posts.append(
                    pd.DataFrame(
                        dict(
                            scenario=scenario,
                            policy=policy,
                            timestamp_utc=hours,
                            purchase_locked_utc=day.decision_utc,
                            weather_released_utc=day.assumed_available_utc,
                            da_released_utc=day.da_available_by_utc,
                            posted_utc=day.posted_utc,
                            forecast_c=day.forecast_temp_c,
                            q_kwh=q_np,
                            rate=rates.cpu().numpy(),
                            anchor_23_kw=input_anchor,
                            next_anchor_23_kw=float(last) if not deadband else np.nan,
                            target_usd=float(target),
                            forecast_revenue_usd=float(revenue),
                        )
                    )
                )
        offset += len(day)
        if checkpoint_dir is not None and (
            (day_i + 1) % 14 == 0 or day_i + 1 == days.ngroups
        ):
            save_checkpoint(
                checkpoint_dir,
                identity,
                day_i + 1,
                state,
                projected,
                bills,
                posts,
                hourly,
            )
        if day_i % 7 == 0:
            print(
                f"{scenario}: completed {date} ({day_i + 1}/{days.ngroups})", flush=True
            )
    rows = []
    flat_bill = bills["flat_deadband"]
    for policy, gross in bills.items():
        month_rebate = np.maximum(gross - 1.02 * flat_bill, 0)
        seasonal = np.maximum(gross.sum(1) - 1.02 * flat_bill.sum(1), 0)
        verified = gross.sum(1) - seasonal
        assert (verified <= 1.02 * flat_bill.sum(1) + 1e-8).all()
        rows.append(
            pd.DataFrame(
                dict(
                    scenario=scenario,
                    policy=policy,
                    household_id=panel.homes.index,
                    flat_usd=flat_bill.sum(1),
                    gross_usd=gross.sum(1),
                    monthly_rebates_usd=month_rebate.sum(1),
                    seasonal_rebate_usd=seasonal,
                    net_usd=verified,
                    **{
                        f"gross_2018_{m:02d}_usd": gross[:, m - 7] for m in range(7, 13)
                    },
                )
            )
        )
    return tuple(pd.concat(part, ignore_index=True) for part in (posts, hourly, rows))


def evaluate(scenario, posts, hourly, bills, out, smoke):
    def view(data, policy):
        return data.loc[data.policy == policy].set_index("timestamp_utc").sort_index()

    baseline = BASE / scenario
    old_posts = pd.read_parquet(baseline / "posts.parquet")
    old_hour = pd.read_parquet(baseline / "hourly.parquet")
    old_bills = pd.read_parquet(baseline / "bills.parquet")
    cand = view(posts, "midnight")
    times = cand.index
    assert times.is_unique and len(times) == (72 if smoke else 4417)
    assert (times[1:] - times[:-1] == pd.Timedelta(hours=1)).all()
    prior = view(old_posts, "joint_ramp").loc[times]
    local = times.tz_convert(TZ)
    date = local.date
    flat = view(hourly, "flat_deadband")
    for col in ("q_kwh", "forecast_c", "target_usd"):
        np.testing.assert_allclose(cand[col], prior[col], rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        cand.forecast_revenue_usd, cand.target_usd, rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        flat.load_kwh,
        view(old_hour, "flat_deadband").loc[times].load_kwh,
        atol=1e-6,
        rtol=0,
    )
    anchors = cand.loc[
        local.hour == 0, ["anchor_23_kw", "next_anchor_23_kw", "posted_utc"]
    ].copy()
    assert pd.isna(anchors.anchor_23_kw.iloc[0])
    np.testing.assert_allclose(
        anchors.anchor_23_kw.to_numpy()[1:], anchors.next_anchor_23_kw.to_numpy()[:-1]
    )
    assert (anchors.posted_utc.dt.tz_convert(TZ).dt.hour == 16).all()
    assert (
        anchors.posted_utc.iloc[1:].to_numpy()
        == times[local.hour == 16][:-1].to_numpy()
    ).all()
    parity = (cand.rate.iloc[:24] - prior.rate.iloc[:24]).abs().max()
    if parity > 1e-6:
        raise ValueError(f"Unmodified day one differs in rates by {parity:g}")
    fh = view(hourly, "midnight")
    ch = view(old_hour, "joint_ramp").loc[times]
    np.testing.assert_allclose(
        fh.load_kwh.iloc[:24], ch.load_kwh.iloc[:24], rtol=1e-7, atol=1e-4
    )
    print(
        f"Day one matched the original joint ramp tariff. Max rate drift {parity:g}.",
        flush=True,
    )
    base = flat.load_kwh
    peak = base.groupby(date).idxmax()
    eligible = (
        times.to_series() - pd.Series(peak.reindex(date).array, index=times)
    ).abs() > pd.Timedelta(hours=1)
    am = (local.month >= 11) & (local.hour >= 6) & (local.hour < 10)
    daily = {}
    summary = []
    for policy, frame, invoice in [
        ("flat_deadband", flat, bills.query("policy=='flat_deadband'")),
        ("joint_ramp", ch, old_bills.query("policy=='joint_ramp'")),
        ("midnight", fh, bills.query("policy=='midnight'")),
    ]:
        load = frame.load_kwh
        jump = (load - base).diff().where(eligible)
        unmasked = jump.groupby(date).max()
        masked = jump.where(local.hour != 0).groupby(date).max()
        metrics = pd.DataFrame(
            {
                "rebound_including_midnight_kw_h": unmasked,
                "rebound_excluding_midnight_kw_h": masked,
                "midnight_excess_ramp_kw_h": (load - base)
                .diff()
                .where(local.hour == 0)
                .groupby(date)
                .max(),
                "absolute_positive_midnight_ramp_kw_h": load.diff()
                .clip(lower=0)
                .where(local.hour == 0)
                .groupby(date)
                .max(),
                "max_positive_ramp_kw_h": load.diff().clip(lower=0).groupby(date).max(),
                "peak_kw": load.groupby(date).max(),
                "procurement_usd": frame.wholesale_usd.groupby(date).sum(),
                "energy_kwh": load.groupby(date).sum(),
            }
        )
        daily[policy] = metrics
        # For smoke tests only, incomplete-period invoices cannot be compared with full-period controls.
        if not smoke:
            assert (
                len(invoice) == 12854
                and (invoice.net_usd <= 1.02 * invoice.flat_usd + 1e-8).all()
            )
        charges = invoice.net_usd.sum() if not smoke else np.nan
        cost = frame.wholesale_usd.sum()
        summary.append(
            dict(
                scenario=scenario,
                policy=policy,
                hours=len(load),
                days=len(metrics),
                mean_daily_peak_kw=metrics.peak_kw.mean(),
                mean_daily_cut_vs_flat_kw=(
                    base.groupby(date).max() - metrics.peak_kw
                ).mean(),
                season_peak_kw=load.max(),
                winter_am_max_kw=load[am].max(),
                summer_peak_kw=load[local.month <= 9].max(),
                rebound_including_midnight_kw_h=unmasked.mean(),
                rebound_excluding_midnight_kw_h=masked.mean(),
                midnight_dominant_days=int((unmasked > masked + 1e-7).sum()),
                mean_midnight_excess_ramp_kw_h=metrics.midnight_excess_ramp_kw_h.mean(),
                max_positive_ramp_kw_h=load.diff().max(),
                energy_kwh=load.sum(),
                procurement_usd=cost,
                seasonal_rebates_usd=invoice.seasonal_rebate_usd.sum()
                if not smoke
                else np.nan,
                net_charges_usd=charges,
                margin_usd=charges - cost,
                max_interior_c=frame.max_interior_c.max(),
                max_robust_c=frame.max_robust_c.max(),
            )
        )
    comparison = []
    for name in daily["midnight"]:
        # Positive reductions favor the candidate. The opening day has no previous night in the test.
        delta = (daily["joint_ramp"][name] - daily["midnight"][name]).dropna()
        lo, hi = block_ci(delta)
        comparison.append(
            dict(
                scenario=scenario,
                metric=name,
                days=len(delta),
                reduction_vs_joint_ramp=delta.mean(),
                low95=lo,
                high95=hi,
            )
        )
    pd.concat(daily, names=["policy", "date"]).to_csv(out / "daily.csv")
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(comparison).to_csv(out / "paired.csv", index=False)
    print(pd.DataFrame(comparison).round(3).to_string(index=False), flush=True)
    return float(parity)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scenario", choices=("cooling", "upgrade12"), required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--checkpoint-dir", type=Path)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.checkpoint_dir and (args.check or args.smoke):
        cli.error("Only full training runs use checkpoints.")
    out = args.output / args.scenario
    out.mkdir(exist_ok=True, parents=True)
    dev = torch.device("cpu" if args.check else args.device)
    torch.set_num_threads(2)
    start = time.monotonic()
    names = ("posts", "hourly", "bills")
    if args.check:
        saved = [pd.read_parquet(out / f"{name}.parquet") for name in names]
        rates = saved[0].set_index(["policy", "timestamp_utc"]).sort_index()
        rerun = run(args.scenario, dev, posted=rates, smoke=args.smoke)
        for a, b in zip(rerun, saved):
            pd.testing.assert_frame_equal(
                a, b, check_exact=False, rtol=1e-10, atol=1e-6
            )
        print(
            "Verified archived rates through CPU settlement, trajectories, anchors and bills.",
            flush=True,
        )
        return
    result = run(
        args.scenario, dev, smoke=args.smoke, checkpoint_dir=args.checkpoint_dir
    )
    for name, data in zip(names, result):
        data.to_parquet(out / f"{name}.parquet", index=False, compression="zstd")
    parity = evaluate(args.scenario, *result, out, args.smoke)
    info = dict(
        scenario=args.scenario,
        device=str(dev),
        device_name=torch.cuda.get_device_name() if dev.type == "cuda" else "CPU",
        torch=str(torch.__version__),
        elapsed_s=time.monotonic() - start,
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        project_source_sha256=checkpoint_identity(args.scenario)["source_sha256"],
        validation_config=selected_config(),
        ramp_weight=RAMP_WEIGHT,
        parity_max_usd_kwh=parity,
        homes=12854,
        days=3 if args.smoke else 184,
        smoke=args.smoke,
        forecast_anchor="Previous 16:00 state propagated to 23:00 with issued weather and expected wet loads",
    )
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
