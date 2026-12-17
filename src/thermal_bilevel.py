"""Causal Stackelberg tariffs with joint wet-appliance and two-node thermal response."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import brentq
import torch

from .citywide import read_inputs
from .citywide_bilevel import (SEED, block_ci, optimize_group_tariffs, profiles, response_curves,
                               scenario_days, selected_config, stage_one, wet_responses)
from .citywide_inputs import TEST
from .ingest import DATA, HOURS, ROOT, TZ
from .physical_thermal_mpc import (
    BAND, CAPACITY, COP_SLOPE, DTYPE, FORECAST_ERROR_DESIGN_C, OUT_AIR, actuator_coefficients, cop,
    bounded_command, day_gains, electricity, free_step, interior_air_excursion,
    operational_market, physical_step, riccati_step, historical_step, planned_command,
)
from .simulate import load_scenarios
from .tariff_followers import exact_schedule
from .tariff_inputs import read_development
from .thermal_bilevel_inputs import OUT as INPUTS
from .thermal_parameters import parameters

OUT = ROOT / "outputs/thermal_bilevel"
POLICIES = ("flat_deadband", "wet_only_intra_day", "joint", "joint_ramp")
RAMP_WEIGHT = 0.0001


@dataclass
class Panel:
    homes: pd.DataFrame
    gross: np.ndarray
    background: np.ndarray
    wet: np.ndarray
    thermal: pd.DataFrame
    expected_background: np.ndarray
    expected_wet: np.ndarray
    expected_gross: np.ndarray
    room: np.ndarray
    sign: int


def meter_panel(scenario):
    homes, dev_gross, dev_wet, dev_time = read_development()
    if scenario == "cooling":
        test_homes, gross, wet, _ = read_inputs()
        pd.testing.assert_index_equal(homes.index, test_homes.index)
        observed = np.load(INPUTS / "cooling.npz", allow_pickle=False)
        np.testing.assert_array_equal(observed["household_id"], homes.index)
        hvac = observed["hvac_wh"]
        background = gross.astype(np.int32) - hvac[:, HOURS >= TEST].astype(np.int32)
        dev_hvac = hvac[:, HOURS.get_indexer(dev_time)]
        raw = pd.read_parquet(DATA / "citywide/annual_hourly.parquet")
        total = raw.filter(regex="_baseline_wh$").sum(axis=1).to_numpy() / 1000
        thermal = parameters("cooling", include_fitted=True).loc[homes.index]
        thermal["opposite_electric_share"] = homes.heating_fuel.eq("Electricity").astype(float)
        sign = -1
    else:
        with np.load(INPUTS / "upgrade12.npz", allow_pickle=False) as packed:
            np.testing.assert_array_equal(packed["household_id"], homes.index)
            meter, flex, hvac = [packed[k] for k in ("total_wh", "wet_wh", "hvac_wh")]
        dev = HOURS.get_indexer(dev_time)
        dev_gross, dev_wet, dev_hvac = meter[:, dev], flex[:, dev], hvac[:, dev]
        gross, wet = meter[:, HOURS >= TEST], flex[:, HOURS >= TEST]
        background = gross - hvac[:, HOURS >= TEST]
        total = meter.sum(axis=0) / 1000
        thermal = parameters("heating", citywide=True, include_fitted=True).loc[homes.index]
        thermal["opposite_electric_share"] = 1.0
        sign = 1
    if (background < 0).any() or (wet > background).any():
        raise ValueError("Wet appliance meters must be part of non-HVAC background")
    base_share, wet_share, room = profiles(dev_gross, dev_wet, dev_time, "test")
    # Keep the same denominator as the gross forecast for the pre-test load shapes.
    _, hvac_share, _ = profiles(dev_gross, dev_hvac, dev_time, "test")
    return Panel(homes, total, background, wet, thermal, base_share - hvac_share, wet_share,
                 base_share, room, sign)


def thermal_day(p, state, forecast, rates, sign, *, actual=None, flat=False, snapshot=None, audit=False,
                historical=False, monitored=None):
    """Forecast and issued control use identical action equations and separate weather tapes."""
    air, mass = state
    signals = torch.stack((forecast, forecast, rates), dim=1)
    gains = [None] * len(rates) if flat else day_gains(signals, p, sign, historical_step if historical else riccati_step)
    weather = forecast if actual is None else actual
    used, limits, states = [], [], []
    active = (p[CAPACITY] > 0) if monitored is None else monitored
    projected = None
    for j, (f, realized, gain) in enumerate(zip(forecast, weather, gains)):
        if j == snapshot:
            # Tomorrow's leader sees today's 16:00 state and today's already
            # posted rates, with the rest of the weather from the archive.
            projected = thermal_day(p, (air, mass), forecast[j:], rates[j:], sign, flat=flat, historical=historical)[0]
        free_air, _ = free_step(air, mass, f, p)
        if flat:
            command = bounded_command(free_air, 0.0, p, sign)
        else:
            planned = planned_command(gain, air, mass)
            low = bounded_command(free_air, -BAND - .18, p, sign)
            high = bounded_command(free_air, BAND + .18, p, sign)
            command = planned.clamp(min=low, max=high)
        next_air, next_mass = physical_step(air, mass, command, realized, p)
        used.append(electricity(command, realized, p, sign))
        if audit:
            expected, _ = physical_step(air, mass, command, f, p)
            robust = expected.abs() + FORECAST_ERROR_DESIGN_C * p[OUT_AIR]
            excursion = interior_air_excursion(air, mass, next_air, command, realized, p)
            limits.append(torch.stack(((excursion * active).amax(), (robust * active).amax())))
            states.append(torch.stack((air.sum(), mass.sum(), next_air.sum(), next_mass.sum())))
        air, mass = next_air, next_mass
    return (air, mass), torch.stack(used, dim=1), limits, states, projected


def historical_thermal_day(*args, **kwargs):
    """Replay of archived signed-price trajectories only."""
    return thermal_day(*args, **kwargs, historical=True)


class ForecastRollout:
    """Replay the same float64 PyTorch graph for each forecast price evaluation on CUDA.

    All days of a given length share the physics equations. Graph inputs (the two
    carried states, issued weather, and proposed rates) are replaced on every call.
    Both the forward trajectory and PyTorch's derivative w.r.t. price are captured.
    """
    def __init__(self, p, sign, historical=False):
        self.historical = historical
        self.p = p
        self.sign = sign
        self.graphs = {}

    def __call__(self, state, forecast, rates):
        def evaluate(air, mass, weather, tariff):
            return thermal_day(self.p, (air, mass), weather, tariff, self.sign, historical=self.historical)[1].sum(0)

        if not rates.is_cuda:
            return evaluate(*state, forecast, rates)
        n = len(rates)
        if n not in self.graphs:
            inputs = (*(x.detach().clone() for x in state), forecast.detach().clone(),
                      rates.detach().clone().requires_grad_())
            with torch.enable_grad():
                self.graphs[n] = torch.cuda.make_graphed_callables(
                    evaluate, inputs, num_warmup_iters=1)
        # The graph's sample tariff requires a gradient. In no-grad calibration
        # calls, retain the input signature without building a backward graph.
        tariff = rates if rates.requires_grad else rates.detach().requires_grad_()
        return self.graphs[n](*state, forecast, tariff).clone()


def joint_tariff(p, state, temperature, sign, q, da, spreads, errors, background, flex,
                 participants, room, flat, target, config, ramp, rollouts):
    """Optimize the common supplier rate and clear exact forecast bill neutrality."""
    device = p.device
    label = torch.zeros(len(background), device=device, dtype=torch.long)
    base, curves = response_curves(background, flex, room, participants, label, 1)
    soft_wet, exact_wet = wet_responses(base, curves)
    low, high = .35 * flat, 2.25 * flat
    h = len(da)
    theta = ((da - da.mean()) / flat).clamp(-1, 1).detach().requires_grad_()
    optimizer = torch.optim.Adam([theta], lr=float(config["lr"]))
    target = target.detach()
    rt = da[None, :] + spreads
    mass = len(errors) * .05
    count = int(mass)

    def thermal(rate, pass_index=0):
        return rollouts[pass_index](state, temperature, rate)

    for step in range(int(config["steps"])):
        optimizer.zero_grad(set_to_none=True)
        centered = .8 * flat * theta.tanh()
        initial = (flat + centered).clamp(low, high)
        tau = .0025 * .35 ** (step / max(1, int(config["steps"]) - 1))
        predicted = soft_wet(initial[None], tau)[0] + thermal(initial)
        offset = (target - (initial * predicted).sum()) / predicted.sum().clamp_min(1e-12)
        rate = (initial + offset).clamp(low, high)
        load = soft_wet(rate[None], tau)[0] + thermal(rate, 1)
        cost = (q * da + rt * ((load[None] + errors).clamp_min(0) - q)).sum(1)
        worst = cost.sort(descending=True).values
        risk = (worst[:count].sum() + (mass - count) * worst[count]) / mass
        residual = (rate * load).sum() - target
        loss = (cost.mean() + float(config["cvar_weight"]) * risk + float(config["peak_weight"]) * load.max()
                + ramp * load.diff().relu().square().sum() + residual.square() / target.clamp_min(1.))
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        shape = (.8 * flat * theta.tanh()).round(decimals=9)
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
            shape *= .5
    raise ValueError("No bounded revenue-neutral joint tariff")


def checkpoint_identity(scenario):
    digest = sha256()
    for name in ("thermal_bilevel", "thermal_parameters", "physical_thermal_mpc", "citywide_bilevel",
                 "tariff_followers", "tariff_inputs"):
        digest.update(Path(__file__).with_name(f"{name}.py").read_bytes())
    return {"source_sha256": digest.hexdigest(), "scenario": scenario, "seed": SEED}


def save_checkpoint(folder, identity, count, state, projected, bills, posts, hourly):
    """Commit one complete set of policy states, household ledgers and posted tariffs."""
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, prefix=".partial-", delete=False) as stream:
        temp = Path(stream.name)
    try:
        with ZipFile(temp, "w") as archive:
            archive.writestr("metadata.json", json.dumps(dict(identity, days=count)))
            arrays = dict(bills)
            for kind, ledger in (("actual", state), ("projected", projected)):
                for policy, pair in ledger.items():
                    arrays[f"{kind}_{policy}"] = torch.stack(pair).detach().cpu().numpy()
            packed = BytesIO()
            np.savez(packed, **arrays)
            archive.writestr("arrays.npz", packed.getvalue())
            for name, frames in (("posts", posts), ("hourly", hourly)):
                archive.writestr(f"{name}.parquet", pd.concat(frames, ignore_index=True).to_parquet(
                    index=False, compression="zstd"))
        temp.replace(folder / f"day-{count:03d}.zip")
    finally:
        temp.unlink(missing_ok=True)


def load_checkpoint(folder, identity, device, state, projected, bills, posts, hourly):
    files = sorted(folder.glob("day-*.zip"))
    if not files:
        return 0
    with ZipFile(files[-1]) as archive:
        metadata = json.loads(archive.read("metadata.json"))
        if any(metadata.get(k) != v for k, v in identity.items()):
            raise ValueError("Checkpoint identity differs from this scenario or source code")
        with np.load(BytesIO(archive.read("arrays.npz")), allow_pickle=False) as arrays:
            for policy in POLICIES:
                bills[policy][:] = arrays[policy]
                for kind, ledger in (("actual", state), ("projected", projected)):
                    ledger[policy] = tuple(torch.as_tensor(
                        arrays[f"{kind}_{policy}"], device=device, dtype=DTYPE).unbind())
        for name, frames in (("posts", posts), ("hourly", hourly)):
            frames.append(pd.read_parquet(BytesIO(archive.read(f"{name}.parquet"))))
    print(f"Resuming after {metadata['days']} completed days.", flush=True)
    return metadata["days"]


def run(scenario, device, *, posted=None, smoke=False, checkpoint_dir=None,
        historical=False, matched=False, capacity="design", smoke_start=0):
    if smoke_start and (not smoke or checkpoint_dir is not None or not 0 <= smoke_start <= 182):
        raise ValueError("Use a valid two-day pilot date without a checkpoint")
    if capacity not in ("design", "fitted"):
        raise ValueError("Unknown thermal rating specification")
    policies = ("flat_deadband", "flat_control", "wet_only_intra_day", "joint_ramp") if matched else POLICIES
    panel = meter_panel(scenario)
    if capacity == "fitted":
        panel.thermal["P_rated"] = panel.thermal.pop("fitted_kw")
    p = actuator_coefficients(panel.thermal, device)
    monitored = torch.as_tensor(panel.thermal.equipped.to_numpy(), device=device, dtype=torch.bool)
    market = operational_market().loc[lambda frame: frame.index >= TEST]
    purchase, history = stage_one(panel.gross)
    pd.testing.assert_index_equal(market.index, purchase.index)
    spreads, errors = scenario_days(history)
    config = selected_config()
    flat = json.loads((ROOT / "outputs/tariff_contest/choice.json").read_text())["test_flat"]
    part, _ = load_scenarios(panel.homes.index, np.zeros(len(panel.homes), dtype=bool))["standard"]
    def tensor(values):
        return torch.as_tensor(values, dtype=DTYPE, device=device)
    part = torch.as_tensor(part, dtype=torch.bool, device=device)
    room = tensor(panel.room)
    state = {policy: (p.new_zeros(p.size(1)), p.new_zeros(p.size(1))) for policy in policies}
    projected = state.copy()
    # The calibration and objective graphs have separate autograd storage.
    rollouts = (ForecastRollout(p, panel.sign), ForecastRollout(p, panel.sign))
    hourly, posts = [], []
    bills = {policy: np.zeros((len(panel.homes), 6)) for policy in policies}
    groups = np.zeros(len(panel.homes), dtype=int)
    days = market.groupby(market.index.tz_convert(TZ).date, sort=True)
    offset = 0
    identity = checkpoint_identity(scenario)
    completed = 0 if checkpoint_dir is None else load_checkpoint(
        checkpoint_dir, identity, device, state, projected, bills, posts, hourly)
    for day_i, (date, day) in enumerate(days):
        if day_i < max(completed, smoke_start):
            offset += len(day)
            continue
        if smoke and day_i == smoke_start + 2:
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
        effective_cop = cop(actual[:, None], p[COP_SLOPE][None, active], panel.sign).mean(1).cpu().numpy()
        ids = np.random.default_rng(SEED + date.toordinal()).integers(0, len(spreads), 128)
        day_spreads, day_errors = spreads[ids][:, clock], errors[ids][:, clock] * point[None]
        background_hat = tensor(panel.expected_background[:, cell] * point)
        wet_hat = tensor(panel.expected_wet[:, cell] * point)
        assert (day.assumed_available_utc < day.decision_utc).all()
        assert ((day.decision_utc < day.da_available_by_utc) & (day.da_available_by_utc < day.posted_utc)).all()
        assert day.posted_utc.nunique() == day.decision_utc.nunique() == 1
        with torch.no_grad():
            ref_hvac = thermal_day(p, projected["flat_deadband"], forecast, flat_rates, panel.sign, flat=True)[1]
            target = (background_hat.sum() + ref_hvac.sum()) * flat
        for policy in policies:
            if posted is not None:
                rates = tensor(posted.loc[(policy, hours), "rate"].to_numpy())
            elif policy in ("flat_deadband", "flat_control"):
                rates = flat_rates
            elif policy == "wet_only_intra_day":
                rates, _ = optimize_group_tariffs(q_np, da_np, day_spreads, day_errors,
                                                panel.expected_gross[:, cell] * point,
                                                panel.expected_wet[:, cell] * point, part, room,
                                                groups, flat, config, device)
                rates = tensor(rates[0])
            else:
                rates = joint_tariff(p, projected[policy], forecast, panel.sign, tensor(q_np), tensor(da_np),
                                    tensor(day_spreads), tensor(day_errors), background_hat, wet_hat, part, room,
                                    flat, target, config, RAMP_WEIGHT if policy == "joint_ramp" else 0.0, rollouts)
            assert torch.isfinite(rates).all() and (rates >= .35 * flat - 1e-12).all() and (rates <= 2.25 * flat + 1e-12).all()
            deadband = policy == "flat_deadband"
            real_background, real_wet = tensor(panel.background[:, i] / 1000), tensor(panel.wet[:, i] / 1000)
            with torch.no_grad():
                if policy in ("joint", "joint_ramp") and capacity == "design":
                    expected_hvac = thermal_day(p, projected[policy], forecast, rates, panel.sign, historical=historical)[1]
                    expected_load, _ = exact_schedule(background_hat, wet_hat, rates, part, room)
                    revenue = (rates * (expected_load + expected_hvac)).sum()
                    torch.testing.assert_close(revenue, target, atol=1e-6, rtol=0)
                else:
                    revenue = target.new_tensor(float("nan"))
                # Realized weather advances the state after each command.
                state[policy], hvac, diagnostics, carry, projected[policy] = thermal_day(
                    p, state[policy], forecast, rates, panel.sign, actual=actual, flat=deadband,
                    snapshot=int(np.flatnonzero(clock == 16).item()), audit=True, historical=historical,
                    monitored=monitored,
                )
                temperatures = torch.stack(diagnostics).cpu().numpy()
                if capacity == "design" and temperatures.max() > BAND + 1e-10:
                    raise RuntimeError(f"Comfort bound failed on {date} for {scenario}/{policy}: {temperatures.max()}")
                shifted, moved = exact_schedule(real_background, real_wet, rates, part, room)
                total = shifted + hvac
                bills[policy][:, date.month - 7] += (rates * total).sum(1).cpu().numpy()
                details[policy] = total.sum(0).cpu().numpy()
                ledger = torch.stack(carry).cpu().numpy()
                hourly.append(pd.DataFrame(dict(scenario=scenario, policy=policy, timestamp_utc=hours,
                    load_kwh=details[policy], hvac_kwh=hvac.sum(0).cpu().numpy(),
                    actual_outdoor_c=day.temp_c.to_numpy(), mean_primary_mode_cop=effective_cop,
                    wet_shifted_kwh=moved.sum(0).cpu().numpy(),
                    wholesale_usd=q_np * da_np + (details[policy] - q_np) * rt_np,
                    max_interior_c=temperatures[:, 0], max_robust_c=temperatures[:, 1],
                    air_start_sum=ledger[:, 0], mass_start_sum=ledger[:, 1],
                    air_end_sum=ledger[:, 2], mass_end_sum=ledger[:, 3])))
                posts.append(pd.DataFrame(dict(scenario=scenario, policy=policy, timestamp_utc=hours,
                    purchase_locked_utc=day.decision_utc, weather_released_utc=day.assumed_available_utc,
                    da_released_utc=day.da_available_by_utc, posted_utc=day.posted_utc,
                    forecast_c=day.forecast_temp_c, q_kwh=q_np, rate=rates.cpu().numpy(),
                    target_usd=float(target), forecast_revenue_usd=float(revenue))))
        offset += len(day)
        if checkpoint_dir is not None and ((day_i + 1) % 14 == 0 or day_i + 1 == days.ngroups):
            save_checkpoint(checkpoint_dir, identity, day_i + 1, state, projected, bills, posts, hourly)
        if day_i % 14 == 0:
            print(f"{scenario}: completed {date} ({day_i + 1}/{days.ngroups})", flush=True)
    rows = []
    flat_bill = bills["flat_deadband"]
    for policy, gross in bills.items():
        month_rebate = np.maximum(gross - 1.02 * flat_bill, 0)
        seasonal = np.maximum(gross.sum(1) - 1.02 * flat_bill.sum(1), 0)
        verified = gross.sum(1) - seasonal
        assert (verified <= 1.02 * flat_bill.sum(1) + 1e-8).all()
        rows.append(pd.DataFrame(dict(scenario=scenario, policy=policy, household_id=panel.homes.index,
                                     flat_usd=flat_bill.sum(1), gross_usd=gross.sum(1),
                                     monthly_rebates_usd=month_rebate.sum(1), seasonal_rebate_usd=seasonal,
                                     net_usd=verified,
                                     **{f"gross_2018_{m:02d}_usd": gross[:, m - 7]
                                        for m in range(7, 13)})))
    return tuple(pd.concat(part, ignore_index=True) for part in (posts, hourly, rows))


def summarize(hourly, bills):
    results = []
    for scenario, panel in hourly.groupby("scenario", sort=False):
        flat = panel[panel.policy == "flat_deadband"].set_index("timestamp_utc").load_kwh
        local = flat.index.tz_convert(TZ)
        for policy, frame in panel.groupby("policy", sort=False):
            load = frame.set_index("timestamp_utc").load_kwh.reindex(flat.index)
            d = local.date
            reduction = flat.groupby(d).max() - load.groupby(d).max()
            lo, hi = block_ci(reduction)
            # The largest increase in hourly rise outside each flat day’s peak ±1 hour.
            peak = flat.groupby(d).idxmax()
            by_hour = pd.Series(peak.reindex(d).array, index=flat.index)
            eligible = np.abs(flat.index.to_series() - by_hour) > pd.Timedelta(hours=1)
            rebound = (load.diff() - flat.diff()).where(eligible & (local.hour != 0)).groupby(d).max().mean()
            finance = bills[(bills.scenario == scenario) & (bills.policy == policy)]
            cost = frame.wholesale_usd.sum()
            winter = (local.month >= 11) & (local.hour >= 6) & (local.hour < 10)
            summer = local.month <= 9
            results.append(dict(scenario=scenario, policy=policy, homes=len(finance), hours=len(frame),
                max_peak_kw=load.max(), summer_peak_kw=load.loc[summer].max(),
                winter_morning_peak_kw=load.loc[winter].max(), daily_peak_cut_kw=reduction.mean(),
                ci_low_kw=lo, ci_high_kw=hi, secondary_rebound_kw_per_hour=rebound,
                wholesale_usd=cost, monthly_rebates_usd=finance.monthly_rebates_usd.sum(),
                seasonal_rebate_usd=finance.seasonal_rebate_usd.sum(), seasonal_margin_usd=finance.net_usd.sum() - cost,
                max_interior_c=frame.max_interior_c.max(), max_robust_c=frame.max_robust_c.max()))
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=("cooling", "upgrade12"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="Save or resume completed fortnights in a scenario-specific directory")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.checkpoint_dir is not None and (args.check or args.smoke):
        parser.error("Checkpoints apply to full production training runs")
    device = torch.device("cpu" if args.check else args.device)
    torch.set_num_threads(2)
    out = args.output / args.scenario
    out.mkdir(parents=True, exist_ok=True)
    names = ("posts", "hourly", "bills")
    if args.check:
        saved = [pd.read_parquet(out / f"{name}.parquet") for name in names]
        rates = saved[0].set_index(["policy", "timestamp_utc"]).sort_index()
        receipt = json.loads((out / "run.json").read_text())
        results = run(args.scenario, device, posted=rates, smoke=args.smoke, historical="controller" not in receipt)
        for a, b in zip(results, saved):
            pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-10, atol=1e-6)
        pd.testing.assert_frame_equal(summarize(*results[1:]), pd.read_csv(out / "summary.csv"),
                                      check_exact=False, rtol=1e-10, atol=1e-6)
        print(f"Verified the {args.scenario} posted tariffs, CPU trajectories and settlement.")
        return
    if args.smoke and args.output == OUT:
        parser.error("Use a separate --output directory for a smoke run")
    results = run(args.scenario, device, smoke=args.smoke, checkpoint_dir=args.checkpoint_dir)
    for name, frame in zip(names, results):
        frame.to_parquet(out / f"{name}.parquet", index=False, compression="zstd")
    summarize(*results[1:]).to_csv(out / "summary.csv", index=False)
    (out / "run.json").write_text(json.dumps(dict(
        device=str(device), device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        torch=str(torch.__version__), hours=len(results[0]) // len(POLICIES), smoke=args.smoke,
        homes=len(results[2]) // len(POLICIES), dtype="float64", optimization=selected_config(),
        controller="piecewise-electricity-v2", exact_wet_settlement=True, gradient_homes=len(results[2]) // len(POLICIES),
        source_sha256=checkpoint_identity(args.scenario)["source_sha256"],
        ramp_weight=RAMP_WEIGHT, stage_one="causal weather Quanto", seed=SEED,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
