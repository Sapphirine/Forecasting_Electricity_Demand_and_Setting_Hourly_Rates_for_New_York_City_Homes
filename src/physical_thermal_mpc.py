"""Causal, hourly two-node thermal control on the held-out 2018 ResStock panels."""
import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from scipy.linalg import expm
from torch import nn

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from src.forecast import TEST, TZ, features, model
from src.thermal_parameters import END as PARAMETER_FIT_END, parameters

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/physical_thermal"
POLICIES = ("deadband_flat", "deadband_dynamic", "decentralized_tariff_mpc",
            "differentiable_neural_thermostat", "day_ahead_intraday_mpc",
            "closed_loop_neural_thermostat")
SCENARIOS = ("baseline_summer_cooling_2r2c", "citywide_summer_cooling_2r2c",
             "upgrade12_electrified_heating_2r2c")
SEED = 6893
BAND = 1.5
FORECAST_ERROR_DESIGN_C = 12.0
COMFORT_COST = 0.012  # dollars per squared degree-hour of indoor-air offset
FLAT_RATE = 0.08
CAL_START = pd.Timestamp("2018-06-02", tz=TZ)
CAL_END = pd.Timestamp("2018-06-30", tz=TZ)
DTYPE = torch.float64
(AA, AM, MA, MM, OUT_AIR, OUT_MASS, HEAT_AIR, HEAT_MASS,
 SETPOINT, GAINS, CAPACITY, COP_SLOPE, OPPOSITE_ELECTRIC_SHARE,
 R_OA, AIR_SELF, AIR_MASS, SLOW, FAST) = range(18)


def guard_clocks(wx, cutoff, da_available, posted):
    if (not np.array_equal(wx.decision_utc, cutoff) or wx.assumed_available_utc.isna().any()
            or not (wx.assumed_available_utc < cutoff).all()
            or not (wx.cycle_utc <= wx.assumed_available_utc).all()):
        raise ValueError("Archived forecast was not available strictly before the 04:00 purchase.")
    if not ((cutoff < da_available) & (da_available < posted) & (posted < wx.index)).all():
        raise ValueError("Day-ahead price unavailable for the 16:00 retail posting.")


def operational_market():
    wx = pd.read_parquet(ROOT / "data/weather/day_ahead.parquet").set_index("timestamp_utc")
    ctx = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index("timestamp_utc")
    if not wx.index.equals(ctx.index) or not wx.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("A continuous, matched hourly weather and market panel is required.")
    day = wx.index.tz_convert(TZ).tz_localize(None).normalize()
    yesterday = day - pd.Timedelta(days=1)
    def previous_clock(hour):
        return (yesterday + pd.Timedelta(hours=hour)).tz_localize(TZ).tz_convert("UTC")
    cutoff, posted = previous_clock(4), previous_clock(16)
    # Match each published DAM price to its conserved ZIP member modification timestamp.
    archive = pd.read_parquet(ROOT / "data/multizone_nyiso/nyiso_11zone_hourly.parquet",
                              columns=["timestamp_utc", "da_file_available_utc", "da_nyc"])
    archive = archive.set_index("timestamp_utc").reindex(ctx.index)
    np.testing.assert_allclose(archive.da_nyc, ctx.da_usd_mwh, rtol=0, atol=0.0001)
    clearing = archive.da_file_available_utc
    guard_clocks(wx, cutoff, clearing, posted)
    frame = wx[["forecast_temp_c", "forecast_dewpoint_c", "assumed_available_utc", "decision_utc"]].join(
        ctx[["temp_c", "da_usd_mwh", "rt_usd_mwh"]])
    frame["posted_utc"] = posted
    frame["da_available_by_utc"] = clearing
    # Predeclared pass-through rule in $/kWh. Identical across training/test; no fitted supplier model.
    frame["rate"] = 0.04 + frame.da_usd_mwh.clip(0, 250) / 1000
    frame["daily_rate"] = frame.rate.groupby(day).transform("mean")
    frame["next_in_post"] = day == pd.DatetimeIndex(np.roll(day, -1))
    for col in ("rate", "forecast_temp_c"):
        frame["next_" + col] = frame[col].shift(-1).where(frame.next_in_post, frame[col])
    if frame.isna().any().any():
        raise ValueError("Missing hourly weather, tariff or settlement observations.")
    return frame


def actuator_coefficients(homes, device):
    """One-hour zero-order-hold map exp([[A,B],[0,0]]) for deviations from setpoint.

    C_air * dT_air = (T_out-T_air)/R_oa + (T_mass-T_air)/R_am + gains + Q.
    C_mass * dT_mass = (T_air-T_mass)/R_am. Q is signed delivered thermal kW.
    """
    g, coupling = 1 / homes.R_oa.to_numpy(), 1 / homes.R_am.to_numpy()
    ca, cm = homes.C_air.to_numpy(), homes.C_mass.to_numpy()
    z = np.zeros((len(homes), 4, 4))
    z[:, 0, 0], z[:, 0, 1] = -(g + coupling) / ca, coupling / ca
    z[:, 1, 0], z[:, 1, 1] = coupling / cm, -coupling / cm
    z[:, 0, 2], z[:, 0, 3] = g / ca, 1 / ca
    transition = expm(z)
    rows = [transition[:, i, j] for i, j in ((0, 0), (0, 1), (1, 0), (1, 1),
                                               (0, 2), (1, 2), (0, 3), (1, 3))]
    rows += [homes[c].to_numpy() for c in ("setpoint_c", "gain_kw", "P_rated", "cop_slope", "opposite_electric_share")]
    trace = z[:, 0, 0] + z[:, 1, 1]
    root = np.sqrt((z[:, 0, 0] - z[:, 1, 1])**2 + 4*z[:, 0, 1]*z[:, 1, 0])
    rows += [1/g, z[:, 0, 0], z[:, 0, 1], (trace+root)/2, (trace-root)/2]
    if np.any(FORECAST_ERROR_DESIGN_C * rows[4] >= BAND - 0.18):
        raise ValueError("The thermal prior does not support a robust comfort interval.")
    return torch.as_tensor(np.stack(rows), dtype=DTYPE, device=device)


def free_step(air, mass, outside, p):
    outdoor_offset = outside - p[SETPOINT]
    return (p[AA]*air + p[AM]*mass + p[OUT_AIR]*outdoor_offset + p[HEAT_AIR]*p[GAINS],
            p[MA]*air + p[MM]*mass + p[OUT_MASS]*outdoor_offset + p[HEAT_MASS]*p[GAINS])


def cop(temp, slope, sign):
    if sign == 1:
        return (2.6 + slope * temp).clamp(1.15, 3.9)
    return (3.8 - slope * (temp-22).clamp_min(0)).clamp(1.9, 4.2)


def bounded_command(free_air, offset, p, sign):
    """Local modulating deadband. Project the forecast endpoint before issuing the command."""
    neutral = free_air.clamp(-0.18, 0.18)
    desired = free_air.clamp(offset - 0.18, offset + 0.18)
    # An offset cannot call for extra opposite-season conditioning (e.g., heating to shed cooling).
    if sign == 1:
        desired = torch.maximum(desired, torch.minimum(neutral, free_air))
    else:
        desired = torch.minimum(desired, torch.maximum(neutral, free_air))
    safe = BAND - FORECAST_ERROR_DESIGN_C * p[OUT_AIR]
    desired = torch.minimum(torch.maximum(desired, -safe), safe)
    return torch.minimum(torch.maximum((desired - free_air) / p[HEAT_AIR], -p[CAPACITY]), p[CAPACITY])


def electricity(command, outside, p, sign):
    active = (sign * command).clamp_min(0) / cop(outside, p[COP_SLOPE], sign)
    return active + auxiliary_electricity(command, p, sign)


def auxiliary_electricity(command, p, sign):
    # Existing electric heating modeled at COP 1. Upgrade 12 reverse-cycle cooling at COP 3.2.
    return (-sign * command).clamp_min(0) * p[OPPOSITE_ELECTRIC_SHARE] / (3.2 if sign == 1 else 1.0)


def other_heat_service(command, p, sign):
    # Explicit delivered thermal energy of the model's nonelectric background heating service.
    return (-sign * command).clamp_min(0) * (1-p[OPPOSITE_ELECTRIC_SHARE])


def local_energy_cost(command, weather, p, sign, rate):
    return electricity(command, weather, p, sign)*rate + 0.05*other_heat_service(command, p, sign)


def mpc_command(free_air, free_mass, p, sign, signal, grid):
    """Per-dwelling two-hour receding-horizon search with a nominal terminal thermostat."""
    forecast, following, rate, next_rate, has_next, _ = signal.unbind()
    q = bounded_command(free_air, grid, p, sign)
    air, mass = free_air + p[HEAT_AIR]*q, free_mass + p[HEAT_MASS]*q
    next_free, _ = free_step(air, mass, following, p)
    q_next = bounded_command(next_free, 0.0, p, sign)
    terminal_air = next_free + p[HEAT_AIR]*q_next
    stage = local_energy_cost(q, forecast, p, sign, rate) + COMFORT_COST * air.square()
    terminal = local_energy_cost(q_next, following, p, sign, next_rate) + COMFORT_COST * terminal_air.square()
    choice = (stage + has_next * terminal).argmin(dim=0, keepdim=True)
    return q.gather(0, choice).squeeze(0)


def delivery_slices(index):
    # Split on the actual New York calendar, including the repeated fall-back hour.
    days = index.tz_convert(TZ).normalize()
    boundaries = np.r_[0, np.flatnonzero(days[1:] != days[:-1]) + 1, len(days)]
    return list(zip(boundaries[:-1], boundaries[1:]))


def remaining_features(frame, s):
    """Summaries of the posted rate/forecast curves still visible at each hour."""
    rows = []
    for begin, end in delivery_slices(frame.index):
        for t in range(begin, end):
            future = s[t:min(end, t + 24)]
            rate, temp = future[:, 2], future[:, 0]
            rows.append(torch.stack(((rate.mean() - rate[0])*20, (rate.max() - rate[0])*20,
                                     (temp.mean() - temp[0])/10, (temp.max() - temp.min())/10)))
    return torch.stack(rows)


def riccati_step(value, p, weather, rate, sign, *, historical=False):
    """Projected finite-horizon control with a local quadratic continuation.

    Heating and cooling have distinct, positive electric prices per thermal
    kWh. Given a quadratic continuation, solve that hour's V-shaped stage
    cost exactly. Propagate the local branch at zero temperature deviation
    backwards. Only the action applied to the building is box-projected.
    """
    v11, v12, v22, l1, l2 = value.unbind()
    a, b, c, d = p[AA], p[AM], p[MA], p[MM]
    u, v = p[HEAT_AIR], p[HEAT_MASS]
    w1, w2 = free_step(0., 0., weather, p)
    h11 = v11 + COMFORT_COST
    z1, z2 = h11*u + v12*v, v12*u + v22*v
    denom = 0.002 + u*z1 + v*z2
    g1, g2 = a*z1 + c*z2, b*z1 + d*z2
    f1, f2 = h11*w1 + v12*w2 + l1, v12*w1 + v22*w2 + l2
    linear = u*f1 + v*f2
    primary = rate / cop(weather, p[COP_SLOPE], sign)
    if historical:
        # Only for archived pre-correction trajectories. The old slope was
        # wrong when conditioning in the opposite direction.
        g0 = linear + 0.5 * sign * primary
        gain = torch.stack((-g1/denom, -g2/denom, -g0/denom))
    else:
        reverse = rate * p[OPPOSITE_ELECTRIC_SHARE] / (3.2 if sign == 1 else 1.)
        heat, cool = (primary, reverse) if sign == 1 else (reverse, primary)
        gain = torch.stack((-g1/denom, -g2/denom, -linear/denom,
                            0.5*heat/denom, 0.5*cool/denom))
        # If zero output minimizes the stage, carry the uncontrolled value.
        g0 = (linear + .5*heat).clamp_max(0) + (linear - .5*cool).clamp_min(0)
        # An outdoor temperature can exactly offset internal gains. Near
        # zero the sign of roundoff in an expm coefficient must not switch
        # the curvature of the entire preceding horizon. Resolve a nominal
        # action within 1e-10 thermal kW of the kink as the idle branch.
        active = g0.abs() > 1e-10 * denom
        g0 = g0 * active
        g1, g2 = g1 * active, g2 * active
    new_value = torch.stack((a*a*h11 + 2*a*c*v12 + c*c*v22 - g1*g1/denom,
                             a*b*h11 + (a*d + b*c)*v12 + c*d*v22 - g1*g2/denom,
                             b*b*h11 + 2*b*d*v12 + d*d*v22 - g2*g2/denom,
                             a*f1 + c*f2 - g1*g0/denom,
                             b*f1 + d*f2 - g2*g0/denom))
    return new_value, gain


def historical_step(value, p, weather, rate, sign):
    return riccati_step(value, p, weather, rate, sign, historical=True)


def planned_command(gain, air, mass):
    free = gain[0] * air + gain[1] * mass + gain[2]
    if len(gain) == 3:
        return free
    return (free - gain[3]).clamp_min(0) + (free + gain[4]).clamp_max(0)


def day_gains(day, p, sign, step):
    """Each gain solves from the current hour to midnight, capped at 24 hours."""
    gains = []
    def backward(curve):
        value = p.new_zeros((5, p.size(1)))
        result = []
        for signal in reversed(curve.unbind()):
            value, gain = step(value, p, signal[0], signal[2], sign)
            result.append(gain)
        return result[::-1]
    if len(day) > 24:
        gains.append(backward(day[:24])[0])
        day = day[1:]
    return gains + backward(day)


def closed_offset(net, air, mass, p, features):
    # Modal time constants (hours) are identified by the two continuous RC poles.
    state = torch.stack((air, mass, torch.log1p(-1 / p[SLOW])/5,
                         torch.log1p(-1 / p[FAST])/3), dim=1)
    return net(torch.cat((features.expand(len(air), -1), state), dim=1)).flatten()


def household_commands(air, mass, p, signal, neural_offset, grid, sign, gain, feedback):
    # signal contains only the current delivery day's posted rates and archived forecasts.
    free_air, free_mass = free_step(air, mass, signal[0], p)
    offset = sign * (10.0 * (signal[5] - signal[2])).clamp(-0.75, 0.75)
    planned = planned_command(gain, air[4], mass[4])
    minimum = bounded_command(free_air[4], -BAND - 0.18, p, sign)
    maximum = bounded_command(free_air[4], BAND + 0.18, p, sign)
    return torch.stack([
        bounded_command(free_air[0], 0.0, p, sign),
        bounded_command(free_air[1], offset, p, sign),
        mpc_command(free_air[2], free_mass[2], p, sign, signal, grid),
        bounded_command(free_air[3], neural_offset, p, sign),
        planned.clamp(min=minimum, max=maximum),
        bounded_command(free_air[5], feedback, p, sign),
    ])


def physical_step(air, mass, command, outside, p):
    free_air, free_mass = free_step(air, mass, outside, p)
    return free_air + p[HEAT_AIR]*command, free_mass + p[HEAT_MASS]*command


def interior_air_excursion(air, mass, next_air, command, outside, p):
    """Exact maximum |air| on [0,1] for the two real modes under constant heat and weather."""
    equilibrium = outside - p[SETPOINT] + p[R_OA]*(p[GAINS] + command)
    start = air - equilibrium
    derivative = p[AIR_SELF]*start + p[AIR_MASS]*(mass-equilibrium)
    slow = (derivative - p[FAST]*start)/(p[SLOW]-p[FAST])
    fast = start - slow
    denominator = p[SLOW]*slow
    ratio = -p[FAST]*fast / torch.where(denominator == 0, 1., denominator)
    t = ratio.clamp_min(1e-100).log() / (p[SLOW]-p[FAST])
    interior = (denominator != 0) & (ratio > 0) & (t > 0) & (t < 1)
    t = t.clamp(0, 1)
    extremum = equilibrium + slow*(p[SLOW]*t).exp() + fast*(p[FAST]*t).exp()
    return torch.maximum(torch.maximum(air.abs(), next_air.abs()), torch.where(interior, extremum.abs(), 0.))


def hour(air, mass, p, sign, signal, neural_offset, grid, gain, feedback, realized_outdoor, previous_air, previous_mass):
    command = household_commands(air, mass, p, signal, neural_offset, grid, sign, gain, feedback)
    # Measurement of this interval's outdoor temperature enters only here, after action selection.
    end_air, end_mass = physical_step(air, mass, command, realized_outdoor, p)
    expected_air, _ = physical_step(air, mass, command, signal[0], p)
    robust_bound = (expected_air.abs() + FORECAST_ERROR_DESIGN_C*p[OUT_AIR])*(p[CAPACITY] > 0)
    energy = electricity(command, realized_outdoor, p, sign).sum(dim=1)
    excursion = interior_air_excursion(air, mass, end_air, command, realized_outdoor, p)
    stats = torch.stack([energy, air.sum(1), mass.sum(1), end_air.sum(1), end_mass.sum(1),
                         (excursion*(p[CAPACITY] > 0)).amax(1), air[:, 0], mass[:, 0], end_air[:, 0],
                         end_mass[:, 0], command[:, 0], auxiliary_electricity(command, p, sign).sum(1),
                         (air-previous_air).abs().amax(1), (mass-previous_mass).abs().amax(1),
                         (excursion*(p[CAPACITY] == 0)).amax(1),
                         other_heat_service(command, p, sign).sum(1), robust_bound.amax(1)])
    return end_air, end_mass, stats


def signals(frame, device):
    cols = ["forecast_temp_c", "next_forecast_temp_c", "rate", "next_rate", "next_in_post", "daily_rate"]
    s = torch.as_tensor(frame[cols].to_numpy(dtype=float), dtype=DTYPE, device=device)
    hour_angle = frame.index.tz_convert(TZ).hour.to_numpy() * (2*np.pi/24)
    feature = torch.stack([(s[:, 0]-18)/10, (s[:, 1]-s[:, 0])/5, (s[:, 2]-0.08)*20,
                           (s[:, 3]-s[:, 2])*20,
                           torch.as_tensor(np.sin(hour_angle), dtype=DTYPE, device=device),
                           torch.as_tensor(np.cos(hour_angle), dtype=DTYPE, device=device)], dim=1)
    return s, feature


def train_thermostat(frame, homes, sign, device, closed=False):
    """Truncated weekly backpropagation; carry state across updates within each training pass."""
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(14 if closed else 6, 8), nn.Tanh(), nn.Linear(8, 1), nn.Tanh()).to(device=device, dtype=DTYPE)
    opt = torch.optim.Adam(net.parameters(), lr=0.025)
    training = frame.loc[(frame.index >= CAL_START) & (frame.index < CAL_END)]
    if (len(training) != 4*168 or PARAMETER_FIT_END >= training.decision_utc.min()
            or training.index[-1] + pd.Timedelta(hours=1) >= frame.loc[TEST, "decision_utc"]):
        raise ValueError("Neural training must finish strictly before the first test purchase.")
    s, features = signals(training, device)
    if closed:
        features = torch.cat((features, remaining_features(training, s)), dim=1)
    p = actuator_coefficients(homes, device)
    # Expected retail charge on forecast weather. The objective uses no future metered energy.
    for _ in range(3):
        air = torch.zeros(len(homes), dtype=DTYPE, device=device)
        mass = torch.zeros_like(air)
        for start in range(0, len(s), 168):
            inputs = features[start:start+168]
            offsets = inputs if closed else net(inputs).flatten()
            cost = air.new_zeros(())
            for signal, offset in zip(s[start:start+168].unbind(), offsets.unbind()):
                if closed:
                    offset = closed_offset(net, air, mass, p, offset)
                free_air, free_mass = free_step(air, mass, signal[0], p)
                command = bounded_command(free_air, offset, p, sign)
                air, mass = free_air + p[HEAT_AIR]*command, free_mass + p[HEAT_MASS]*command
                cost = cost + (local_energy_cost(command, signal[0], p, sign, signal[2])
                               + COMFORT_COST*air.square()).mean()
            opt.zero_grad(set_to_none=True)
            (cost / 168).backward()
            opt.step()
            air, mass = air.detach(), mass.detach()
    return net.eval()


def simulate(held, homes, policy, sign, device, engine, batch_size=4096):
    if not homes.equipped.iloc[0]:
        homes = homes.sort_values("equipped", ascending=False, kind="stable")
    signals_h, features = signals(held, device)
    closed_features = torch.cat((features, remaining_features(held, signals_h)), dim=1)
    observed = torch.as_tensor(held.temp_c.to_numpy(), dtype=DTYPE, device=device)
    # Zero first makes equal-cost MPC ties select the nominal thermostat.
    grid = torch.tensor([0.0, -0.45, 0.45, -0.9, 0.9], dtype=DTYPE, device=device)[:, None]
    total = None
    with torch.inference_mode():
        open_net, closed_net = policy
        offsets = open_net(features).flatten()
        transition, planner = engine
        for start in range(0, len(homes), batch_size):
            part = homes.iloc[start:start+batch_size]
            p = actuator_coefficients(part, device)
            # Exactly one initialization for the entire 4,417-hour trajectory.
            air = torch.zeros((len(POLICIES), len(part)), dtype=DTYPE, device=device)
            mass = torch.zeros_like(air)
            previous_air, previous_mass = air.clone(), mass.clone()
            chunks = []
            for begin, end in delivery_slices(held.index):
                gains = day_gains(signals_h[begin:end], p, sign, planner)
                for t, gain in enumerate(gains, begin):
                    feedback = closed_offset(closed_net, air[5], mass[5], p, closed_features[t])
                    air, mass, stats = transition(air, mass, p, sign, signals_h[t], offsets[t], grid,
                                                  gain, feedback, observed[t], previous_air, previous_mass)
                    previous_air, previous_mass = air.clone(), mass.clone()
                    chunks.append(stats)
            stats = torch.stack(chunks).cpu().numpy()
            if total is None:
                total = stats
            else:
                total[:, :5] += stats[:, :5]
                total[:, 11] += stats[:, 11]
                total[:, 5] = np.maximum(total[:, 5], stats[:, 5])
                total[:, 12:15] = np.maximum(total[:, 12:15], stats[:, 12:15])
                total[:, 15] += stats[:, 15]
                total[:, 16] = np.maximum(total[:, 16], stats[:, 16])
    if total is None:
        raise ValueError("No conditioned dwellings.")
    total[:, 1:5] /= len(homes)
    if not np.isfinite(total).all() or total[:, 5].max() > BAND + 1e-8:
        raise AssertionError("Realized indoor temperatures violate the comfort projection.")
    if total[:, 16].max() > BAND + 1e-10:
        raise AssertionError("A rated actuator cannot meet the robust forecast comfort projection.")
    if total[:, 12:14].any():
        raise AssertionError("A dwelling state was reset between hourly transitions.")
    np.testing.assert_array_equal(total[1:, 1:3], total[:-1, 3:5])
    np.testing.assert_array_equal(total[1:, 6:8], total[:-1, 8:10])
    return total, homes.index[0]


def weather_purchase(frame, gross, held):
    """Single pre-test ridge fit with archived weather and completed 48+ hour lags."""
    panel = frame.assign(gross=gross)
    x = features(panel, "gross", "weather")
    cutoff = held.decision_utc.iloc[0]
    available = panel.index + pd.Timedelta(hours=1)
    train = (available < cutoff) & x.notna().all(axis=1) & panel.gross.notna()
    if not ((held.index - pd.Timedelta(hours=47)) < held.decision_utc).all():
        raise ValueError("Recent load or weather lag is unavailable at 04:00 D-1.")
    ridge = model("ridge", 300).fit(x.loc[train], panel.gross.loc[train])
    return np.maximum(0., ridge.predict(x.loc[held.index]))


def score(scenario, held, gross_history, background_history, homes, total, representative, sign, q_weather):
    from src.electrification_study import block_ci

    index = held.index
    civil = index.tz_convert(TZ)
    summer = civil.month.isin([7, 8, 9])
    winter = civil.month.isin([11, 12])
    afternoon = summer & (civil.weekday < 5) & (civil.hour >= 14) & (civil.hour < 18)
    morning = winter & (civil.hour >= 6) & (civil.hour < 10)
    # Common supplier purchase of the same elapsed hour one week ago. No household sees this array.
    lag = index - pd.Timedelta(days=7)
    if not ((lag + pd.Timedelta(hours=1)) < held.decision_utc).all():
        raise ValueError("Supplier quantity depends on an unfinished interval.")
    q = gross_history.loc[lag].to_numpy()
    gross = gross_history.loc[index].to_numpy()
    background = background_history.loc[index].to_numpy()
    if not np.isfinite(background).all() or np.any(background < 0):
        raise ValueError("Invalid non-HVAC and untouched household background.")
    # Replace the equipped systems' metered end uses; all other source end uses remain exogenous.
    load = background[:, None] + total[:, 0]
    flat = load[:, 0]
    if not (load >= 0).all():
        raise ValueError("Negative delivered portfolio energy.")
    peaks = pd.DataFrame(load, index=index).groupby(civil.date).max()
    p = actuator_coefficients(homes.loc[[representative]], torch.device("cpu")).numpy()[:, 0]
    equipped = homes.loc[homes.equipped.astype(bool)]
    temp = held.temp_c.to_numpy()
    slope = equipped.cop_slope.to_numpy()
    cold = winter & (temp < 0)
    mild = winter & (temp >= 7) & (temp < 12)
    def mean_cop(mask):
        # Accumulate in batches to avoid a citywide household x season allocation.
        if not mask.any():
            raise ValueError("Temperature bin has no support on the requested horizon.")
        return sum(cop(torch.tensor(temp[mask])[:, None], torch.tensor(slope[j:j+256]), sign).sum().item()
                   for j in range(0, len(slope), 256)) / (mask.sum() * len(slope))
    cold_cop, mild_cop = mean_cop(cold), mean_cop(mild)
    ramp_hours = morning & (civil.hour > 6)
    delta = pd.DataFrame(load, index=index).diff().clip(lower=0)
    morning_ramps = delta.loc[ramp_hours].groupby(civil[ramp_hours].date).max().mean()
    rows, traces = [], []
    for k, name in enumerate(POLICIES):
        cuts = peaks.iloc[:, 0] - peaks.iloc[:, k]
        lo, hi = block_ci(cuts)
        rate = FLAT_RATE if k == 0 else held.rate.to_numpy()
        cost = ((held.da_usd_mwh*q + held.rt_usd_mwh*(load[:, k]-q))/1000).sum()
        weather_cost = ((held.da_usd_mwh*q_weather + held.rt_usd_mwh*(load[:, k]-q_weather))/1000).sum()
        summer_peak, winter_peak = load[summer, k].max(), load[winter, k].max()
        peak_mask = winter if sign == 1 else summer
        rows.append(dict(scenario=scenario, policy=name, homes=len(homes), conditioned_homes=len(equipped),
                         hours=len(index), days=len(peaks), passive_homes=len(homes)-len(equipped),
                         max_peak_kw=load[:, k].max(), observed_max_peak_kw=gross.max(),
                         observed_summer_peak_kw=gross[summer].max(), observed_winter_peak_kw=gross[winter].max(),
                         flat_gross_mae_kw=np.mean(np.abs(flat-gross)), flat_gross_bias_kw=np.mean(flat-gross),
                         flat_minus_observed_peak_kw=flat.max()-gross.max(),
                         summer_peak_kw=summer_peak, winter_peak_kw=winter_peak,
                         winter_to_summer_peak_ratio=winter_peak/summer_peak,
                         mean_daily_peak_kw=peaks.iloc[:, k].mean(), daily_peak_cut_kw=cuts.mean(),
                         peak_cut_ci95_lo=lo, peak_cut_ci95_hi=hi, electricity_change_vs_flat_kwh=(load[:, k]-flat).sum(),
                         max_indoor_temp_excursion_c=total[:, 5, k].max(),
                         max_unconditioned_excursion_c=total[:, 14, k].max(),
                         coned_pilot_window_reduction_pct=100*(1-load[afternoon, k].mean()/flat[afternoon].mean()),
                         winter_morning_window_reduction_pct=100*(1-load[morning, k].mean()/flat[morning].mean()),
                         mean_winter_morning_up_ramp_kw_per_h=morning_ramps.iloc[k],
                         winter_morning_ramp_cut_kw_per_h=morning_ramps.iloc[0]-morning_ramps.iloc[k],
                         peak_season_hvac_kwh=total[peak_mask, 0, k].sum(),
                         peak_season_opposite_electric_kwh=total[peak_mask, 11, k].sum(),
                         peak_season_nonelectric_heat_kwh_th=total[peak_mask, 15, k].sum(),
                         mean_cop_below_0c=cold_cop, mean_cop_7_to_12c=mild_cop,
                         cold_cop_degradation_pct=100*(1-cold_cop/mild_cop),
                         gross_retail_charge_usd=(load[:, k]*rate).sum(), cost_usd=cost,
                         lag7_cost_usd=cost, weather_cost_usd=weather_cost))
        tr = held[["forecast_temp_c", "temp_c", "assumed_available_utc", "decision_utc",
                   "da_available_by_utc", "posted_utc"]].copy()
        tr["scenario"], tr["policy"] = scenario, name
        tr["household_id"] = representative
        tr["posted_rate_usd_kwh"] = rate
        tr["modeled_hvac_kw"] = total[:, 0, k]
        tr["opposite_mode_electric_kw"] = total[:, 11, k]
        tr["nonelectric_heat_kw_th"] = total[:, 15, k]
        tr["max_passive_abs_air_c"] = total[:, 14, k]
        tr["max_projected_abs_air_with_weather_margin_c"] = total[:, 16, k]
        tr["lag7_purchase_kwh"] = q
        tr["weather_purchase_kwh"] = q_weather
        tr["da_usd_mwh"], tr["rt_usd_mwh"] = held.da_usd_mwh, held.rt_usd_mwh
        tr["source_background_kw"] = background
        tr["observed_gross_kw"] = gross
        tr["portfolio_load_kw"] = load[:, k]
        for col, pos in [("mean_dt_air", 1), ("mean_dt_mass", 2), ("mean_next_air", 3),
                         ("mean_next_mass", 4), ("max_abs_air_c", 5), ("dt_air", 6),
                         ("dt_mass", 7), ("next_dt_air", 8), ("next_dt_mass", 9),
                         ("command_thermal_kw", 10), ("max_abs_air_continuity_error_c", 12),
                         ("max_abs_mass_continuity_error_c", 13)]:
            tr[col] = total[:, pos, k]
        # Independently re-evaluate both rows of the physical transition for the saved home.
        thermal = p[GAINS] + tr.command_thermal_kw
        ambient = tr.temp_c - p[SETPOINT]
        for pred, actual in [(p[AA]*tr.dt_air + p[AM]*tr.dt_mass + p[OUT_AIR]*ambient + p[HEAT_AIR]*thermal, tr.next_dt_air),
                             (p[MA]*tr.dt_air + p[MM]*tr.dt_mass + p[OUT_MASS]*ambient + p[HEAT_MASS]*thermal, tr.next_dt_mass)]:
            np.testing.assert_allclose(pred, actual, atol=2e-12, rtol=1e-12)
        traces.append(tr.reset_index())
    return rows, traces


def observed_heat_performance(metered, held):
    """ResStock upgrade-12 held-out electric end uses and delivered heating, for scoring only."""
    held = held.loc[held.index.tz_convert(TZ).month.isin([11, 12])]
    heat = metered.loc[held.index]
    supply = heat.upgrade12_delivered_heating_kwhth
    compressor = heat.upgrade12_heating_kwh
    backup = heat.upgrade12_heating_hp_bkup_kwh
    fans = heat.upgrade12_heating_fans_pumps_kwh + heat.upgrade12_heating_hp_bkup_fa_kwh
    result = {}
    for name, mask in (("below_0c", held.temp_c < 0), ("7_to_12c", held.temp_c.between(7,12,inclusive="left"))):
        electricity = (compressor + backup + fans)[mask].sum()
        result[name] = dict(hours=int(mask.sum()), electric_heating_kwh=float(electricity),
                            delivered_heat_kwh_th=float(supply[mask].sum()),
                            system_cop=float(supply[mask].sum()/electricity),
                            resistance_backup_electric_share=float(backup[mask].sum()/electricity))
    return result


def run_all(device, out, smoke=False, *, historical=False, compile_cuda=False):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    frame = operational_market()
    held = frame.loc[frame.index >= TEST]
    if len(held) != 4417:
        raise ValueError("Expected every July–December test hour, including both fall-back hours.")
    if smoke:
        held = held.iloc[:48]
    ids = pd.read_csv(ROOT / "data/processed/cohort.csv").household_id
    city = pd.read_csv(ROOT / "data/citywide/cohort.csv").set_index("household_id")
    city_ids = city.index
    annual = pd.read_parquet(ROOT / "data/citywide/annual_hourly.parquet").set_index("timestamp_utc")
    heat = pd.read_parquet(ROOT / "data/electrification/upgrade12_portfolio_hourly.parquet").set_index("timestamp_utc")
    histories = (annual.primary100_baseline_wh/1000,
                 annual.filter(regex="_baseline_wh$").sum(axis=1)/1000,
                 heat.total_kwh)
    cooling, heating = parameters("cooling"), parameters("heating")
    cooling["opposite_electric_share"] = city.heating_fuel.eq("Electricity").reindex(cooling.index).astype(float)
    heating["opposite_electric_share"] = 1.0
    if not smoke:
        metered = pd.read_parquet(ROOT / "data/thermal/primary_hvac_meter.parquet")
        city_hvac = pd.read_parquet(ROOT / "data/thermal/citywide_equipped_hvac.parquet")
        backgrounds = (metered.baseline_background_kwh, histories[1] - city_hvac.equipped_hvac_kwh,
                       metered.upgrade12_background_kwh)
    calibration = pd.concat([cooling.assign(mode="cooling"), heating.assign(mode="heating")])
    # A compiled hour fuses the household-local tensor operations. The CPU backend uses the same functions.
    engine = tuple(torch.compile(fn, fullgraph=True, dynamic=True) if device.type == "cuda" and compile_cuda else fn
                   for fn in (hour, historical_step if historical else riccati_step))
    rows, traces = [], []
    cooling_net = None
    for k, (scenario, gross) in enumerate(zip(SCENARIOS, histories)):
        sign = 1 if k == 2 else -1
        all_homes = heating if k == 2 else cooling
        homes = all_homes.loc[city_ids if k == 1 else ids]
        if k == 1:
            net = cooling_net
        else:
            fitted = homes.loc[homes.equipped.astype(bool)]
            net = tuple(train_thermostat(frame, fitted, sign, device, closed) for closed in (False, True))
            if k == 0:
                cooling_net = net
        print(f"{scenario}: {len(homes):,} dwellings, {len(held):,} continuous hours on {device}.", flush=True)
        total, rep = simulate(held, homes, net, sign, device, engine)
        if smoke:
            rows.append(dict(scenario=scenario, homes=len(homes), hours=len(held),
                             max_conditioned_air_excursion_c=total[:, 5].max(),
                             max_abs_state_gap_c=total[:, 12:14].max()))
            continue
        result, history = score(scenario, held, gross, backgrounds[k], homes, total, rep, sign,
                                weather_purchase(frame, gross, held))
        rows.extend(result)
        traces.extend(history)
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    if smoke:
        summary.to_csv(out / "smoke.csv", index=False)
        return
    winter = summary.loc[summary.scenario == SCENARIOS[2]].set_index("policy").winter_peak_kw
    summer = summary.loc[summary.scenario == SCENARIOS[0]].set_index("policy").summer_peak_kw
    summary["upgrade12_winter_to_primary_summer_peak_ratio"] = summary.policy.map(winter/summer)
    if not np.isfinite(summary.select_dtypes("number")).all().all():
        raise ValueError("Incomplete thermal benchmark.")
    calibration.to_parquet(out / "dwelling_parameters.parquet", compression="zstd")
    pd.concat(traces, ignore_index=True).to_parquet(out / "trajectories.parquet", index=False, compression="zstd")
    summary.to_csv(out / "physical_2r2c_summary.csv", index=False)
    receipt = dict(device=str(device), device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                   vram_gib=torch.cuda.get_device_properties(device).total_memory/2**30 if device.type == "cuda" else 0,
                   torch_version=str(torch.__version__), seed=SEED, smoke=smoke,
                   calibration="May 2018", neural_training="[2018-06-02, 2018-06-30) America/New_York",
                   test_start=str(held.index[0]), test_end=str(held.index[-1]), hours=len(held),
                   forecast_error_design_c=FORECAST_ERROR_DESIGN_C,
                   forecast_error_design_exceedances=int(((held.temp_c-held.forecast_temp_c).abs()>FORECAST_ERROR_DESIGN_C).sum()),
                   winter_window="held-out November and December 2018", summer_window="July through September 2018",
                   baseline_accounting="Observed background plus modeled equipped HVAC. Unequipped load remains metered.",
                   weather="KLGA MOS cycle with 6 h dissemination assumption; archive available strictly before 04:00 D-1",
                   thermostat="2 h search and up-to-24 h finite-horizon linear quadratic MPC with robust first-action projection",
                   neural_features="forecast-only open loop and state feedback with RC modal times and remaining posted weather/rate summaries",
                   purchases="common 168-hour lag and pre-test Ridge(300) weather at 04:00 D-1",
                   other_heat_rate_usd_per_kwh_delivered=0.05,
                   source_upgrade12_heating=observed_heat_performance(metered, held))
    if not historical:
        receipt.update(controller="piecewise-electricity-v2", thermostat="2 h search and projected local quadratic control with separate heat/cooling slopes")
    (out / "run.json").write_text(json.dumps(receipt, indent=2) + "\n")


def causality_checks():
    frame = operational_market()
    # The controller's market tensors are invariant to every realized temperature and RT price.
    sample = frame.loc[TEST:].iloc[:48].copy()
    sentinel = sample.assign(temp_c=sample.temp_c+100, rt_usd_mwh=-1e6)
    for actual, changed in zip(signals(sample, "cpu"), signals(sentinel, "cpu")):
        torch.testing.assert_close(actual, changed, atol=0, rtol=0)
    p = torch.tensor([[0.85], [0.10], [0.05], [0.95], [0.05], [0.001], [0.3], [0.01],
                      [22.], [0.2], [5.], [0.06], [0.], [5.], [-0.2], [0.1], [-0.03], [-0.25]], dtype=DTYPE)
    air, mass = (torch.zeros(len(POLICIES), 1, dtype=DTYPE) for _ in range(2))
    grid = torch.tensor([[0.0], [0.5], [-0.5]], dtype=DTYPE)
    signal = signals(sample, "cpu")[0][0]
    inputs = (air, mass, p, -1, signal, torch.tensor(0.1, dtype=DTYPE), grid, torch.zeros((3, 1), dtype=DTYPE), torch.zeros(1, dtype=DTYPE))
    first = hour(*inputs, torch.tensor(20.), air, mass)
    second = hour(*inputs, torch.tensor(30.), air, mass)
    torch.testing.assert_close(first[2][10], second[2][10], atol=0, rtol=0)
    if torch.equal(first[0], second[0]):
        raise AssertionError("Realized ambient change did not perturb the physical rollout.")
    # Midnight is an information boundary, even when the next rate/forecast changes radically.
    midnight = delivery_slices(sample.index)[0][1]
    altered = sample.copy()
    altered.iloc[midnight:, altered.columns.get_indexer(["rate", "forecast_temp_c"])] += 500.
    base, _ = signals(sample, "cpu")
    changed, _ = signals(altered, "cpu")
    torch.testing.assert_close(remaining_features(sample, base)[:midnight],
                               remaining_features(altered, changed)[:midnight], rtol=0, atol=0)
    # Direct dense least-squares solution of the same finite-horizon objective
    # verifies the backward recursion independently for one dwelling's first move.
    day = base[:midnight]
    gains = day_gains(day, p, -1, historical_step)
    def objective(commands):
        x, m = air[0] + 0.2, mass[0] - 0.1
        loss = 0.
        for command, sig in zip(commands, day):
            x, m = physical_step(x, m, command, sig[0], p)
            loss = loss + COMFORT_COST*x.square() + 0.002*command.square() - sig[2]*command/cop(sig[0], p[COP_SLOPE], -1)
        return loss.sum()
    zeros = torch.zeros(len(day), dtype=DTYPE, requires_grad=True)
    gradient, = torch.autograd.grad(objective(zeros), zeros)
    optimum = torch.linalg.solve(torch.autograd.functional.hessian(objective, zeros), -gradient)
    torch.testing.assert_close(gains[0][0, 0]*0.2 - gains[0][1, 0]*0.1 + gains[0][2, 0],
                               optimum[0], atol=1e-10, rtol=1e-10)
    for col in ("rate", "forecast_temp_c"):
        last_hours = frame.index.tz_convert(TZ).hour == 23
        np.testing.assert_array_equal(frame.loc[last_hours, "next_" + col], frame.loc[last_hours, col])
    wx = pd.read_parquet(ROOT / "data/weather/day_ahead.parquet").set_index("timestamp_utc").loc[sample.index]
    for invalid_wx, invalid_da in ((wx.assign(assumed_available_utc=wx.decision_utc), sample.da_available_by_utc),
                                   (wx, sample.posted_utc)):
        try:
            guard_clocks(invalid_wx, wx.decision_utc, invalid_da, sample.posted_utc)
        except ValueError:
            continue
        raise AssertionError("Rejected-clock regression: feature admitted at the cutoff.")


def verify_exact_transition(homes):
    from scipy.integrate import solve_ivp

    # Compare an independently integrated continuous ODE for two different real dwellings.
    for _, row in homes.iloc[[0, -1]].iterrows():
        initial = [0.7, -0.2]
        weather, thermal_kw = row.setpoint_c + 8.0, -2.0
        def derivative(_time, state):
            air, mass = state
            exchange = (mass - air) / row.R_am
            ambient = (weather - row.setpoint_c - air) / row.R_oa
            return [(ambient + exchange + row.gain_kw + thermal_kw)/row.C_air, -exchange/row.C_mass]
        solution = solve_ivp(derivative, (0,1), initial, rtol=1e-12, atol=1e-13)
        coefficients = actuator_coefficients(row.to_frame().T.astype(float), "cpu")
        actual = physical_step(*initial, thermal_kw, weather, coefficients)
        np.testing.assert_allclose([float(x.item()) for x in actual], solution.y[:, -1], rtol=0, atol=2e-11)


def check(out, device):
    causality_checks()
    verify_exact_transition(pd.read_parquet(out / "dwelling_parameters.parquet").drop(columns="mode"))
    receipt = json.loads((out / "run.json").read_text())
    if receipt["smoke"] or receipt["hours"] != 4417:
        raise ValueError("Expected a complete benchmark.")
    with tempfile.TemporaryDirectory() as tmp:
        replay = Path(tmp)
        run_all(device, replay, historical="controller" not in receipt)
        # Include hour-level actions, purchases' weather and tariff clocks, comfort and both carried states.
        repeated = json.loads((replay / "run.json").read_text())
        device_fields = {"device", "device_name", "vram_gib", "torch_version"}
        if ({k:v for k,v in repeated.items() if k not in device_fields}
                != {k:v for k,v in receipt.items() if k not in device_fields}):
            raise AssertionError("Numerical or clock provenance in the run receipt changed.")
        for path in ("physical_2r2c_summary.csv", "trajectories.parquet", "dwelling_parameters.parquet"):
            read = pd.read_csv if path.endswith(".csv") else pd.read_parquet
            actual, expected = read(replay/path), read(out/path)
            same_device = (receipt["device"] == str(device) and receipt["torch_version"] == str(torch.__version__)
                           and receipt["device_name"] == (torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"))
            pd.testing.assert_frame_equal(actual, expected, check_exact=same_device, rtol=2e-10, atol=2e-8)
    print("Verified thermal parameters, hourly controls and trajectories, and all 18 summary rows.")


def main(default_output=OUTPUT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Use a 48-hour horizon in a separate smoke directory.")
    parser.add_argument("--historical", action="store_true", help="Replay the old signed-price controller for provenance only")
    parser.add_argument("--compile-cuda", action="store_true", help="Opt in to Inductor fusion on a compatible worker")
    args = parser.parse_args()
    if args.check and args.device == "auto":
        args.device = "cpu"
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if args.check and args.smoke:
        parser.error("--check requires the full horizon")
    if args.check:
        check(args.output, device)
    else:
        target = args.output if args.historical or args.output != OUTPUT else ROOT / "build/physical-v2"
        run_all(device, target / "smoke" if args.smoke else target, args.smoke,
                historical=args.historical, compile_cuda=args.compile_cuda)


if __name__ == "__main__":
    main()
