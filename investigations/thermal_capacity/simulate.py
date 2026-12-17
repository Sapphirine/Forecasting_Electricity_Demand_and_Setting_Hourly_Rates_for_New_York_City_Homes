"""Replay fixed rate schedules with physical limits chosen before examining demand."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from load_inputs import HERE, DATES, SCENARIOS, TZ, load_equipment, cohorts, reference, VALID
from prepare import require
from src.physical_thermal_mpc import (
    BAND,
    CAPACITY,
    DTYPE,
    actuator_coefficients,
    bounded_command,
    day_gains,
    electricity,
    free_step,
    interior_air_excursion,
    physical_step,
    planned_command,
    riccati_step,
)

TOL = 1e-8
PRICE_ARMS = ("flat", "own", "cross")


def tensor(x):
    return torch.as_tensor(np.asarray(x, dtype=float), dtype=DTYPE)


def limits(scenario, thermal, x, price):
    """Positive heat, absolute cooling and supplemental heat in thermal kW."""
    h = tensor(x[scenario + "_heat_kwth"])
    c = tensor(x[scenario + "_cool_kwth"])
    b = tensor(x[scenario + "_backup_kwth"])
    d = tensor(thermal.P_rated)
    f = tensor(thermal.fitted_kw)
    z = torch.zeros_like(d)
    cases = {"design": (d, d, z), "fitted": (f, f, z), "primary": (h, c, z), "backup": (h, c, b)}
    if scenario == "upgrade12":
        # A fixed stress level, not a temperature forecast or an equipment curve.
        cases["retained90"] = (0.9 * h, c, b)
    if price == "cross":
        cases = {"backup": cases["backup"]}
    heating, cooling, backup = [torch.stack(list(vals)) for vals in zip(*cases.values())]
    require(
        (heating >= 0).all() and (cooling >= 0).all() and (backup >= 0).all(), "Negative device capacity"
    )
    return list(cases), heating, cooling, backup


def service(request, heating, cooling, backup, actual, p, sign):
    """Apply limits after the command. Resistance heat draws one electric kWh per thermal kWh."""
    command = request.clamp(min=-cooling, max=heating + backup)
    supplementary = (command - heating).clamp_min(0.0)
    power = electricity(command - supplementary, actual, p, sign) + supplementary
    return command, power, supplementary


def combinations(cases, masks):
    # The archived full-coverage experiments include all homes the earlier model called equipped.
    # Sized cases are evaluated only where the pertinent separate units are represented.
    groups = []
    for j, case in enumerate(cases):
        for group, use in masks.items():
            if group == "original" and case not in {"design", "fitted"}:
                continue
            if group != "original" and case == "fitted":
                continue
            if group in ("common", "common_full") and case not in {"design", "backup"}:
                continue
            if group == "full" and case != "backup":
                continue
            groups.append((j, case, group, use))
    return groups


def check_reference(scenario, price, table, signals):
    if price == "cross":
        return
    key = "flat_control" if price == "flat" else "joint_ramp"
    delta = 0 if price == "flat" else signals.advance_own
    for case in ("design", "fitted"):
        data = table.loc[(table["case"] == case) & (table["group"] == "original")].set_index(
            "timestamp_utc"
        )
        source = (
            reference(scenario, "hourly")
            if case == "design"
            else pd.read_parquet(VALID / scenario / "fitted_hours.parquet")
        )
        bench = source.loc[source.policy.eq(key)].set_index("timestamp_utc").sort_index()
        pd.testing.assert_index_equal(data.index, bench.index)
        if case == "design":
            np.testing.assert_allclose(data.hvac_kwh, bench.hvac_kwh, atol=1e-6, rtol=0)
            require(data.over_count.sum() == 0, "Design should stay inside the comfort band")
        np.testing.assert_allclose(data.max_abs_c, bench.max_interior_c, atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            signals.background + data.hvac_kwh + delta, bench.load_kwh, atol=1e-6, rtol=0
        )


@torch.no_grad()
def run(scenario, price, cache: Path, out: Path):
    start = perf_counter()
    torch.set_num_threads(1)
    signals = pd.read_parquet(cache / "signals.parquet")
    pd.testing.assert_index_equal(signals.index, DATES)
    thermal = pd.read_parquet(cache / "thermal.parquet")
    x = load_equipment()
    pd.testing.assert_index_equal(thermal.index, x.index)
    masks = cohorts(scenario, x, thermal.equipped.to_numpy(dtype=bool))
    sign = 1 if scenario == "upgrade12" else -1
    p = actuator_coefficients(thermal, torch.device("cpu"))
    cases, primary, cooling, backup = limits(scenario, thermal, x, price)
    groups = combinations(cases, masks)
    # The continuation does not use capacity. Remove the common symmetric clip,
    # then apply each directional limit after the comfort projection.
    p[CAPACITY] = torch.full_like(p[CAPACITY], torch.inf)
    air = torch.zeros_like(primary)
    mass = torch.zeros_like(primary)
    failed = np.zeros(air.shape, dtype=np.int32)
    worst = np.zeros(air.shape)
    stats = [
        "hvac_kwh",
        "backup_kwh",
        "clipped_count",
        "denied_kwhth",
        "over_count",
        "max_abs_c",
        "end_excess_sum_c",
        "heat_kwhth",
        "cool_kwhth",
        "over_high_end",
        "over_low_end",
    ]
    block = np.zeros((len(groups), len(signals), len(stats)), dtype=np.float64)
    flags = np.empty((len(signals), (len(x) + 7) // 8), dtype=np.uint8)
    pos = 0
    for day, day_signal in signals.groupby(signals.index.tz_convert(TZ).date):
        f = tensor(day_signal.forecast_temp_c)
        a = tensor(day_signal.temp_c)
        r = tensor(day_signal[price])
        gains = day_gains(torch.stack((f, f, r), dim=1), p, sign, riccati_step)
        for j, gain in enumerate(gains):
            free_air, _ = free_step(air, mass, f[j], p)
            low = bounded_command(free_air, -BAND - 0.18, p, sign)
            high = bounded_command(free_air, BAND + 0.18, p, sign)
            request = planned_command(gain, air, mass).clamp(min=low, max=high)
            # Realized weather enters after requesting service and only affects power and state.
            command, power, extra = service(request, primary, cooling, backup, a[j], p, sign)
            after, after_mass = physical_step(air, mass, command, a[j], p)
            excursion = interior_air_excursion(air, mass, after, command, a[j], p)
            denied = (request - command).abs().numpy()
            heat = command.clamp_min(0.0).numpy()
            cool = (-command).clamp_min(0.0).numpy()
            hvac, resist, interior = power.numpy(), extra.numpy(), excursion.numpy()
            over = interior > BAND + TOL
            end = after.numpy()
            excess = np.maximum(np.abs(end) - BAND, 0.0)
            flags[pos] = np.packbits(over[cases.index("backup")])
            failed += over
            np.maximum(worst, interior, out=worst)
            for k, (i, case, cohort, use) in enumerate(groups):
                block[k, pos] = (
                    np.dot(hvac[i], use),
                    np.dot(resist[i], use),
                    np.count_nonzero((denied[i] > TOL) & use),
                    np.dot(denied[i], use),
                    np.count_nonzero(over[i] & use),
                    interior[i, use].max(),
                    np.dot(excess[i], use),
                    np.dot(heat[i], use),
                    np.dot(cool[i], use),
                    np.count_nonzero((end[i] > BAND + TOL) & use),
                    np.count_nonzero((end[i] < -BAND - TOL) & use),
                )
            air, mass = after, after_mass
            pos += 1
    require(pos == len(signals) and np.isfinite(block).all(), "Incomplete trajectory")
    rows, incidences = [], []
    for k, (i, case, cohort, use) in enumerate(groups):
        d = pd.DataFrame(block[k], index=signals.index, columns=stats)
        for key in ("over_count", "clipped_count", "over_high_end", "over_low_end"):
            d[key] = d[key].astype(int)
        rows.append(d.assign(case=case, group=cohort, monitored=int(use.sum())))
        count = failed[i, use]
        require(count.sum() == d.over_count.sum(), "Comfort totals disagree")
        incidences.append(
            dict(
                case=case,
                group=cohort,
                monitored=int(use.sum()),
                any_homes=int(np.count_nonzero(count)),
                hours_any=int(d.over_count.gt(0).sum()),
                home_hours=int(count.sum()),
                total_hours=int(len(count) * pos),
                fraction=float(count.sum() / (len(count) * pos)),
                at_least_24h=int((count >= 24).sum()),
                at_least_168h=int((count >= 168).sum()),
                p95_hours=float(np.quantile(count, 0.95)),
                max_hours=int(count.max()),
                max_abs_c=float(worst[i, use].max()),
                excess_end_sum_c=d.end_excess_sum_c.sum(),
                hot_end=int(d.over_high_end.sum()),
                cold_end=int(d.over_low_end.sum()),
            )
        )
    table = pd.concat(rows).reset_index()
    check_reference(scenario, price, table, signals)
    out.mkdir(exist_ok=True, parents=True)
    np.save(cache / f"{price}_band.npy", flags, allow_pickle=False)
    table.to_parquet(out / f"{price}_hourly.parquet", compression="zstd", index=False)
    incidence = pd.DataFrame(incidences)
    incidence.to_csv(out / f"{price}_comfort.csv", index=False)
    print(
        scenario,
        price,
        round(perf_counter() - start, 2),
        "s\n",
        incidence[
            ["case", "group", "monitored", "any_homes", "home_hours", "fraction", "max_abs_c"]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("price", choices=PRICE_ARMS)
    args = parser.parse_args()
    run(args.scenario, args.price, HERE / "cache" / args.scenario, HERE / "results" / args.scenario)
