"""Read-only audit of compact thermal stress evidence and its matched tariff tapes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import platform

import numpy as np
import pandas as pd

from load_inputs import (
    HERE,
    ROOT,
    DATES,
    SCENARIOS,
    VALID,
    TZ,
    load_equipment,
    reference,
)
from prepare import digest, require, KBTU_H_TO_KW
from score import tests, stress_events

OUT = HERE / "results"
RECEIPT = HERE / "receipt.json"


def receipt_paths(compact):
    evidence = [
        HERE / f
        for f in (
            "equipment.parquet",
            "equipment.json",
            "prepare.py",
            "simulate.py",
            "load_inputs.py",
            "replay.py",
            "score.py",
            "verify.py",
        )
    ]
    evidence += list(OUT.glob("*.csv")) + list(OUT.glob("*.parquet")) + list(OUT.glob("*/*_comfort.csv"))
    if compact:
        core = [
            ROOT / "data/processed/context.parquet",
            ROOT / "src/inference.py",
            ROOT / "src/ingest.py",
            ROOT / "src/citywide_inputs.py",
        ]
        return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(evidence + core)}
    shared = [
        ROOT / "src" / (f + ".py")
        for f in (
            "citywide",
            "citywide_bilevel",
            "citywide_inputs",
            "forecast",
            "ingest",
            "inference",
            "physical_thermal_mpc",
            "pricing",
            "simulate",
            "tariff_inputs",
            "thermal_parameters",
            "thermal_bilevel",
            "thermal_bilevel_inputs",
            "thermal_validation",
        )
    ]
    shared += [
        VALID / s / f
        for s in SCENARIOS
        for f in (
            "posts.parquet",
            "hourly.parquet",
            "bills.parquet",
            "fitted_hours.parquet",
            "responses.csv",
        )
    ]
    shared += [
        ROOT / f
        for f in (
            "data/weather/day_ahead.parquet",
            "data/processed/context.parquet",
            "data/multizone_nyiso/nyiso_11zone_hourly.parquet",
            "outputs/validation/market_hours.parquet",
            "data/thermal/dwelling_metadata.parquet",
            "data/thermal/may_load_weather_contrast.parquet",
            "data/thermal/household_cooling.parquet",
            "data/thermal/may_cooling_thermal_kwh.parquet",
            "data/thermal/bilevel/may_heat_kwh.parquet",
            "data/thermal/bilevel/may_heat_kwhth.parquet",
            "data/thermal/bilevel/cooling.npz",
            "data/thermal/bilevel/upgrade12.npz",
            "data/citywide/cohort.csv",
            "data/citywide/manifest.json",
            "data/citywide/source_manifest.parquet",
            "data/citywide/development/manifest.json",
            "data/citywide/annual_hourly.parquet",
        )
    ]
    for folder in ("data/citywide", "data/citywide/development"):
        shared.extend((ROOT / folder).glob("households-*.npz"))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(evidence + shared)}


def unit_checks():
    import torch
    from simulate import service, tensor
    from src.physical_thermal_mpc import COP_SLOPE, OPPOSITE_ELECTRIC_SHARE, DTYPE

    np.testing.assert_allclose(12 * KBTU_H_TO_KW, 3.516852842, rtol=0, atol=1e-8)
    p = torch.zeros((18, 6), dtype=DTYPE)
    p[COP_SLOPE] = 0.06
    p[OPPOSITE_ELECTRIC_SHARE] = 1.0
    request = tensor([-7.0, -1.0, 0.0, 1.0, 2.5, 5.0])
    heat = tensor([2.0] * 6)
    cool = tensor([3.0] * 6)
    backup = tensor([1.0] * 6)
    q, power, r = service(request, heat, cool, backup, tensor(0.0), p, 1)
    np.testing.assert_allclose(q, [-3.0, -1.0, 0.0, 1.0, 2.5, 3.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(r, [0.0, 0.0, 0.0, 0.0, 0.5, 1.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        power, [3 / 3.2, 1 / 3.2, 0.0, 1 / 2.6, 2 / 2.6 + 0.5, 2 / 2.6 + 1.0], rtol=0, atol=1e-12
    )
    p[OPPOSITE_ELECTRIC_SHARE] = 0.0
    q, power, r = service(request, heat, cool, backup * 0, tensor(22.0), p, -1)
    np.testing.assert_allclose(power, [3 / 3.8, 1 / 3.8, 0.0, 0.0, 0.0, 0.0], rtol=0, atol=1e-12)
    require((q <= 2.0).all() and (q >= -3.0).all() and (r == 0.0).all(), "Failed asymmetric limit check")


def verify_results(compact):
    x = load_equipment()
    require(
        x.cooling_eligible.sum() == 11134
        and x.upgrade12_eligible.sum() == 11230
        and x.common_unshared.sum() == 5560
        and (x.common_unshared & x.original_full).sum() == 2305,
        "Changed cohort",
    )
    require((x.upgrade12_eligible == x.upgrade12_backup_kwth.gt(0)).all(), "Missing upgrade")
    t = pd.read_parquet(OUT / "comparison.parquet")
    daily = pd.read_parquet(OUT / "daily.parquet")
    summary = pd.read_csv(OUT / "summary.csv")
    require(len(t) == 4 * 4417 and len(daily) == len(summary) * 184, "Incomplete time series")
    if compact:
        market = (
            pd.read_parquet(ROOT / "data/processed/context.parquet")
            .set_index("timestamp_utc")
            .loc[DATES]
        )
    else:
        from src.physical_thermal_mpc import operational_market

        market = operational_market().loc[DATES]
    dates = DATES.tz_convert(TZ).normalize().tz_localize(None)
    require(dates.nunique() == 184 and (dates.value_counts() == 25).sum() == 1, "Wrong delivery blocks")
    for (scenario, price), frame in t.groupby(["scenario", "price"]):
        v = frame.set_index("timestamp_utc").sort_index()
        pd.testing.assert_index_equal(v.index, DATES)
        other = SCENARIOS[1 - SCENARIOS.index(scenario)]
        use = scenario if price == "own" else other
        own = t.loc[t.scenario.eq(scenario) & t.price.eq("own")].set_index("timestamp_utc").loc[DATES]
        donor = t.loc[t.scenario.eq(use) & t.price.eq("own")].set_index("timestamp_utc").loc[DATES]
        np.testing.assert_array_equal(v.hourly_rate, donor.hourly_rate)
        for field in ("flat_load_kw", "flat_rate", "ordered_kwh", "flat_over", "flat_hvac_kw"):
            np.testing.assert_array_equal(v[field], own[field])
        require(
            v.flat_rate.nunique() == 1
            and v.hourly_rate.between(0.35 * v.flat_rate, 2.25 * v.flat_rate).all(),
            "Out-of-bounds rates",
        )
        if not compact:
            for s, key, rate in (
                (scenario, "flat_control", "flat_rate"),
                (use, "joint_ramp", "hourly_rate"),
            ):
                posts = (
                    reference(s, "posts").query("policy==@key").set_index("timestamp_utc").sort_index()
                )
                pd.testing.assert_index_equal(posts.index, DATES)
                np.testing.assert_array_equal(v[rate], posts.rate)
                if s == scenario:
                    np.testing.assert_array_equal(v.ordered_kwh, posts.q_kwh)
                require(
                    (
                        (posts.weather_released_utc < posts.purchase_locked_utc)
                        & (posts.purchase_locked_utc < posts.da_released_utc)
                        & (posts.da_released_utc < posts.posted_utc)
                        & (posts.posted_utc < posts.index)
                    ).all(),
                    "Invalid information clock",
                )
        delta = v.hourly_load_kw - v.flat_load_kw
        np.testing.assert_allclose(
            delta, v.hourly_hvac_kw - v.flat_hvac_kw + v.wet_kw, atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(v.saving_usd, -delta * market.rt_usd_mwh / 1000, atol=1e-7, rtol=0)
        require(
            v.wet_kw.groupby(dates).cumsum().max() < 1e-6
            and v.wet_kw.groupby(dates).sum().abs().max() < 1e-6,
            "Violation of wet load release or conservation",
        )
        where = (
            (summary.scenario == scenario)
            & (summary.price == price)
            & (summary.group == "eligible")
            & (summary["case"] == "backup")
            & (summary.wet == "delay")
        )
        require(where.sum() == 1, "Absent or duplicated summary")
        row = summary.loc[where].iloc[0]
        f = v.flat_load_kw.groupby(dates).max()
        h = v.hourly_load_kw.groupby(dates).max()
        metrics = [
            f.mean(),
            h.mean(),
            (f - h).mean(),
            f.max(),
            h.max(),
            v.saving_usd.sum(),
            v.flat_over.sum(),
            v.hourly_over.sum(),
        ]
        np.testing.assert_allclose(
            metrics,
            [
                row.flat_mean_kw,
                row.hourly_mean_kw,
                row.relief_kw,
                row.flat_peak_kw,
                row.hourly_peak_kw,
                row.saved_usd,
                row.flat_over_count,
                row.hourly_over_count,
            ],
            rtol=0,
            atol=1e-6,
        )
    for s in SCENARIOS:
        for price in ("flat", "own", "cross"):
            a = pd.read_csv(OUT / s / (price + "_comfort.csv"))
            require(
                (a.total_hours == a.monitored * 4417).all() and (a.home_hours <= a.total_hours).all(),
                "Invalid comfort denominator",
            )
            np.testing.assert_allclose(a.fraction, a.home_hours / a.total_hours, rtol=0, atol=1e-12)
    for name, expected in zip(["intervals", "peaks", "omissions"], [tests(daily), *stress_events(t)]):
        saved = pd.read_csv(OUT / (name + ".csv"))
        if name == "omissions":
            expected.omitted = expected.omitted.astype(str)
        pd.testing.assert_frame_equal(saved, expected, check_exact=False, atol=1e-7, rtol=1e-10)
    pairs = pd.read_csv(OUT / "paired_comfort.csv")
    require(
        (pairs.hourly_count - pairs.flat_count == pairs.new_hours - pairs.prevented_hours).all(),
        "Unpaired comfort",
    )
    require(
        (pairs.n == pairs.more_hours + pairs.fewer_hours + pairs.no_change).all(), "Unpaired households"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--compact", action="store_true", help="Audit saved evidence without device panels or PyTorch"
    )
    group.add_argument(
        "--record", action="store_true", help="Write a new source and evidence digest after checks"
    )
    args = p.parse_args()
    if not args.compact:
        unit_checks()
    verify_results(args.compact)
    hashes = receipt_paths(args.compact)
    if args.record:
        receipt = dict(
            checked_utc=datetime.now(timezone.utc).isoformat(),
            device="CPU float64",
            python=platform.python_version(),
            packages={
                pkg: version(pkg)
                for pkg in ("numpy", "pandas", "scipy", "torch", "pyarrow", "scikit-learn")
            },
            days=184,
            hours=4417,
            dwellings=12854,
            intervals=dict(seed=6893, draws=4000, lengths=[7, 14, 28], wrap=False),
            sha256=hashes,
        )
        RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n")
    expected = json.loads(RECEIPT.read_text())["sha256"]
    if args.compact:
        expected = {
            name: sha
            for name, sha in expected.items()
            if name in hashes or name.startswith("investigations/thermal_capacity/")
        }
    changed = [name for name in set(hashes) | set(expected) if hashes.get(name) != expected.get(name)]
    require(not changed, f"Changed inputs or outputs {changed}")
    mode = "saved comparisons" if args.compact else "archived posts and purchases"
    print(f"Verified {mode}, paired peaks, comfort and {len(hashes)} source/evidence digests.")
