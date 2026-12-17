"""Build compact CPU replay inputs from validated purchase, tariff, and device ledgers."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from prepare import HERE, ROOT, digest, require

sys.path.insert(0, str(ROOT))

from src.pricing import Behavior, schedule
from src.simulate import load_scenarios
from src.ingest import HOURS, TZ
from src.citywide_inputs import TEST

INPUTS = ROOT / "data/thermal/bilevel"

VALID = ROOT / "outputs/validation/thermal"
SCENARIOS = ("cooling", "upgrade12")
DATES = HOURS[HOURS >= TEST]


def load_equipment():
    receipt = json.loads((HERE / "equipment.json").read_text())
    require(
        digest(HERE / "equipment.parquet") == receipt["equipment_sha256"], "Equipment digest mismatch"
    )
    x = pd.read_parquet(HERE / "equipment.parquet")
    require(len(x) == 12854 and x.index.is_unique, "Wrong equipment panel")
    return x


def cohorts(scenario, x, equipped):
    eligible = x[f"{scenario}_eligible"].to_numpy(dtype=bool)
    require((~eligible | equipped).all(), "Ineligible unit in the active group")
    common = x.common_unshared.to_numpy(dtype=bool)
    full = x.original_full.to_numpy(dtype=bool)
    return dict(
        original=equipped,
        eligible=eligible,
        common=common,
        full=eligible & full,
        common_full=common & full,
    )


def reference(scenario, name):
    return pd.read_parquet(VALID / scenario / (name + ".parquet"))


def inputs(scenario, out: Path):
    from src.thermal_bilevel import meter_panel, operational_market
    from src.thermal_validation import independent

    other = SCENARIOS[1 - SCENARIOS.index(scenario)]
    x = load_equipment()
    posts, hourly, bills = [reference(scenario, name) for name in ("posts", "hourly", "bills")]
    independent(posts, hourly, bills)
    market = operational_market().loc[DATES].copy()
    for s, key in [(scenario, "own"), (other, "cross")]:
        review = reference(s, "posts")
        for policy, label in (("joint_ramp", key), ("flat_control", "flat")):
            ledger = review.loc[review.policy.eq(policy)].set_index("timestamp_utc").sort_index()
            pd.testing.assert_index_equal(ledger.index, DATES)
            for col, saved in [
                ("decision_utc", "purchase_locked_utc"),
                ("assumed_available_utc", "weather_released_utc"),
                ("da_available_by_utc", "da_released_utc"),
                ("posted_utc", "posted_utc"),
            ]:
                require((ledger[saved] == market[col]).all(), f"Different clocks for {s}")
            np.testing.assert_allclose(ledger.forecast_c, market.forecast_temp_c, atol=1e-10, rtol=0)
            if label == "flat" and "flat" in market:
                np.testing.assert_array_equal(market.flat, ledger.rate)
            market[label] = ledger.rate
            if key == "own":
                market["order"] = ledger.q_kwh
    market = market[
        ["forecast_temp_c", "temp_c", "da_usd_mwh", "rt_usd_mwh", "order", "flat", "own", "cross"]
    ]
    require(len(market) == 4417 and market.flat.nunique() == 1, "Price coverage failed")
    require(market[["own", "cross"]].gt(0).all().all(), "Non-positive rates")
    print(scenario, "loading and validating devices", flush=True)
    panel = meter_panel(scenario)
    pd.testing.assert_index_equal(panel.homes.index, x.index)
    pd.testing.assert_index_equal(panel.thermal.index, x.index)
    thermal = panel.thermal.copy()
    require(
        thermal.equipped.sum() == (11259 if scenario == "cooling" else 12854), "Changed equipment count"
    )
    masks = cohorts(scenario, x, thermal.equipped.to_numpy(dtype=bool))
    with np.load(INPUTS / (scenario + ".npz"), allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["household_id"], x.index)
        hvac = saved["hvac_wh"][:, -len(market) :]
    require((hvac[~masks["original"]] == 0).all(), "Double counted excluded HVAC")
    for label, use in masks.items():
        market[f"restore_{label}"] = hvac[~use].sum(axis=0) / 1000
    market["background"] = panel.background.sum(axis=0) / 1000
    np.testing.assert_allclose(
        market.background + hvac.sum(axis=0) / 1000, panel.gross[-len(market) :], atol=1e-9, rtol=0
    )
    del hvac
    part = load_scenarios(x.index, np.zeros(len(x), dtype=bool))["standard"][0]
    for key in ("own", "cross"):
        changes = []
        for _, pos in market.groupby(market.index.tz_convert(TZ).date).indices.items():
            idx = slice(pos[0], pos[-1] + 1)
            b, w = panel.background[:, idx] / 1000, panel.wet[:, idx] / 1000
            delivered, moved, early, _ = schedule(
                b,
                w,
                market[key].iloc[idx].to_numpy(),
                part,
                panel.room,
                Behavior(delay_only=True),
                reserve_both=True,
                details=True,
            )
            np.testing.assert_allclose(delivered.sum(1), b.sum(1), atol=1e-8, rtol=0)
            require(early == 0 and (delivered - b).cumsum(1).max() < 1e-8, "Premature release")
            changes.append(np.c_[(delivered - b).sum(0), moved.sum(0)])
        delta = np.concatenate(changes)
        market[f"delay_{key}"] = delta[:, 0]
        market[f"moved_{key}"] = delta[:, 1]
    joint = hourly.loc[hourly.policy.eq("joint_ramp")].set_index("timestamp_utc").loc[DATES]
    market["advance_own"] = joint.load_kwh - joint.hvac_kwh - market.background
    require(abs(market.advance_own.sum()) < 1e-6, "Nonconserving issued wet schedule")
    out.mkdir(exist_ok=True, parents=True)
    market.to_parquet(out / "signals.parquet", compression="zstd")
    thermal.to_parquet(out / "thermal.parquet", compression="zstd")
    print(scenario, "staged", {k: int(v.sum()) for k, v in masks.items()}, flush=True)


if __name__ == "__main__":
    for scenario in SCENARIOS:
        inputs(scenario, HERE / "cache" / scenario)
