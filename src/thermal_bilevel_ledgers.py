"""Check the physical and financial ledgers against the independent NumPy household LP."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .ingest import ROOT, TZ
from .physical_thermal_mpc import BAND, operational_market
from .pricing import protected_bill, schedule, settlement
from .simulate import load_scenarios
from .thermal_bilevel import OUT, POLICIES, TEST, meter_panel


def check(scenario, output, *, smoke=False):
    path = output / scenario
    market = operational_market().loc[lambda x: x.index >= TEST]
    if smoke:
        market = market.iloc[:48]
    local = market.index.tz_convert(TZ)
    days = market.groupby(local.date, sort=False).indices
    panel = meter_panel(scenario)
    participants, _ = load_scenarios(panel.homes.index, np.zeros(len(panel.homes), dtype=bool))["standard"]
    flat_rate = json.loads((ROOT / "outputs/tariff_contest/choice.json").read_text())["test_flat"]
    posts = pd.read_parquet(path / "posts.parquet")
    hourly = pd.read_parquet(path / "hourly.parquet")
    bills = pd.read_parquet(path / "bills.parquet")
    for table in (posts, hourly, bills):
        assert table.scenario.eq(scenario).all() and set(table.policy) == set(POLICIES)
    months = [f"gross_2018_{m:02d}_usd" for m in range(7, 13)]
    flat = bills.loc[bills.policy == "flat_deadband"].set_index("household_id").reindex(panel.homes.index)
    assert np.isfinite(flat[months]).all(axis=None)
    largest_error = 0.
    for policy in POLICIES:
        tariff = posts.loc[posts.policy == policy].set_index("timestamp_utc")
        flux = hourly.loc[hourly.policy == policy].set_index("timestamp_utc")
        for frame in (tariff, flux):
            pd.testing.assert_index_equal(frame.index, market.index, check_names=False, exact=False)
        cash = bills.loc[bills.policy == policy].set_index("household_id")
        pd.testing.assert_index_equal(cash.index, panel.homes.index, check_names=False, exact=False)
        for field, reference in (("purchase_locked_utc", "decision_utc"),
                                 ("weather_released_utc", "assumed_available_utc"),
                                 ("da_released_utc", "da_available_by_utc"), ("posted_utc", "posted_utc")):
            np.testing.assert_array_equal(tariff[field], market[reference])
        assert (tariff.weather_released_utc < tariff.purchase_locked_utc).all()
        assert (tariff.da_released_utc < tariff.posted_utc).all()
        assert (tariff.posted_utc < tariff.index).all()
        np.testing.assert_array_equal(tariff.forecast_c, market.forecast_temp_c)
        np.testing.assert_array_equal(flux.actual_outdoor_c, market.temp_c)
        assert tariff.rate.between(.35 * flat_rate - 1e-12, 2.25 * flat_rate + 1e-12).all()
        if policy == "flat_deadband":
            np.testing.assert_array_equal(tariff.rate, np.full(len(tariff), flat_rate))
        if policy in ("joint", "joint_ramp"):
            np.testing.assert_allclose(tariff.forecast_revenue_usd, tariff.target_usd, rtol=0, atol=1e-6)
        for node in ("air", "mass"):
            start = flux[f"{node}_start_sum"].to_numpy()
            end = flux[f"{node}_end_sum"].to_numpy()
            assert start[0] == 0.
            np.testing.assert_allclose(start[1:], end[:-1], rtol=0., atol=1e-7)
        assert (flux[["max_robust_c", "max_interior_c"]] <= BAND + 1e-10).all(axis=None)

        gross = cash[months].to_numpy()
        net, rebates = protected_bill(gross, flat[months].to_numpy(), .02)
        np.testing.assert_allclose(net + rebates, gross, rtol=0, atol=1e-9)
        np.testing.assert_allclose(cash.monthly_rebates_usd, rebates.sum(1), rtol=0, atol=1e-9)
        net, rebates = protected_bill(gross.sum(1), flat[months].sum(axis=1).to_numpy(), .02)
        for observed, expected in ((cash.net_usd, net), (cash.seasonal_rebate_usd, rebates),
                                   (cash.gross_usd, gross.sum(1)), (cash.flat_usd, flat[months].sum(axis=1))):
            np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-9)
        for month, pair in (tariff.rate * flux.load_kwh).groupby(local.month):
            np.testing.assert_allclose(pair.sum(), gross[:, month - 7].sum(), rtol=0, atol=1e-6)
        expected_cost = settlement(tariff.q_kwh, flux.load_kwh, market.da_usd_mwh / 1000, market.rt_usd_mwh / 1000)
        np.testing.assert_allclose(flux.wholesale_usd, expected_cost, rtol=0, atol=1e-9)

        for positions in days.values():
            span = slice(positions[0], positions[-1] + 1)
            background = panel.background[:, span] / 1000.
            wet = panel.wet[:, span] / 1000.
            delivered, outbound = schedule(background, wet, tariff.rate.iloc[span].to_numpy(),
                                           participants, panel.room)
            np.testing.assert_allclose(delivered.sum(1), background.sum(1), rtol=0., atol=1e-9)
            for actual, oracle in ((flux.wet_shifted_kwh.iloc[span], outbound.sum(0)),
                                   (flux.load_kwh.iloc[span] - flux.hvac_kwh.iloc[span], delivered.sum(0))):
                largest_error = max(largest_error, float(np.max(np.abs(actual - oracle))))
                np.testing.assert_allclose(actual, oracle, rtol=0, atol=1e-6)
    print(f"{scenario}: {len(POLICIES)} policies, {len(market):,} hours, {len(flat):,} homes. "
          f"Max independent NumPy LP difference {largest_error:.3g} kWh. Verified both bill caps, "
          "monthly payments, wholesale settlement, clocks, continuous state carry and comfort.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=("cooling", "upgrade12"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    check(args.scenario, args.output, smoke=args.smoke)


if __name__ == "__main__":
    main()
