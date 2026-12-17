"""Decompose the modeled response at fixed posts, purchases and weather.

The controller ignores wet-appliance loads. This makes it possible to cross
its saved hourly electricity trajectory with independent NumPy schedules.
The two deferral-only variants consume jobs only when they become available.
"""

import argparse
import numpy as np
import pandas as pd

from .inference import paired
from .market_clock import OUT, TZ
from .pricing import Behavior, STANDARD, schedule
from .simulate import load_scenarios
from .thermal_bilevel import meter_panel, operational_market
from .thermal_validation import score, independent, NAMES

DEST = OUT / "thermal"


def assembled(scenario, folder):
    posts, hours, bills = [
        pd.read_parquet(folder / (key + ".parquet")) for key in NAMES
    ]
    independent(posts, hours, bills)
    summary, daily = score(hours, bills)
    pd.testing.assert_frame_equal(
        summary, pd.read_csv(folder / "summary.csv"), rtol=0, atol=1e-6
    )
    pd.testing.assert_frame_equal(
        paired(daily, scenario), pd.read_csv(folder / "paired.csv"), rtol=0, atol=1e-6
    )
    reference = pd.read_csv(folder / "daily.csv", index_col=0, parse_dates=[0])
    pd.testing.assert_frame_equal(
        daily, reference, check_names=False, check_freq=False, rtol=0, atol=1e-7
    )
    wide = hours.pivot(index="timestamp_utc", columns="policy", values="load_kwh")
    hvac = hours.pivot(index="timestamp_utc", columns="policy", values="hvac_kwh")
    rates = posts.pivot(index="timestamp_utc", columns="policy", values="rate")
    orders = posts.pivot(index="timestamp_utc", columns="policy", values="q_kwh")
    if not orders.nunique(axis=1).eq(1).all():
        raise ValueError("Policy changed the locked purchase")
    verify_bills(bills, wide, rates)
    panel = meter_panel(scenario)
    part = load_scenarios(panel.homes.index, np.zeros(len(panel.homes), dtype=bool))[
        "standard"
    ][0]
    local = wide.index.tz_convert(TZ)
    dates = local.tz_localize(None).normalize()
    deferral = Behavior(delay_only=True)
    rows = []
    for day, idx in pd.Series(np.arange(len(local)), index=dates).groupby(level=0):
        take = slice(idx.iloc[0], idx.iloc[-1] + 1)
        price = rates.joint_ramp.iloc[take].to_numpy()
        b, w = panel.background[:, take] / 1000, panel.wet[:, take] / 1000
        table = {"none": b.sum(0)}
        rows_day = {}
        for key, behavior, reserved in (
            ("joint", STANDARD, False),
            ("delay", deferral, False),
            ("delay_fixed", deferral, True),
        ):
            load, moved, early, value = schedule(
                b,
                w,
                price,
                part,
                panel.room,
                behavior,
                details=True,
                reserve_both=reserved,
            )
            np.testing.assert_allclose(load.sum(1), b.sum(1), atol=1e-9, rtol=0)
            if behavior.delay_only and (early or (load - b).cumsum(1).max() > 1e-9):
                raise ValueError("Used a job before arrival")
            if reserved and (value > rows_day["joint"][2] + 1e-8):
                raise ValueError("Removing arcs improved a minimum-cost solution")
            table[key] = load.sum(0)
            rows_day[key] = (moved.sum(), early, value)
        out = pd.DataFrame(index=wide.index[take])
        out["flat"] = wide.flat_control.iloc[take]
        out["deadband"] = wide.flat_deadband.iloc[take]
        out["wet"] = table["joint"] + hvac.flat_control.iloc[take]
        out["hvac"] = table["none"] + hvac.joint_ramp.iloc[take]
        for key in rows_day:
            out[key] = table[key] + hvac.joint_ramp.iloc[take]
            out[key + "_moved"], out[key + "_early"], out[key + "_value"] = rows_day[
                key
            ]
        np.testing.assert_allclose(
            out.flat, table["none"] + hvac.flat_control.iloc[take], atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(
            out.joint, wide.joint_ramp.iloc[take], atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(
            out.wet + out.hvac - out.flat, out.joint, atol=1e-7, rtol=0
        )
        rows.append(out)
    return pd.concat(rows), orders.joint_ramp, bills


def verify_bills(bills, wide, rates):
    months = wide.index.tz_convert(TZ).month
    for policy in wide:
        actual = bills[bills.policy == policy].set_index("household_id")
        cols = [f"gross_2018_{m:02d}_usd" for m in range(7, 13)]
        np.testing.assert_allclose(
            actual[cols].sum(),
            (wide[policy] * rates[policy]).groupby(months).sum(),
            atol=1e-6,
            rtol=0,
        )
        # The legacy per-home net field is seasonal. The primary validation
        # summary recomputes net from monthly rebates. Verify both explicitly.
        seasonal = np.maximum(actual.gross_usd - 1.02 * actual.flat_usd, 0)
        np.testing.assert_allclose(
            seasonal, actual.seasonal_rebate_usd, atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(
            actual.gross_usd - seasonal,
            actual.net_usd,
            atol=1e-8,
            rtol=0,
        )


def finances(bills, folder):
    totals = bills.groupby("policy")[
        ["gross_usd", "monthly_rebates_usd", "seasonal_rebate_usd"]
    ].sum()
    summary = pd.read_csv(folder / "summary.csv", index_col="policy").loc[totals.index]
    totals["cost_usd"] = summary.cost_usd
    totals["monthly_net_usd"] = totals.gross_usd - totals.monthly_rebates_usd
    totals["seasonal_net_usd"] = totals.gross_usd - totals.seasonal_rebate_usd
    totals["monthly_margin_usd"] = totals.monthly_net_usd - totals.cost_usd
    totals["seasonal_margin_usd"] = totals.seasonal_net_usd - totals.cost_usd
    np.testing.assert_allclose(
        totals.monthly_net_usd, summary.net_usd, atol=1e-7, rtol=0
    )
    np.testing.assert_allclose(
        totals.seasonal_net_usd,
        bills.groupby("policy").net_usd.sum(),
        atol=1e-7,
        rtol=0,
    )
    return totals.reset_index()


def incidence(bills):
    """Compare the deadband reference with the price-matched flat controller."""
    cols = [f"gross_2018_{m:02d}_usd" for m in range(7, 13)]
    gross = (
        bills[bills.policy == "joint_ramp"].set_index("household_id")[cols].sort_index()
    )
    rows = []
    for anchor in ["flat_deadband", "flat_control"]:
        base = (
            bills[bills.policy == anchor].set_index("household_id")[cols].sort_index()
        )
        pd.testing.assert_index_equal(gross.index, base.index)
        for allowance in (0, 0.02):
            rebate = (gross - (1 + allowance) * base).clip(lower=0)
            net = gross - rebate
            if ((net - (1 + allowance) * base) > 1e-8).any().any():
                raise ValueError("Monthly cap breached")
            change = (net - base).sum(axis=1)
            rows.append(
                dict(
                    reference=anchor,
                    allowance=allowance,
                    credited_months=(rebate > 1e-8).sum().sum(),
                    credited_homes=(rebate.max(axis=1) > 1e-8).sum(),
                    households=len(gross),
                    rebate_usd=rebate.sum().sum(),
                    net_usd=net.sum().sum(),
                    net_gain_homes=(change < -1e-8).sum(),
                    net_loss_homes=(change > 1e-8).sum(),
                    net_change_p05=change.quantile(0.05),
                    net_change_median=change.median(),
                    net_change_p95=change.quantile(0.95),
                )
            )
    return pd.DataFrame(rows)


def analyze(scenario, folder):
    table, q, bills = assembled(scenario, folder)
    local = table.index.tz_convert(TZ).tz_localize(None)
    dates = local.normalize()
    market = operational_market().loc[table.index]
    system = pd.read_parquet(OUT / "market_hours.parquet")
    coincident = [system[c].idxmax() for c in ("nyca_mw", "zone_j_mw")]
    spread = market.rt_usd_mwh / 1000
    results = []
    keys = ["deadband", "flat", "wet", "hvac", "joint", "delay", "delay_fixed"]
    peak = table[keys].groupby(dates).max()
    contrasts = pd.DataFrame(index=peak.index)
    for key in keys:
        delta = table.flat - table[key]
        savings = delta * spread
        effect = peak.flat - peak[key]
        cost = (
            table[key] * market.rt_usd_mwh + q * (market.da_usd_mwh - market.rt_usd_mwh)
        ) / 1000
        if key not in ("flat", "deadband"):
            contrasts[key + "_kw"] = effect
            contrasts[key + "_usd"] = savings.groupby(dates).sum()
        wet = "joint" if key == "wet" else key
        agg = [
            table[wet + "_" + c].groupby(dates).first().sum()
            if wet in ("joint", "delay", "delay_fixed")
            else 0.0
            for c in ("moved", "early", "value")
        ]
        results.append(
            dict(
                response=key,
                mean_daily_kw=peak[key].mean(),
                cut_kw=effect.mean(),
                peak_kw=peak[key].max(),
                worse_peak_days=(effect < -1e-8).sum(),
                nyca_kw=delta.loc[coincident[0]],
                zone_j_kw=delta.loc[coincident[1]],
                shifted_kwh=agg[0],
                early_kwh=agg[1],
                wet_utility_gain_usd=agg[2],
                cost_usd=cost.sum(),
                saving_usd=savings.sum(),
                kwh=table[key].sum(),
                max_increase_kw=(-delta).max(),
                max_drop_kw=delta.max(),
            )
        )
    contrasts["interaction_kw"] = (
        contrasts.joint_kw - contrasts.hvac_kw - contrasts.wet_kw
    )
    np.testing.assert_allclose(
        contrasts.joint_usd, contrasts.hvac_usd + contrasts.wet_usd, atol=1e-7, rtol=0
    )
    return {
        "responses": pd.DataFrame(results),
        "response_intervals": paired(contrasts, scenario),
        "incidence": incidence(bills),
        "finances": finances(bills, folder),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for scenario in ("cooling", "upgrade12"):
        folder = DEST / scenario
        for name, frame in analyze(scenario, folder).items():
            path = folder / (name + ".csv")
            if args.write:
                frame.to_csv(path, index=False)
            pd.testing.assert_frame_equal(
                pd.read_csv(path), frame, atol=1e-7, rtol=1e-10
            )
            if name == "responses":
                print(scenario)
                print(
                    frame[
                        [
                            "response",
                            "cut_kw",
                            "nyca_kw",
                            "zone_j_kw",
                            "shifted_kwh",
                            "early_kwh",
                            "saving_usd",
                        ]
                    ].to_string(index=False)
                )


if __name__ == "__main__":
    main()
