"""Reconcile the two dashboard stories with the underlying project settlement ledgers."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.citywide_bilevel import block_ci

OUT = Path("build/gcp_review/extras")
TZ = "America/New_York"
OUT.mkdir(parents=True, exist_ok=True)


def table(path):
    return pd.read_parquet(path).set_index("timestamp_utc").sort_index()


def dashboard():
    data = Path("dashboard/data/today2026.js").read_text()
    state = json.loads(data.split("=", 1)[1].strip().rstrip(";"))
    purchases = table(
        "outputs/multizone_nyiso/stgat_dfl_johnsons_su_cvar/purchases.parquet"
    )
    purchases = purchases[
        (purchases.reference_purchase == "archived_combined") & (purchases.cap == 0.15)
    ]
    context = pd.read_parquet("data/forecast_upgrade/context.parquet")
    market = purchases.join(context, validate="one_to_one")
    dates = market.index.tz_convert(TZ).strftime("%Y-%m-%d")
    rows = []
    corrected = []
    for date, day in state["days"].items():
        m = market.loc[dates == date]
        assert len(m) == 24
        for col, code in [
            ("da_usd_mwh", "da_usd_mwh"),
            ("rt_usd_mwh", "rt_usd_mwh"),
            ("zone_load_mw", "load_mw"),
            ("purchase_mwh", "graph_buy_mw"),
        ]:
            np.testing.assert_allclose(m[col], day[code], atol=0.05001, rtol=0)
        delta = np.array(day["shift_shape"]) * day["max_city_cut_mw"]
        assert abs(delta.sum()) < 1e-6

        # Preserve the old demo's full absolute charge for the historical audit.
        # The corrected dashboard uses $1 per MWh moved, i.e. half this charge.
        def bill(q, change):
            return (
                q * m.da_usd_mwh
                + (m.zone_load_mw + change - q) * m.rt_usd_mwh
                + (q - m.baseline_mwh).abs()
            ).sum()

        base, policy = bill(m.baseline_mwh, 0), bill(m.purchase_mwh, 0)
        graph = base - policy
        da, rt = -delta @ m.da_usd_mwh, -delta @ m.rt_usd_mwh
        np.testing.assert_allclose(
            [graph, da],
            [day["archived_audit"]["double_fee_usd"], day["archived_audit"]["day_ahead_shift_usd"]],
            atol=0.51,
            rtol=0,
        )
        np.testing.assert_allclose(
            base - bill(m.purchase_mwh, delta), graph + rt, atol=1e-6, rtol=0
        )
        delta_q = m.purchase_mwh - m.baseline_mwh
        moved = delta_q.abs().sum() / 2
        np.testing.assert_allclose(delta_q.sum(), 0, atol=1e-7)
        net = delta_q @ (m.rt_usd_mwh - m.da_usd_mwh) - moved
        np.testing.assert_allclose([net, moved], [day["graph_saving_usd"], day["fee_usd"]],
                                   atol=1e-6, rtol=0)
        for share in (0, 0.00378, 0.10, 0.25, 0.50, 1.0):
            fixed_cost = (
                m.purchase_mwh * m.da_usd_mwh
                + (m.zone_load_mw + share * delta - m.purchase_mwh) * m.rt_usd_mwh
            ).sum() + moved
            np.testing.assert_allclose(
                base - fixed_cost, net + share * rt, atol=1e-6, rtol=0
            )
            corrected.append(
                dict(
                    date=date,
                    share=share,
                    fee_usd=moved,
                    graph_saving_usd=net,
                    shift_saving_usd=rt * share,
                    fixed_order_saving_usd=base - fixed_cost,
                    peak_cut_mw=m.zone_load_mw.max()
                    - (m.zone_load_mw + share * delta).max(),
                )
            )
            rows.append(
                dict(
                    date=date,
                    season=day["season"],
                    share=share,
                    graph_usd=graph,
                    shift_da_usd=da * share,
                    shift_rt_usd=rt * share,
                    current_dashboard_usd=day["archived_audit"]["double_fee_usd"]
                    + share * day["archived_audit"]["day_ahead_shift_usd"],
                    fixed_order_scenario_usd=graph + share * rt,
                    change_usd=share * (rt - da),
                    peak_cut_mw=m.zone_load_mw.max()
                    - (m.zone_load_mw + share * delta).max(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "demo_days.csv", index=False)
    pd.DataFrame(corrected).to_csv(OUT / "demo_settlement.csv", index=False)


def residential():
    h = table("outputs/thermal_bilevel/cooling/hourly.parquet")
    loads = h.pivot(columns="policy", values="load_kwh")
    p = table("outputs/citywide_bilevel/citywide_bilevel_hourly.parquet")
    t = table("outputs/physical_thermal/trajectories.parquet")
    t = t[
        (t.scenario == "citywide_summer_cooling_2r2c") & (t.policy == "deadband_flat")
    ]
    posts = table("outputs/thermal_bilevel/cooling/posts.parquet").query(
        "policy=='joint_ramp'"
    )
    assert len(t) == 4417 and t.index.equals(loads.index) and t.index.equals(p.index)
    np.testing.assert_allclose(
        loads.flat_deadband, t.portfolio_load_kw, atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(posts.q_kwh, p.quanto_purchase_kwh, atol=1e-6, rtol=0)
    dates = t.index.tz_convert(TZ).date

    def settle(q, load):
        hour = (q * t.da_usd_mwh + (load - q) * t.rt_usd_mwh) / 1000
        return hour.groupby(dates).sum()

    matched = pd.read_csv(OUT / "cooling_daily.csv", index_col=0, parse_dates=True)
    matched.index = matched.index.date
    base = settle(t.lag7_purchase_kwh, loads.flat_deadband)
    ridge = settle(p.ridge_weather_kwh, loads.flat_deadband)
    hedged = settle(posts.q_kwh, loads.flat_deadband)
    joint = settle(posts.q_kwh, loads.joint_ramp)
    np.testing.assert_allclose(
        hedged, matched.flat_deadband_cost_usd, atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(joint, matched.joint_ramp_cost_usd, atol=1e-6, rtol=0)
    steps = {
        "lag7_deadband": base,
        "weather_ridge_deadband": ridge,
        "quanto_deadband": hedged,
        "quanto_flat_mpc": matched.flat_mpc_cost_usd,
        "quanto_joint_ramp": joint,
    }
    rows = []
    prev = base
    for name, cost in steps.items():
        assert cost.index.equals(base.index)
        gain = prev - cost
        lo, hi = block_ci(gain)
        clo, chi = block_ci(base - cost)
        rows.append(
            dict(
                step=name,
                total_usd=cost.sum(),
                step_saving_usd=gain.sum(),
                cumulative_saving_usd=(base - cost).sum(),
                step_daily_low=lo,
                step_daily_high=hi,
                cumulative_daily_low=clo,
                cumulative_daily_high=chi,
            )
        )
        prev = cost
    pd.DataFrame(rows).to_csv(OUT / "matched_costs.csv", index=False)
    ref = pd.read_csv("outputs/physical_thermal/physical_2r2c_summary.csv")
    ref = ref.query("scenario=='citywide_summer_cooling_2r2c'").copy()
    ref["saved_vs_lag_deadband_usd"] = base.sum() - ref.weather_cost_usd
    ref["season_peak_cut_kw"] = loads.flat_deadband.max() - ref.max_peak_kw
    ref[
        [
            "policy",
            "weather_cost_usd",
            "saved_vs_lag_deadband_usd",
            "season_peak_cut_kw",
        ]
    ].to_csv(OUT / "separate_thermostat_study.csv", index=False)


def break_even():
    s = pd.read_csv("outputs/policy/summary.csv")
    frame = s[
        (s.forecast == "weather") & (s.response == "standard") & (s.allowance == 0.02)
    ]
    assert frame.policy.is_unique
    ref = frame.set_index("policy")
    flat = ref.loc["flat", "gross_usd"]
    bill = ref.loc["optimized"]
    pd.DataFrame(
        [
            dict(
                homes=100,
                flat_usd=flat,
                cap=1.02,
                max_revenue_usd=1.02 * flat,
                procurement_usd=bill.cost_usd,
                unavoidable_gap_usd=bill.cost_usd - 1.02 * flat,
                actual_deficit_usd=-bill.margin_usd,
                rebates_usd=bill.rebate_usd,
                break_even_uplift_pct=100 * (bill.cost_usd / flat - 1),
            )
        ]
    ).to_csv(OUT / "bill_ceiling.csv", index=False)


if __name__ == "__main__":
    break_even()
    residential()
    dashboard()
    print("All residential and selected grid day settlement checks passed.")
