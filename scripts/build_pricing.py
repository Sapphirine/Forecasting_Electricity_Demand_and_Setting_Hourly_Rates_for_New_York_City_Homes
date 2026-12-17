"""Build the pricing demo with the same order, rate and invoice ledgers as the report."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "outputs/validation"
NY = "America/New_York"


def roster(n, increments):
    folder = VAL / "nested" / str(n)
    orders = pd.read_parquet(folder / "orders.parquet").set_index("timestamp_utc")
    ledger = pd.read_parquet(folder / "hourly.parquet")
    flat = ledger.query("policy=='flat'").set_index("timestamp_utc")
    day = orders.index.tz_convert(NY).strftime("%Y-%m-%d")
    spread = flat.rt_usd_mwh - flat.da_usd_mwh
    effects = pd.read_csv(folder / "effects.csv").set_index("pair")
    intervals = (
        pd.read_csv(folder / "intervals.csv")
        .query("block_days==28")
        .set_index("contrast")
    )
    components = pd.read_csv(folder / "daily.csv", index_col="date")
    purchase = {}
    for pair, old, new, kind in (
        ("HW", "no_weather_kwh", "weather_kwh", "original"),
        ("PF", "same_past", "same_issued", "matched"),
    ):
        first, last = orders[old] / 1000, orders[new] / 1000
        daily = components.filter(like=pair + "_").copy()
        daily.columns = daily.columns.str.removeprefix(pair + "_").str.removesuffix(
            "_usd"
        )
        switches = np.floor(last + 0.5) - np.floor(first + 0.5)
        daily["whole"] = (spread * switches).groupby(day).sum()
        daily["switched_hours"] = switches.ne(0).groupby(day).sum()
        daily["first_error"] = (
            (orders[old] - orders.actual_kwh).abs().groupby(day).mean()
        )
        daily["last_error"] = (
            (orders[new] - orders.actual_kwh).abs().groupby(day).mean()
        )
        np.testing.assert_allclose(
            daily.purchase,
            ((last - first) * spread).groupby(day).sum(),
            atol=1e-7,
            rtol=0,
        )
        check = increments.loc[n, kind]
        np.testing.assert_allclose(
            daily.whole.sum(), check.standalone_usd, atol=1e-7, rtol=0
        )
        cols = [
            "purchase",
            "response",
            "whole",
            "switched_hours",
            "first_error",
            "last_error",
        ]
        cells = flat.loc[:, "settlement_usd"].sum()
        grid = (
            ledger[ledger.policy.isin([a + b for a in pair for b in pair])]
            .groupby("policy")
            .settlement_usd.sum()
        )
        np.testing.assert_allclose(
            grid.loc[pair[0] * 2] - grid.loc[pair[1] * 2],
            daily.combined.sum(),
            atol=1e-7,
            rtol=0,
        )
        purchase[pair] = dict(
            grid=grid.to_dict(),
            order=check.standalone_usd,
            hours=int(check.switched_hours),
            effects=effects.loc[pair].to_dict(),
            daily=daily[cols].round(9).values.tolist(),
            interval=(
                intervals.loc[pair + "_purchase_usd", ["lo", "hi"]] * 184
            ).tolist(),
        )
    summary = pd.read_csv(folder / "rates/summary.csv").set_index("policy")
    caps = pd.read_csv(folder / "rates/caps.csv")
    risk = (
        pd.read_csv(folder / "recovery.csv")
        .query(
            "period=='season' and reference=='development' and order=='W' and allowance==0.02"
        )
        .set_index("scope")
    )
    metrics = [
        "saving_usd",
        "average_cut_kw",
        "worse_days",
        "shifted_kwh",
        "nyca_annual_kw",
        "nyc_annual_kw",
        "nyca_top100_kw",
        "nyc_top100_kw",
        "peak_kw",
        "expected_saving_usd",
    ]
    budgets = {}
    for name, group in caps.groupby("policy"):
        budgets[name] = {
            str(int(k * 100)) if np.isfinite(k) else "none": row
            for k, row in group.set_index("allowance")[
                [
                    "net_usd",
                    "margin_usd",
                    "rebate_usd",
                    "paying_more",
                    "paying_less",
                    "credited",
                    "p95_usd",
                    "savings_from_shift_usd",
                ]
            ]
            .to_dict("index")
            .items()
        }
    incentives = pd.read_csv(folder / "rates/incentives.csv")
    metrics_by_rule = [
        "shifted_kwh",
        "average_cut_kw",
        "saving_usd",
        "net_gain_usd",
        "worse_than_passive",
    ]
    for (policy, a), outcomes in incentives.groupby(["policy", "allowance"]):
        if sorted(outcomes.rule) != ["full_month", "gross", "to_date"]:
            raise ValueError("Missing household response rule")
        key = str(round(100 * a)) if np.isfinite(a) else "none"
        choices = outcomes.set_index("rule")[metrics_by_rule]
        np.testing.assert_allclose(
            choices.loc["gross", metrics_by_rule[:3]],
            summary.loc[policy, metrics_by_rule[:3]],
            atol=1e-7,
            rtol=0,
        )
        budgets[policy][key]["incentives"] = choices.round(9).to_dict("index")
    recovery = pd.read_csv(folder / "rates/recovery_prices.csv")
    months = pd.read_csv(folder / "rates/recovery_months.csv")
    for r in recovery.itertuples():
        key = str(round(100 * r.allowance)) if np.isfinite(r.allowance) else "none"
        account = budgets[r.policy][key]
        monthly = months[
            (months.policy == r.policy) & (months.allowance == r.allowance)
        ].sort_values("month")
        if monthly.month.tolist() != [f"2018-{month:02d}" for month in range(7, 13)]:
            raise ValueError("Incomplete sequence of monthly supplier accounts")
        np.testing.assert_allclose(
            [r.actual_margin_usd, r.old_reference_cents],
            [account["margin_usd"], 100 * flat.flat_usd_kwh.iloc[0]],
            atol=1e-7,
            rtol=0,
        )
        account["recovery"] = {
            "needed": r.funded_reference_cents,
            "prior": r.prior_reference_cents,
            "rise": r.adder_cents,
            "months": {
                k: monthly[k + "_margin_usd"].round(8).tolist()
                for k in ("reset", "actual", "prior", "fixed")
            },
            "above": {
                k: int(monthly[k + "_above"].sum())
                for k in ("reset", "actual", "prior", "fixed")
            },
        }
    weights = pd.read_csv(folder / "balanced/summary.csv").set_index("policy")
    selected = weights[weights.index.str.startswith("balanced_")].copy()
    selected["weight"] = selected.index.str.removeprefix("balanced_").astype(float)
    keys = [
        "weight",
        "average_cut_kw",
        "worse_days",
        "saving_usd",
        "net_usd",
        "shifted_kwh",
    ]
    np.testing.assert_allclose(cells, summary.at["flat", "cost_usd"], atol=1e-7, rtol=0)
    return dict(
        dates=components.index.tolist(),
        purchase=purchase,
        rates=summary[metrics].round(9).to_dict("index"),
        budgets=budgets,
        frontier=selected.sort_values("weight")[keys].to_dict("records"),
        ceiling=risk.at["any_hour", "max_margin_usd"],
        ceiling_gain=risk.at["any_hour", "max_saving_usd"],
        minimum_rate=risk.at["any_hour", "necessary_flat_usd_kwh"],
        flat=flat.flat_usd_kwh.iloc[0],
        flat_cost=cells,
    )


def thermal():
    data = {}
    for scenario in ("cooling", "upgrade12"):
        path = VAL / "thermal" / scenario
        summary = pd.read_csv(path / "summary.csv").set_index("policy")
        money = pd.read_csv(path / "finances.csv").set_index("policy")
        ci = (
            pd.read_csv(path / "paired.csv")
            .query("block_days==28 and contrast=='price_kw'")
            .iloc[0]
        )
        base, control, joint = (
            summary.at[k, "mean_peak_kw"]
            for k in ("flat_deadband", "flat_control", "joint_ramp")
        )
        response = pd.read_csv(path / "responses.csv").set_index("response")
        np.testing.assert_allclose(
            control - joint, response.at["joint", "cut_kw"], atol=1e-7, rtol=0
        )
        stress = pd.read_csv(path / "fitted_stress.csv").set_index("policy")
        data[scenario] = dict(
            controller=base - control,
            dynamic_both=control - joint,
            total=base - joint,
            lo=ci.lo,
            hi=ci.hi,
            nyca=response.at["joint", "nyca_kw"],
            worse=int(response.at["joint", "worse_peak_days"]),
            stress=int(stress.at["flat_control", "over_band_hours"]),
            accounts=money.join(summary[["mean_peak_kw"]])[
                [
                    "mean_peak_kw",
                    "cost_usd",
                    "monthly_margin_usd",
                    "monthly_rebates_usd",
                ]
            ].to_dict("index"),
        )
    return data


def build():
    increments = pd.read_csv(VAL / "bid_increments.csv").set_index(["homes", "pair"])
    data = {str(n): roster(n, increments) for n in (100, 1000, 12854)}
    data["thermal"] = thermal()
    data["operator"] = (
        pd.read_csv(VAL / "operator_scores.csv")
        .pivot(index="window", columns="method", values="mae_mw")
        .to_dict("index")
    )
    text = json.dumps(data, allow_nan=False, separators=(",", ":"))
    (ROOT / "dashboard/data/pricing.js").write_text(
        "window.NYC_PRICING=" + text + ";\n"
    )
    print(
        "Built three rosters, exact daily purchase contrasts, posted rates and thermal controls."
    )


if __name__ == "__main__":
    build()
