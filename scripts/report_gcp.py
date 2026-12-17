"""Render report values from the fixed November extension and matched thermal replays."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/gcp_review"
HISTORY = "historical_2022_2026_10"
NOVEMBER = "fresh_2026_11"


def table(path, *keys):
    frame = pd.read_csv(OUT / (path + ".csv"))
    return frame.set_index(list(keys), verify_integrity=True) if keys else frame


def number(x, places=0):
    return f"{x:,.{places}f}".replace("-", r"\numminus{}")


def bounds(lo, hi, places=2):
    return f"[{number(lo, places)}, {number(hi, places)}]"


def market(values):
    scores = table("forecasts/scores", "period", "model", "reference")
    rows = []
    for period, n, title in [(HISTORY, 42359, "Jan 2022--Oct 2026"),
                             ("historical_2026_01_10", 7295, "Jan--Oct 2026"),
                             (NOVEMBER, 721, "Nov 2026")]:
        p7 = scores.loc[period, "operator_mw", "operator_mw"]
        two = scores.loc[period, "neural_combined", "operator_mw"]
        three = scores.loc[period, "blend", "neural_combined"]
        if not p7.hours == two.hours == three.hours == n:
            raise ValueError("Forecast period mismatch")
        np.testing.assert_allclose(two.mae_mw - three.mae_mw, three.gain_mw)
        rows.append(" & ".join([title, f"{p7.mae_mw:.2f}", f"{two.mae_mw:.2f}",
                                f"{three.mae_mw:.2f}", bounds(three.gain_lo, three.gain_hi)]) + r"\\")
    values["ForecastRows"] = "\n".join(rows)
    diag = table("checks/forecast_diagnostics", "span", "reference").loc[NOVEMBER, "neural_combined"]
    values["NovSaving"] = number(diag.saved)
    values["NovBest"] = number(diag.best_day_usd)

    claims = table("policy/summary", "anchor", "policy", "period")
    for arm, key in (("single5", "Single"), ("graph5", "Graph")):
        history = claims.loc["blend", arm, "historical"]
        nov = claims.loc["blend", arm, "2026-Nov"]
        if history.hours != 42359 or nov.hours != 721 or nov.net_saving >= 0:
            raise ValueError("Review the purchasing comparison against the two test periods")
        values[key + "Gain"] = number(history.net_saving / 1e6, 2)
        values[key + "Risk"] = number(history.incremental_cvar95)
        values[key + "Loss"] = number(-nov.net_saving)
    graph_nov = claims.loc["blend", "graph5", "2026-Nov"]
    if graph_nov.ci_hi >= 0:
        raise ValueError("Review the November graph loss interval")
    values["GraphLossLow"] = number(-graph_nov.ci_hi)
    values["GraphLossHigh"] = number(-graph_nov.ci_lo)
    paired = table("policy/paired", "anchor", "period").loc["blend", "historical"]
    values["Difference"] = bounds(-paired.ci_hi / 1e6, -paired.ci_lo / 1e6)
    all_in = claims.loc["blend", "single5", "historical"]
    values["AgainstOperator"] = number(all_in.total_vs_p7 / 1e6, 2)
    values["AgainstOperatorCI"] = bounds(all_in.p7_lo / 1e6, all_in.p7_hi / 1e6)
    price = table("sensitivity/zone_dfl_sensitivity", "year", "run").loc["2022_2026_pooled"]
    values["Original"] = number(price.at["original", "net_saving_usd"] / 1e6, 3)
    values["Revised"] = number(price.at["archive_2015", "net_saving_usd"] / 1e6, 3)


def residential(values):
    metered = table("extras/mfred_decomposition").iloc[0]
    values["MeterPremium"] = number(metered.blend_minus_neural_usd, 2)
    values["MeterCov"] = number(metered.covariance_usd, 2)
    values["Gap"] = number(table("extras/bill_ceiling").iloc[0].unavoidable_gap_usd, 2)
    components = table("extras/peak_components", "scenario", "component")
    arms = table("extras/thermal", "scenario", "arm")
    for scenario, key in (("cooling", "Original"), ("upgrade12", "Pump")):
        controller = components.loc[scenario, "controller"]
        price = components.loc[scenario, "dynamic_both"]
        total = components.loc[scenario, "total"]
        np.testing.assert_allclose(controller.mean_peak_cut_kw + price.mean_peak_cut_kw, total.mean_peak_cut_kw)
        values[key + "MPC"] = number(controller.mean_peak_cut_kw, 1)
        values[key + "Price"] = number(price.mean_peak_cut_kw, 1)
        values[key + "PriceCI"] = bounds(price.low_kw, price.high_kw, 1)
        values[key + "Saved"] = number(arms.at[(scenario, "joint_ramp"), "saving_vs_flat_mpc_usd"])
        folder = "thermal/" + scenario
        summary = table(folder + "/summary", "policy")
        metric = "rebound_including_midnight_kw_h"
        paired = table(folder + "/paired", "metric").loc[metric]
        original, candidate = summary.at["joint_ramp", metric], summary.at["midnight", metric]
        np.testing.assert_allclose(original - candidate, paired.reduction_vs_joint_ramp)
        values[key + "Base"] = number(original, 1)
        values[key + "New"] = number(candidate, 1)
        values[key + "Change"] = bounds(-paired.high95, -paired.low95, 1)
    winter = pd.read_csv(ROOT / "outputs/thermal_bilevel/winter_diagnostics.csv").set_index("policy")
    ramp = winter.loc["joint_ramp"]
    values["WinterBills"] = number(ramp.winter_bills_over_102pct)
    values["Preheat"] = number(ramp.cold_morning_hvac_delta_02_06_kw / 1000, 3)
    values["MorningCut"] = number(-ramp.cold_morning_hvac_delta_06_10_kw / 1000, 3)
    values["WinterCredit"] = number(arms.at[("upgrade12", "joint_ramp"), "seasonal_rebate_usd"], 2)


def main():
    values = {}
    market(values)
    residential(values)
    text = "".join(r"\newcommand{\gcp" + key + "}{" + value + "}\n" for key, value in values.items())
    (ROOT / "report/gcp-values.tex").write_text(text)


if __name__ == "__main__":
    main()
