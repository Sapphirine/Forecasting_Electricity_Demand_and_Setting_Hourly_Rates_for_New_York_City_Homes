"""Render the report's cross-study figure and bill comparison from scored output tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
REPORT = ROOT / "report"


SCENARIOS = {"cooling": "Original equipment", "upgrade12": "Upgrade 12"}
TARIFFS = {"flat_deadband": "Flat deadband", "wet_only_intra_day": "Wet-only price",
           "joint": "Joint price", "joint_ramp": "Joint price + ramp penalty"}


def joint_summary():
    rows = pd.concat([pd.read_csv(OUT / "thermal_bilevel" / name / "summary.csv")
                      for name in SCENARIOS]).set_index(["scenario", "policy"], verify_integrity=True)
    expected = pd.MultiIndex.from_product([SCENARIOS, TARIFFS], names=rows.index.names)
    rows = rows.loc[expected]
    if not ((rows.homes == 12854) & (rows.hours == 4417)).all():
        raise ValueError("The report needs both full 12,854-home, 184-day thermal studies.")
    return rows


def draw(joint):
    scaling = pd.read_csv(OUT / "mfred_hierarchy/scaling.csv").sort_values("apartments")
    tariffs = pd.read_csv(OUT / "tariff_economics/cluster_tariffs.csv").sort_values("k")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.05), layout="constrained",
                             gridspec_kw={"width_ratios": [1.12, 1, 1.05]})
    ax = axes[0]
    for arm, color, marker, label in [("history", "#677582", "s", "History"),
                                      ("weather", "#006d77", "o", "Issued weather")]:
        name = arm + "_hourly_nmae_pct"
        ax.plot(scaling.apartments, scaling[name], label=label, color=color, marker=marker, ms=3)
        ax.fill_between(scaling.apartments, scaling[name + "_lo95"], scaling[name + "_hi95"],
                        color=color, alpha=.12, lw=0)
    ax.set_xscale("log")
    ax.set_xticks([15, 60, 195, 390], ["15", "60", "195", "390"])
    ax.minorticks_off()
    ax.set(xlabel="Apartments", ylabel="Hourly normalized MAE (%)")
    ax.set_title("(a) Manhattan meters", loc="left", weight="bold")
    ax.legend(frameon=False, fontsize=6.5)
    ax = axes[1]
    groups = tariffs[tariffs.k > 1]
    col = "mean_secondary_rebound_ramp_kw_per_h_vs_uniform"
    ax.axvline(0, color=".45", ls=":", lw=1)
    ax.errorbar(groups[col], groups.k.astype(str), xerr=[groups[col] - groups[col + "_lo95"],
                groups[col + "_hi95"] - groups[col]], fmt="o", capsize=3, ms=3, color="#925118")
    ax.set(xlabel="Ramp change vs. one group (kW/h)", ylabel="Tariff groups")
    ax.set_title("(b) Off-peak rebound", loc="left", weight="bold")
    ax.set_ylim(-.55, 2.55)
    ax = axes[2]
    policies = ["wet_only_intra_day", "joint", "joint_ramp"]
    positions = np.arange(len(policies))
    ax.axhline(0, color=".45", ls=":", lw=1)
    for scenario, shift, color, marker in [("cooling", -.10, "#006d77", "o"),
                                           ("upgrade12", .10, "#925118", "s")]:
        group = joint.loc[scenario].loc[policies]
        cut = group.daily_peak_cut_kw
        ax.errorbar(positions + shift, cut, yerr=[cut - group.ci_low_kw, group.ci_high_kw - cut],
                    fmt=marker, capsize=2, ms=3, color=color, label=SCENARIOS[scenario])
    ax.set_xticks(positions, ["Wet only", "Joint", "Joint + ramp"])
    ax.set(xlim=(-.55, 2.55), ylabel="Mean daily peak cut (kW)")
    ax.set_title("(c) Thermal and wet loads", loc="left", weight="bold")
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(REPORT / "figures/problem-matched-comparisons.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def contracts_table():
    arms = pd.read_csv(OUT / "tariff_economics/protection_contracts.csv").query(
        "k == 1 and cohort == 'citywide'").set_index(["contract", "enrollment"])
    rows = []
    for key, label in [("unprotected", "Unprotected"), ("monthly_cap_2pct", "Monthly cap"),
                       ("seasonal_cap_2pct", "Seasonal cap"), ("borenstein_twopart_hedged", "Baseline hedge")]:
        universal = arms.loc[key, "opt_out_universal"]
        chosen = arms.loc[key, "opt_in_adverse_selection"]
        bills = f"{abs(universal.net_bill_change_usd):,.0f}"
        if universal.net_bill_change_usd < 0:
            bills = r"\numminus{}" + bills
        rows.append(f"{label} & {bills} & {chosen.enrolled_homes:,.0f} & "
                    f"{chosen.adverse_selection_margin_erosion_usd:,.0f}" + r"\\")
    (REPORT / "contract-rows.tex").write_text(r"\newcommand{\contractrows}{" + "\n".join(rows) + "}\n")


def systems_values():
    path = OUT / "gpu_benchmark/gcp_cloud/cloud_engine_summary.csv"
    a100 = OUT / "gpu_benchmark/a100/summary.csv"
    values = {}
    if path.is_file():
        cloud = pd.read_csv(path).query("homes == 250000 and query == 'all_months'").set_index("phase")
        values.update(BqSeconds=f"{cloud.at['uncached', 'seconds']:.3f}",
                      BqCacheSeconds=f"{cloud.at['bi_repeat', 'seconds']:.3f}",
                      SparkGcsSeconds=f"{cloud.at['gcs', 'seconds']:.2f}",
                      SparkHdfsSeconds=f"{cloud.at['hdfs', 'seconds']:.2f}",
                      BqCost=f"{cloud.at['uncached', 'cost_usd']:.3f}",
                      SparkCost=f"{cloud.at['gcs', 'cost_usd']:.3f}")
    if a100.is_file():
        gpu = pd.read_csv(a100).query("engine == 'cuda_tensor_engine'")
        annual = gpu.query("homes == 250000 and query == 'all_months'").iloc[0]
        tariffs = gpu.query("homes == 12854 and query == 'daily_tariff_grid'").iloc[0]
        values.update(AHundredSeconds=f"{annual.warm_seconds:.2f}",
                      AHundredTariffs=f"{tariffs.schedules_per_second/1e6:.1f}",
                      AHundredBatch=f"{int(tariffs.household_batch):,}")
    (REPORT / "systems-values.tex").write_text("".join(
        r"\newcommand{\system" + key + "}{" + value + "}\n" for key, value in values.items()
    ))


def winter_outcomes():
    folder = OUT / "thermal_bilevel/upgrade12"
    hourly = pd.read_parquet(folder / "hourly.parquet")
    flat = hourly[hourly.policy == "flat_deadband"].set_index("timestamp_utc")
    if len(flat) != 4417 or not flat.index.is_unique:
        raise ValueError("Winter diagnostics require the complete July–December held-out ledger.")
    local = flat.index.tz_convert("America/New_York")
    morning = (local.month >= 11) & (local.hour >= 6) & (local.hour < 10)
    morning_temperature = flat.actual_outdoor_c[morning].groupby(local.date[morning]).mean()
    cold_dates = morning_temperature[morning_temperature < 0].index
    cold = np.isin(local.date, cold_dates)
    ahead = cold & (local.hour >= 2) & (local.hour < 6)
    delivery = cold & morning
    six_am = cold & (local.hour == 6)
    subzero = (local.month >= 11) & (flat.actual_outdoor_c < 0)
    mild = (local.month >= 11) & flat.actual_outdoor_c.between(7, 12, inclusive="left")
    cold_cop = flat.loc[subzero, "mean_primary_mode_cop"].mean()
    mild_cop = flat.loc[mild, "mean_primary_mode_cop"].mean()
    bills = pd.read_parquet(folder / "bills.parquet")
    months = ["gross_2018_11_usd", "gross_2018_12_usd"]
    ref = bills[bills.policy == "flat_deadband"].set_index("household_id")[months]

    diagnostics = []
    for policy in TARIFFS:
        arm = hourly[hourly.policy == policy].set_index("timestamp_utc").loc[flat.index]
        hvac = arm.hvac_kwh - flat.hvac_kwh
        air = (arm.air_start_sum - flat.air_start_sum) / len(ref)
        mass = (arm.mass_start_sum - flat.mass_start_sum) / len(ref)
        gross = bills[bills.policy == policy].set_index("household_id")[months].loc[ref.index]
        excess = (gross - 1.02 * ref).clip(lower=0)
        diagnostics.append(dict(
            scenario="upgrade12", policy=policy, cold_mornings=len(cold_dates),
            cold_morning_hvac_delta_02_06_kw=hvac[ahead].mean(),
            cold_morning_hvac_delta_06_10_kw=hvac[delivery].mean(),
            cold_morning_air_state_delta_06_c=air[six_am].mean(),
            cold_morning_mass_state_delta_06_c=mass[six_am].mean(),
            all_winter_06_10_peak_kw=arm.load_kwh[morning].max(),
            subzero_primary_mode_cop=cold_cop, mild_primary_mode_cop=mild_cop,
            subzero_winter_hours=int(subzero.sum()), mild_winter_hours=int(mild.sum()),
            winter_household_months=gross.size, winter_bills_over_102pct=int((excess > 1e-8).sum().sum()),
            positive_flat_household_months=int((ref > 0).sum().sum()),
            max_winter_monthly_premium_pct=100 * (gross / ref.where(ref > 0) - 1).max().max(),
            winter_monthly_rebates_usd=excess.sum().sum(),
        ))
    scored = pd.DataFrame(diagnostics).set_index("policy")
    scored.to_csv(OUT / "thermal_bilevel/winter_diagnostics.csv")
    row = scored.loc["joint_ramp"]
    return (
        f"Across {len(cold_dates)} held-out mornings averaging below freezing from 06:00 through "
        f"09:59, the ramp-penalized joint tariff changed heat-pump portfolio HVAC demand by "
        f"{row.cold_morning_hvac_delta_02_06_kw:+,.1f} kW on average from 02:00 to 05:59 and "
        f"{row.cold_morning_hvac_delta_06_10_kw:+,.1f} kW from 06:00 to 09:59 relative to flat. "
        f"At 06:00 the changes in mean indoor air and thermal-mass temperature were "
        f"{row.cold_morning_air_state_delta_06_c:+.3f}°C and "
        f"{row.cold_morning_mass_state_delta_06_c:+.3f}°C. During November and December, the mean "
        f"modeled heating COP was {cold_cop:.2f} below freezing and {mild_cop:.2f} at 7–12°C, a "
        f"{(1 - cold_cop / mild_cop):.1%} decline. "
        "[Winter diagnostics for all four policies](../outputs/thermal_bilevel/winter_diagnostics.csv)\n\n"
        f"Under the ramp-penalized joint price, {int(row.winter_bills_over_102pct):,} of "
        f"{int(row.winter_household_months):,} November and December household bills exceeded the "
        f"monthly flat bill by more than 2% before rebates. Among positive flat bills, the "
        f"largest monthly increase was "
        f"{row.max_winter_monthly_premium_pct:.1f}%. Applying a monthly ceiling would credit "
        f"${row.winter_monthly_rebates_usd:,.2f} for those two months. The seasonal ceiling "
        "settles once in December. [Household bills and rebates](../outputs/thermal_bilevel/upgrade12/bills.parquet)"
    )


def thermal_results(joint):
    cooling = joint.loc["cooling", "joint"]
    winter = joint.loc["upgrade12"]
    values = {
        "CoolingDaily": f"{cooling.daily_peak_cut_kw:.1f}",
        "CoolingLow": f"{cooling.ci_low_kw:.1f}",
        "CoolingHigh": f"{cooling.ci_high_kw:.1f}",
        "CoolingWetDaily": f"{joint.loc[('cooling', 'wet_only_intra_day'), 'daily_peak_cut_kw']:.1f}",
        "CoolingRampDaily": f"{joint.loc[('cooling', 'joint_ramp'), 'daily_peak_cut_kw']:.1f}",
        "WinterFlat": f"{winter.at['flat_deadband', 'winter_morning_peak_kw']:,.0f}",
        "WinterWet": f"{winter.at['wet_only_intra_day', 'winter_morning_peak_kw']:,.0f}",
        "WinterJoint": f"{winter.at['joint', 'winter_morning_peak_kw']:,.0f}",
        "WinterRamp": f"{winter.at['joint_ramp', 'winter_morning_peak_kw']:,.0f}",
        "MaxComfort": f"{joint.max_interior_c.max():.2f}",
    }
    (REPORT / "thermal-values.tex").write_text("".join(
        r"\newcommand{\joint" + key + "}{" + value + "}\n" for key, value in values.items()
    ))
    demand = ["| Equipment | Tariff | Six-month maximum (kW) | Mean daily peak cut vs. flat (kW, 95% CI) | "
              "Rebound excluding midnight (kW/h) | Nov–Dec morning maximum (kW) |",
              "|---|---|---:|---:|---:|---:|"]
    settlement = ["| Equipment | Tariff | Wholesale cost ($) | Monthly rebates ($) | "
                  "Seasonal rebate ($) | Margin after seasonal rebate ($) | Largest air deviation (°C) |",
                  "|---|---|---:|---:|---:|---:|---:|"]
    tex_rows = []
    labels = {"flat_deadband": "Flat", "wet_only_intra_day": "Wet only",
              "joint": "Joint", "joint_ramp": "Joint + ramp"}
    for (scenario, policy), row in joint.iterrows():
        if policy == "flat_deadband":
            tex_rows.append(r"\multicolumn{6}{l}{\emph{" + SCENARIOS[scenario] + r"}}\\")
        margin_k = row.seasonal_margin_usd / 1000
        margin_tex = (r"\numminus{}" if margin_k < 0 else "") + f"{abs(margin_k):,.1f}"
        tex_rows.append(f"{labels[policy]} & {row.max_peak_kw/1000:.2f} & "
                        f"{row.secondary_rebound_kw_per_hour:,.1f} & {row.wholesale_usd/1000:,.1f} & "
                        f"{margin_tex} & {row.seasonal_rebate_usd:,.0f}"
                        + r"\\")
        label = f"| {SCENARIOS[scenario]} | {TARIFFS[policy]}"
        demand.append(f"{label} | {row.max_peak_kw:,.1f} | {row.daily_peak_cut_kw:,.1f} "
                      f"[{row.ci_low_kw:,.1f}, {row.ci_high_kw:,.1f}] | "
                      f"{row.secondary_rebound_kw_per_hour:,.1f} | {row.winter_morning_peak_kw:,.1f} |")
        settlement.append(f"{label} | {row.wholesale_usd:,.2f} | {row.monthly_rebates_usd:,.2f} | "
                          f"{row.seasonal_rebate_usd:,.2f} | {row.seasonal_margin_usd:,.2f} | "
                          f"{row.max_interior_c:.3f} |")
    with (REPORT / "thermal-values.tex").open("a") as tex:
        tex.write(r"\newcommand{\jointRows}{" + "\n".join(tex_rows) + "}\n")
    doc = ROOT / "docs/thermal-bilevel.md"
    before, rest = doc.read_text().split("<!-- scored results begin -->")
    _, after = rest.split("<!-- scored results end -->")
    doc.write_text(before + "<!-- scored results begin -->\n\n" + "\n".join(demand)
                   + "\n\n" + "\n".join(settlement) + "\n\n" + winter_outcomes() + "\n\n<!-- scored results end -->" + after)


if __name__ == "__main__":
    joint = joint_summary()
    draw(joint)
    contracts_table()
    systems_values()
    thermal_results(joint)
