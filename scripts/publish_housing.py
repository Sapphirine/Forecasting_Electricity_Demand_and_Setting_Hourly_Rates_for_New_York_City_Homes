"""Build the housing comparison guide and offline dashboard from scored result tables."""
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .report_comparisons import winter_outcomes
else:
    from report_comparisons import winter_outcomes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def table(path):
    return pd.read_csv(OUT / path)


def study(key, name, title, unit, columns, rows, facts, interpretation, guide, scores):
    return dict(key=key, name=name, title=title, unit=unit, columns=columns, rows=rows, facts=facts,
                interpretation=interpretation, guide=f"docs/{guide}.md", scores=f"outputs/{scores}")


def manhattan():
    scores = table("mfred/metrics.csv").set_index("model")
    names = {"weekly": "Previous week", "history": "History ridge", "weather_ridge": "Weather ridge",
             "weather": "Weather boosting (selected)"}
    rows = [[label, f"{r.mae_kwh:.2f}", f"{r.daily_peak_mae_kw:.2f}", f"\u0024{r.cost_usd:,.2f}"]
            for key, label in names.items() for r in [scores.loc[key]]]
    w, h = scores.loc["weather"], scores.loc["history"]
    ci = table("mfred/paired.csv").query("reference == 'history' and metric == 'hourly_mae_gain_kwh'").iloc[0]
    return study("manhattan", "Manhattan apartments", "Measured apartment portfolio in 2022",
                 "Hourly MAE is in kWh across 390 apartments. Peak MAE compares daily maxima on complete days.",
                 ["Forecast", "Hourly MAE", "Peak MAE (kW)", "Purchase cost"], rows,
                 [["Matched hours", f"{w.matched_hours:,.0f}"], ["Complete days", f"{w.complete_days:.0f}"],
                  ["MAE gain · 95% interval", f"{ci.lower95:.2f} to {ci.upper95:.2f} kWh"],
                  ["Fixed-load saving", f"\u0024{h.cost_usd-w.cost_usd:,.2f}"]],
                 "The 2019–20 training and 2021 validation preceded the 2022 test. Each public group averages 15 apartments. The purchase comparison uses actual delivered energy and historical prices. Individual bills and tariff response remain unobserved.",
                 "mfred", "mfred/metrics.csv")


def refits():
    scores = table("mfred_refits/metrics.csv").set_index("model")
    names = {"frozen_weather_ridge": "Weather ridge · frozen", "refit_weather_ridge": "Weather ridge · weekly",
             "frozen_weather": "Weather trees · frozen", "refit_weather": "Weather trees · weekly"}
    rows = [[name, f"{r.mae_kwh:.3f}", f"{r.daily_peak_mae_kw:.2f}", f"${r.cost_usd:,.2f}"]
            for key, name in names.items() for r in [scores.loc[key]]]
    old, new = scores.loc["frozen_weather"], scores.loc["refit_weather"]
    gains = table("mfred_refits/paired.csv")
    ci = gains.query("reference == 'frozen_weather' and candidate == 'refit_weather' and metric == 'hourly_mae_gain_kwh'").iloc[0]
    return study("refits", "Manhattan weekly refits", "Does weekly retraining improve purchasing?",
                 "Every model forecasts the same metered portfolio on the same 2022 hours. Peak error uses complete days.",
                 ["Forecast", "Hourly MAE (kWh)", "Peak MAE (kW)", "Purchase cost"], rows,
                 [["Weekly purchase origins", "53"], ["Hourly gain · 95% interval", f"{ci.lower95:+.3f} to {ci.upper95:+.3f} kWh"],
                  ["Tree purchase cost change", f"+${new.cost_usd-old.cost_usd:.2f}"]],
                 "Each weekly refit uses only labels available by the first purchase. Updating the trees modestly reduced point error while worsening daily peak forecasts and increasing procurement cost. The frozen model remains the primary comparison.",
                 "mfred", "mfred_refits/metrics.csv")


def external():
    scores = table("losalamos/metrics.csv").query("period == 'test_pooled'").set_index("model")
    selected = scores[scores.validation_selected].iloc[0]
    names = {"previous_week": "Previous week", "four_week_mean": "Four-week mean",
             "ridge_1": "Meter ridge (penalty 1)", "ridge_100": "Meter ridge (penalty 100)"}
    rows = [[label, f"{r.mae_kwh:.3f}", f"{r.rmse_kwh:.3f}", f"{r.peak_mae_kwh:.3f}"]
            for key, label in names.items() for r in [scores.loc[key]]]
    return study("losalamos", "Los Alamos household meters", "Individual household forecasts in 2018–19",
                 "Errors are for one meter and one hour. Peak error is for a daily maximum on a complete meter-day.",
                 ["History model", "Hourly MAE (kWh)", "RMSE (kWh)", "Peak MAE (kW)"], rows,
                 [["Meters with test observations", f"{selected.scored_meters:.0f}"],
                  ["Matched meter-hours", f"{selected.meter_hours:,.0f}"],
                  ["Selected MAE gain · 95% interval", f"{selected.gain_ci025_kwh:.3f} to {selected.gain_ci975_kwh:.3f} kWh"]],
                 "The 2017 validation selected a ridge regression per meter. The four-week mean gave the lowest peak error on the later dates. This New Mexico test measures predictability from load history. It supplies no NYC weather, pricing or bill-response evidence.",
                 "losalamos", "losalamos/metrics.csv")


def monthly():
    scores = table("registry_2026/metrics.csv").set_index("model")
    prior = table("registry_contest/metrics.csv").query("year == 'combined'").set_index("model")
    rows = []
    for period, frame, selected in [("2024–25", prior, "selected"), ("Jan–Jun 2026", scores, "weather_recent")]:
        for label, key in [("Same month of 2019", "latest"), ("Selected weather model", selected)]:
            r = frame.loc[key]
            rows.append([period, label, f"{r.mae_kwh_account:.3f}", f"{r.account_weighted_mae:.3f}"])
    w = scores.loc["weather_recent"]
    d = table("registry_2026/sensitivity.csv").set_index("comparator").loc["latest"]
    return study("registry", "Con Edison ZIPs", "Con Edison residential demand across two test periods",
                 "Both columns measure kWh per account-month. The first weights each ZIP-month equally. The second uses account counts.",
                 ["Test period", "Forecast", "Equal-ZIP MAE", "Account-weighted MAE"], rows,
                 [["Test ZIPs", f"{w.zips:.0f}"], ["ZIP-months · earlier / later", f"{prior.at['selected', 'zip_months']:,.0f} / {w.zip_months:,.0f}"],
                  ["Months favoring weather", f"{d.months_improved:.0f} of 6"],
                  ["Gain omitting one month", f"{d.leave_one_month_min:+.2f} to {d.leave_one_month_max:+.2f} kWh"]],
                 "The same 173 ZIPs share 24 monthly weather realizations in 2024–25 and six in 2026. The weather model and the same-month 2019 template nearly tied under equal ZIP weights. Account weights favor the simpler template. The earlier 14.0% advantage did not carry forward to this period.",
                 "registry-2026", "registry_2026/metrics.csv")


def neural():
    all_scores = table("household_neural/metrics.csv")
    scores = all_scores.query("scope == 'full'").set_index("model")
    names = {"ridge_kwh": "Enriched ridge", "neural_kwh": "End-use network", "selected_kwh": "75% ridge + 25% network"}
    rows = [[label, f"{r.mae_kwh:.3f}", f"{r.daily_peak_mae_kw:.2f}"]
            for key, label in names.items() for r in [scores.loc[key]]]
    w = scores.loc["selected_kwh"]
    unseen = all_scores.query("scope == 'unseen_ids' and model == 'selected_kwh'").iloc[0]
    return study("neural", "Household neural forecast", "2012 training and 2018 evaluation on 250 simulated homes",
                 "Both models use decision-time inputs. The selected blend weights the household neural forecast by 25%.",
                 ["Forecast", "Hourly MAE (kWh)", "Peak MAE (kW)"], rows,
                 [["Matched 2018 hours", f"{w.hours:,.0f}"],
                  ["MAE gain · 95% interval", f"{w.gain_p025:+.3f} to {w.gain_p975:+.3f} kWh"],
                  ["Wholesale cost change", f"+\u0024{-w.wholesale_saving_usd:.2f}"],
                  ["MAE change · 50 held-aside homes", f"{-unseen.gain_kwh:+.3f} kWh"]],
                 "The blend slightly improved point error for all 250 modeled homes. Its interval includes zero, purchasing cost rose and demand error increased on the 50 homes excluded from training and selection. The project retains enriched ridge for this portfolio.",
                 "household-neural", "household_neural/metrics.csv")


def sampling():
    scores = table("housing_sampling/summary.csv").pivot(index="homes", columns="design", values="mean_hourly_mae_w")
    rows = [[f"{size:,}", f"{r.uniform:.2f}", f"{r.borough:.2f}", f"{r.borough_and_preperiod_quintile:.2f}"]
            for size, r in scores.iterrows()]
    run = json.loads((OUT / "housing_sampling/run.json").read_text())
    fixed, prior = run["representative_100"], run["original_100"]
    return study("sampling", "Weighted housing samples", "Estimating the hourly curve of 12,854 simulated homes",
                 "Values are mean absolute curve errors in W per home over paired sample draws. Lower values indicate more representative samples.",
                 ["Sample size", "Uniform", "Borough", "Borough + prior use"], rows,
                 [["Paired draws per design and size", f"{run['draws_per_design']:,}"],
                  ["Evaluated hours", f"{run['hours']:,}"],
                  ["Original 100 · realized MAE", f"{prior['hourly_mae_w_per_home']:.2f} W/home"],
                  ["Frozen weighted 100 · realized MAE", f"{fixed['hourly_mae_w_per_home']:.2f} W/home"]],
                 "Strata combine borough with pre-evaluation consumption quintile. The released 100 IDs and expansion weights let a user reproduce the hourly estimate. These weights describe the simulated portfolio. Actual NYC population weights and customer responses require separate evidence.",
                 "housing-sampling", "housing_sampling/summary.csv")


def weather_scale():
    results = table("losalamos_weather/metrics.csv")
    common = results.query("period == 'test_2018' and clock == 'mountain' and scope == 'same_119'").set_index("size")
    sizes = [1, 5, 15, 50, 119]
    rows = [[str(n), f"{r.history_mae_kwh_per_meter:.4f}", f"{r.weather_mae_kwh_per_meter:.4f}",
             f"{r.gain_pct:+.1f}%"] for n in sizes for r in [common.loc[n]]]
    largest = common.loc[119]
    return study("weather-scale", "Los Alamos weather by portfolio size", "When did local weather improve demand forecasts?",
                 "Errors are kWh per meter-hour, averaged over matched portfolios and hours in 2018. Positive gains favor issued weather.",
                 ["Meters", "History MAE", "Weather MAE", "Gain"], rows,
                 [["Matched hours", f"{largest.unique_hours:,.0f}"], ["Days with support", f"{largest.unique_days:.0f}"],
                  ["119 meters · peak MAE", f"{largest.history_peak_mae_kw:.2f} to {largest.weather_peak_mae_kw:.2f} kW"]],
                 "Forecasts used archived Los Alamos airport temperatures and dew points available before each purchase. Five was the smallest tested size with a positive seven-day block interval on the common dates. Results depend on the available meters, hours and clock convention. This study measures demand and peak error.",
                 "losalamos-weather", "losalamos_weather/metrics.csv")


def roster_settlement():
    results = table("roster_settlement/summary.csv").set_index(["roster", "contrast"])
    rows = []
    for key, label in [("original_100", "Original 100"), ("stratified_100", "Weighted 100"), ("census", "All 12,854")]:
        info = results.loc[key, "weather_information"]
        tariff = results.loc[key, "joint_tariff_change"]
        rows.append([label, f"${info.saving_usd:,.2f}", f"${tariff.saving_usd:,.2f}",
                     f"{tariff.daily_peak_reduction_kw:.2f}", f"{tariff.peak_of_period_reduction_kw:.2f}"])
    return study("roster-settlement", "Tariff outcomes from 100 homes", "Can 100 homes reproduce citywide settlement?",
                 "Earlier comparison for 12,854 simulated homes. The blended order used readings ending at 04:00. Choose the strict reading time in Study comparisons to see what changed.",
                 ["Roster", "Weather saving", "Revised saving", "Mean daily peak reduction", "Period peak reduction"], rows,
                 [["Test period", "184 delivery days"], ["Roster forecasts", "Weekly refits"],
                  ["Weighted roster", "Borough × prior use"]],
                 "Weighting brought the revised procurement saving and average daily peak closer to the census. The fixed weighted roster overestimated the season’s maximum reduction. Time-block intervals for the reductions in absolute error include zero.",
                 "roster-settlement", "roster_settlement/summary.csv")


def signed_usd(value):
    return f"{'−' if value < 0 else '+'}${abs(value):,.0f}"


def dfl_study():
    zj = table("dfl/zonej_summary.csv").set_index(["year", "rule"])
    mf = table("dfl/mfred_summary.csv").set_index("rule")
    p100 = table("dfl/primary100_summary.csv").set_index(["scope", "rule"])
    z_sp26 = zj.loc[("2026", "spread_60d")]
    z_dfl26 = zj.loc[("2026", "dfl_zerosum_mod")]
    z_pool = zj.loc[("2022_2026_pooled", "dfl_zerosum_mod")]
    z_str = zj.loc[("2022_2026_pooled", "dfl_zerosum_strict")]
    mz = table("multizone_nyiso/multizone_stgat_settlement.csv").set_index(["period", "rule"]) if (OUT / "multizone_nyiso/multizone_stgat_settlement.csv").is_file() else None
    mz_dfl_path = OUT / "multizone_nyiso/stgat_dfl_johnsons_su_cvar/settlement.csv"
    mz_dfl = pd.read_csv(mz_dfl_path).query("cap == 0.15 and reference_purchase == 'archived_combined'").set_index("period") if mz_dfl_path.is_file() else None
    rows = [
        ["Zone J · Jan–Oct 2026", "Trailing 60d spread", f"−\u0024{abs(z_sp26.net_saving_usd):,.0f}", f"{z_sp26.net_saving_usd_per_mwh:+.4f}"],
        ["Zone J · Jan–Oct 2026", "DFL zero-sum (selected)", f"+\u0024{z_dfl26.net_saving_usd:,.0f}", f"{z_dfl26.net_saving_usd_per_mwh:+.4f}"],
    ]
    if mz_dfl is not None:
        for label, key, ref in (("Jan–Oct 2026", "2026", z_dfl26), ("2022–26 pooled", "2022_2026_pooled", z_pool)):
            row = mz_dfl.loc[key]
            mwh = ref.net_saving_usd / ref.net_saving_usd_per_mwh
            rows.append([f"Zone J · {label}", "11-zone CVaR graph vs. combined",
                         signed_usd(row.net_saving_usd), f"{row.net_saving_usd / mwh:+.4f}"])
    if mz is not None:
        m26 = mz.loc[("2026", "multizone_stgat_johnsons_su")]
        mpool = mz.loc[("2022_2026_pooled", "multizone_stgat_johnsons_su")]
        for period, row in (("Jan–Oct 2026", m26), ("2022–26 pooled", mpool)):
            rows.append([f"Zone J · {period}", "11-zone plug-in hedge vs. P-7",
                         signed_usd(row.net_saving_usd), f"{row.net_saving_usd_per_mwh:+.4f}"])
    rows.extend([
        ["Zone J · 2022–26 pooled", "DFL zero-sum (selected)", f"+\u0024{z_pool.net_saving_usd:,.0f}", f"{z_pool.net_saving_usd_per_mwh:+.4f}"],
        ["Zone J · 2022–26 pooled", "DFL strict shrinkage", f"+\u0024{z_str.net_saving_usd:,.0f}", f"{z_str.net_saving_usd_per_mwh:+.4f}"],
        ["Manhattan 390 apts · 2022", "DFL vs. weather point", f"+\u0024{mf.loc['dfl_weather', 'saving_vs_weather_point_usd']:,.2f}", f"{mf.loc['dfl_weather', 'saving_vs_point_per_mwh']:+.4f}"],
        ["Primary 100 · 169 days", "DFL vs. weather point", f"+\u0024{p100.loc[('169_hedging_days', 'dfl_selected'), 'saving_vs_point_usd']:,.2f}", "—"],
    ])
    facts = [
        ["2026 Zone J DFL daily 95% CI", f"+\u0024{z_dfl26.mean_daily_saving_ci_low:,.0f} to +\u0024{z_dfl26.mean_daily_saving_ci_high:,.0f}"],
        ["2022–26 11-zone daily 95% CI", f"{signed_usd(mpool.daily_ci95_low)} to {signed_usd(mpool.daily_ci95_high)}"] if mz is not None else ["2022–26 strict daily 95% CI", f"+\u0024{z_str.mean_daily_saving_ci_low:,.0f} to +\u0024{z_str.mean_daily_saving_ci_high:,.0f}"],
        ["Manhattan 95% daily CVaR", f"\u0024{mf.loc['weather', 'daily_cvar95_usd']:.2f} → \u0024{mf.loc['dfl_weather', 'daily_cvar95_usd']:.2f}"],
        ["100-home surplus vs. q90", f"{p100.loc[('169_hedging_days', 'q90'), 'surplus_mwh']:.1f} → {p100.loc[('169_hedging_days', 'dfl_selected'), 'surplus_mwh']:.1f} MWh"],
    ]
    return study(
        "dfl-procurement", "Decision-focused & 11-zone ST-GAT", "End-to-end two-settlement & 11-zone congestion trading (2018–Oct 2026)",
        "Zonal rules preserve exact daily energy within ±5% per hour and pay $1/MWh moved. Residential hedgers adjust within ±15%.",
        ["Market & test window", "Rule", "Net saving", "$/MWh"], rows, facts,
        "Training the 11-zone graph directly on two-settlement cost and 95% CVaR raised 2022–26 savings to $1.54M against the archived combined forecast, though the simpler single-zone CVaR policy still led at $3.05M on the same dates.",
        "dfl-procurement", "dfl/zonej_summary.csv",
    )


def tsfm_scales():
    return table("tsfm/multiscale_by_scale.csv").set_index(["domain", "period", "scale", "model"])


def tsfm_operator_2026():
    return table("tsfm/zonej_operator_comparison.csv").query("period == '2026'").set_index("model")


def tsfm_study():
    scale_scores = tsfm_scales()
    archive = table("tsfm/archived_primary100_calibration.csv").set_index("method")
    risk = table("tsfm/conformal_calibration.csv").query("series_id == 'citywide12854' and method == 'aci'").iloc[0]
    operator = tsfm_operator_2026()
    labels = {"losalamos": "Los Alamos meters", "mfred": "Manhattan apartments",
              "residential": "NYC simulated homes", "zonej": "NYISO Zone J"}
    methods = ["baseline", "univariate", "weather", "adapted", "physical_plus_weather"]
    rows = []
    for (domain, period, size), group in scale_scores.groupby(level=[0, 1, 2], sort=False):
        if domain == "zonej":
            if period == "historical_2022_2025":
                continue
            label = "Zone J · 2026" if period == "postrelease_2026" else "Zone J · 2022–26"
        else:
            label = f"{labels[domain]} · {int(size):,}"
        errors = group.droplevel([0, 1, 2]).pooled_normalized_mae_pct
        rows.append([label, *[f"{errors[model]:.2f}%" for model in methods]])
    return study(
        "tsfm-scale", "Chronos-2 · 192-hour context",
        "Chronos-2 with 192 hours of history on the RTX laptop",
        "Each percentage is total absolute hourly error divided by measured or simulated load on shared "
        "holdout hours. The final column blends the weather ridge and weather-aware Chronos-2 with a "
        "weight selected on pre-test validation for each portfolio.",
        ["Cohort and size", "Weather ridge", "Univariate Chronos-2", "Weather Chronos-2",
         "Embedding residual head", "Validation blend"], rows,
        [["Historical 100-home coverage after calibration warm-up",
          f"{archive.loc['raw', 'matched_coverage']:.1%} raw and {archive.loc['aci', 'matched_coverage']:.1%} "
          f"with delayed adaptive calibration on {int(archive.loc['aci', 'matched_evaluation_hours']):,} hours"],
         ["Citywide worst-5% daily wholesale cost",
          f"${risk.median_daily_cvar95_usd:,.2f} with the median purchase and "
          f"${risk.validated_daily_cvar95_usd:,.2f} with the validation-selected hedge"],
         ["2026 Zone J hourly MAE",
          f"{operator.loc['weather_plus_operator', 'mae_mw']:.2f} MW with Chronos-2, weather and P-7, "
          f"{operator.loc['operator_only', 'mae_mw']:.2f} MW with the issued P-7 forecast alone"]],
        "In this 192-hour run, univariate Chronos-2 had lower hourly MAE than the weather ridge through 15 Los Alamos meters. "
        "The ridge led at 30, 60 and 119. In a separate L4 run with 512 hours the univariate model still led at 119. The 2026 region follows the checkpoint release. Earlier public records may overlap pretraining.",
        "tsfm-benchmark", "tsfm/multiscale_by_scale.csv",
    )


def electrification_card():
    ov = json.loads((OUT / "electrification/electrification_overview.json").read_text())
    sc = table("electrification/summary.csv").set_index(["portfolio", "policy"])
    rows = []
    for port, pol, label in [
        ("baseline_upgrade0_wet", "risk1_price", "Baseline · revised LP"),
        ("baseline_upgrade0_wet", "risk1_price_discrete_cycles", "Baseline · discrete cycles"),
        ("baseline_upgrade0_wet", "stackelberg_gpu", "Baseline · Stackelberg GPU"),
        ("electrified_upgrade12_wet_only", "risk1_price", "Upgrade 12 (wet) · revised LP"),
        ("electrified_upgrade12_wet_plus_hpwh", "risk1_price", "Upgrade 12 (+HPWH) · revised LP"),
        ("electrified_upgrade12_wet_plus_hpwh", "risk1_price_discrete_cycles", "Upgrade 12 (+HPWH) · discrete"),
        ("electrified_upgrade12_wet_plus_hpwh", "stackelberg_gpu", "Upgrade 12 (+HPWH) · Stackelberg"),
    ]:
        r = sc.loc[(port, pol)]
        rows.append([label, f"{r.shifted_kwh:,.1f}", f"{r.mean_daily_peak_reduction_vs_flat_kw:.3f}", f"{r.max_peak_kw:.2f}"])
    return study(
        "electrification", "NYC electrification & cycles", "Heat-pump electrification, discrete cycles and Stackelberg tariffs",
        "All rows replay Jul–Dec 2018 across the 100 primary NYC buildings with 64 participating homes and 2% monthly bill protection.",
        ["Portfolio & schedule", "Shifted (kWh)", "Daily peak cut (kW)", "Max peak (kW)"], rows,
        [["Annual winter peak", f"{ov['baseline_winter_peak_kw']:.1f} → {ov['electrified_winter_peak_kw']:.1f} kW"],
         ["Annual portfolio demand", f"{ov['baseline_annual_mwh']:.1f} → {ov['electrified_annual_mwh']:.1f} MWh"],
         ["Electrified weather saving", f"\u0024{sc.loc[('electrified_upgrade12_wet_plus_hpwh', 'flat'), 'weather_flat_saving_usd']:,.2f}"],
         ["Discrete HPWH retention", "71.3% of LP peak cut"]],
        "ResStock 2024.2 upgrade=12 converts 88 fossil-heated NYC homes to cold-climate heat pumps and heat-pump water heaters. Unbroken appliance cycles sharply curtail wet-only shifting, whereas flexible water-heating tanks preserve over 2 kW of daily peak reduction.",
        "electrification", "electrification/summary.csv",
    )


def thermal_mpc_card():
    scores = table("physical_thermal/physical_2r2c_summary.csv")
    cohorts = {"baseline_summer_cooling_2r2c": "Primary cooling", "citywide_summer_cooling_2r2c": "Citywide cooling",
               "upgrade12_electrified_heating_2r2c": "Upgrade 12 heating"}
    policies = {"deadband_flat": "Flat deadband", "deadband_dynamic": "Dynamic deadband",
                "decentralized_tariff_mpc": "Two-hour tariff MPC", "differentiable_neural_thermostat": "Open-loop neural",
                "day_ahead_intraday_mpc": "Projected quadratic control", "closed_loop_neural_thermostat": "State-aware neural"}
    rows = [[cohorts[r.scenario], policies[r.policy], f"{r.max_peak_kw:,.2f}",
             f"{r.coned_pilot_window_reduction_pct:+.2f}%", f"{r.winter_morning_window_reduction_pct:+.2f}%"]
            for r in scores.itertuples()]
    mpc = scores[scores.policy == "decentralized_tariff_mpc"].set_index("scenario")
    heat = mpc.loc["upgrade12_electrified_heating_2r2c"]
    return study(
        "thermal-mpc", "Earlier thermal control", "Earlier thermostat experiment before the cooling correction",
        "Window reductions compare each policy with its own cohort’s flat deadband. A negative reduction means demand increased.",
        ["Cohort", "Controller", "Period peak (kW)", "Summer 2–6 pm", "Winter 6–10 am"], rows,
        [["Test hours per policy", f"{int(heat.hours):,}"],
         ["Upgrade 12 winter/summer peak under MPC", f"{heat.winter_to_summer_peak_ratio:.3f}×"],
         ["MPC mean COP below freezing", f"{heat.mean_cop_below_0c:.2f}"]],
        "These trajectories predate the reverse-cycle correction. The projected quadratic rule clips the current action only. See Season and equipment for revised results.",
        "physical-thermal", "physical_thermal/physical_2r2c_summary.csv",
    )


def citywide_bilevel_card():
    cb = table("citywide_bilevel/citywide_12854_bilevel_summary.csv").set_index("policy")
    rows = []
    for pol, lbl in [
        ("flat", "Flat reference rate"),
        ("original_tariff", "Original 100-home tariff"),
        ("transferred_heuristic", "Transferred 100-home heuristic"),
        ("citywide_neutral_bilevel_ridge", "Citywide tariff with ridge purchase"),
        ("citywide_neutral_bilevel_stochastic", "Citywide tariff with scenario order"),
    ]:
        r = cb.loc[pol]
        chg = r.extra_customer_charges_vs_flat_usd
        chg_s = f"−\u0024{abs(chg):,.0f}" if chg < -0.5 else (f"+\u0024{chg:,.0f}" if chg > 0.5 else "\u00240")
        rows.append([lbl, f"{r.mean_daily_peak_kw:.2f}", f"{r.daily_peak_cut_vs_flat_kw:.2f}", chg_s, f"{int(r.rebated_months):,}"])
    b = cb.loc["citywide_neutral_bilevel_stochastic"]
    ridge = cb.loc["citywide_neutral_bilevel_ridge"]
    return study(
        "citywide-bilevel", "Earlier 12,854-home tariffs", "Earlier tariff solver with the 04:00 and 16:00 decisions",
        "New York local time, day before delivery. Each rate is calibrated on the predicted response. The bill columns use realized household demand with monthly 2% protection.",
        ["Citywide policy", "Mean peak (kW)", "Cut vs. flat (kW)", "Customer Δ vs. flat", "Rebated months"], rows,
        [["Scenario peak cut vs. flat · 95% interval", f"{b.peak_cut_ci95_lo:.2f} to {b.peak_cut_ci95_hi:.2f} kW"],
         ["Scenario wholesale cost", f"${b.wholesale_cost_usd:,.2f}"],
         ["Ridge wholesale cost", f"${ridge.wholesale_cost_usd:,.2f}"],
         ["Scenario rebates", f"${b.rebate_usd:,.2f}"]],
        "This run targeted gross payments with an earlier clearing rule. The new solver handles ties and payment jumps. Actual bills also reflect household demand and credits.",
        "citywide-bilevel", "citywide_bilevel/citywide_12854_bilevel_summary.csv",
    )


def tariff_economics_card():
    groups = table("tariff_economics/cluster_tariffs.csv")
    contracts = table("tariff_economics/protection_contracts.csv")
    uniform = contracts.query("cohort == 'citywide' and k == 1").set_index(["contract", "enrollment"])
    monthly = uniform.loc["monthly_cap_2pct", "opt_out_universal"]
    seasonal = uniform.loc["seasonal_cap_2pct", "opt_out_universal"]
    selection = uniform.loc["unprotected", "opt_in_adverse_selection"]
    rows = [[str(int(r.k)), f"{r.mean_secondary_rebound_ramp_kw_per_h:.2f}",
             f"{r.mean_daily_max_kw:,.2f}", f"{r.absolute_peak_kw:,.2f}",
             f"${r.procurement_cost_usd:,.2f}"] for r in groups.itertuples()]
    return study(
        "tariff-economics", "Group tariffs and equity", "Group pricing, synchronized rebound and bill protection",
        "Each tariff design uses the same 04:00 purchase. Rebound measures the increment in off-peak slope caused by shifting, in kW per hour.",
        ["Tariff groups", "Mean daily rebound", "Mean daily peak (kW)", "Season peak (kW)", "Wholesale cost"], rows,
        [["Uniform monthly-cap payout", f"${monthly.rebate_usd:,.2f}"],
         ["Uniform seasonal-cap payout", f"${seasonal.rebate_usd:,.2f}"],
         ["Unprotected opt-in", f"{selection.enrolled_homes:,} of {selection.homes:,}"],
         ["Opt-in margin erosion", f"${selection.adverse_selection_margin_erosion_usd:,.2f}"]],
        "The household ledger separates each home's exposure to the price pattern from its savings through load shifting. Both caps use the same hourly schedules and are repriced for every bootstrap draw.",
        "tariff-economics", "tariff_economics/cluster_tariffs.csv",
    )


def verifier_results():
    scores = table("evidence/gpu_verifier/llm_verifier_summary.csv")
    suites = scores.suite.unique()
    native = table("evidence/interactive/comparisons.csv")
    native = native[native.configuration.eq("all_deployed") & native.suite.isin(suites)]
    if set(native.suite) != set(suites):
        raise ValueError("Published native and GPU benchmark suites differ.")
    return scores, native


def gpu_verifier_card():
    scores, native = verifier_results()
    sums = scores.groupby("mode").sum(numeric_only=True)
    first = sums.iloc[0]
    paths = [OUT / "evidence/cards.json", OUT / "evidence/housing/cards.json"]
    cards = sum(len(json.loads(path.read_text())) for path in paths)
    supported, unsupported = int(first.answerable), int(first.unsupported)
    total = supported + unsupported
    rows = [["Local MiniLM / rank fusion", f"{native.total_correct.sum()}/{total}",
             f"{native.correct_supported.sum()}/{supported}", f"{native.correct_refusals.sum()}/{unsupported}"]]
    names = {"bge_reranker_v2_m3": "BGE cross-encoder",
             "bge_plus_Qwen2.5-7B-Instruct": "BGE + unconditional Qwen-7B",
             "bge_selective_gate_Qwen2.5-7B-Instruct": "BGE + selective Qwen-7B"}
    for mode, label in names.items():
        if mode in sums.index:
            row = sums.loc[mode]
            rows.append([label, f"{int(row.correct)}/{total}", f"{int(row.correct_answerable)}/{supported}",
                         f"{int(row.correct_abstentions)}/{unsupported}"])
    return study(
        "gpu-verifier", "BGE + Qwen-7B audit verifier", "Evidence retrieval and unsupported claims",
        f"{total} held-out questions across {len(scores.suite.unique())} suites, with {cards} source-pinned result cards.",
        ["Verifier", "Correct", "Supported", "Refusals"], rows,
        [["Supported questions", str(supported)], ["Unsupported questions", str(unsupported)]],
        "A correct response selects the expected evidence card or declines an unsupported claim. Each source card identifies the result file and its hash.",
        "evidence", "evidence/gpu_verifier/llm_verifier_summary.csv",
    )


def report_values():
    meters = table("mfred/metrics.csv").set_index("model")
    history, weather = meters.loc["history"], meters.loc["weather"]
    interval = table("mfred/paired.csv").query("reference == 'history'").set_index("metric")
    sampled = json.loads((OUT / "housing_sampling/run.json").read_text())
    draws = table("housing_sampling/summary.csv").query("homes == 100").set_index("design")
    registry = table("registry_2026/metrics.csv").set_index("model")
    individual = table("losalamos/metrics.csv").query("period == 'test_pooled'")
    selected = individual[individual.validation_selected].iloc[0]
    nets = table("household_neural/metrics.csv").query("scope == 'full'").set_index("model")
    values = {
        "mfHist": f"{history.mae_kwh:.2f}", "mfWeather": f"{weather.mae_kwh:.2f}",
        "mfRidge": f"{meters.loc['weather_ridge', 'mae_kwh']:.2f}",
        "mfHours": f"{weather.matched_hours:,.0f}", "mfDays": f"{weather.complete_days:.0f}",
        "mfSaving": f"{history.cost_usd-weather.cost_usd:,.2f}", "mfVolume": f"{weather.matched_mwh:,.2f}",
        "mfHistPeak": f"{history.daily_peak_mae_kw:.2f}", "mfWeatherPeak": f"{weather.daily_peak_mae_kw:.2f}",
        "mfGainLo": f"{interval.loc['hourly_mae_gain_kwh', 'lower95']:.2f}",
        "mfGainHi": f"{interval.loc['hourly_mae_gain_kwh', 'upper95']:.2f}",
        "zipGain": f"{registry.loc['latest','mae_kwh_account']-registry.loc['weather_recent','mae_kwh_account']:.2f}",
        "zipLatest": f"{registry.loc['latest','account_weighted_mae']:.2f}",
        "zipWeather": f"{registry.loc['weather_recent','account_weighted_mae']:.2f}",
        "laHours": f"{selected.meter_hours:,}", "laRidge": f"{selected.mae_kwh:.3f}",
        "laWeek": f"{individual.set_index('model').loc['previous_week','mae_kwh']:.3f}",
        "resNeural": f"{nets.loc['selected_kwh','mae_kwh']:.3f}", "resRidge": f"{nets.loc['ridge_kwh','mae_kwh']:.3f}",
        "resNetCost": f"{-nets.loc['selected_kwh','wholesale_saving_usd']:.2f}",
        "stratUniform": f"{draws.loc['uniform','mean_hourly_mae_w']:.2f}",
        "stratJoint": f"{draws.loc['borough_and_preperiod_quintile','mean_hourly_mae_w']:.2f}",
        "stratFixed": f"{sampled['representative_100']['hourly_mae_w_per_home']:.2f}",
        "stratOriginal": f"{sampled['original_100']['hourly_mae_w_per_home']:.2f}",
    }
    if (OUT / "dfl/zonej_summary.csv").is_file():
        zj_dfl = table("dfl/zonej_summary.csv").set_index(["year", "rule"])
        mf_dfl = table("dfl/mfred_summary.csv").set_index("rule")
        p100_dfl = table("dfl/primary100_summary.csv").set_index(["scope", "rule"])
        ov_el = json.loads((OUT / "electrification/electrification_overview.json").read_text())
        sc_el = table("electrification/summary.csv").set_index(["portfolio", "policy"])
        z26 = zj_dfl.loc[("2026", "dfl_zerosum_mod")]
        values.update({
            "dflZoneSave": f"{z26.net_saving_usd:,.0f}",
            "dflZonePerMwh": f"{z26.net_saving_usd_per_mwh:.4f}",
            "dflZoneLo": f"{z26.mean_daily_saving_ci_low:,.0f}",
            "dflZoneHi": f"{z26.mean_daily_saving_ci_high:,.0f}",
            "dflMfredTotalSave": f"{mf_dfl.loc['dfl_weather', 'saving_vs_history_usd']:,.2f}",
            "dflPrimarySave": f"{p100_dfl.loc[('169_hedging_days', 'dfl_selected'), 'saving_vs_point_usd']:.2f}",
            "elecWinterPeak": f"{ov_el['electrified_winter_peak_kw']:.2f}",
            "elecHpwhCut": f"{sc_el.loc[('electrified_upgrade12_wet_plus_hpwh', 'risk1_price'), 'mean_daily_peak_reduction_vs_flat_kw']:.2f}",
            "elecDiscCut": f"{sc_el.loc[('electrified_upgrade12_wet_plus_hpwh', 'risk1_price_discrete_cycles'), 'mean_daily_peak_reduction_vs_flat_kw']:.2f}",
        })
    if (OUT / "multizone_nyiso/multizone_stgat_settlement.csv").is_file():
        mz_s = table("multizone_nyiso/multizone_stgat_settlement.csv").set_index(["period", "rule"])
        pt_s = table("physical_thermal/physical_2r2c_summary.csv").set_index(["scenario", "policy"])
        cb_s = table("citywide_bilevel/citywide_12854_bilevel_summary.csv").set_index("policy")
        gv_s, native = verifier_results()
        gate = gv_s[gv_s["mode"] == "bge_selective_gate_Qwen2.5-7B-Instruct"]
        m_pool = mz_s.loc[("2022_2026_pooled", "multizone_stgat_johnsons_su")]
        m_26 = mz_s.loc[("2026", "multizone_stgat_johnsons_su")]
        c_safe = pt_s.loc[("baseline_summer_cooling_2r2c", "decentralized_tariff_mpc")]
        h_safe = pt_s.loc[("upgrade12_electrified_heating_2r2c", "decentralized_tariff_mpc")]
        b_city = cb_s.loc["citywide_neutral_bilevel_stochastic"]
        full_qwen = gv_s[gv_s["mode"] == "bge_plus_Qwen2.5-7B-Instruct"]
        verifier_meta = json.loads((OUT / "evidence/gpu_verifier/run.json").read_text())
        values.update({
            "mzPoolSaveM": f"{m_pool.net_saving_usd / 1e6:.2f}",
            "mzZoneSave": f"{m_26.net_saving_usd:,.0f}",
            "mzPoolLo": f"{m_pool.daily_ci95_low:,.0f}",
            "mzPoolHi": f"{m_pool.daily_ci95_high:,.0f}",
            "thermSummerMax": f"{c_safe.summer_peak_kw:.2f}",
            "thermPilotPct": f"{c_safe.coned_pilot_window_reduction_pct:.2f}",
            "thermWinterMax": f"{h_safe.winter_peak_kw:.2f}",
            "cityBilevelCutOrig": f"{b_city.daily_peak_cut_vs_orig_kw:.2f}",
            "cityBilevelCutFlat": f"{b_city.daily_peak_cut_vs_flat_kw:.2f}",
            "cityBilevelBillGap": f"{abs(b_city.extra_customer_charges_vs_flat_usd):,.0f}",
            "cityBilevelDirection": "above" if b_city.extra_customer_charges_vs_flat_usd >= 0 else "below",
            "cityBilevelLow": f"{b_city.peak_cut_ci95_lo:.2f}",
            "cityBilevelHigh": f"{b_city.peak_cut_ci95_hi:.2f}",
            "cityBilevelRebates": f"{b_city.rebated_months:,.0f}",
            "bgeTotal": str(int(gv_s[gv_s["mode"] == "bge_reranker_v2_m3"]["correct"].sum())),
            "verifierN": str(int(gate.questions.sum())),
            "unsupportedN": str(int(gate.unsupported.sum())),
            "gateRefusal": str(int(gate.correct_abstentions.sum())),
            "nativeTotal": str(int(native.total_correct.sum())),
            "gateTotal": str(int(gate["correct"].sum())),
            "qwenFullTotal": str(int(full_qwen["correct"].sum())),
            "qwenFullRefusal": str(int(full_qwen["correct_abstentions"].sum())),
            "qwenGateCalls": str(int(verifier_meta["gated_calls"])),
        })
        if ("citywide_summer_cooling_2r2c", "day_ahead_intraday_mpc") in pt_s.index:
            c_flat = pt_s.loc[("citywide_summer_cooling_2r2c", "deadband_flat")]
            c_intra = pt_s.loc[("citywide_summer_cooling_2r2c", "day_ahead_intraday_mpc")]
            c_closed = pt_s.loc[("citywide_summer_cooling_2r2c", "closed_loop_neural_thermostat")]
            values.update({
                "thermCityFlatMax": f"{c_flat.max_peak_kw:,.0f}",
                "thermIntraMax": f"{c_intra.max_peak_kw:,.0f}",
                "thermIntraPct": f"{c_intra.coned_pilot_window_reduction_pct:.2f}",
                "thermIntraDailyCut": f"{c_intra.daily_peak_cut_kw:.2f}",
                "thermClosedMax": f"{c_closed.max_peak_kw:,.0f}",
                "thermClosedPct": f"{c_closed.coned_pilot_window_reduction_pct:.2f}",
                "thermClosedDailyCut": f"{c_closed.daily_peak_cut_kw:.2f}",
                "thermClosedWxSave": f"{c_closed.lag7_cost_usd - c_closed.weather_cost_usd:,.0f}",
            })
    if (OUT / "multizone_nyiso/stgat_dfl_johnsons_su_cvar/settlement.csv").is_file():
        mz_cvar = table("multizone_nyiso/stgat_dfl_johnsons_su_cvar/settlement.csv").query("cap == 0.15").set_index(["reference_purchase", "period"])
        p7_pool = mz_cvar.loc[("as_issued_p7", "2018_2026_pooled")]
        comb_pool = mz_cvar.loc[("archived_combined", "2022_2026_pooled")]
        comb_26 = mz_cvar.loc[("archived_combined", "2026")]
        values.update({
            "mzCvarPSevenM": f"{p7_pool.net_saving_usd / 1e6:.2f}",
            "mzCvarCombM": f"{comb_pool.net_saving_usd / 1e6:.2f}",
            "mzCvarCombLo": f"{abs(comb_pool.daily_ci95_low):,.0f}",
            "mzCvarCombHi": f"{comb_pool.daily_ci95_high:,.0f}",
            "mzCvarTwSixSave": f"{comb_26.net_saving_usd:,.0f}",
        })
    if (OUT / "tariff_economics/ramp_regularized/comparison.csv").is_file():
        rr = table("tariff_economics/ramp_regularized/comparison.csv").query("arm == 'ramp_regularized' and k == 8").iloc[0]
        values.update({
            "rampRegPeakCut": f"{abs(rr.mean_daily_max_kw_vs_uniform):.2f}",
            "rampRegPeriodCut": f"{abs(rr.absolute_peak_kw_vs_uniform):.2f}",
            "rampRegRebound": f"{rr.mean_secondary_rebound_ramp_kw_per_h_vs_uniform:.2f}",
            "rampRegReboundLo": f"{rr.mean_secondary_rebound_ramp_kw_per_h_vs_uniform_lo95:.2f}",
            "rampRegReboundHi": f"{rr.mean_secondary_rebound_ramp_kw_per_h_vs_uniform_hi95:.2f}",
            "rampRegBillSave": f"{abs(rr.gross_customer_bills_usd_vs_uniform):,.0f}",
        })
    if (OUT / "gpu_benchmark/l4/summary.csv").is_file():
        l4_b = table("gpu_benchmark/l4/summary.csv").query("homes == 12854 and engine == 'cuda_tensor_engine'").set_index("query")
        values.update({
            "lFourScanSec": f"{l4_b.loc['all_months', 'warm_seconds']:.3f}",
            "lFourTariffSec": f"{l4_b.loc['daily_tariff_grid', 'cold_seconds']:.2f}",
            "lFourTariffRateM": f"{l4_b.loc['daily_tariff_grid', 'schedules_per_second'] / 1e6:.1f}",
        })
    if (OUT / "tsfm/l4_auto/multiscale_by_scale.csv").is_file():
        l4_tsfm = table("tsfm/l4_auto/multiscale_by_scale.csv").set_index(["domain", "period", "scale", "model"])
        l4_mint = table("tsfm/l4_auto/chronos2_mint/scores.csv").set_index("method")
        l4_cal = table("tsfm/l4_auto/adapted_conformal_calibration.csv").assign(
            scale=lambda df: df.scale.astype(str)).query(
            "domain == 'losalamos' and scale == '1' and period == 'test'").groupby("method").coverage.mean()
        values.update({
            "cTwoLFourOneMeter": f"{l4_tsfm.loc[('losalamos', 'full_holdout', '1', 'univariate'), 'mean_portfolio_mae']:.4f}",
            "cTwoLFourLaPerMeter": f"{l4_tsfm.loc[('losalamos', 'full_holdout', '119', 'adapted'), 'mae_per_meter_or_apartment_or_home']:.4f}",
            "cTwoLFourLaRawCov": f"{100 * l4_cal['raw']:.2f}",
            "cTwoLFourLaAciCov": f"{100 * l4_cal['aci']:.2f}",
            "cTwoLFourCityMae": f"{l4_tsfm.loc[('residential', 'full_holdout', '12854', 'adapted'), 'mean_portfolio_mae']:.2f}",
            "cTwoLFourCityBlend": f"{l4_tsfm.loc[('residential', 'full_holdout', '12854', 'physical_plus_adapted'), 'mean_portfolio_mae']:.2f}",
            "cTwoLFourZoneMae": f"{l4_tsfm.loc[('zonej', 'full_holdout', 'region', 'adapted'), 'mean_portfolio_mae']:.2f}",
            "cTwoLFourZoneTwSix": f"{l4_tsfm.loc[('zonej', 'postrelease_2026', 'region', 'adapted'), 'mean_portfolio_mae']:.2f}",
            "cTwoMintMae": f"{l4_mint.loc['chronos2_mint_shrink', 'top_mae_kwh']:.3f}",
            "cTwoNeuralMintBlend": f"{l4_mint.loc['neural_chronos2_mint_blend', 'top_mae_kwh']:.3f}",
        })
    if (OUT / "tariff_economics/protection_contracts.csv").is_file():
        contracts = table("tariff_economics/protection_contracts.csv").query("k == 1 and cohort == 'citywide'")
        arms = contracts.set_index(["contract", "enrollment"])
        premium = arms.loc[("monthly_cap_2pct", "opt_out_universal"), "monthly_minus_seasonal_payout_same_enrollees_usd"]
        erosion = arms.loc[("unprotected", "opt_in_adverse_selection"), "adverse_selection_margin_erosion_usd"]
        values.update(cityCapPremium=f"{premium:,.0f}", cityOptInErosion=f"{erosion:,.0f}")
    if (OUT / "tsfm/multiscale_by_scale.csv").is_file():
        mae = tsfm_scales().xs("full_holdout", level="period").mean_portfolio_mae
        operator = tsfm_operator_2026()
        values.update({
            "tsfmOneMeter": f"{mae.loc['losalamos', '1', 'univariate']:.4f}",
            "tsfmMfredBlend": f"{mae.loc['mfred', '390', 'physical_plus_univariate']:.2f}",
            "cTwoPrimaryBlend": f"{mae.loc['residential', '100', 'physical_plus_weather']:.2f}",
            "cTwoMfredBlend": f"{mae.loc['mfred', '390', 'physical_plus_weather']:.2f}",
            "cTwoZonePSeven": f"{operator.loc['weather_plus_operator', 'mae_mw']:.2f}",
        })
    target = ROOT / "report/housing-values.tex"
    target.parent.mkdir(exist_ok=True)
    target.write_text("".join(r"\newcommand{\housing" + k + "}{" + v + "}\n" for k, v in values.items()))


def joint_tariff_card(scenario, cohort):
    path = f"thermal_bilevel/{scenario}/summary.csv"
    scores = table(path).set_index("policy")
    names = {"flat_deadband": "Flat deadband", "wet_only_intra_day": "Wet-only tariff and thermostat",
             "joint": "Joint tariff", "joint_ramp": "Joint tariff with ramp penalty"}
    rows = []
    for policy, name in names.items():
        r = scores.loc[policy]
        rows.append([name, f"{r.max_peak_kw:,.1f}", f"{r.daily_peak_cut_kw:,.1f} [{r.ci_low_kw:,.1f}, {r.ci_high_kw:,.1f}]",
                     f"{r.secondary_rebound_kw_per_hour:,.1f}", f"${r.wholesale_usd:,.0f}", f"{r.max_interior_c:.3f}"])
    r = scores.loc["joint"]
    sign = "−" if r.seasonal_margin_usd < 0 else ""
    return study(
        f"joint-{scenario}", f"Earlier joint tariffs · {cohort}", f"Earlier thermostat and wet-appliance tariffs for {cohort}",
        "Each policy serves the same 12,854 modeled dwellings from July through December 2018. "
        "Brackets give paired seven-day block-bootstrap 95% intervals against the flat deadband.",
        ["Retail policy", "Maximum (kW)", "Mean daily peak cut (kW)", "Secondary rebound (kW/h)",
         "Wholesale cost", "Interior excursion (°C)"], rows,
        [["Joint tariff · seasonal supplier margin", f"{sign}${abs(r.seasonal_margin_usd):,.0f}"],
         ["Joint tariff · monthly rebates", f"${r.monthly_rebates_usd:,.0f}"],
         ["Joint tariff · seasonal rebates", f"${r.seasonal_rebate_usd:,.0f}"],
         ["Joint tariff · winter morning maximum", f"{r.winter_morning_peak_kw:,.0f} kW"]],
        "These earlier runs predate the cooling and tariff corrections. "
        "Households move wet appliances and carry indoor air and thermal mass across midnight. "
        "The two rebate totals apply the same 2% household bill cap under separate monthly or cumulative seasonal settlement.",
        "thermal-bilevel", path,
    )


def cloud_engine_card():
    path = "gpu_benchmark/gcp_cloud/cloud_engine_summary.csv"
    scores = table(path).query("homes == 250000 and phase != 'cache_fill'")
    labels = {"bigquery_serverless": "BigQuery", "dataproc_spark_28vcpu": "Dataproc Spark (28 vCPU)"}
    phases = {"uncached": "Uncached", "bi_repeat": "Cached result", "gcs": "GCS", "hdfs": "HDFS"}
    queries = {"all_months": "All months", "july_partition": "July, partitioned",
               "july_unpartitioned": "July, full layout"}
    rows = [[labels[row.engine], phases[row.phase], queries[row.query], f"{row.seconds:.3f}",
             f"{row.rows_per_second/1e6:.2f}", f"${row.cost_usd:.4f}"] for row in scores.itertuples()]
    return study(
        "cloud-aggs", "Earlier cloud scans", "Earlier cloud timing with Spark filter pushdown off",
        "Query timings include result collection. Throughput uses the number of matching household-hours.",
        ["System", "Read path", "Scope", "Wall time (s)", "Million rows/s", "List cost"], rows,
        [["Annual panel", "2,190,000,000 synthetic household-hours"],
         ["Ledger check", "Exact watt-hours and household counts over 8,760 hours"]],
        "BigQuery may reuse a result. See Spark on GCS and HDFS for the later runs with Parquet pushdown on.",
        "cloud-execution", path,
    )


def main():
    report_values()
    winter_outcomes()
    studies = [manhattan(), refits(), monthly(), external(), weather_scale(), sampling(), roster_settlement(), neural()]
    if (OUT / "dfl/zonej_summary.csv").is_file():
        studies.append(dfl_study())
    if (OUT / "tsfm/multiscale_by_scale.csv").is_file():
        studies.append(tsfm_study())
    if (OUT / "dfl/zonej_summary.csv").is_file():
        studies.append(electrification_card())
    if (OUT / "physical_thermal/physical_2r2c_summary.csv").is_file():
        studies.extend([thermal_mpc_card(), citywide_bilevel_card(), gpu_verifier_card()])
    if (OUT / "tariff_economics/protection_contracts.csv").is_file():
        studies.append(tariff_economics_card())
    if (OUT / "gpu_benchmark/gcp_cloud/run_receipt.json").is_file():
        studies.append(cloud_engine_card())
    for scenario, cohort in (("cooling", "original cooling systems"), ("upgrade12", "Upgrade 12 heat pumps")):
        studies.append(joint_tariff_card(scenario, cohort))
    related = {
        "cloud-aggs": [("Google Cloud job IDs and rates", "outputs/gpu_benchmark/gcp_cloud/run_receipt.json")],
        "registry": [("2024–25 scores", "outputs/registry_contest/metrics.csv")],
        "weather-scale": [("Aggregation figure", "outputs/losalamos_weather/aggregation.png")],
        "roster-settlement": [("Uncertainty by outcome", "outputs/roster_settlement/uncertainty.csv"), ("Reading times", "outputs/validation/rosters/scores.csv"), ("Sampling error by clock", "outputs/validation/rosters/errors.csv")],
        "refits": [("Paired intervals", "outputs/mfred_refits/paired.csv")],
        "dfl-procurement": [("11-zone ST-GAT", "outputs/multizone_nyiso/multizone_stgat_settlement.csv"), ("Manhattan DFL", "outputs/dfl/mfred_summary.csv"), ("100-home DFL", "outputs/dfl/primary100_summary.csv")],
        "tsfm-scale": [("Pre-test blend weights", "outputs/tsfm/validation_weights.csv"),
                       ("Coverage and cost risk", "outputs/tsfm/conformal_calibration.csv"),
                       ("Matched archived coverage", "outputs/tsfm/archived_primary100_calibration.csv"),
                       ("Issued Zone J operator forecasts", "outputs/tsfm/zonej_operator_comparison.csv")],
        "electrification": [("Cohort overview", "outputs/electrification/electrification_overview.json")],
        "thermal-mpc": [("Device and calibration dates", "outputs/physical_thermal/run.json"), ("Hourly state continuity", "outputs/physical_thermal/trajectories.parquet")],
        "citywide-bilevel": [("May–June validation", "outputs/citywide_bilevel/validation.csv"), ("Group tariff and contract study", "docs/tariff-economics.md")],
        "tariff-economics": [("Contract and enrollment results", "outputs/tariff_economics/protection_contracts.csv"),
                             ("Borough and building results", "outputs/tariff_economics/borough_equity.csv")],
        "gpu-verifier": [("Question-level verifier predictions", "outputs/evidence/gpu_verifier/llm_verifier_predictions.csv")],
    }
    for scenario in ("cooling", "upgrade12"):
        base = f"outputs/thermal_bilevel/{scenario}"
        related[f"joint-{scenario}"] = [("Posted rates and decision times", f"{base}/posts.parquet"),
                                        ("Hourly trajectory and settlement", f"{base}/hourly.parquet"),
                                        ("Household bill and rebates", f"{base}/bills.parquet"),
                                        ("Vertex job receipt", f"{base}/vertex_job.json"),
                                        ("SHA-pinned claims", "outputs/evidence/thermal_cards.json")]
    related["joint-upgrade12"].append(("Winter pre-heating and bill outcomes", "outputs/thermal_bilevel/winter_diagnostics.csv"))
    for entry in studies:
        entry["related"] = related.get(entry["key"], [])
    data = ROOT / "dashboard/data"
    data.mkdir(exist_ok=True, parents=True)
    (data / "housing.js").write_text("window.HOUSING=" + json.dumps(studies, ensure_ascii=False, allow_nan=False) + ";\n")
    lines = ["# Measured housing and household sampling", "",
             "This collection retains the earlier comparisons. The [current study](../outputs/validation/README.md) identifies revised price, thermostat, timing and inference results.", "",
             "The Manhattan and Con Edison studies test forecasts on metered residential demand in New York. The Los Alamos studies test individual-meter forecasts and the value of weather at different portfolio sizes. ResStock experiments measure forecast error, sampling error and the effect of sampling on citywide settlement. The price-response and household bills in the main tariff experiment remain simulated. [Open the housing dashboard](../dashboard/lab.html#housing)", ""]
    for s in studies:
        lines += ["## " + s["title"], "", s["unit"], "", "| " + " | ".join(s["columns"]) + " |",
                  "|" + "---|" * len(s["columns"])]
        lines += ["| " + " | ".join(row) + " |" for row in s["rows"]]
        lines += [""] + [f"- {key} — {value}" for key, value in s["facts"]]
        links = [("Methods and sources", s["guide"]), ("Machine-readable results", s["scores"]), *s["related"]]
        lines += ["", s["interpretation"] + " " + " · ".join(f"[{label}](../{path})" for label, path in links), ""]
    (ROOT / "docs/housing-validation.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
