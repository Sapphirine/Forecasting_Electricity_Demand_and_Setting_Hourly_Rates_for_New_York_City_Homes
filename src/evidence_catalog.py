"""Generate source-linked cards for the measured replication and systems experiments."""
import json

import pandas as pd


def add_extensions(root, add):
    def table(path):
        return pd.read_csv(root / path)

    def metadata(path):
        return json.loads((root / path).read_text())

    census = "outputs/citywide/run.json"
    run = metadata(census)
    all_homes = "outputs/citywide/summary.csv"
    original = table(all_homes).query("scope == 'all' and method == 'refitted'").set_index("forecast")
    n = int(original.loc["weather", "homes"])
    add("fullcohort", "How large was the full simulated NYC housing dataset?",
        f"The complete eligible portfolio has {n:,} occupied dwelling models and {run['total_source_quarter_hours']:,} quarter-hour source intervals. The six-month replay produced {run['unique_household_months']:,} distinct household-months. Each dwelling has unit weight.",
        "all/refitted; total_source_quarter_hours and unique_household_months", all_homes, census)
    add("citycost", "What did weather save in the original full-cohort purchasing study?",
        f"In the {n:,}-home simulation, adding weather to the refitted forecast reduced six-month wholesale cost by ${original.loc['no_weather','cost_usd']-original.loc['weather','cost_usd']:,.2f} under the original posted tariffs. Both arms reached {original.loc['weather','maximum_kw']:,.2f} kW peak demand.",
        "all/refitted/weather versus all/refitted/no_weather", all_homes)
    transfer = "outputs/citywide_tariff_contest/summary.csv"
    city = table(transfer).set_index(["purchase", "policy"])
    old, new = city.loc["incumbent", "original"], city.loc["challenger", "selected"]
    add("citypeak", "What happened to peak load when the new tariff transferred to 12,854 homes?",
        f"The mean daily peak fell {old.mean_daily_peak_kw-new.mean_daily_peak_kw:.2f} kW and the six-month maximum fell {old.peak_kw-new.peak_kw:.2f} kW. The model applied the 100-home schedules to all eligible simulated dwellings and used a citywide purchase forecast.",
        "incumbent/original versus challenger/selected", transfer)
    add("citybills", "What happened to customer payments and rebates under the transferred citywide tariff?",
        f"Net charges rose ${new.net_receipts_usd-old.net_receipts_usd:,.2f} versus the original citywide system. {int(new.rebated_homes):,} simulated households received a rebate at least once, for ${new.rebate_usd:,.2f} total. Each monthly bill was limited to {new.maximum_bill_change_pct:.0f}% above its flat reference.",
        "incumbent/original versus challenger/selected; customer receipts and rebates", transfer)
    grid = "outputs/purchase_contest/forecast_scores.csv"
    scores = table(grid).query("year == 2026").set_index("model")
    add("grid2026", "How accurate were the measured 2026 NYC grid load forecasts?",
        f"Across {int(scores.loc['combined','hours']):,} Zone J hours from January–October 2026, mean absolute error was {scores.loc['incumbent','mae_mw']:.2f} MW for the previous weather regression, {scores.loc['local_champion','mae_mw']:.2f} locally, {scores.loc['operator_only','mae_mw']:.2f} for NYISO alone and {scores.loc['combined','mae_mw']:.2f} for the local/operator blend selected before evaluation.",
        "2026/incumbent, local_champion, operator_only, combined", grid)
    pairs = "outputs/purchase_contest/combined_comparisons.csv"
    gains = table(pairs).query("year == 2026").set_index("comparator")
    op = gains.loc["operator_only"]
    add("operator_ci", "Is the combined model's advantage over NYISO's published forecast certain?",
        f"The frozen combination led the raw P-7 operator by {op.mae_reduction_mw:.2f} MW in January–October 2026. Its paired seven-day-block 95% interval was {op.mae_ci_low:.2f} to +{op.mae_ci_high:.2f} MW, including zero.",
        "2026/operator_only/mae_reduction_mw and confidence limits", pairs)
    g = gains.loc["incumbent"]
    add("gridcost", "What was the purchasing value of buying the combined 2026 grid forecast?",
        f"The point purchase for the local/NYISO combination saved {g.saving_usd_per_mwh:+.3f} dollars per delivered MWh versus the prior weather model, a cost increase. The paired 95% savings interval was {g.saving_ci_low:+.3f} to {g.saving_ci_high:+.3f} dollars/MWh.",
        "2026/incumbent/saving_usd_per_mwh", pairs)
    purchase = "outputs/purchase_contest/purchase_scores.csv"
    bid = table(purchase).query("year == 2026 and selected").iloc[0]
    add("spread", "Did the 60-day price-spread purchasing rule pay for its trading costs?",
        f"Redistributing up to 5% of each hourly purchase within its day lost ${-bid.net_saving_usd_per_mwh:.4f} per delivered MWh in January–October 2026 versus buying the combined forecast. Friction was ${bid.friction_usd:,.0f} in the hypothetical whole-zone settlement.",
        "2026/selected spread_60d/net savings and friction", purchase)
    neural = "outputs/zone_neural/operator_check.csv"
    nets = table(neural).query("year == 2026 and stage == 'test'").set_index("model")
    add("neuralgrid", "What did substituting a neural local model into the NYISO blend achieve?",
        f"With the same operator weight the exploratory neural combination reduced 2026 MAE from {nets.loc['original_combined','mae_mw']:.2f} to {nets.loc['neural_combined','mae_mw']:.2f} MW. The neural local estimate alone scored {nets.loc['neural_local','mae_mw']:.2f} MW. This test was designed after the original 2026 findings.",
        "test/2026/original_combined, neural_combined, neural_local", neural)
    hardware = "outputs/zone_neural/hardware.csv"
    device = table(hardware).set_index("device")
    add("hardware", "How fast was the grid neural network on the laptop CPU and GPU?",
        f"The Zone J network experiment took {device.loc['cpu','seconds_total']:.1f} s on {int(device.loc['cpu','thread_count'])} CPU threads and {device.loc['cuda','seconds_total']:.1f} s on the {device.loc['cuda','hardware']} using CUDA. These timings apply to this measured configuration.",
        "cpu and cuda/seconds_total", hardware)
    registry = "outputs/registry_contest/metrics.csv"
    monthly = table(registry).query("year == 'combined'").set_index("model")
    add("registry", "Did weather improve actual residential ZIP-level monthly usage forecasts?",
        f"Across 2024–2025, the selected weather-adjusted template reduced Con Edison MAE from {monthly.loc['latest','mae_kwh_account']:.2f} to {monthly.loc['selected','mae_kwh_account']:.2f} kWh per account-month versus the last available year. Account-weighted MAE fell from {monthly.loc['latest','account_weighted_mae']:.2f} to {monthly.loc['selected','account_weighted_mae']:.2f}.",
        "combined/latest and selected/error metrics", registry)
    regdesign = "outputs/registry/design.json"
    rd = metadata(regdesign)
    add("registry_scope", "How much measured utility billing data were evaluated?",
        f"The New York Utility Energy Registry comparison scored {int(monthly.loc['selected','zip_months']):,} ZIP-months across {int(monthly.loc['selected','zips'])} NYC ZIP codes. The {rd['unique_test_months']} test months are in 2024 and 2025. These are utility-reported residential-account aggregates.",
        "combined/selected/zips and zip_months; unique_test_months", registry, regdesign)
    years = "outputs/multiyear/metrics.csv"
    y = table(years).query("study == 'paired_homes' and year == 2018").set_index("model")
    add("pairedyears", "Did a weather model trained in 2012 transfer to 2018?",
        f"For the first 250 paired building models the 2012-trained ridge scored {y.loc['weather','mae']:.2f} kWh hourly MAE with weather versus {y.loc['history','mae']:.2f} for the history-only fit. The 2018 test spanned {int(y.loc['weather','hours']):,} hours after demand-lag warmup.",
        "paired_homes/2018/history and weather", years)
    homes = "outputs/residential_contest/metrics.csv"
    residential = table(homes).query("stage == 'test'").set_index(["study", "model"])
    for card_id, study, title, cohort in [
        ("replication250", "new250", "Did the model improve the second disjoint 250-home cohort?", "additional 250 models trained in 2012"),
        ("home_models", "primary100", "Did the two-airport regression/tree mixture improve the 100 pricing homes?", "primary 100 pricing homes"),
    ]:
        before, after = (residential.loc[study, model] for model in ("incumbent", "selected_kwh"))
        add(card_id, title, f"In the {cohort}, portfolio error fell from {before.mae_kwh:.2f} to {after.mae_kwh:.2f} kWh per evaluation hour in 2018 ({100*(1-after.mae_kwh/before.mae_kwh):.1f}%). The households are ResStock simulations.",
            f"{study}/test/incumbent and selected_kwh", homes)
    rates = "outputs/tariff_contest/summary.csv"
    tariffs = table(rates).query("period == 'test'").set_index(["arm","rule"])
    a,b = tariffs.loc["incumbent","original_posted"],tariffs.loc["challenger","risk1_price"]
    add("tariff100", "How did the revised forecast and peak-risk tariff perform on 100 homes?",
        f"The joint change cut six-month wholesale spending by ${a.cost_usd-b.cost_usd:.2f} and the maximum by {a.peak_kw-b.peak_kw:.3f} kW on previously examined 2018 dates. The supplier still had a ${-b.margin_usd:,.2f} simulated energy-margin deficit.",
        "test/incumbent/original_posted versus challenger/risk1_price", rates)
    bills = "outputs/tariff_contest/bill_comparison.json"
    ledger = metadata(bills)
    add("tariffbills", "Whose bills rose under the new 100-home tariff, and why did margin improve?",
        f"Net customer payments rose ${ledger['net_bill_difference_usd']:.2f} against the old system; procurement fell ${a.cost_usd-b.cost_usd:.2f}. {ledger['paid_more_than_original']} of {ledger['household_months']} household-months paid over half a cent more. The median increase was ${ledger['median_month_difference_usd']:.2f}; each bill respected the 2% flat-reference cap.",
        "test joint change; matched household-months", rates,bills)
    temporal = "outputs/temporal/metrics.csv"
    temporal_results = table(temporal).set_index("model")
    cnn, ridge = temporal_results.loc["temporal_weather_cpu"], temporal_results.loc["ridge_weather"]
    add("cnn", "How did the one-dimensional temporal CNN compare with ridge on residential load?",
        f"The weather convolution on CPU scored {cnn.mae:.2f} kWh hourly MAE versus {ridge.mae:.2f} for weather ridge on the same {int(cnn.n_hours):,} hours of the 100-home test.",
        "temporal_weather_cpu and ridge_weather/point forecast", temporal)
    add("intervals", "What coverage did the nominal 80% residential forecast bands achieve?",
        f"The CPU temporal weather model's empirical interval coverage was {100*cnn.coverage:.2f}% across {int(cnn.interval_hours):,} hours; the mean width was {cnn.mean_width_kwh:.2f} kWh. The matching ridge intervals covered {100*ridge.coverage:.2f}%.",
        "temporal_weather_cpu and ridge_weather/coverage and width", temporal)
    hedge = "outputs/hedging/frontier.csv"
    risk = table(hedge).query("arm == 'weather'").set_index("rule")
    add("tailrisk", "How did a 90th-percentile hedge change daily expected shortfall and surplus?",
        f"On {int(risk.loc['q90','days'])} flat-rate weather days, the cost of the worst 5% of days (95% CVaR) averaged ${risk.loc['q90','daily_cvar95_usd']:.2f} for q90 versus ${risk.loc['point','daily_cvar95_usd']:.2f} for the point buy. Surplus energy rose from {risk.loc['point','surplus_kwh']/1000:.2f} to {risk.loc['q90','surplus_kwh']/1000:.2f} MWh.",
        "weather/point and q90/daily_cvar95_usd and surplus_kwh", hedge)
    station = "outputs/stations/point_scores.csv"
    airports = table(station).set_index("model")
    add("station", "Did weighting the two airport forecasts help the original regression?",
        f"The validation-selected KLGA/KJFK mix scored {airports.loc['validation_mix','mae_kwh']:.3f} kWh hourly MAE, versus {airports.loc['ridge_weather','mae_kwh']:.3f} for LaGuardia and {airports.loc['jfk','mae_kwh']:.3f} for JFK alone on the original household test.",
        "validation_mix, ridge_weather, jfk; mae_kwh", station)
    thermal = "outputs/thermal/exposure.csv"
    cool = table(thermal).set_index("hours_group")
    add("cooling", "How much air conditioning coincided with the largest demand peaks?",
        f"Cooling used {cool.loc['coincident_peak','mean_cooling_kw']:.2f} kW at the {cool.loc['coincident_peak','mean_demand_kw']:.2f} kW 100-home peak. Across the top {int(cool.loc['top_one_percent','hours'])} hours cooling accounted for {100*cool.loc['top_one_percent','cooling_share']:.1f}% of energy, versus {100*cool.loc['top_one_percent','movable_appliance_share']:.1f}% for movable wet appliances.",
        "coincident_peak and top_one_percent", thermal)
    ramp = "outputs/load_shape/summary.csv"
    shape = table(ramp).query("period == 'all' and forecast == 'weather' and cohort == 'primary_100'").set_index("policy")
    add("ramp", "How did the tariff affect hour-to-hour demand ramps?",
        f"Under weather-informed optimized prices, mean absolute hourly ramp was {shape.loc['optimized','mean_absolute_ramp_kw']:.3f} kW, versus {shape.loc['flat','mean_absolute_ramp_kw']:.3f} under flat retail prices for the same modeled homes.",
        "primary100/weather/all/flat and optimized", ramp)
    stream = "outputs/stream/evidence.json"
    events = metadata(stream)
    add("crash", "How did the SQLite event stream recover from the worker crash and duplicate messages?",
        f"The restarted consumer suppressed {events['duplicates']} duplicates and accepted {events['accepted_after_watermark']} late corrections. Its final ledger reconciled {events['hourly_settlements']:,} hourly settlements and {events['household_bills']:,} protected household-month/cap rows.",
        "fault recovery, duplicates and reconciled ledgers", stream)
    add("lineage", "What could the RDF and SPARQL decision provenance trace?",
        f"The graph supported {events['sparql_queries']} SPARQL queries over {events['decision_paths']} forecast-arm/day paths and {events['linked_monthly_ledgers']} linked monthly ledgers. {events['forecasts_with_verified_cycles']} weather forecasts had verified pre-purchase cycles.",
        "decision_paths, linked_monthly_ledgers, forecasts_with_verified_cycles", stream)
    others = "outputs/transfer/evidence.json"
    tr = metadata(others)
    add("transfer900", "How much 900-home transfer saving came from the scaled purchase?",
        f"For {tr['transfer_homes']} disjoint simulated homes, procurement fell ${tr['weather_procurement_saving_usd']:,.2f}; ${tr['purchase_quantity_component_usd']:,.2f} came from the scaled purchase and ${tr['realized_delivery_component_usd']:.2f} from changed delivery. The market dates were shared with the first 100.",
        "transfer_homes and purchase/delivery decomposition", others)
    recovery = "data/forecast_upgrade/july_dispatch_recovery.json"
    prices = metadata(recovery)
    add("missingprice", "How were missing July 2026 real-time wholesale prices reconstructed?",
        f"The pipeline recovered {prices['original_missing_hourly_prices']} missing Zone J hourly real-time prices by duration-weighting dispatch intervals and checked {prices['overlap_with_published_hourly_prices']} overlapping official prices, with a maximum discrepancy of ${prices['maximum_overlap_difference_usd_mwh']:.3f}/MWh.",
        "original_missing_hourly_prices, overlap and maximum difference", recovery)


def add_problem_studies(root, add):
    """Pin the inputs and row selectors for each decision, physical or system comparison."""
    def table(path):
        return pd.read_csv(root / path)

    quanto = "outputs/multizone_nyiso/quanto_decomposition.csv"
    row = table(quanto).query("portfolio == 'MFRED-390' and rule == 'refit_weather'").iloc[0]
    add("quanto_covariance", "Why did the Manhattan weekly weather refit cost more despite lower forecast error?",
        f"The Bessembinder–Lemmon decomposition attributes ${row.delta_covariance_term_usd:.2f} of the "
        f"${row.delta_cost_usd:.2f} extra 2022 procurement cost to the change in covariance between load error "
        f"and the settlement spread. The change in mean spread times mean error contributed ${row.delta_mean_term_usd:.2f}. "
        "This comparison uses the archived MFRED refit and frozen forecasts.",
        "MFRED-390 / refit_weather vs frozen_weather / delta_cost_usd and both additive terms", quanto)

    ablation = "outputs/multizone_nyiso/ablation.csv"
    settlements = "outputs/multizone_nyiso/multizone_stgat_settlement.csv"
    loss = table(ablation).query("fold_year == 2022").groupby("model").spread_nll.mean()
    savings = table(settlements).query("period == '2022_2026_pooled'").set_index("rule").net_saving_usd_per_mwh
    decisions = "outputs/multizone_nyiso/stgat_dfl_johnsons_su_cvar/settlement.csv"
    graph = table(decisions).query("cap == 0.15 and period == '2022_2026_pooled' and reference_purchase == 'archived_combined'").iloc[0]
    add("multizone_gat", "What did the 11-zone NYISO graph attention and Johnson SU price distribution achieve?",
        f"Across seeds on the 2022 fold, mean spread negative log likelihood was {loss.stgat_gaussian:.2f} "
        f"with graph attention and Gaussian errors, and {loss.stgat_johnsons_su_quanto_aci:.2f} with Johnson’s SU. "
        f"The 11-zone spatio-temporal GAT hedge saved ${savings.multizone_stgat_johnsons_su:.4f}/MWh versus a point "
        f"purchase over 2022–2026. Single-zone decision-focused purchasing saved ${savings.single_zone_dfl:.4f}/MWh."
        " The four-head CVaR graph saved "
        f"${graph.net_saving_usd:,.0f} against the archived combined purchase on {graph.days:,} matched days.",
        "2022 ablation and 2022–26 pooled net settlement with movement friction", ablation, settlements, decisions)

    scaling = "outputs/mfred_hierarchy/scaling.csv"
    small, large = (table(scaling).set_index("groups").loc[k] for k in (1, 26))
    add("mfred_scaling", "How did archived weather procurement value scale from 15 to 390 Manhattan apartments?",
        f"On {int(large.matched_hours):,} common hours in 2022, the mean savings from weather versus history were "
        f"${small.weather_saving_usd_per_mwh:.2f}/MWh for portfolios of one 15-apartment MFRED group and "
        f"${large.weather_saving_usd_per_mwh:.2f}/MWh across all 26 groups "
        f"(seven-day block 95% interval ${large.weather_saving_usd_per_mwh_lo95:.2f} to ${large.weather_saving_usd_per_mwh_hi95:.2f}/MWh).",
        "groups=1,26 / weather_saving_usd_per_mwh and paired interval", scaling)

    reconciliation = "outputs/mfred_hierarchy/reconciliation.csv"
    hierarchy = table(reconciliation).set_index("method")
    direct, panel, mint = (hierarchy.loc[m] for m in ("direct_top_down", "global_panel_bottom_up", "mint_shrinkage"))
    mint_scores = "outputs/tsfm/l4_auto/chronos2_mint/scores.csv"
    reconciled = table(mint_scores).set_index("method")
    chronos = reconciled.loc["chronos2_mint_shrink"]
    blend = reconciled.loc["neural_chronos2_mint_blend"]
    add("mfred_mint", "How did MinT shrinkage reconciliation change the Manhattan 26-group aggregate forecast?",
        f"The direct 390-apartment forecast scored {direct.hourly_mae_kwh:.2f} kWh MAE. Summing the shared group "
        f"network scored {panel.hourly_mae_kwh:.2f} and coherent MinT scored {mint.hourly_mae_kwh:.2f} using "
        f"2021 validation covariance. MinT daily peak MAE was {mint.peak_mae_kw:.2f} kW and its 2022 procurement "
        f"cost was ${mint.procurement_cost_usd:,.2f}, versus ${panel.procurement_cost_usd:,.2f} bottom-up."
        f" On {int(blend.hours):,} common hours the L4-tuned Chronos-2 MinT forecast scored {chronos.top_mae_kwh:.3f} kWh. "
        f"The validation-selected {blend.chronos_weight:.0%} Chronos blend with the neural forecast scored {blend.top_mae_kwh:.3f} kWh.",
        "portfolio-total MinT and L4 matched-hour neural/Chronos blend", reconciliation, mint_scores)

    weather = "outputs/mfred_hierarchy/weather_uncertainty_ablation.csv"
    evening = "outputs/mfred_hierarchy/evening_bias.csv"
    ridge = table(weather).query("recipe=='mfred_ridge' and stage=='test'").set_index("arm")
    event = table(evening).query("period=='2022-07-12' and formulation=='mf'").set_index("design")
    add("weather_soft_hinges", "Did Taylor–Buizza soft temperature hinges and masonry thermal inertia fix the July 12 evening peak?",
        f"The 2021-selected Gaussian expected hinges and 24/72-hour accumulation reduced 2022 MFRED hourly MAE "
        f"from {ridge.loc['point','mae_kwh']:.2f} to {ridge.loc['soft_inertia','mae_kwh']:.2f} kWh. On July 12 "
        f"the point-hinge model underestimated the evening maximum by {abs(event.loc['point','signed_peak_bias_kw']):.2f} kW "
        f"and soft hinges with inertia underestimated it by {abs(event.loc['soft_inertia','signed_peak_bias_kw']):.2f} kW.",
        "mfred_ridge / test / point and soft_inertia; 2022-07-12 / mf / signed_peak_bias_kw", weather, evening)

    crossover = "outputs/tsfm/multiscale_by_scale.csv"
    scales = table(crossover).query("domain=='losalamos' and period=='full_holdout'").set_index(["scale", "model"])
    add("chronos_crossover", "Where did Chronos-2 beat physical weather regression as Los Alamos meters aggregated?",
        f"Across {int(scales.loc[('1','univariate'),'common_hours']):,} matched hours, univariate Chronos-2 scored "
        f"{scales.loc[('1','univariate'),'mean_portfolio_mae']:.3f} kWh mean individual-meter MAE versus "
        f"{scales.loc[('1','baseline'),'mean_portfolio_mae']:.3f} for the physical baseline. At 119 meters the "
        f"corresponding portfolio errors were {scales.loc[('119','univariate'),'mean_portfolio_mae']:.2f} and "
        f"{scales.loc[('119','baseline'),'mean_portfolio_mae']:.2f} kWh. The crossover study also covers "
        "Manhattan groups, two simulated NYC cohorts and Zone J.",
        "losalamos / full_holdout / scale 1,119 / baseline and univariate", crossover)

    adapted = "outputs/tsfm/full_finetune/multiscale_by_scale.csv"
    checkpoints = "outputs/tsfm/full_finetune/full_fit_model_receipts.csv"
    fit = table(checkpoints).set_index("domain").loc["mfred"]
    scored = table(adapted).query("domain=='mfred' and scale=='390' and period=='full_holdout'").set_index("model")
    add("chronos_finetune", "How much did full Chronos-2 domain fine-tuning improve the Manhattan total?",
        f"BF16 parameter training used {int(fit.training_windows):,} MFRED pre-test windows at learning rate "
        f"{fit.learning_rate:g} and selected checkpoint step {int(fit.best_step)} on validation. At 390 apartments, "
        f"2022 MAE was {scored.loc['weather','mean_portfolio_mae']:.2f} kWh for issued-weather Chronos-2 "
        f"and {scored.loc['adapted','mean_portfolio_mae']:.2f} after full adaptation. The validation-weighted "
        f"physical/adapted blend scored {scored.loc['physical_plus_adapted','mean_portfolio_mae']:.2f} kWh.",
        "MFRED fit receipt; mfred / 390 / full_holdout / weather, adapted and physical_plus_adapted", checkpoints, adapted)

    calibration = "outputs/tsfm/archived_primary100_calibration.csv"
    calibrated_risk = "outputs/tsfm/full_finetune/adapted_conformal_calibration.csv"
    risk = table(calibrated_risk).query("domain=='residential' and scale=='100' and method=='aci' and period=='test'").iloc[0]
    ci = table(calibration).set_index("method")
    add("chronos_aci", "Did online adaptive conformal inference repair the archived Chronos-2 interval coverage?",
        f"After a {int(ci.loc['aci','seed_days'])}-day seed period, raw 80% weather quantiles covered "
        f"{ci.loc['raw','matched_coverage']:.2%} and adaptive conformal inference covered {ci.loc['aci','matched_coverage']:.2%} "
        f"on the same {int(ci.loc['aci','matched_evaluation_hours']):,} primary-home hours. Mean width grew from "
        f"{ci.loc['raw','matched_mean_width_kwh']:.2f} to {ci.loc['aci','matched_mean_width_kwh']:.2f} kWh. "
        f"Updates used settled errors with a {ci.loc['aci','settlement_embargo_hours']:.0f}-hour embargo. In the separate "
        f"full fine-tune, the validation-selected interval hedge scored ${risk.validated_daily_cvar95_usd:.2f} daily "
        f"procurement CVaR95 versus ${risk.median_daily_cvar95_usd:.2f} for buying the median.",
        "archived primary100 / raw and aci; full fine-tune residential / 100 / test / aci", calibration, calibrated_risk)

    thermal = "outputs/physical_thermal/physical_2r2c_summary.csv"
    r = table(thermal).query("scenario=='citywide_summer_cooling_2r2c' and policy=='decentralized_tariff_mpc'").iloc[0]
    closed = table(thermal).query("scenario=='citywide_summer_cooling_2r2c' and policy=='closed_loop_neural_thermostat'").iloc[0]
    add("thermal_2r2c", "How much peak relief did continuous Bacher–Madsen 2R2C thermostat control deliver citywide?",
        f"In {int(r.homes):,} simulated homes, decentralized model predictive thermostat control cut the mean "
        f"daily peak by {r.daily_peak_cut_kw:.2f} kW versus flat deadband control (95% interval "
        f"{r.peak_cut_ci95_lo:.2f} to {r.peak_cut_ci95_hi:.2f} kW). Its maximum indoor temperature excursion "
        f"was {r.max_indoor_temp_excursion_c:.2f} °C. The closed-loop neural thermostat reached a season maximum "
        f"of {closed.max_peak_kw:,.0f} kW. Its weather-informed procurement cost was ${closed.weather_cost_usd:,.0f} "
        f"versus ${closed.lag7_cost_usd:,.0f} with the seven-day-lag purchase.",
        "citywide_summer_cooling_2r2c / decentralized_tariff_mpc", thermal)

    overview = "outputs/electrification/electrification_overview.json"
    policies = "outputs/electrification/summary.csv"
    e = json.loads((root / overview).read_text())
    hpwh = table(policies).query("portfolio=='electrified_upgrade12_wet_plus_hpwh' and policy=='stackelberg_gpu'").iloc[0]
    add("winter_heat_pumps", "How large was the upgrade 12 winter heat-pump peak, and what did water-heater flexibility achieve?",
        f"Across {e['buildings_total']} matched ResStock homes, source upgrade 12 winter demand peaked at "
        f"{e['electrified_winter_peak_kw']:.2f} kW and summer at {e['electrified_summer_peak_kw']:.2f} kW. "
        f"The electrified wet-appliance plus heat-pump water-heater Stackelberg schedule reduced the mean "
        f"daily peak {hpwh.mean_daily_peak_reduction_vs_flat_kw:.2f} kW versus flat. These winter-inversion "
        "and flexibility results are modeled.",
        "electrified winter/summer peak; electrified_upgrade12_wet_plus_hpwh / stackelberg_gpu", overview, policies)

    bilevel = "outputs/citywide_bilevel/citywide_12854_bilevel_summary.csv"
    selection = "outputs/citywide_bilevel/validation.csv"
    leader = table(bilevel).query("purchase_rule=='quanto'").iloc[0]
    add("bilevel_clock", "What did the two-stage citywide Stackelberg leader achieve with a pre-clearing Quanto purchase?",
        f"At 04:00 D−1 the supplier fixed its purchase using pre-clearing information. At 16:00 it observed cleared "
        f"day-ahead prices and set a tariff calibrated on shifted predicted demand. May–June validation selected "
        f"the leader settings. Across {int(leader.homes):,} homes the mean daily peak fell "
        f"{leader.daily_peak_cut_vs_flat_kw:.2f} kW versus flat, and the fixed-schedule Quanto purchase saved "
        f"${leader.fixed_schedule_hedge_saving_vs_ridge_usd:,.2f} versus ridge over {int(leader.days)} days.",
        "selected validation settings; purchase_rule=quanto / fixed_schedule_hedge_saving_vs_ridge_usd", selection, bilevel)

    clusters = "outputs/tariff_economics/cluster_tariffs.csv"
    row = table(clusters).set_index("k").loc[8]
    penalty = "outputs/tariff_economics/ramp_regularized/comparison.csv"
    ramp = table(penalty).query("arm == 'ramp_regularized'").iloc[0]
    add("cluster_rebound", "Did eight cluster tariffs reduce synchronized rebound compared with one broadcast price?",
        f"Across {int(row.days)} days and {int(row.households):,} simulated homes, eight pre-test usage groups "
        f"increased the mean secondary off-peak rebound ramp by {row.mean_secondary_rebound_ramp_kw_per_h_vs_uniform:.2f} kW/h "
        f"and the mean daily maximum by {row.mean_daily_max_kw_vs_uniform:.2f} kW relative to uniform pricing. "
        f"Gross customer bills fell ${-row.gross_customer_bills_usd_vs_uniform:,.2f}."
        f" With the validated ramp penalty, eight-group rebound changed by "
        f"{ramp.mean_secondary_rebound_ramp_kw_per_h_vs_uniform:+.2f} kW/h versus uniform.",
        "k=8 / differences relative to k=1", clusters, penalty)

    contracts = "outputs/tariff_economics/protection_contracts.csv"
    ledgers = table(contracts).query("cohort=='citywide' and k==8")
    universal = ledgers.query("enrollment=='opt_out_universal'").set_index("contract")
    month, season, hedge = (universal.loc[key] for key in ("monthly_cap_2pct", "seasonal_cap_2pct", "borenstein_twopart_hedged"))
    add("bill_protection", "How did cumulative seasonal bill protection and the Borenstein two-part baseline hedge compare?",
        f"With the same eight-group schedules for {int(season.household_months):,} simulated household-months, "
        f"2% rebates totaled ${month.rebate_usd:,.2f} with monthly settlement and ${season.rebate_usd:,.2f} "
        f"with a cumulative six-month cap. The Borenstein two-part contract priced frozen baseline use at the flat "
        f"rate and deviations dynamically. With zero shifting the hedge raised aggregate bills "
        f"${hedge.contract_structural_change_usd:,.2f} versus flat. Active shifting saved ${hedge.contract_active_gain_usd:,.2f}, "
        f"leaving a net increase of ${hedge.net_bill_change_usd:,.2f}.",
        "citywide / k=8 / opt_out_universal / monthly and seasonal caps and borenstein_twopart_hedged", contracts)
    geography = "outputs/tariff_economics/borough_equity.csv"
    opt = ledgers.query("contract=='seasonal_cap_2pct' and enrollment=='opt_in_adverse_selection'").iloc[0]
    borough = table(geography).query("cohort=='citywide' and k==8 and contract=='seasonal_cap_2pct' and enrollment=='opt_out_universal' and stratum=='borough'").set_index("group")
    add("enrollment_equity", "How did rational opt-in and borough bill impacts vary under seasonal protection?",
        f"Among {int(opt.homes):,} simulated homes offered the eight-group seasonal cap, {int(opt.enrolled_homes):,} "
        f"opted in based on pre-test structural bill expectations. Supplier margin eroded by "
        f"${opt.adverse_selection_margin_erosion_usd:,.2f} relative to universal enrollment. With universal coverage, "
        f"six-month net bills fell ${-borough.loc['Brooklyn','net_bill_change_usd_per_home']:.2f} per Brooklyn home "
        f"and rose ${borough.loc['Manhattan','net_bill_change_usd_per_home']:.2f} per Manhattan home.",
        "citywide / k=8 / seasonal_cap_2pct / opt-in margin erosion; opt-out universal borough net bills", contracts, geography)

    systems = "outputs/gpu_benchmark/summary.csv"
    timing = table(systems).query("homes==12854")
    engines = timing.query("query=='all_months'").set_index("engine")
    gpu = engines.loc["cuda_tensor_engine"]
    extra_paths, panel_times, tariff_times = [], [], []
    # The frozen question suite was scored against the original CUDA and L4 cards.
    # The additional cloud runs are published in systems_cards.json.
    source = "outputs/gpu_benchmark/l4/summary.csv"
    if (root / source).is_file():
        matched = table(source).query("homes==12854 and engine=='cuda_tensor_engine'").set_index("query")
        extra_paths.append(source)
        panel_times.append(f"L4 took {matched.at['all_months', 'warm_seconds']:.2f} s on the same annual panel.")
        rate = matched.at["daily_tariff_grid", "schedules_per_second"]
        batch = matched.at["daily_tariff_grid", "household_batch"]
        tariff_times.append(f"L4 ran {rate/1e6:.2f} million schedules/s at a batch of {int(batch):,} homes.")
    add("cuda_panel", "How fast did Arrow, Spark and CUDA aggregate the simulated citywide hourly panel?",
        f"On {int(gpu.rows):,} modeled household-hours ({int(gpu.source_quarter_hour_equivalents):,} source "
        f"quarter-hour equivalents), the warm all-months reduction took {engines.loc['pyarrow_cpu_1t','warm_seconds']:.3f} s "
        f"in one-thread PyArrow, {engines.loc['spark_local_8t','warm_seconds']:.3f} s in eight-thread Spark "
        f"and {gpu.warm_seconds:.3f} s in streaming CUDA. Integer watt-hour totals matched." + (" " + " ".join(panel_times) if panel_times else ""),
        "homes=12854 / panel_aggregation / all_months / warm_seconds", systems, *extra_paths)
    sched = timing.query("query=='daily_tariff_grid'").set_index("engine")
    g, cpu = sched.loc["cuda_tensor_engine"], sched.loc["numpy_cpu"]
    add("cuda_schedules", "How much throughput did CUDA gain for batched household appliance schedules?",
        f"For {int(g.homes):,} homes, {int(g.candidates)} tariffs and {int(g.days)} days, warm CUDA ran "
        f"{g.schedules_per_second/1e6:.2f} million schedules/s against NumPy’s {cpu.schedules_per_second/1e6:.2f} "
        f"million/s. Warm execution times were {g.warm_seconds:.2f} s and {cpu.warm_seconds:.2f} s respectively. "
        "The benchmark compares the same bounded appliance response." + (" " + " ".join(tariff_times) if tariff_times else ""),
        "homes=12854 / tariff_optimization / daily_tariff_grid / schedules_per_second and warm_seconds", systems, *extra_paths)
