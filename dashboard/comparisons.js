"use strict";
window.NYCComparisonViews = function({el, options, makeTable, d3}) {

// Each view names its published CSV, comparison dimension, conditioning variables
// and measures. Confidence limits always come from the same row as the estimate.
// Keep file identity separate from columns with the same name (source, adaptation).
const rosters = ["100","1000","12854"];
const nested = name => ({files:rosters.map(n => "validation/nested/" + n + "/" + name), versions:rosters});
const equipment = ["cooling","upgrade12"];
const thermalFiles = name => ({files:equipment.map(mode => "validation/thermal/" + mode + "/" + name), versions:equipment});
const comparisonStudies = {
  dispatch: {
    name:"Dispatch prices", title:"How much does within-hour allocation change cost?",
    design:"For the same 100 homes, compare published hourly prices with dispatch prices weighted by actual duration. Spread each order evenly over the hour. Allocate delivery uniformly, by public Zone J load, or by simulated quarter-hour demand with uniform arrivals. The utility’s account allocation is unknown.",
    file:"validation/dispatch_sensitivity",by:"method",filters:[],
    metrics:[["combined_usd","Total saving ($)"],["purchase_usd","Order contribution ($)"],["demand_usd","Demand contribution ($)"],["cost_HH_usd","Historical inputs ($)"],["cost_WW_usd","Issued guidance ($)"]],
  },
  weatherValue: {
    name: "Morning and afternoon value", title: "Where did issued weather change cost?",
    design: "The order changes first, with delivered demand fixed. Next, the new order enters the supplier’s margin screen. Finally, weather enters the price signal. The last two changes together measure the demand response contribution. Reversing their order redistributes the two terms. Each row covers the same 184 days.",
    ...nested("effects"), by:"pair", filters:["roster"], labels:{HW:"Ridge pair",PF:"Same tree settings + past observations"},
    metrics:[["purchase_usd","Morning purchase saving ($)"],["response_usd","Total from changed demand ($)"],["screen_usd","Screen first ($)"],["signal_usd","Then price signal ($)"],["signal_first_usd","Signal first ($)"],["screen_second_usd","Then screen ($)"],["combined_usd","Combined ($)"],["without_top5_usd","Without five largest gains ($)"],["changed_post_hours","Different posted prices (hours)"]],
  },
  shapes: {
    name:"Temperature models", title:"Does the best model depend on the tuning grid?",
    design:"Use identical delivery hours within each sample. Compare order costs at fixed demand. The original penalty is 300 for 100 simulated homes and 1 for the Manhattan meters. The wider grid adds 1,000. A shared penalty minimizes average validation error across specifications.",
    file:"validation/weather_models/scores",by:"model",filters:["study","tuning"],defaults:{study:"resstock",tuning:"published_penalty"},
    labels:{original:"Original history",original_weather:"Original weather",calendar:"Calendar",calendar_cubic:"Calendar + cubic",past:"Past observations",issued:"Past + issued",wall:"Issued · civil lags",extended:"Expanded calendar + past",extended_cubic:"Expanded + cubic",extended_spline:"Expanded + spline",bounded_spline:"Spline · scale floor"},
    metrics:[["mae_kwh","Mean absolute error (kWh)"],["cost_usd","Purchase cost ($)"],["alpha","Ridge penalty"],["validation_mae_kwh","Validation error (kWh)"],["rmse_kwh","Root mean square error (kWh)"]],
  },
  weatherPairs: {
    name:"Weather and order costs", title:"Which forecast changes lowered procurement cost?",
    design:"Each row replaces one forecast with another. A positive value indicates lower cost at observed wholesale prices. Intervals use paired daily blocks. The adjusted test covers all error and cost differences within each sample, penalty rule and block length.",
    file:"validation/weather_models/intervals",by:"change",filters:["family","tuning","block_days"],defaults:{family:"manhattan",tuning:"published_penalty",block_days:28},
    metrics:[["estimated_total","Saving ($)","lo_total","hi_total"],["positive_days","Days with lower cost"],["negative_days","Days with higher cost"],["p_holm","Holm-adjusted p-value"]],
  },
  residualOrders: {
    name:"Order above or below forecast",title:"What did an extra purchase buy?",
    design:"Adjust the order by a past load residual quantile from the same six-hour band, subject to a 15% limit. Compare 169 matched days at flat demand. These rules may change total purchases and have no fee in this test.",
    file:"validation/season/hedges",by:"rule",filters:["arm"],defaults:{arm:"weather"},
    metrics:[["saving_usd","Saving vs point order ($)"],["adjustment_mwh","Change in purchases (MWh)"],["overbook_mwh","Surplus (MWh)"],["underbook_mwh","Shortfall (MWh)"],["tail_daily_loss_usd","Worst 5% daily incremental cost ($)"],["worse_days","Days with higher cost"]],
  },
  rosterClock: {
    name:"Reading time and sampling",title:"Does the last meter reading change the saving?",
    design:"Each 100-home sample estimates results for all 12,854 simulated dwellings. The strict clock withholds readings that end exactly at 04:00. The earlier clock includes them. Compare the blended order and revised tariff with the original weather design. Only the order changes between the clocks. Each roster keeps its delivered loads and both posted schedules.",
    file:"validation/rosters/scores",by:"roster",filters:["clock"],defaults:{clock:"strict"},
    labels:{original_100:"Original 100",stratified_100:"Weighted 100",census:"All 12,854"},
    metrics:[["total_saving_usd","Combined saving ($)"],["order_saving_usd","Order saving ($)"],["delivery_saving_usd","Delivery saving ($)"],["change_vs_inclusive_usd","Change from earlier clock ($)"]],
  },
  seasonal: {
    name:"Season and equipment",title:"Do heat pumps amplify peak relief?",
    design:"Compare the same 184 delivery days across the two equipment scenarios. The difference is heat pumps minus original equipment. Earlier prices used an older control rule. Select longer blocks to test how persistence affects the interval.",
    file:"validation/season/thermal_tests",by:"contrast",filters:["block_days"],defaults:{block_days:28},
    labels:{corrected_cooling_kw:"Original equipment",corrected_upgrade12_kw:"Heat pumps",corrected_difference_kw:"Difference",archived_cooling_kw:"Earlier · original",archived_upgrade12_kw:"Earlier · heat pumps",archived_difference_kw:"Earlier · difference"},
    metrics:[["mean","Mean peak reduction (kW)","lo","hi"],["positive_days","Days with positive change"],["negative_days","Days with negative change"],["p_holm","Holm-adjusted p-value"]],
  },
  increments: {
    name:"Whole-MW orders", title:"Can a small portfolio change the submitted quantity?",
    design:"Round each hour to the nearest MW. Stand-alone savings can disappear if both orders round to zero. The uniform scenario adds the same unknown fractional position to both alternatives and averages over all offsets. No other customers’ positions were observed.",
    file:"validation/bid_increments", by:"homes", filters:["pair"], defaults:{pair:"original"},
    metrics:[["standalone_usd","Saving after rounding ($)"],["switched_hours","Hours with changed orders"],["fractional_usd","Internal allocation saving ($)"],["uniform_mean_usd","Uniform offset expectation ($)"],["min_usd","Worst constant offset ($)"],["max_usd","Best constant offset ($)"]],
  },
  displacement: {
    name:"Rebound and higher peaks",title:"Did the rate create a new peak at another hour?",
    design:"Compare each day with its unshifted profile. A new high occurs when demand exceeds the flat peak at a previously lower hour. Rebound is the largest positive increase in ramp rate outside the flat peak and its adjacent hours. Transitions include midnight when the prior day is available.",
    ...nested("rates/peaks"),by:"policy",filters:["roster"],
    metrics:[["higher_days","Days with higher peaks"],["new_high_days","New highs at a different hour (days)"],["mean_rebound_kw_h","Average off-peak rebound (kW/h)"],["max_kw","Period maximum (kW)"],["peak_to_average","Peak-to-average ratio"],["largest_ramp_kw_h","Largest upward ramp (kW/h)"]],
  },
  billGroups: {
    name:"Who pays more?",title:"How are the bill changes distributed?",
    design:"Sum each household’s six protected bills before counting winners and losers. Every home faces the same price. Only modeled participants can reschedule use. Building categories describe the unweighted roster. Some categories contain very few homes.",
    ...nested("rates/incidence"),by:"group",filters:["roster","attribute","policy"],defaults:{policy:"peak",attribute:"active"},
    metrics:[["mean_usd","Mean bill increase ($)"],["homes","Homes in group"],["paying_more","Homes paying more"],["paying_less","Homes paying less"],["any_credit","Homes receiving a credit"],["any_increase","Homes with any higher bill"],["mean_without_shifts_usd","Mean change at fixed load ($)"],["mean_from_shifts_usd","Shift contribution ($)"],["p95_usd","95th percentile change ($)"]],
  },
  conditions: {
    name:"Weather on delivery days",title:"Which days accounted for the purchase savings?",
    design:"Group days by observed mean outdoor temperature after settlement. These labels never enter an order. Purchase and demand effects compare the original ridge pair and tariff screen. Totals reflect unequal numbers of days.",
    ...nested("rates/weather"),by:"weather",filters:["roster"],
    metrics:[["purchase_usd","Order contribution ($)"],["demand_usd","Demand contribution ($)"],["combined_usd","Combined saving ($)"],["days","Delivery days"],["days_saved","Days with lower cost"],["fallback","Days reverting to flat"]],
  },
  incentives: {
    name:"Credits and appliance choices",title:"Does protection weaken the incentive to shift?",
    design:"Hold the order, prices and eligible requests fixed. Gross ignores credits. The daily rule uses the bill through today. Full month knows all future charges and requests. Household gains subtract waiting costs and compare with leaving requests in place at the same price. All three choices are simulations.",
    ...nested("rates/incentives"),by:"rule",filters:["roster","policy","allowance"],defaults:{policy:"peak",allowance:"0.02"},
    labels:{gross:"Gross charges",to_date:"Bill to date",full_month:"Full month · hindsight"},
    metrics:[["average_cut_kw","Mean daily peak cut (kW)"],["shifted_kwh","Energy shifted (kWh)"],["worse_days","Days with a higher peak"],["saving_usd","Energy cost saved ($)"],["net_gain_usd","Household gain after waiting ($)"],["worse_than_passive","Household months with a loss"],["credit_usd","Credits ($)"],["margin_usd","Energy margin ($)"]],
  },
  recoveryPrice: {
    name:"Funding the monthly cap",title:"What reference price covers the six months of energy?",
    design:"Hold orders, schedules and hourly price differences fixed. Add one amount per kWh to every rate and the flat bill reference until net charges equal wholesale cost. This uses realized costs. The old threshold is 102% of the original flat bill for every comparison.",
    ...nested("rates/recovery_prices"),by:"policy",filters:["roster","allowance"],defaults:{allowance:"0.02"},
    metrics:[["funded_reference_cents","Break-even reference (¢/kWh)"],["adder_cents","Increase (¢/kWh)"],["old_ceiling_violations","Bills above old 102% threshold"],["months_at_loss","Months at a loss"],["old_reference_margin_usd","Margin with original bill reference ($)"],["prior_reference_margin_usd","Margin with previous price strip ($)"]],
  },
  protected: {
    name:"Tariffs and protected bills", title:"How much peak reduction comes with higher bills?",
    design:"All policies keep the morning order. The peak and cost screens match projected protected receipts to flat. The matched time-of-use and wholesale shapes use that same rule. Wet loads can only move later. Peak-day counts compare to no shifting. Each monthly credit limits the energy bill to 102% of flat.",
    ...nested("rates/summary"),by:"policy",filters:["roster"],
    metrics:[["average_cut_kw","Mean daily peak reduction (kW)"],["saving_usd","Procurement saving ($)"],["margin_usd","Energy margin ($)"],["worse_days","Days with higher peaks"],["nyca_annual_kw","Reduction at NYCA peak (kW)"],["nyc_annual_kw","Reduction at Zone J peak (kW)"],["paying_more","Household-months paying more"],["credited","Household-months with credit"],["shifted_kwh","Energy shifted (kWh)"]],
  },
  billLimit: {
    name:"Monthly protection", title:"Who absorbs the cost of the bill limit?",
    design:"Vary the maximum premium each household can pay above its flat energy bill. The posted rates, household schedules and wholesale orders stay fixed. Credited households can still pay more than under flat service.",
    ...nested("rates/caps"),by:"policy",filters:["roster","allowance"],defaults:{allowance:"0.02"},
    metrics:[["paying_more","Household-months paying more"],["credited","Household-months with credit"],["rebate_usd","Total credits ($)"],["margin_usd","Energy margin ($)"],["median_usd","Median bill change ($)"],["max_increase_usd","Largest bill increase ($)"]],
  },
  recovery: {
    name:"Cost recovery limit",title:"Could perfect appliance scheduling close the deficit?",
    design:"Give the supplier future real-time prices and the maximum protected receipts. Let each wet load move to the cheapest permitted hour, ignoring competition for capacity and customer inconvenience. A negative upper bound rules out recovery for that order and bill limit. A positive bound leaves feasibility open.",
    ...nested("recovery"),by:"scope",filters:["roster","reference","order","allowance","period"],defaults:{period:"season",order:"W",allowance:"0.02",reference:"development"},
    metrics:[["max_margin_usd","Upper bound on margin ($)"],["max_saving_usd","Largest possible cost reduction ($)"],["necessary_flat_usd_kwh","Necessary reference floor ($/kWh)"],["necessary_allowance","Necessary premium (fraction)"]],
  },
  meterTest: {
    name:"Measured Manhattan demand", title:"What does weather add beyond recent outdoor conditions?",
    design:"Direct models use 7,328 hours with matched station and meter coverage in 2022. Compare past conditions with issued guidance at the same tree complexity or after tuning. The separate hierarchy test uses 7,712 hours across 26 groups of 15 apartments. All costs apply simulated orders to the same metered demand within each test.",
    file:"validation/measured/scores",by:"model",filters:["family"],
    metrics:[["mae_kwh","Aggregate MAE (kWh)"],["cost_usd","Energy cost ($)"],["cost_usd_mwh","Energy cost ($/MWh)"],["bias_kwh","Forecast bias (kWh)"]],
  },
  release: {
    name:"NYISO forecast timing", title:"Which P-7 was available before the order?",
    design:"The archived ZIP timestamps proxy availability in New York time. The 04:00 and 05:00 checks usually see an earlier file that covers the delivery day. Later forecasts are diagnostics only. The 08:15 and 16:00 cutoffs use the latest available file, even if the file starting on the target day has yet to appear.",
    file:"validation/operator_scores",by:"method",filters:["window"],
    metrics:[["mae_mw","Hourly MAE (MW)"],["rmse_mw","Hourly RMSE (MW)"],["target_file_days","Days using the target file"],["archived_after_order_days","Days with release after order"]],
  },
  trading: {
    name:"Spread orders and regional inputs",title:"Does adding other NYISO zones help a matched purchase rule?",
    design:"Hold the forecast, 5% hourly limit, daily energy and $1 per MWh moved fixed. Compare single-zone and regional inputs to the same network with three seeds. The earlier graph and neural policies use different architectures and losses. The simple spread and scenario rules use the last 56 eligible days.",
    file:"validation/regional/summary",by:"policy",filters:["period"],defaults:{period:"Nov26"},
    metrics:[["net_saving_usd","Net saving ($)"],["transaction_usd","Movement fees ($)"],["loss_cvar95","Mean incremental cost in worst 5% ($)"],["profitable_days","Profitable days"],["worst_day_usd","Worst day ($)"]],
  },
  contextTests: {
    name:"Chronos-2 history length",title:"Does pooling erase the univariate advantage?",
    design:"On the same Los Alamos meters, 192 hours of history and 512 hours yield different rankings. Context, hardware and adaptation recipe vary together. The 28-day intervals resample calendar dates across the full panel. Pretraining overlap is unknown.",
    file:"validation/contexts",by:"meters",filters:["context"],
    metrics:[["gain","Physical minus univariate MAE per meter (kWh)","lo28","hi28"],["baseline","Physical MAE per meter (kWh)"],["univariate","Univariate MAE per meter (kWh)"],["adapted","Adapted MAE per meter (kWh)"]],
  },
  delayed: {
    name:"Delayed calibration",title:"How close is coverage to the 80% target?",
    design:"Scores arrive in batches after delivery. Displayed coverage is empirical. Clipped updates and delayed feedback do not guarantee 80% coverage in each period. The width and score use the unit shown under the chart.",
    file:"validation/delayed_intervals",by:"method",filters:["domain","scale","context"],
    metrics:[["coverage","Empirical coverage (fraction)"],["width","Mean interval width"],["interval_score","Mean interval score"],["bound_hours","Hours at a calibration bound"]],
  },
  thermostat: {
    name:"Price response at fixed control",title:"Which load changed when rates varied by hour?",
    design:"On 184 days, change only the price seen by each type of flexible load. Keep the smart controller, weather and order fixed. The joint response can differ from the sum of its parts. The additional deadband case also changes the controller. All cases assume enlarged equipment capacity.",
    ...thermalFiles("responses"),by:"response",filters:["equipment"],
    labels:{deadband:"Flat · deadband",flat:"Flat · smart",joint:"Hourly · both",hvac:"Hourly · HVAC",wet:"Hourly · wet loads",delay:"Delay · reallocate capacity",delay_fixed:"Delay · fixed arc limits"},
    metrics:[["cut_kw","Mean daily peak reduction (kW)"],["worse_peak_days","Days with a higher peak"],["saving_usd","Procurement saving ($)"],["nyca_kw","Reduction at NYCA peak (kW)"],["zone_j_kw","Reduction at Zone J peak (kW)"],["early_kwh","Wet loads moved earlier (kWh)"]],
  },
  equipmentLimits: {
    name:"Thermostat capacity stress",title:"Can fitted equipment keep the comfort band?",
    design:"Repeat control without the assumed capacity floor. A violation counts an hour with at least one modeled home outside the band. The count says little about a typical home. Calibration and a feasible control policy would both be needed before deployment.",
    ...thermalFiles("fitted_stress"),by:"policy",filters:["equipment"],
    metrics:[["over_band_hours","Hours with any violation"],["worst_interior_c","Largest indoor excursion (°C)"],["hvac_kwh","HVAC use (kWh)"]],
  },
  thermalBills: {
    name:"Thermostat bill credits",title:"What changes when credits settle each month?",
    design:"Hold control and purchases fixed. A six-month cap permits higher premiums in individual months. Margin subtracts wholesale energy cost from receipts after credits.",
    ...thermalFiles("finances"),by:"policy",filters:["equipment"],
    metrics:[["monthly_margin_usd","Margin with monthly cap ($)"],["seasonal_margin_usd","Margin with seasonal cap ($)"],["monthly_rebates_usd","Monthly credits ($)"],["seasonal_rebate_usd","Seasonal credits ($)"]],
  },
  matchedSpark: {
    name:"Spark on GCS and HDFS",title:"How much work can partition selection avoid?",
    design:"Spark read the same integer watt-hours with Parquet filter pushdown on a three-worker Dataproc cluster. The July predicates return the same energy. The larger roster repeats existing records. Each warm median uses three scans after the first.",
    file:"validation/spark/summary",by:"query",filters:["homes","phase"],defaults:{homes:250000},
    metrics:[["median","Warm median (s)"],["first_s","First query (s)"],["min","Warm minimum (s)"],["max","Warm maximum (s)"]],
  },
  matchedCUDA: {
    name:"A100 tariff timing",title:"What remains of the GPU advantage after setup?",
    design:"Time the same 248,339,280 candidate schedules and household batch size on one machine. End-to-end times include setup. Kernel throughput excludes preparation, data movement and reduction. Change the batch size to reveal the sensitivity of each implementation.",
    file:"validation/matched/tariffs",by:"engine",filters:["batch"],
    metrics:[["seconds","Median end-to-end time (s)"],["setup_s","Setup time (s)"],["kernel_s","Computation time (s)"],["end_to_end_million_schedules_s","Million schedules/s including setup"],["compute_million_schedules_s","Million schedules/s in computation"]],
  },
  matchedScan: {
    name:"Arrow and GPU scans",title:"Does offloading aggregation help once decoding is included?",
    design:"Compare integer summaries on the same Vertex AI host after staging Parquet locally. Both paths include the Arrow reader. The larger input repeats 12,854 models to stress I/O. These timings exclude cloud staging.",
    file:"validation/matched/scans",by:"engine",filters:["homes","query"],
    metrics:[["median","Warm median (s)"],["first_s","First query (s)"],["min","Warm minimum (s)"],["max","Warm maximum (s)"]],
  },
  peakControls: {
    name: "Thermostats and hourly prices", title: "What changed when the electricity price started varying by hour?",
    design: "Each scenario uses the same 12,854 modeled homes across 184 days in July–December 2018. Adding smart control at a flat price gives the first reduction. Keeping that controller and switching to hourly prices gives the next. The two contributions add to the total. The appliance and HVAC rows split the pricing contribution by averaging both orders of activation.",
    file: "gcp_review/extras/peak_components", by: "component", filters: ["scenario"],
    metrics: [["mean_peak_cut_kw","Mean daily peak reduction (kW)","low_kw","high_kw"]],
  },
  midnight: {
    name: "Midnight ramp penalty", title: "Did the added midnight penalty reduce rebound?",
    design: "Keep the existing ramp penalty. Extending the penalty through midnight increased average rebound by 36.6 kW/h with original equipment (95% interval +9.3 to +67.0). The heat-pump change was −1.6 kW/h (−15.3 to +10.9). Rebound is the largest hourly increase relative to a conventional flat-price profile, excluding the reference peak and its neighboring hours.",
    files: ["gcp_review/thermal/cooling/summary","gcp_review/thermal/upgrade12/summary"], by: "policy", filters: ["scenario"],
    metrics: [["rebound_including_midnight_kw_h","Mean daily rebound including midnight (kW/h)"],
      ["rebound_excluding_midnight_kw_h","Mean daily rebound excluding midnight (kW/h)"],
      ["mean_daily_peak_kw","Mean daily peak (kW)"],["season_peak_kw","Season peak (kW)"],
      ["max_positive_ramp_kw_h","Largest upward ramp (kW/h)"],["procurement_usd","Wholesale cost ($)"],
      ["seasonal_rebates_usd","Six-month bill credits ($)"],["margin_usd","Energy margin after credits ($)"],
      ["max_interior_c","Maximum indoor temperature deviation (°C)"]],
  },
  strictForecast: {
    name: "Zone J forecasts through November", title: "Did adding Chronos-2 lower forecast error on later dates?",
    design: "The three-model blend improved on the two-model baseline through October. In November 2026 it averaged 60.82 MW of error versus 57.87 MW for the two-model baseline. The paired 95% interval for the reduction spans zero. Use the reference selector for relative measures. Positive gains or savings favor the forecast on each row.",
    file: "gcp_review/forecasts/scores", by: "model", filters: ["period","reference"],
    defaults: {period:"fresh_2026_11",reference:"neural_combined"},
    metrics: [["mae_mw","Hourly mean absolute error (MW)"],["gain_mw","Error reduction vs reference (MW)","gain_lo","gain_hi"],
      ["saving_usd","Total purchase saving vs reference ($)"],["saving_per_mwh","Saving vs reference ($/MWh)","saving_lo","saving_hi"]],
  },
  strictPolicy: {
    name: "Zone J purchasing through November", title: "What did trading add to the same starting order?",
    design: "Positive savings mean a lower simulated cost. Both models increased costs in November. Historically the single-zone model saved more overall, while the graph had lower average losses on its worst 5% of days. The paired historical difference in savings has a 95% interval spanning zero. Changing the graph cap from 5% to 15% left the orders unchanged.",
    file: "gcp_review/policy/summary", labels: {flat:"Unchanged order"}, by: "policy", filters: ["period","anchor"],
    defaults: {period:"2026-Nov",anchor:"blend"},
    metrics: [["net_saving","Net saving vs unchanged order ($)","ci_lo","ci_hi"],
      ["total_vs_p7","Net saving vs pre-order NYISO P-7 ($)","p7_lo","p7_hi"],
      ["fee","Fees for energy moved ($)"],["incremental_cvar95","Worst 5% average daily extra cost ($)"],
      ["worst_day","Largest daily extra cost ($)"]],
  },
  matchedMeters: {
    name: "Manhattan forecast cost replay", title: "Did greater forecast accuracy lower purchasing cost?",
    design: "The neural and Chronos-2 blend had the lowest error across 7,712 matched hourly readings for 390 Manhattan apartments. It raised the simulated cost by $150.94 relative to the neural forecast. These 2022 outcomes rescore archived forecasts at the same delivered load and prices.",
    file: "gcp_review/extras/mfred_scores", labels: {blend:"Neural + Chronos-2"}, by: "model", filters: [],
    metrics: [["mae_kwh","Hourly portfolio mean absolute error (kWh)"],["cost_usd","Total purchase cost ($)"],["daily_peak_mae_kw","Daily peak mean absolute error (kW)"]],
  },
  priceClock: {
    name: "Price release sensitivity", title: "How much does the timing of price data matter?",
    design: "This earlier single-zone comparison fixes the archived demand forecast and varies which price files the network can use. Excluding prices unavailable before 4 a.m. back to 2015 reduced pooled savings from $3.05M to $2.54M. Both intervals for mean daily savings span zero. The separate November comparison also changed the training window and the starting forecast.",
    file: "gcp_review/sensitivity/zone_dfl_sensitivity", by: "run", filters: ["year"],
    metrics: [["net_saving_usd","Net purchase saving ($)"],["friction_usd","Movement fees ($)"],["daily_incremental_worst5pct_usd","Worst 5% average daily extra cost ($)"]],
  },
  scaling: {
    name: "Measured Manhattan aggregation", title: "How does weather value change with apartment count?",
    design: "For groups of 15 to 390 Manhattan apartments, compare the change in forecast error and cost per MWh when weather enters the model. We trained on 2019–20, used 2021 for validation and scored the models on 2022 meter readings.",
    file: "mfred_hierarchy/scaling", by: "apartments", filters: [],
    metrics: [
      ["weather_saving_usd_per_mwh", "Procurement saving ($/MWh)"],
      ["weather_hourly_nmae_gain_pp", "Hourly error reduction (percentage points)"],
      ["weather_peak_nmae_gain_pp", "Daily peak error reduction (percentage points)"],
    ],
  },
  chronosMint: {
    name: "Chronos and neural reconciliation", title: "Which forecast best predicts Manhattan’s total?",
    design: "Compare blends for 26 Manhattan meter groups and their sum. The RTX and L4 runs used 192 and 512 hours of context respectively. Both scored the same 7,712 hours in 2022. We cannot rule out overlap with Chronos-2 pretraining data.",
    files: ["tsfm/full_finetune/chronos2_mint/scores","tsfm/l4_auto/chronos2_mint/scores"], versions: ["RTX 100-step","L4 validation-selected"],
    by: "method", filters: ["adaptation"], defaults: {adaptation: "L4 validation-selected"},
    metrics: [["top_mae_kwh","Hourly portfolio MAE (kWh)"],["group_mae_kwh","Hourly group MAE (kWh)"]],
  },
  regularizedRamp: {
    name: "Ramp-regularized group pricing", title: "How did eight prices change peaks, bills and off-peak ramps?",
    design: "Eight group prices lowered gross bills relative to one rate. That also lowered supplier receipts. These early optimizations use a different response approximation and revenue search from the revised wet-load study. A lower bill is a transfer until the change in wholesale cost is counted.",
    file: "tariff_economics/ramp_regularized/comparison", by: "arm", filters: [],
    metrics: [["mean_secondary_rebound_ramp_kw_per_h_vs_uniform","Off-peak ramp change (kW/h)","mean_secondary_rebound_ramp_kw_per_h_vs_uniform_lo95","mean_secondary_rebound_ramp_kw_per_h_vs_uniform_hi95"],
      ["mean_daily_max_kw_vs_uniform","Daily peak change (kW)"],["gross_customer_bills_usd_vs_uniform","Gross bill change ($)"]],
  },
  hierarchy: {
    name: "Manhattan forecast reconciliation", title: "Does reconciling 26 group forecasts help the portfolio?",
    design: "Compare forecasting 26 Manhattan apartment groups independently with fitting a joint model and reconciling the forecasts to their sum. The earlier shrinkage calculation uses the Ledoit–Wolf identity target. See the measured meter test for an off-diagonal alternative.",
    file: "mfred_hierarchy/reconciliation", by: "method", filters: [],
    metrics: [["hourly_mae_kwh", "Hourly MAE (kWh)"], ["peak_mae_kw", "Daily peak MAE (kW)"], ["procurement_cost_usd", "Procurement cost ($)"], ["procurement_saving_usd_per_mwh_vs_direct", "Saving versus direct ($/MWh)"]],
  },
  weather: {
    name: "Weather uncertainty and thermal inertia", title: "Do soft temperature hinges improve evening predictions?",
    design: "Test smooth temperature thresholds and multi-day weather features in Manhattan meter data and the 2018 simulation. The cost of underprediction depends on the sign and magnitude of the real-time spread.",
    files: ["mfred_hierarchy/weather_uncertainty_ablation", "residential_contest/weather_uncertainty_ablation"],
    by: "arm", filters: ["study", "recipe", "stage"], defaults: {stage: "test"},
    metrics: [["summer_evening_peak_bias_kw", "Summer evening peak bias (kW)"], ["mae_kwh", "Hourly MAE (kWh)"], ["daily_peak_mae_kw", "Daily peak MAE (kW)"]],
  },
  quanto: {
    name: "Load–spread covariance", title: "Which part of the purchase error changes the bill?",
    design: "A difference in cost at fixed load splits into mean spread times mean order change and their covariance. A closer forecast can cost more when its largest errors coincide with high spreads. The archived table name refers to this arithmetic decomposition.",
    file: "multizone_nyiso/quanto_decomposition", by: "rule", filters: ["portfolio", "period", "forecast_clock", "reference"],
    defaults: {portfolio: "MFRED-390", reference: "frozen_weather"},
    metrics: [["delta_cost_usd", "Total cost change ($)"], ["delta_covariance_term_usd", "Covariance contribution ($)"], ["delta_mean_term_usd", "Mean spread × bias contribution ($)"]],
  },
  graphCvar: {
    name: "Archived graph purchasing", title: "How much did the graph save on each issued purchase?",
    design: "The earlier graph study trained on historical price and load data. With the archived combined forecast it saved an estimated $1.54M over January 2022–October 2026. Its interval included zero. The newer November comparison uses a different forecast and a common training window.",
    file: "multizone_nyiso/stgat_dfl_johnsons_su_cvar/settlement", by: "period", filters: ["reference_purchase","cap"],
    defaults: {reference_purchase: "archived_combined", cap: "0.15"},
    metrics: [["net_saving_usd","Net saving against reference ($)"],["friction_usd","Movement fees ($)"]],
  },
  network: {
    name: "Eleven-zone network ablation", title: "Does the graph or the spread distribution help?",
    design: "Earlier ablations vary spatial aggregation and the distribution used to model extreme spreads. See the matched regional-input test to compare information with model class and loss held fixed.",
    file: "multizone_nyiso/ablation", by: "model", filters: ["fold_year", "seed"],
    metrics: [["net_saving_usd_per_mwh", "Net saving ($/MWh)"], ["spread_nll", "Spread negative log likelihood"], ["coverage", "Interval coverage (fraction)"], ["mean_interval_width_usd_mwh", "Mean interval width ($/MWh)"]],
  },
  grid: {
    name: "Zone J multizone settlement", title: "How much does the purchase rule save?",
    design: "Compare 11-zone purchasing rules with point forecasts for NYISO Zone J from January 2022 through October 2026. The zonal price and congestion records start in 2017. Net savings include the cost of moving purchases.",
    file: "multizone_nyiso/multizone_stgat_settlement", by: "rule", filters: ["period", "reference_purchase"], defaults: {reference_purchase: "archived_combined"},
    metrics: [["net_saving_usd_per_mwh", "Net saving ($/MWh)"], ["net_saving_usd", "Net saving ($)"], ["friction_usd", "Execution friction ($)"]],
  },
  chronos: {
    name: "Chronos-2 across portfolio sizes", title: "How does performance vary by run and portfolio?",
    design: "The 192-hour RTX run shows a crossover between 15 and 30 Los Alamos meters against the univariate forecast. With 512 hours on the L4, univariate Chronos-2 still leads that baseline at 119. Pretraining overlap is unknown.",
    files: ["tsfm/multiscale_by_scale", "tsfm/full_finetune/multiscale_by_scale","tsfm/l4_auto/multiscale_by_scale"], versions: ["Embedding residual head", "Full fine-tuning","L4 validation-selected"],
    by: "model", filters: ["adaptation", "domain", "scale", "period"], defaults: {domain: "mfred", scale: "390"},
    metrics: [["pooled_normalized_mae_pct", "Normalized hourly MAE (%)"], ["mean_portfolio_mae", "Mean portfolio MAE (delivery unit)"], ["gain_mae_vs_physical", "Gain over physical forecast (delivery unit)", "gain_mae_lo95", "gain_mae_hi95"], ["mean_portfolio_cost_usd", "Mean portfolio procurement cost ($)"]],
  },
  finetuning: {
    name: "Chronos-2 domain fine-tuning", title: "Does updating the model improve on a residual head?",
    design: "Compare a frozen encoder and residual head with two fitting recipes. Hardware, input length and adaptation all vary across runs. The 512-hour L4 setting uses pre-test model selection.",
    files: ["tsfm/multiscale_by_scale", "tsfm/full_finetune/multiscale_by_scale","tsfm/l4_auto/multiscale_by_scale"], versions: ["Embedding residual head", "Full fine-tuning","L4 validation-selected"],
    by: "adaptation", where: {model: "adapted"}, filters: ["domain", "scale", "period"], defaults: {domain: "mfred", scale: "390"},
    metrics: [["pooled_normalized_mae_pct", "Normalized hourly MAE (%)"], ["mean_portfolio_mae", "Mean portfolio MAE (delivery unit)"], ["mean_portfolio_cost_usd", "Mean portfolio procurement cost ($)"]],
  },
  calibration: {
    name: "Chronos-2 interval calibration", title: "How does delayed calibration change interval coverage?",
    design: "These historical calibration curves target 80% coverage under delayed feedback. The label timing and clipped adaptive updates make coverage an empirical diagnostic.",
    files: ["tsfm/conformal_calibration", "tsfm/full_finetune/adapted_conformal_calibration","tsfm/l4_auto/adapted_conformal_calibration"], versions: ["Issued-weather quantiles", "Full fine-tuning","L4 validation-selected"],
    by: "method", filters: ["adaptation", "domain", "scale", "series_id", "period"], defaults: {domain: "residential", scale: "100", period: "test"},
    metrics: [["coverage", "Empirical coverage (fraction)"], ["mean_width", "Mean interval width (delivery unit)"], ["winkler_score", "Winkler interval score"], ["validated_daily_cvar95_usd", "Validated purchase daily CVaR₉₅ ($)"]],
  },
  archivedIntervals: {
    name: "Archived 100-home Chronos intervals", title: "Does online calibration restore 80% coverage?",
    design: "After a 28-day calibration period, we compared the same 3,721 hours for 100 modeled homes. With meter readings delayed 24 hours, the raw intervals covered 76.46% of outcomes. Adaptive calibration covered 80.19%.",
    file: "tsfm/archived_primary100_calibration", by: "method", filters: [],
    metrics: [["matched_coverage", "Empirical coverage (fraction)"], ["matched_mean_width_kwh", "Mean interval width (kWh)"]],
  },
  thermal: {
    name: "Thermostat and heat-pump control", title: "How much does continuous thermal control reduce peak load?",
    design: "Earlier two-state building simulations use an enlarged capacity assumption. See the fixed-control test and fitted capacity stress for the revised controller and comfort checks.",
    file: "physical_thermal/physical_2r2c_summary", by: "policy", filters: ["scenario"], defaults: {scenario: "citywide_summer_cooling_2r2c"},
    metrics: [["daily_peak_cut_kw", "Mean daily peak reduction (kW)", "peak_cut_ci95_lo", "peak_cut_ci95_hi"], ["max_peak_kw","Maximum demand (kW)"], ["lag7_cost_usd","Seven-day-lag purchase ($)"], ["weather_cost_usd","Weather-informed purchase ($)"], ["winter_peak_kw", "Winter peak (kW)"], ["summer_peak_kw", "Summer peak (kW)"], ["max_indoor_temp_excursion_c", "Maximum indoor temperature excursion (°C)"], ["cost_usd", "Procurement cost ($)"]],
  },
  jointTariffs: {
    name: "Joint thermal and wet-appliance tariffs", title: "How does a jointly designed tariff change peaks and bills?",
    design: "The 2018 simulation prices HVAC and flexible appliances together for 12,854 homes. With heat pumps, the ramp-penalized tariff reduced the winter morning maximum from 29,424 to 28,175 kW. This earlier rebound measure excludes midnight. The separate midnight study counts that transition for both tariffs.",
    files: ["thermal_bilevel/cooling/summary", "thermal_bilevel/upgrade12/summary"], by: "policy", filters: ["scenario"],
    metrics: [
      ["daily_peak_cut_kw", "Mean daily peak reduction (kW)", "ci_low_kw", "ci_high_kw"],
      ["max_peak_kw", "Season maximum (kW)"], ["winter_morning_peak_kw", "Winter morning maximum (kW)"],
      ["secondary_rebound_kw_per_hour", "Secondary rebound (kW/h)"], ["wholesale_usd", "Wholesale cost ($)"],
      ["seasonal_margin_usd", "Supplier margin after seasonal rebates ($)"], ["seasonal_rebate_usd", "Seasonal rebates ($)"],
      ["monthly_rebates_usd", "Rebates with separate monthly caps ($)"], ["max_interior_c", "Maximum interior excursion (°C)"],
      ["max_robust_c", "Maximum robust comfort bound (°C)"],
    ],
  },
  winterPreheating: {
    name: "Preheating and winter bills", title: "When did heat pumps draw power on cold mornings?",
    design: "For heat-pump homes on cold mornings, compare heating use before and after 06:00 and count winter months that exceed the bill limit before credits. These records use the earlier temperature controller.",
    file: "thermal_bilevel/winter_diagnostics", by: "policy", filters: [],
    metrics: [
      ["cold_morning_hvac_delta_02_06_kw", "HVAC demand change, 02:00–06:00 (kW)"],
      ["cold_morning_hvac_delta_06_10_kw", "HVAC demand change, 06:00–10:00 (kW)"],
      ["cold_morning_mass_state_delta_06_c", "Mean thermal-mass temperature change at 06:00 (°C)"],
      ["max_winter_monthly_premium_pct", "Largest monthly bill increase before rebates (%)"],
      ["winter_bills_over_102pct", "Household-months more than 2% above flat"],
      ["winter_monthly_rebates_usd", "November–December monthly rebates ($)"],
    ],
  },
  electrification: {
    name: "Electrified household flexibility", title: "How do electrified appliance schedules change peak load?",
    design: "Compare modeled appliance scheduling and water heating for baseline and upgraded homes in July–December 2018. These scenarios use assigned equipment and participation.",
    file: "electrification/summary", by: "policy", filters: ["portfolio"],
    metrics: [["mean_daily_peak_reduction_vs_flat_kw", "Mean daily peak reduction (kW)", "peak_red_ci95_lo", "peak_red_ci95_hi"], ["max_peak_kw", "Absolute peak (kW)"], ["margin_usd", "Supplier margin ($)"]],
  },
  clock: {
    name: "Citywide two-stage market clock", title: "What changes after fixing the day-ahead purchase?",
    design: "In the earlier 12,854-home run the order was locked by 04:00 on the prior day and retail prices set at 16:00. Those are project choices. Later experiments change the response model and revenue search.",
    file: "citywide_bilevel/citywide_12854_bilevel_summary", by: "policy", filters: [],
    metrics: [["wholesale_cost_usd", "Wholesale procurement cost ($)"], ["fixed_schedule_hedge_saving_vs_ridge_usd", "Fixed-schedule saving versus ridge ($)", "hedge_saving_ci95_lo_usd", "hedge_saving_ci95_hi_usd"], ["mean_daily_peak_kw", "Mean daily peak (kW)"], ["rebated_months", "Rebated household-months"]],
  },
  clusters: {
    name: "Cluster-differentiated tariffs", title: "Does dividing households into tariff groups reduce rebound?",
    design: "Compare K = 1, 2, 4 and 8 tariffs on 184 days. The gross bill reduction measures a transfer from supplier to customers. Simultaneous restarts can also raise off-peak ramps.",
    file: "tariff_economics/cluster_tariffs", by: "k", filters: [],
    metrics: [["mean_secondary_rebound_ramp_kw_per_h_vs_uniform", "Secondary rebound change (kW/h)"], ["mean_daily_max_kw_vs_uniform", "Mean daily peak change (kW)"], ["absolute_peak_kw_vs_uniform", "Six-month peak change (kW)"], ["procurement_cost_usd_vs_uniform", "Procurement cost change ($)"], ["gross_customer_bills_usd_vs_uniform", "Gross bill change ($)"]],
  },
  contracts: {
    name: "Bill protection and enrollment", title: "Who pays for bill protection?",
    design: "Compare monthly and six-month caps across 77,124 modeled bills. With a seasonal limit, an expensive winter month can be offset by a cheaper summer month. The household receives a smaller credit in that case.",
    file: "tariff_economics/protection_contracts", by: "contract", filters: ["cohort", "k", "enrollment"],
    metrics: [["rebate_usd", "Protection payout ($)"], ["structural_change_usd", "Structural bill change ($)"], ["active_gain_usd", "Active shifting gain ($)"], ["net_bill_change_usd", "Net bill change ($)"], ["supplier_margin_usd", "Supplier margin ($)"], ["adverse_selection_margin_erosion_usd", "Adverse-selection margin erosion ($)"]],
  },
  equity: {
    name: "Household bill equity", title: "How do bill changes differ across households?",
    design: "Compare modeled gross and net bills by borough, building type, age and heating exposure. The roster carries equal weights and contains no observed tariff choices. These comparisons cannot establish fairness.",
    file: "tariff_economics/borough_equity", by: "group", filters: ["cohort", "k", "contract", "enrollment", "stratum"], defaults: {contract: "seasonal_cap_2pct"},
    metrics: [["net_bill_change_usd_per_home", "Net bill change ($/home)"], ["structural_change_usd_per_home", "Structural change ($/home)"], ["active_gain_usd_per_home", "Active shifting gain ($/home)"], ["rebate_usd_per_home", "Protection payout ($/home)"], ["enrollment_share", "Enrollment share (fraction)"]],
  },
  cloud: {
    name: "BigQuery and distributed Spark", title: "What does an exact city-scale query cost?",
    design: "This earlier BigQuery and Dataproc run used different caching, pushdown and storage settings. Use the revised Spark comparison for an experiment with pushdown and first-query times. The 250,000-home workload repeats input rows.",
    file: "gpu_benchmark/gcp_cloud/cloud_engine_summary", by: "phase",
    filters: ["engine", "homes", "query"], defaults: {homes: "250000", query: "all_months"},
    metrics: [["seconds", "Wall time (seconds)"], ["rows_per_second", "Matching rows per second"],
      ["cost_usd", "Query cost at list rates (USD)"], ["usd_per_billion_rows", "USD per billion matching rows"]],
  },
  crossGpu: {
    name: "Matched GPU scaling", title: "How does the same workload run on each GPU?",
    design: "Historical trials use different hosts and transfer costs. The 100,000-home case repeats rows. Use the matched A100 experiment for timings that hold the household batch size fixed.",
    files: ["gpu_benchmark/summary","gpu_benchmark/l4/summary","gpu_benchmark/a100/matched100k/summary"], versions: ["RTX PRO 2000","Colab L4","Vertex Spot A100"],
    by: "adaptation", filters: ["query","homes"], defaults: {query: "all_months", homes: "12854"}, where: {engine: "cuda_tensor_engine"},
    metrics: [["warm_seconds","Warm wall time (seconds)"],["cold_seconds","Cold wall time (seconds)"]],
  },
  engines: {
    name: "Arrow, Spark and CUDA aggregation", title: "How fast does each engine reduce the panel?",
    design: "Earlier local trials on the 12,854-home panel and repeated inputs compare summary agreement and per-machine timings. They do not fix the storage path and parallelism across all engines.",
    file: "gpu_benchmark/summary", by: "engine", where: {workload: "panel_aggregation"}, filters: ["homes", "query"],
    metrics: [["warm_seconds", "Warm query time (s)"], ["cold_seconds", "Cold query time (s)"], ["rows_per_second", "Warm throughput (rows/s)"], ["peak_rss_mib", "Peak process memory (MiB)"], ["peak_vram_mib", "Peak GPU memory (MiB)"]],
  },
  schedules: {
    name: "Batched follower throughput", title: "How fast can each engine evaluate household schedules?",
    design: "These earlier speed measurements omit setup or use different batch sizes. See the A100 tariff timing comparison for the same candidate grid with matched batches and setup included.",
    file: "gpu_benchmark/summary", by: "engine", where: {workload: "tariff_optimization"}, filters: ["homes"],
    metrics: [["schedules_per_second", "Schedules per second"], ["warm_seconds", "Warm execution time (s)"], ["cold_transfer_seconds", "Cold transfer time (s)"], ["peak_vram_mib", "Peak GPU memory (MiB)"]],
  },
  verifier: {
    name: "Evidence verification", title: "Does selective language-model verification improve retrieval?",
    design: "Frozen local and GPU predictions on 185 evaluation questions. Thresholds were selected on 52 development questions. The score balances supported matches and correct abstentions. The optional local answer service uses different weights.",
    file: "evidence/gpu_verifier/llm_verifier_summary", by: "mode", filters: ["suite"],
    metrics: [["balanced_accuracy", "Balanced accuracy (fraction)"], ["correct_answerable", "Correct supported answers"], ["correct_abstentions", "Correct refusals"], ["median_ms", "Median latency (ms)"]],
  },
};

const comparisonLabels = {
  roster:"Modeled homes", equipment:"Equipment", allowance:"Maximum bill premium", period:"Period",
  "0.02":"2%", "0.05":"5%", "0.1":"10%", "0":"0", order:"Order", W:"Issued weather", H:"History only",
  W_whole:"Weather · rounded", season:"July–December", development:"May 1–Jun 29 fit", prior_strip:"Jul–Dec 2017 mean",
  any_hour:"All wet · any hour", all_delay:"All wet · later", enrolled_delay:"Enrolled share · later",
  enrolled_both:"Enrolled share · either direction", all_both:"All wet · either direction",
  peak:"Peak screen", cost:"Cost screen", pooled:"Shared · peak screen", tou:"Time of use",
  pooled_cost:"Shared · cost screen", pooled_tou:"Shared · time of use", pooled_wholesale:"Shared · wholesale",
  True:"Yes",False:"No",active:"Can shift",low_wet:"Low wet-load share",all_homes:"Entire roster",
  HH:"History order and signal", WH:"Weather order, history signal", HW:"History order, weather signal",
  WW:"Weather order and signal", no_peak:"Weather · no penalty",
  tou_matched:"Matched time of use", wholesale_matched:"Matched wholesale", wholesale:"Pass-through",
  early_mw:"P-7 by 04:00", close_mw:"P-7 before 05:00", buffered_mw:"Buffered P-7", later_mw:"P-7 by 08:15",
  post_mw:"P-7 by 16:00", first_target_mw:"Target file · unrestricted", Nov26:"November 2026",
  "2022-Oct26":"Jan 2022–Oct 2026", "Jan-Oct26":"Jan–Oct 2026", context:"Context (hours)",
  scenario_cvar:"Scenario CVaR", nyc:"NYC inputs", all:"All zones", spread:"Mean spread",
  july_timestamp:"July · time filter", july_partition:"July · partition filter", hdfs:"HDFS", gcs:"GCS",
  cuda:"A100", arrow:"Arrow", numpy:"NumPy", batch:"Homes per batch", meters:"Meter count",
  direct:"Direct", off_diagonal:"Off-diagonal shrinkage", ledoit_wolf:"Ledoit–Wolf",
  controller: "Smart thermostat alone", dynamic_both: "Hourly pricing added", wet: "Pricing · wet appliances",
  hvac: "Pricing · heating and cooling", total: "Total peak reduction", midnight: "Penalty including midnight",
  operator_mw: "P-7 before 04:00", neural_combined: "Two-model baseline", blend: "Three-model blend",
  corrected_operator:"Bias-corrected NYISO", chronos2:"Chronos-2", neural_local:"Local neural forecast",
  validation_2018_2021:"2018–2021 validation", historical_2022_2026_10:"Jan 2022–Oct 2026",
  historical_2026_01_10:"Jan–Oct 2026", fresh_2026_11:"Nov 2026 · later dates",
  historical:"Jan 2022–Oct 2026", "2026-Jan-Oct":"Jan–Oct 2026", "2026-Nov":"Nov 2026 · later dates",
  anchor:"Starting order", single5:"Single zone · ±5%", graph5:"11-zone graph · ±5%", graph15:"11-zone graph · ±15%",
  archive_2015:"Release filter from 2015", archive_2017:"Release filter from 2017", "2022_2026_pooled":"Jan 2022–Oct 2026",

  cap: "Hourly cap (fraction)", day_ahead_intraday_mpc: "Intra-day MPC", closed_loop_neural_thermostat: "State-aware neural thermostat",
  family:"Sample", block_days:"Block length (days)", arm:"Forecast inputs", study:"Sample", tuning:"Penalty choice", resstock:"100 modeled NYC homes", manhattan:"390 Manhattan apartments",
  shared:"Wider grid · shared", selected:"Wider grid · per model", published_penalty:"Original study penalty",
  k: "Tariff groups", domain: "Dataset", scale: "Portfolio scale", filters: "Filters",
  series_id: "Roster", fold_year: "Ablation year", reference_purchase: "Reference purchase",
  forecast_clock: "Information cutoff", stratum: "Household characteristic", scenario: "Cohort",
  baseline_summer_cooling_2r2c: "100 baseline homes · cooling",
  citywide_summer_cooling_2r2c: "12,854 baseline homes · cooling",
  upgrade12_electrified_heating_2r2c: "100 upgrade 12 homes · electrified heating",
  cooling: "Original cooling systems", flat_deadband: "Flat deadband", wet_only_intra_day: "Wet-only tariff with thermostat",
  joint: "Joint tariff", joint_ramp: "Joint tariff with ramp penalty",
  deadband_flat: "Flat deadband", deadband_dynamic: "Dynamic deadband",
  decentralized_tariff_mpc: "Decentralized tariff MPC", differentiable_neural_thermostat: "Neural thermostat",
  published_inclusive_0400: "Published · includes 04:00", strict_pre_0400: "Strictly before 04:00",
  losalamos: "Los Alamos meters", mfred: "Manhattan apartments", residential: "NYC modeled homes",
  zonej: "NYISO Zone J", citywide: "NYC baseline homes", upgrade12: "Electrified homes · upgrade 12",
  manhattan390: "390 Manhattan apartments", primary100: "100 NYC homes", citywide12854: "12,854 NYC homes",
  soft: "Expected hinge", point_inertia: "Point hinge + thermal inertia", soft_inertia: "Expected hinge + thermal inertia",
  mint_shrinkage: "MinT shrinkage", pooled_gbdt_bottom_up: "Pooled GBDT bottom-up",
  direct_top_down: "Direct top-down", independent_bottom_up: "Independent bottom-up", global_panel_bottom_up: "Global panel bottom-up",
  point: "Point", baseline: "Physical baseline", aci: "Adaptive conformal inference", split_cqr: "Split CQR", rolling_cqr: "Rolling CQR",
  monthly_cap_2pct: "Monthly 2% cap", seasonal_cap_2pct: "Seasonal 2% cap",
  borenstein_twopart_hedged: "Borenstein two-part hedge", opt_in_adverse_selection: "Opt-in", opt_out_universal: "Universal",
  pyarrow_cpu_1t: "PyArrow · 1 thread", spark_local_8t: "Spark SQL · 8 threads", cuda_tensor_engine: "PyTorch CUDA",
  bigquery_serverless: "BigQuery", dataproc_spark_28vcpu: "Dataproc Spark · 28 vCPU",
  gcs: "GCS scan", hdfs: "HDFS scan", bi_repeat: "BI result cache", cache_fill: "Cache fill",
  numpy_cpu: "NumPy CPU", stgat_gaussian: "STGAT · Gaussian", stgat_johnsons_su_quanto_aci: "STGAT · Johnson’s SU + covariance adjustment + ACI",
  single_zone_gaussian: "Single zone · Gaussian", single_zone_johnsons_su: "Single zone · Johnson’s SU",
  bge_reranker_v2_m3: "BGE reranker", "bge_plus_Qwen2.5-7B-Instruct": "BGE + Qwen 7B",
  "bge_selective_gate_Qwen2.5-7B-Instruct": "BGE + selective Qwen 7B",
};

const studyArchitectures = {
  weatherValue: {
    stage:"Each date has four combinations of morning order and afternoon signal. The order also enters the test for rejecting a proposed rate.",
    arch:"The ridge pair reproduces the project forecast. The tree pair gives both models recent observations and calendar interactions, then adds issued guidance to one.",
    gpu:"July–December 2018 has 4,417 hours. Recompute the contrasts from bills and orders in the nested portfolio tables. Dollar totals are for six months.",
  },
  release: {
    stage:"The order closes at 04:00 by design. The earlier P-7 often covers the target day before the file beginning on that date arrives.",
    arch:"The timestamps in archived files approximate publication times. ZIP revisions can obscure earlier versions. Later forecasts cannot enter an earlier order.",
    gpu:"The UTC join preserves both autumn 01:00 hours. Compare forecast errors within one window and check how often each file was available.",
  },
  thermostat: {
    stage:"A price change acts through wet appliances, HVAC or both. The comparison with a basic thermostat additionally changes the control rule.",
    arch:"A finite-horizon quadratic controller uses forecast weather and feedback with clipped actions. The delay-only stresses keep the posted tariff and alter headroom reservations.",
    gpu:"A100 jobs saved prices and loads. An independent CPU replay checked household bills and hourly energy. Capacity stress tests remove the enlarged design assumption.",
  },
};

const legacyCaveats = {
  peakControls:"The revised fixed-control comparison changes the thermal controller and tariff solver.",
  midnight:"This experiment predates the thermal controller correction. Rebound here uses the original reference.",
  jointTariffs:"See the revised fixed-control experiment for corrected equipment dynamics and the bill audit.",
  strictPolicy:"The network architecture, covariates and loss all change. The matched regional comparison isolates the input change.",
  strictForecast:"The operator reference uses the earlier P-7. Pretraining overlap is unknown.",
};

function renderArchGrid(boxId, info) {
  const node = el(boxId);
  if (!node) return;
  if (!info) { node.replaceChildren(); return; }
  const cols = [
    ["Purpose", info.stage],
    ["Method", info.arch],
    ["Computation", info.gpu],
  ];
  node.replaceChildren(...cols.map(([label, text]) => {
    const div = document.createElement("div");
    div.className = "arch-box";
    const sm = document.createElement("small");
    sm.textContent = label;
    const p = document.createElement("p");
    p.textContent = text;
    div.append(sm, p);
    return div;
  }));
}

function comparisonLabel(value) {
  const raw = String(value);
  if (comparisonLabels[raw]) return comparisonLabels[raw];
  return raw.replaceAll("_", " ").replace(/^\w/, first => first.toUpperCase());
}

function setupComparisons(tables) {
  const studySelect = el("comparisonStudy");
  const metricSelect = el("comparisonMetric");
  const rawSelect = el("resultTable");
  let study, rows, filters, visibleRows, page = 0;
  const pageSize = 10;
  const downloadLink = (id, table) => el(id).setAttribute("href", "../outputs/" + table);
  const sources = study => study.files || [study.file];
  const availableStudies = Object.keys(comparisonStudies).filter(key =>
    sources(comparisonStudies[key]).some(name => tables[name + ".csv"]));
  const archived = study => !sources(study).some(name => name.startsWith("validation/"));
  options("comparisonStudy", availableStudies, "weatherValue", key =>
    (archived(comparisonStudies[key]) ? "Archive · " : "") + comparisonStudies[key].name);

  function updateRawTable() {
    const key = rawSelect.value;
    const {columns, rows: all} = tables[key];
    const query = el("resultSearch").value.trim().toLowerCase();
    const filtered = query ? all.filter(row => row.some(v => v !== null && String(v).toLowerCase().includes(query))) : all;
    const start = page * pageSize;
    const slice = filtered.slice(start, start + pageSize);
    el("resultRows").replaceChildren(makeTable(columns, slice.map(row => row.map(v => v ?? "—"))));
    el("resultCount").textContent = slice.length ? (start + 1) + "–" + (start + slice.length) + " of " + filtered.length.toLocaleString() : "No matching rows";
    el("resultPrevious").disabled = page === 0;
    el("resultNext").disabled = start + pageSize >= filtered.length;
    downloadLink("resultSource", key);
  }
  const resetPage = () => {page = 0; updateRawTable();};
  el("resultPrevious").onclick = () => {page--; updateRawTable();};
  el("resultNext").onclick = () => {page++; updateRawTable();};
  rawSelect.onchange = resetPage;
  el("resultSearch").oninput = resetPage;
  for (const key of Object.keys(tables).sort()) rawSelect.add(new Option(key, key));

  function valueText(value) {
    if (!Number.isFinite(value)) return "—";
    if (Math.abs(value) < 1e-9) return "0";
    return Number(value.toPrecision(5)).toLocaleString("en-US", {maximumSignificantDigits: 6});
  }

  function draw() {
    const [metric, label, low, high] = study.metrics.find(([key]) => key === metricSelect.value);
    const data = visibleRows.map(row => {
      const lo = row[low] ?? row[metric + "_lo95"] ?? row[metric + "_ci95_lo"];
      const hi = row[high] ?? row[metric + "_hi95"] ?? row[metric + "_ci95_hi"];
      const v = row[metric];
      const key = row[study.by];
      const rowLabel = study.labels?.[key] || comparisonLabel(key);
      return {label:rowLabel, v, lo, hi,
        interval: Number.isFinite(v) && Number.isFinite(lo) && Number.isFinite(hi)};
    });
    const endpoints = [0, ...data.flatMap(d => d.interval ? [d.v, d.lo, d.hi] : [d.v]).filter(Number.isFinite)];
    const [min, max] = d3.extent(endpoints);
    const x = d3.scaleLinear([min, max === min ? max + 1 : max], [2, 298]);
    const chart = d3.select("#comparisonChart").attr("aria-label", label);
    chart.selectAll("*").remove();
    const plotted = chart.selectAll(".comparison-row").data(data).join("div").attr("class","comparison-row");
    plotted.append("div").attr("class","comparison-label").text(d =>
      study.by === "apartments" ? d.label + " apartments" : study.by === "k" ? "K = " + d.label : d.label);
    const marks = plotted.append("svg").attr("aria-hidden",true).attr("viewBox","0 0 300 20").attr("preserveAspectRatio","none");
    marks.append("line").attr("class","comparison-zero").attr("x1",x(0)).attr("x2",x(0)).attr("y1",0).attr("y2",20);
    marks.filter(d => Number.isFinite(d.v)).append("rect")
      .attr("x",d => Math.min(x(0),x(d.v))).attr("y",6).attr("width",d => Math.max(1,Math.abs(x(0)-x(d.v)))).attr("height",8)
      .attr("fill",d => d.v < 0 ? "#b92f45" : "#015ea9");
    const intervals = marks.filter(d => d.interval);
    intervals.append("line").attr("class","comparison-whisker").attr("x1",d=>x(d.lo)).attr("x2",d=>x(d.hi)).attr("y1",10).attr("y2",10);
    for (const end of ["lo","hi"]) {
      intervals.append("line").attr("class","comparison-whisker").attr("x1",d=>x(d[end])).attr("x2",d=>x(d[end])).attr("y1",4).attr("y2",16);
    }
    const monetary = (metric.endsWith("_usd") || metric === "estimated_total") && ["weatherPairs", "shapes", "residualOrders"].includes(studySelect.value);
    const values = plotted.append("div").attr("class","comparison-value").text(d => monetary && Number.isFinite(d.v)
      ? d.v.toLocaleString("en-US", {minimumFractionDigits:2,maximumFractionDigits:2}) : valueText(d.v));
    values.filter(d=>d.interval).append("small").text(d => "[" + valueText(d.lo) + ", " + valueText(d.hi) + "]");
    const row = visibleRows[0], caption = [];
    if (row.unit) caption.push("Delivery unit · " + row.unit);
    if (row.matched_hours || row.common_hours) caption.push((row.matched_hours || row.common_hours).toLocaleString() + " matched hours");
    if (row.days && visibleRows.every(r=>r.days===row.days)) caption.push(row.days.toLocaleString() + " days");
    if (row.homes && visibleRows.every(r=>r.homes===row.homes) && !study.filters.includes("homes")) caption.push(row.homes.toLocaleString() + " homes");
    if (data.some(d => d.interval)) caption.push("Whiskers and brackets show 95% intervals");
    if (data.some(d => !Number.isFinite(d.v))) caption.push("— indicates an unavailable measurement");
    el("comparisonNote").textContent = caption.join(" · ");
    const chartSources = [...new Set(visibleRows.map(r => r.source))];
    const anchor = el("comparisonSource");
    downloadLink("comparisonSource", row.source);
    const sourceLabel = source => study.versions?.[sources(study).indexOf(source.slice(0,-4))] || "Chart data";
    anchor.textContent = chartSources.length === 1 ? "Download chart data (CSV)" : sourceLabel(row.source) + " (CSV)";
    const extraSources = el("comparisonOtherSources");
    extraSources.replaceChildren();
    for (const source of chartSources.slice(1)) {
      const link = document.createElement("a");
      link.href = "../outputs/" + source;
      link.textContent = sourceLabel(source) + " (CSV)";
      extraSources.append(" · ", link);
    }
  }

  function updateFilters() {
    visibleRows = rows;
    for (const control of filters) {
      const key = control.name;
      const choices = [...new Set(visibleRows.map(row => row[key]).filter(v => v != null).map(String))];
      const preferred = [control.value, String(study.defaults?.[key]), choices[0]].find(v => choices.includes(v));
      control.replaceChildren(...choices.map(v => new Option(comparisonLabel(v), v)));
      control.parentElement.hidden = !choices.length;
      control.disabled = choices.length <= 1;
      if (!choices.length) continue;
      control.value = preferred;
      visibleRows = visibleRows.filter(row => String(row[key]) === preferred);
    }
    const available = study.metrics.filter(([key]) => visibleRows.some(row => Number.isFinite(row[key])));
    const selected = metricSelect.value;
    metricSelect.replaceChildren(...available.map(([k,name]) => new Option(name,k)));
    if (available.some(([k])=>k===selected)) metricSelect.value=selected;
    draw();
    const source = visibleRows[0].source;
    if (rawSelect.value !== source) {
      rawSelect.value = source;
      el("resultSearch").value = "";
      resetPage();
    }
  }

  function chooseStudy(key) {
    if (!availableStudies.includes(key)) return;
    studySelect.value = key;
    study = comparisonStudies[key];
    el("comparisonTitle").textContent = study.title;
    const descriptor = sources(study)[0];
    let scope = "Modeled homes";
    if (["shapes","weatherPairs","increments","weather","chronos","finetuning","calibration","delayed"].includes(key)) scope = "Measured and modeled demand";
    else if (["engines","cloud","matchedSpark","matchedScan","crossGpu"].includes(key)) scope = "System test with repeated inputs";
    else if (["matchedCUDA","schedules","verifier"].includes(key)) scope = "System test";
    else if (["contextTests","chronosMint"].includes(key)) scope = "Measured demand";
    else if (/measured|regional|operator|contexts|multizone|mfred|tsfm|gcp_review/.test(descriptor) && !["peakControls","midnight"].includes(key)) scope = "Measured demand · hypothetical orders";
    el("comparisonDesign").textContent = [archived(study) ? "Earlier benchmark." : "", legacyCaveats[key], study.design].filter(Boolean).join(" ");

    const tag = el("comparisonScope");
    if (tag) tag.textContent = scope;
    renderArchGrid("comparisonArchBox", studyArchitectures[key]);
    rows = sources(study).flatMap((name, index) => {
      const source = name + ".csv";
      if (!tables[source]) return [];
      const {columns, rows: values} = tables[source];
      return values.map(v => ({
        ...Object.fromEntries(columns.map((c,i) => [c,v[i]])), source,
        ...Object.fromEntries(study.filters.filter(k => ["roster","equipment","adaptation"].includes(k)).map(k => [k,study.versions?.[index]])),
      }));
    }).filter(row => Object.entries(study.where || {}).every(([k,v]) => row[k] === v));
    if (key === "weatherPairs") {
      const names = comparisonStudies.shapes.labels;
      rows = rows.filter(row => row.contrast.endsWith("_usd"));
      for (const row of rows) {
        const [first, second] = row.contrast.slice(0,-4).split("_to_");
        row.change = names[first] + " → " + names[second];
      }
    }
    if (key === "seasonal") rows = rows.filter(row => row.contrast.endsWith("_kw"));
    el("comparisonFilters").replaceChildren();
    filters = study.filters.map(key => {
      const label = document.createElement("label");
      label.append(comparisonLabel(key));
      const control = document.createElement("select");
      control.name = key;
      control.onchange = updateFilters;
      label.append(control);
      el("comparisonFilters").append(label);
      return control;
    });
    metricSelect.replaceChildren();
    updateFilters();
  }
  metricSelect.onchange = draw;
  studySelect.onchange = () => {
    chooseStudy(studySelect.value);
    history.replaceState(null, "", "#comparisons/" + studySelect.value);
  };
  chooseStudy("weatherValue");
  return chooseStudy;
}

return {renderArchGrid, setupComparisons};
};
