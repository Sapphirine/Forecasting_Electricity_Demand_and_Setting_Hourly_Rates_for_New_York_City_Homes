(() => {
"use strict";
const {EXPERIMENTS,d3} = window;
const el = key => document.getElementById(key);
const modelNames = {ridge_weather:"Ridge · weather",temporal_weather_cpu:"Temporal CNN · weather",weekly_naive:"Previous week",ridge_no_weather:"Ridge · history",temporal_no_weather_cpu:"Temporal CNN · history"};
const ruleNames = {q10:"10th percentile",q25:"25th percentile",median:"Median correction",point:"Point purchase",q75:"75th percentile",q90:"90th percentile"};
const ruleOrder = Object.keys(ruleNames);
const fmt = (n, digits=2) => Number(n).toLocaleString("en-US",{minimumFractionDigits:digits,maximumFractionDigits:digits});
const dollars = n => n.toLocaleString("en-US",{style:"currency",currency:"USD"});
const signed = (n,f) => (n<0?"−":n>0?"+":"") + f(Math.abs(n));
function options(id, keys, selected, display=x=>x){el(id).replaceChildren(...keys.map(k=>new Option(display(k),k)));el(id).value=selected;}
const {renderArchGrid, setupComparisons} = window.NYCComparisonViews({el, options, makeTable, d3});
function stats(id,items){
  const dl=document.createElement("dl");
  items.forEach(([label,v])=>{const dt=document.createElement("dt"),dd=document.createElement("dd");dt.textContent=label;dd.textContent=v;dl.append(dt,dd);});
  el(id).replaceChildren(dl);
}
function makeTable(titles, rows) {
  const t=document.createElement("table"),tr=t.createTHead().insertRow(),b=t.createTBody();
  titles.forEach(x=>{const h=document.createElement("th");h.textContent=x;tr.append(h);});
  rows.forEach(row=>{const r=b.insertRow();row.forEach(x=>r.insertCell().textContent=x);});return t;
}
function svgFor(id, description){
  const container=d3.select("#"+id);container.selectAll("*").remove();
  return container.append("svg").attr("viewBox","0 0 660 277").attr("aria-label",description).attr("role","img");
}
function grid(svg,y){
  svg.append("g").attr("class","grid").attr("transform","translate(62,0)").call(d3.axisLeft(y).ticks(5).tickSize(-565).tickFormat(""));
}
function plotInterval() {
  const key=el("model").value,d=EXPERIMENTS.days[el("forecastDay").value],m=d.models[key];
  const metric=EXPERIMENTS.metrics.find(x=>x.model===key);
  const svg=svgFor("intervalChart","Portfolio forecast, actual baseline demand, and nominal 80 percent interval");
  const x=d3.scaleLinear().domain([0,m.length-1]).range([62,628]);
  const y=d3.scaleLinear().domain([0,Math.max(d3.max(d.actual),d3.max(m,r=>r[2]))]).nice().range([236,14]);
  grid(svg,y);
  svg.append("path").datum(m).attr("d",d3.area().x((_,i)=>x(i)).y0(r=>y(r[1])).y1(r=>y(r[2]))).attr("fill","#c7dded");
  function draw(v,col,dash){svg.append("path").datum(v).attr("d",d3.line().x((_,i)=>x(i)).y(q=>y(q))).attr("fill","none").attr("stroke",col).attr("stroke-width",2.7).attr("stroke-dasharray",dash);}
  draw(m.map(r=>r[0]),"#b92f45","6 3");draw(d.actual,"#182d38",null);
  svg.append("g").attr("class","axis").attr("transform","translate(0,236)").call(d3.axisBottom(x).tickValues(d3.range(0,m.length,4)).tickFormat(i=>d.hours[i].slice(0,5)).tickSize(4));
  svg.append("g").attr("class","axis").attr("transform","translate(62,0)").call(d3.axisLeft(y).ticks(5));
  const hits=m.filter(r=>r[3]).length;
  stats("forecastStats",[["Inside the band on this date",hits+" / "+m.length+" hours"],["Coverage over 4,057 scored hours",fmt(100*metric.coverage,1)+"%"],["Mean width over scored hours",fmt(metric.mean_width_kwh)+" kWh"],["MAE over all 4,417 test hours",fmt(metric.mae)+" kWh"]]);
}
function plotRisk(){
  const arm=el("arm").value,rule=el("rule").value, all=EXPERIMENTS.hedges.filter(r=>r.arm===arm), r=all.find(x=>x.rule===rule);
  const svg=svgFor("riskChart","Hedge rule by total procurement cost and mean cost in the worst five percent of days").attr("role","group");
  const x=d3.scaleLinear().domain(d3.extent(all,p=>p.cost_usd)).nice(5).range([73,611]);
  const y=d3.scaleLinear().domain(d3.extent(all,p=>p.daily_cvar95_usd)).nice(5).range([218,22]);
  grid(svg,y);
  svg.append("g").attr("class","axis").attr("transform","translate(0,218)").call(d3.axisBottom(x).ticks(5).tickFormat(d3.format("$,.0f")));
  svg.append("g").attr("class","axis").attr("transform","translate(62,0)").call(d3.axisLeft(y).ticks(5).tickFormat(d3.format("$.0f")));
  svg.append("text").attr("class","axis-label").attr("x",330).attr("y",261).attr("text-anchor","middle").text("Total procurement cost over 169 days");
  svg.append("text").attr("class","axis-label").attr("x",62).attr("y",12).text("Worst 5% of days · mean cost");
  all.forEach(row=>{
    const c=svg.append("circle").attr("class","point").attr("cx",x(row.cost_usd)).attr("cy",y(row.daily_cvar95_usd)).attr("r",row.rule===rule?8:5).attr("fill",row.rule===rule?"#b92f45":"#015ea9").attr("stroke","white").attr("stroke-width",1.4).attr("tabindex",0).attr("role","button").attr("aria-label",ruleNames[row.rule]);
    c.attr("aria-pressed",String(row.rule===rule)).attr("data-rule",row.rule);
    function select(){
      const focused=document.activeElement===c.node();
      el("rule").value=row.rule;
      plotRisk();
      if(focused) el("riskChart").querySelector('[data-rule="'+row.rule+'"]').focus({preventScroll:true});
    }
    c.on("click",select).on("keydown", event=>{if(event.key==="Enter"||event.key===" "){event.preventDefault();select();}});
    c.append("title").text(ruleNames[row.rule]+" · "+dollars(row.cost_usd));
  });
  stats("riskStats",[["Total procurement cost",dollars(r.cost_usd)],["Difference from point hedge",signed(r.delta_cost_usd,dollars)],["Worst 5% daily mean cost",dollars(r.daily_cvar95_usd)],["Shortfall / surplus volumes",fmt(r.shortfall_kwh/1000,1)+" / "+fmt(r.surplus_kwh/1000,1)+" MWh"],["Mean daily cost difference · 95% interval",signed(r.delta_daily_ci95_lo,dollars)+" to "+signed(r.delta_daily_ci95_hi,dollars)]]);
}
function transfer(){
  const d=EXPERIMENTS.transfer,w=d.arms.weather,n=d.arms.no_weather;
  el("transferTable").replaceChildren(makeTable(["Disjoint cohort","With weather","History only"],[
    ["Hourly portfolio MAE",fmt(w.mae_kwh)+" kWh",fmt(n.mae_kwh)+" kWh"],["Cost per home",dollars(w.cost_usd_per_home),dollars(n.cost_usd_per_home)],["Maximum portfolio demand",fmt(w.max_coincident_kw)+" kW",fmt(n.max_coincident_kw)+" kW"],["Mean monthly bill change",fmt(w.mean_monthly_bill_change_pct)+"%",fmt(n.mean_monthly_bill_change_pct)+"%"],["Households receiving rebates",w.rebate_recipients,n.rebate_recipients]]));
  stats("transferStats",[["Additional modeled households",d.transfer_homes],["IDs shared with primary cohort",d.overlap_homes],["Weather saving from scaled purchases",dollars(d.purchase_quantity_component_usd)],["Weather saving from delivery response",dollars(d.realized_delivery_component_usd)]]);
}
function audit(){
  const day=el("auditDay").value,arm=el("auditArm").value, row=EXPERIMENTS.lineage.find(r=>r.date===day&&r.arm===arm),month=row.ledger_month;
  function utc(v){return v?v.slice(0,16).replace("T"," ")+" UTC":"History-only decision";}
  const steps=[["Weather cycle",utc(row.cycle_utc)],["Purchase cutoff",utc(row.purchase_utc)],["Retail tariff posted",utc(row.posted_utc)],["Daily wholesale cost",dollars(row.cost_usd)]];
  el("lineage").replaceChildren(...steps.map(([k,v])=>{const d=document.createElement("div"),s=document.createElement("small"),t=document.createElement("span");s.textContent=k;t.textContent=v;d.append(s,t);return d;}));
  el("revisionTitle").textContent=month+" · 2% bill allowance";
  const rows=EXPERIMENTS.postings.filter(r=>r.arm===arm&&r.month===month);
  el("revisionTable").replaceChildren(makeTable(["Revision","Watermark (UTC)","Rebates","Energy margin"],rows.map(r=>[r.version,r.watermark.slice(0,16),dollars(r.rebate),dollars(r.margin)])));
  const s=EXPERIMENTS.stream;
  stats("streamStats",[["Post-watermark corrections",s.accepted_after_watermark],["Duplicates suppressed",s.duplicates],["Durable offset at simulated crash",s.checkpoint_next_offset_after_crash],["Verified linked decision paths",s.decision_paths]]);
}
function evidence(card,prefix=null,reason=null){
  const box=el("answer");box.replaceChildren();
  function add(tag,t){const a=document.createElement(tag);a.textContent=t;box.append(a);return a;}
  if(prefix)add("small",prefix);
  if(!card){add("h3","Insufficient evidence");add("p",reason || "The local service did not find a supported answer in the study results.");return;}
  add("h3",card.title);add("p",card.answer);add("small",card.selector);
  card.sources.forEach(s=>{const a=add("a",s.path);a.className="source";a.href="../"+s.path;a.title="SHA-256 "+s.sha256;});
}
function studyYears(){
  const years = {homes:["2018"],grid:["2022","2023","2024","2025"],full:["2018"],monthly:["combined","2024","2025"]};
  const choices = years[el("study").value];
  options("studyYear",choices,choices[0],v=>v==="combined"?"2024–2025":v);
  renderStudy();
}
function renderStudy(){
  const d=EXPERIMENTS, study=el("study").value, year=el("studyYear").value;
  let bars, facts, unit, note, title;
  if(study==="homes" || study==="grid"){
    const scope=study==="homes"?"paired_homes":"zone_j";
    const rows=d.year_scores.filter(r=>r.study===scope && String(r.year)===year);
    const ci=d.year_ci.find(r=>r.study===scope && String(r.year)===year);
    const weather=rows.find(r=>r.model==="weather");
    const names={weekly_naive:"Previous week",history:"Calendar and history",weather:"With forecast weather"};
    bars=rows.map(r=>[names[r.model],r.mae]);
    title=study==="homes"?"Demand for 250 matched dwelling models":"Measured Zone J grid demand";
    unit=weather.unit;
    facts=[["Test hours",fmt(weather.hours,0)],["Improvement over previous week",fmt(weather.mae_skill_vs_naive*100,1)+"%"],["MAE reduction vs history · 95% interval",fmt(ci.mae_reduction_lo)+" to "+fmt(ci.mae_reduction_hi)+" "+unit]];
    note=study==="homes"?"The model was trained, tuned and frozen in 2012. The same building models were simulated with 2018 weather. January 1–7 supplies demand lags.":"Trained on 2014–2019, validated on 2020–2021 and frozen before 2022. Measured load includes residential, commercial and other customers. The paired interval resamples seven-day blocks.";
  } else if(study==="full"){
    const rows=d.population.filter(r=>r.scope==="all" && r.method==="refitted");
    const w=rows.find(r=>r.forecast==="weather"),h=rows.find(r=>r.forecast==="no_weather");
    bars=[["Calendar and history",h.mae_kwh],["With forecast weather",w.mae_kwh]];
    title="Portfolio of all eligible occupied NYC models";unit="kWh";
    facts=[["Modeled dwellings",fmt(w.homes,0)],["Source quarter-hours",fmt(d.population_design.total_source_quarter_hours,0)],["Weather procurement saving",dollars(h.cost_usd-w.cost_usd)]];
    note="This 2018 experiment refits demand forecasts for all eligible models, preserves the original retail schedules, and settles each household bill. The previous 100 and 900 dwellings belong to this portfolio.";
  } else {
    const rows=d.registry.filter(r=>String(r.year)===year),previous=rows.find(r=>r.model==="latest_year_naive"),seasonal=rows.find(r=>r.model==="seasonal_prediction");
    bars=[["Repeat 2019 monthly profile",previous.mae_kwh_account],["Seasonal profile",seasonal.mae_kwh_account]];
    title="Con Edison residential electricity by ZIP";unit="kWh per account-month";
    facts=[["ZIPs scored",fmt(seasonal.zips,0)],["ZIP-months scored",fmt(seasonal.zip_months,0)],["Final fit through","2019"]];
    note="Both methods use only calendar information after 2019. Each ZIP-month has equal weight. Utility account counts and residential billing totals preserve their original monthly frequency.";
  }
  const max=Math.max(...bars.map(r=>r[1]));
  const nodes=bars.map(([label,val])=>{
    const row=document.createElement("div"),line=document.createElement("div"),value=document.createElement("strong"),bar=document.createElement("span");
    line.textContent=label;value.textContent=fmt(val);line.append(value);bar.style.width=(100*val/max)+"%";row.append(line,bar);return row;
  });
  el("repMetric").textContent=title;el("repBars").replaceChildren(...nodes);el("repUnit").textContent="Mean absolute error · "+unit+" · shorter is better";
  el("repDetail").textContent=note;
  relatedHousing("repDetail", study === "monthly" ? "registry" : study === "homes" ? "neural" : null);
  stats("repStats",facts);
}
const challengeStudies = {
  grid:"Measured NYC grid", dflGrid:"Decision-focused zonal bids", primary100:"100 pricing homes", citywide12854:"All 12,854 homes",
  paired250:"250 homes across years", new250:"250 additional homes", retail:"100-home tariff and bills", cityRetail:"12,854-home tariff and bills", electrification:"NYC heat-pump electrification", monthly:"Measured residential ZIPs", domain:"Purchases, base rate and pre-cooling", partitions:"Local Spark and Arrow timings"
};
const challengeArchitectures = {
  grid: {
    stage: "Estimate hourly and peak errors in measured New York City demand.",
    arch: "Four forward validation years select a combination of local regression, boosted trees and NYISO’s public forecast. The 04:00 order uses an earlier P-7 release.",
    gpu: "The neural blend was tried after viewing the original scores. See the market clock comparison for the later operator benchmark."
  },
  dflGrid: {
    stage: "Check whether rescheduling an energy purchase would have lowered the cost of serving measured Zone J load.",
    arch: "Each rule preserves the energy in its own reference schedule. The table combines two studies that use different reference orders.",
    gpu: "For a common reference, see the matched regional comparison. It also tests an expected-spread rule and a scenario optimizer against the same order."
  },
  primary100: {
    stage: "Test whether richer weather features improve the original 100-home forecast.",
    arch: "Compare regression with multiple weather stations, temperature response curves, boosted trees and a regression–tree blend.",
    gpu: "This is an earlier model comparison. The current weather study gives both arms the same released history and changes only the issued guidance."
  },
  citywide12854: {
    stage: "Repeat the residential forecast comparison across the complete simulation roster.",
    arch: "The aggregate forecast uses summed hourly energy from 12,854 simulated homes. It shares the weather and price dates of the smaller rosters.",
    gpu: "The table compares hourly energy errors and the cost of changing the order at fixed demand. The pricing demo separately models household response."
  },
  paired250: {
    stage: "Test a forecast in a different weather year on the same dwelling models.",
    arch: "Fit the models on 2012 simulations, freeze the coefficients and evaluate them on 2018 simulations.",
    gpu: "The four models use the same hours. This single change of weather year cannot establish performance across climates."
  },
  new250: {
    stage: "Test transfer to 250 additional building models.",
    arch: "Reuse the first cohort’s model choice on disjoint building identifiers. The two cohorts experience the same calendar and weather.",
    gpu: "This test changes the buildings. Its hours overlap the earlier 2018 evaluation."
  },
  retail: {
    stage: "Separate the effects of a richer weather forecast and a different price rule in the earlier tariff experiment.",
    arch: "Cross the prior and enriched forecasts with two pricing rules. Each bill is capped at 102% of its flat monthly reference.",
    gpu: "The receipt target uses predicted consumption. Compare the realized credits, receipts and costs separately. The four-way pricing demo asks a different question about morning and afternoon weather."
  },
  cityRetail: {
    stage: "Apply a price chosen on 100 homes to all 12,854 simulated dwellings.",
    arch: "Hold the tariff fixed across the larger roster and settle 77,124 household-months. The 100 development homes are part of that roster.",
    gpu: "The transfer test differs from choosing a new price for the entire roster. Neither estimates actual participation."
  },
  electrification: {
    stage: "Measure how much appliance flexibility survives continuous cycles in a simulated retrofit.",
    arch: "The 100-home study tests a heat-pump upgrade, flexible hot water and a rule that keeps each appliance cycle together.",
    gpu: "The assumed hot-water flexibility affects the result. The separate thermostat study tests equipment ratings and comfort limits on the full roster."
  },
  monthly: {
    stage: "Forecast reported residential energy per account from Con Edison ZIP totals.",
    arch: "Use the original monthly frequency. Compare a previous profile and a seasonal forecast with pooled weather sensitivity.",
    gpu: "Each ZIP-month contributes equally. Account counts cannot identify individual tenant bills."
  },
  domain: {
    stage: "Vary a purchasing or response assumption in the earlier 100-home experiment.",
    arch: "Compare indexed and fixed base rates, shift-aware orders and thermal pre-cooling with losses over the same dates.",
    gpu: "Only contrasts that hold other inputs fixed isolate the changed assumption. Inspect the peak and supplier margin together."
  },
  partitions: {
    stage: "Compare local scans of equivalent energy records.",
    arch: "Single-thread Arrow and Spark SQL with two, four or eight threads aggregate monthly Parquet partitions. Both return integer watt-hour totals.",
    gpu: "These local timings depend on the machine and run order. The matched cloud studies report setup, first runs and warm trials separately."
  }
};
function changeChallengeStudy(){
  const currentStudy=el("challengeStudy").value;
  if(currentStudy==="monthly"){
    options("challengeYear",["combined","2024","2025"],"combined",y=>y==="combined"?"2024–2025":y);
    renderChallenge();return;
  }
  if(currentStudy==="dflGrid"){
    options("challengeYear",["2026","2022_2026_pooled","2025","2024","2023","2022"],"2026",
      y=>y==="2026"?"Jan–Oct 2026":y==="2022_2026_pooled"?"2022–Oct 2026":y);
    renderChallenge();return;
  }
  const isGrid=currentStudy==="grid";
  options("challengeYear",isGrid?[2026,2025,2024,2023,2022]:[2018],isGrid?2026:2018,
    y=>y===2026?"Jan–Oct 2026":String(y));
  renderChallenge();
}
function renderChallenge(){
  const d=EXPERIMENTS, study=el("challengeStudy").value, year=Number(el("challengeYear").value);
  let headings, rows, facts, note, title;
  if(study==="grid"){
    const scores=d.grid_challenge.filter(r=>r.year===year);
    const names={incumbent:"Prior weather regression",local_champion:"Selected local model",operator_only:"Published NYISO forecast",older_operator_only:"Older NYISO forecast",combined:"Selected local + NYISO"};
    const results=Object.fromEntries(scores.map(r=>[r.model,r]));
    headings=["Forecast","Hourly MAE (MW)","Daily peak MAE (MW)"];
    rows=scores.map(r=>[names[r.model],fmt(r.mae_mw),fmt(r.daily_peak_mae_mw)]);
    const neural=d.neural_challenge.find(r=>r.year===year && r.model==="local_plus_mlp64_32");
    rows.push(["Local + neural network · exploratory",fmt(neural.mae_mw),fmt(neural.daily_peak_mae_mw)]);
    const augmented=d.operator_neural.find(r=>r.year===year);
    rows.push(["Neural local + NYISO · exploratory",fmt(augmented.mae_mw),fmt(augmented.daily_peak_mae_mw)]);
    const ref=d.grid_comparisons.find(r=>r.year===year && r.comparator==="operator_only");
    const bid=d.grid_rules.find(r=>r.year===year);
    title="Measured Zone J demand";
    facts=[["Test hours",fmt(results.combined.hours,0)],["MAE gain vs prior regression",fmt(100*(1-results.combined.mae_mw/results.incumbent.mae_mw),1)+"%"],
      ["Gain vs NYISO · 95% interval",fmt(ref.mae_ci_low)+" to "+fmt(ref.mae_ci_high)+" MW"],
      ["Spread-based purchase saving vs point",signed(bid.net_saving_usd_per_mwh,x=>"$"+fmt(x,3))+"/MWh"]];
    note="Model and purchase choices use four forward validation years ending in 2021. This earlier test ends in October 2026. The neural follow-up was designed after the 2026 results were known. The purchasing rule moves up to 5% per hour within each day and pays $1 per MWh moved.";
  } else if(study==="dflGrid"){
    const period=el("challengeYear").value;
    const scores=d.dfl_zone.filter(r=>String(r.year)===period);
    const mz=(d.multizone_stgat||[]).find(r=>String(r.period)===period && r.rule==="multizone_stgat_johnsons_su");
    const names={point:"Point forecast purchase",spread_60d:"Trailing 60-day spread rule",dfl_zerosum_mod:"Single-zone DFL allocator · selected",dfl_zerosum_strict:"Single-zone DFL strict shrinkage"};
    headings=["Zonal rule","Purchase reference","Net saving vs reference","$ / MWh","Friction paid"];
    rows=["point","spread_60d","dfl_zerosum_mod","dfl_zerosum_strict"].map(k=>{
      const r=scores.find(x=>x.rule===k);
      return [names[k],"Combined forecast",signed(r.net_saving_usd,dollars),signed(r.net_saving_usd_per_mwh,v=>"$"+fmt(v,4)),dollars(r.friction_usd)];
    });
    if(mz){
      rows.push(["11-zone graph hedge","Issued P-7",signed(mz.net_saving_usd,dollars),signed(mz.net_saving_usd_per_mwh,v=>"$"+fmt(v,4)),dollars(mz.friction_usd)]);
    }
    const win=scores.find(x=>x.rule==="dfl_zerosum_mod");
    title="Earlier Zone J purchases with two different references";
    facts=[["Scored days",fmt(win.days,0)],["Single-zone DFL · daily 95% interval",signed(win.mean_daily_saving_ci_low,dollars)+" to "+signed(win.mean_daily_saving_ci_high,dollars)],mz?["11-zone graph · daily 95% interval",signed(mz.daily_ci95_low,dollars)+" to "+signed(mz.daily_ci95_high,dollars)]:["Worst 5% daily loss vs point",dollars(win.daily_incremental_worst5pct_usd)]];
    note="Each rule moves up to 5% per hour and pays $1 per MWh moved. Compare savings within a purchase reference. Differences between these two studies also reflect different forecasts and data cutoffs.";
  } else if(study==="electrification"){
    const sc=d.electrification, ov=d.electrification_overview;
    const pick=(port,pol)=>sc.find(r=>r.portfolio===port && r.policy===pol);
    const items=[
      ["Baseline · revised LP",pick("baseline_upgrade0_wet","risk1_price")],
      ["Baseline · discrete cycles",pick("baseline_upgrade0_wet","risk1_price_discrete_cycles")],
      ["Baseline · Stackelberg GPU",pick("baseline_upgrade0_wet","stackelberg_gpu")],
      ["Upgrade 12 (+HPWH) · revised LP",pick("electrified_upgrade12_wet_plus_hpwh","risk1_price")],
      ["Upgrade 12 (+HPWH) · discrete cycles",pick("electrified_upgrade12_wet_plus_hpwh","risk1_price_discrete_cycles")],
      ["Upgrade 12 (+HPWH) · Stackelberg GPU",pick("electrified_upgrade12_wet_plus_hpwh","stackelberg_gpu")],
    ];
    headings=["Portfolio & schedule","Shifted (kWh)","Daily peak cut (kW)","Max peak (kW)"];
    rows=items.map(([lbl,r])=>[lbl,fmt(r.shifted_kwh,1),fmt(r.mean_daily_peak_reduction_vs_flat_kw,3),fmt(r.max_peak_kw,2)]);
    title="ResStock upgrade=12 electrification, discrete cycles & Stackelberg tariffs";
    facts=[["Annual winter peak",fmt(ov.baseline_winter_peak_kw,1)+" → "+fmt(ov.electrified_winter_peak_kw,1)+" kW"],["Annual MWh",fmt(ov.baseline_annual_mwh,1)+" → "+fmt(ov.electrified_annual_mwh,1)],["Fossil-heated baseline homes",fmt(ov.baseline_fossil_heated_homes,0)+" of 100"]];
    note="In this simulation 88 of the 100 homes initially used fossil heat. Keeping cycles together left a 2.03 kW mean daily peak cut after the upgrade when 65% of water heating was assumed flexible.";
  } else if(study==="monthly"){
    const current=el("challengeYear").value, scores=d.monthly_challenge.filter(r=>String(r.year)===current);
    const names={latest:"Repeat last available year",seasonal:"Previous seasonal model",selected:"Weather-adjusted ZIP template"};
    headings=["Forecast","MAE (kWh/account-month)","Account-weighted MAE"];
    rows=scores.map(r=>[names[r.model],fmt(r.mae_kwh_account),fmt(r.account_weighted_mae)]);
    const prev=scores.find(r=>r.model==="latest"), now=scores.find(r=>r.model==="selected");
    title="Con Edison reported residential consumption";
    facts=[["NYC ZIP codes",fmt(now.zips,0)],["Scored ZIP-months",fmt(now.zip_months,0)],["Error reduction",fmt(100*(1-now.mae_kwh_account/prev.mae_kwh_account),1)+"%"]];
    note="The ZIP template uses utility records through 2019, pooled weather sensitivity and information available at the start of the target month. Earlier validation uses revised historical data.";
  } else if(study==="partitions"){
    const timings=d.partition_times;
    const record=(engine,study,query)=>timings.find(r=>r.engine===engine&&r.study===study&&r.query===query);
    const names={pandas_arrow:"pandas / Arrow · 1 thread",spark2:"Spark SQL · 2 threads",spark4:"Spark SQL · 4 threads",spark8:"Spark SQL · 8 threads"};
    headings=["Local aggregation","100 homes (s)","12,854 homes (s)","Citywide July, pruned (s)"];
    rows=Object.entries(names).map(([key,name])=>[name,fmt(record(key,"primary100","all_months").median,3),fmt(record(key,"citywide12854","all_months").median,3),fmt(record(key,"citywide12854","july_partition").median,3)]);
    const full=record("spark8","citywide12854","all_months"), month=record("spark8","citywide12854","july_partition");
    facts=[["Citywide household-hours",fmt(full.household_hours,0)],["Files scanned for July",fmt(month.eligible_files,0)+" of "+fmt(full.eligible_files,0)],["Citywide hours checked",fmt(full.output_hours,0)]];
    title="Warm median time to aggregate equivalent household records";
    note="Seconds exclude Spark startup and file staging. Spark and Arrow reproduced the same integer watt-hour totals. Month pruning limits scanned files for a July query. The local benchmark guide reports startup, memory and repeated-trial ranges.";
  } else if(study==="domain"){
    const scenarios=Object.fromEntries(d.domain_scenarios.map(r=>[r.scenario,r]));
    const names={fixed_peak:"Fixed-base peak tariff",indexed_peak:"Indexed-base peak tariff",selected_point:"Revised tariff · point purchase",aware_buy:"Purchase for expected shifts",path_buy:"Purchase across four price paths",hvac_05:"Pre-cooling · 5%",hvac_10:"Pre-cooling · 10%",hvac_15:"Pre-cooling · 15%"};
    headings=["Scenario","Wholesale cost","Mean daily peak (kW)","Extra energy (kWh)"];
    rows=Object.entries(names).map(([key,name])=>{const r=scenarios[key];return [name,dollars(r.cost_usd),fmt(r.mean_daily_peak_kw,3),fmt(r.extra_energy_kwh,2)];});
    const fixed=scenarios.fixed_peak,indexed=scenarios.indexed_peak;
    facts=[["Flat fallback days",fmt(fixed.fallback_days,0)+" → "+fmt(indexed.fallback_days,0)],["Margin with indexed reference",dollars(indexed.margin_usd)],["Margin with original cap",dollars(indexed.fixed_cap_margin_usd)],["Indexed bills above original cap",fmt(indexed.above_fixed_cap,0)+" of 600"]];
    title="Changes to one decision at a time · 100 simulated homes";
    note="Compare the indexed tariff with the fixed-base peak tariff. For procurement and cooling, compare with the revised tariff’s point purchase. All rows cover the same 184 days. Pre-cooling is a modeled bound with thermal losses.";
  } else if(study==="cityRetail"){
    headings=["Forecast and tariff","Mean daily peak (kW)","Procurement","Net receipts"];
    rows=d.city_tariffs.map(r=>[(r.purchase==="challenger"?"New":"Prior")+" forecast, "+(r.policy==="original"?"original":"new")+" tariff",fmt(r.mean_daily_peak_kw),dollars(r.cost_usd),dollars(r.net_receipts_usd)]);
    const a=d.city_tariffs.find(r=>r.purchase==="incumbent" && r.policy==="original"),b=d.city_tariffs.find(r=>r.purchase==="challenger" && r.policy==="selected");
    facts=[["Simulated homes",fmt(b.homes,0)],["Six-month peak reduction",fmt(a.peak_kw-b.peak_kw)+" kW"],["New tariff rebates",dollars(b.rebate_usd)],["Net supplier energy margin",dollars(b.margin_usd)]];
    title="100-home tariffs transferred to all 12,854 homes";
    note="Each home receives the selected 100-home tariff for the same delivery day. Citywide purchases use forecasts trained for this population. The 95% interval for the mean daily peak reduction is 19.87 to 36.10 kW.";
  } else if(study==="retail"){
    headings=["Forecast and tariff","Procurement","Max kW","Net receipts","Rebates"];
    rows=d.retail.filter(r=>r.rule!=="flat").sort((a,b)=>b.arm.localeCompare(a.arm)||a.rule.localeCompare(b.rule))
      .map(r=>[(r.arm==="challenger"?"New":"Prior")+" forecast, "+(r.rule==="original_posted"?"original":"new")+" tariff",dollars(r.cost_usd),fmt(r.peak_kw,3),dollars(r.net_receipts),dollars(r.rebate)]);
    const bills=d.bill_comparison;
    facts=[["Household-months",fmt(bills.household_months,0)],["Higher bill vs original tariff",fmt(bills.paid_more_than_original,0)],["Median monthly difference",signed(bills.median_month_difference_usd,dollars)],["Rebated household-months",fmt(bills.rebated_household_months,0)]];
    title="Joint and separate effects on 100 simulated homes";
    note="The selected tariff targets projected flat receipts and keeps the actual monthly bill within 2% of the flat reference. Counts of higher bills use a half-cent threshold. July–December was previously studied and provides an exploratory comparison.";
  } else {
    const models=d.home_models.filter(r=>r.study===study), choice=d.home_choices[study];
    const names={incumbent:"Prior weather regression",sky:"Enriched weather regression",boost:"Boosted trees",blend:"Regression/tree average"};
    headings=["Forecast","Hourly MAE (kWh)","RMSE (kWh)"];
    rows=["incumbent","sky","boost","blend"].map(key=>{
      const r=models.find(x=>x.model===key);
      return [names[key]+(key===choice?" · selected":""),fmt(r.mae_kwh),fmt(r.rmse_kwh)];
    });
    const ci=d.home_ci.find(r=>r.study===study);
    facts=[["Scored hours",fmt(models[0].hours,0)],["MAE gain vs prior",fmt(ci.mae_gain_kwh)+" kWh"],["MAE gain · 95% interval",fmt(ci.mae_gain_p025)+" to "+fmt(ci.mae_gain_p975)+" kWh"],["Fixed-load purchasing saving",dollars(ci.procurement_saving_usd)]];
    title=challengeStudies[study]+" · simulated hourly demand";
    note=["paired250","new250"].includes(study)?"Coefficients trained in 2012 were frozen for 2018. The additional 250 homes were assigned the first cohort’s model choice before their test outcomes were examined.":"Validation preceded the July–December 2018 test. The 100 pricing homes are a subset of the full 12,854-dwelling portfolio.";
  }
  el("challengeTitle").textContent=title;el("challengeResults").replaceChildren(makeTable(headings,rows));
  if (typeof renderArchGrid === "function") renderArchGrid("challengeArchBox", challengeArchitectures[study]);
  el("challengeDetail").textContent=note;
  relatedHousing("challengeDetail", study === "monthly" ? "registry" : study === "paired250" ? "neural" : null);
  stats("challengeStats",facts);
}
function relatedHousing(element, key) {
  if (!key) return;
  const link = document.createElement("a");
  link.href = "#housing/" + key;
  link.textContent = key === "registry" ? "Compare the two Con Edison test periods" : "Compare the 250-home neural forecast";
  el(element).append(" ", link);
}

function showHousingStudy() {
  const study = window.HOUSING.find(item => item.key === el("housingStudy").value);
  el("housingTitle").textContent = study.title;
  el("housingTable").replaceChildren(makeTable(study.columns, study.rows));
  el("housingUnits").textContent = study.unit;
  el("housingDetail").textContent = study.interpretation;
  el("housingSource").href = "../" + study.guide;
  el("housingScores").href = "../" + study.scores;
  const extras = el("housingOtherFiles");
  extras.replaceChildren();
  for (const [label, path] of study.related || []) {
    const link = document.createElement("a");
    link.href = "../" + path;
    link.textContent = label;
    extras.append(" · ", link);
  }
  stats("housingStats", study.facts);
}

function init(){
  if(!window.EXPERIMENTS){el("loadStatus").textContent="Research data are missing. Run the lab build from the project guide.";return;}
  const d=EXPERIMENTS;
  const chooseComparison = setupComparisons(d.study_tables);
  options("housingStudy", window.HOUSING.map(s => s.key), "manhattan", k => window.HOUSING.find(s => s.key === k).name);
  el("housingStudy").addEventListener("change", () => {
    showHousingStudy();
    history.replaceState(null, "", "#housing/" + el("housingStudy").value);
  });
  showHousingStudy();
  options("model",d.models,"ridge_weather",k=>modelNames[k]);options("forecastDay",Object.keys(d.days),"2018-09-24");
  options("rule",ruleOrder,"point",k=>ruleNames[k]);options("auditDay",[...new Set(d.lineage.map(q=>q.date))],"2018-07-31");
  const housingCards = window.HOUSING_EVIDENCE_CARDS || [];
  const evidenceCollections = {all: [...d.cards, ...housingCards], benchmark: d.cards, housing: housingCards, release: d.release_cards};
  const liveSearch = location.protocol !== "file:" && new URLSearchParams(location.search).get("ask") === "1";
  const currentCards = () => evidenceCollections[el("evidenceScope").value];
  function changeScope() {
    const cards = currentCards();
    el("freeForm").hidden = !liveSearch || el("evidenceScope").value === "release";
    const initial = cards.find(q => q.id === "procurement") || cards[0];
    options("card", cards.map(q => q.id), initial.id, k => cards.find(q => q.id === k).title);
    evidence(initial);
  }
  el("evidenceScope").addEventListener("change", changeScope);
  changeScope();
  for(const [ids,fn] of [[["model","forecastDay"],plotInterval],[["arm","rule"],plotRisk],[["auditDay","auditArm"],audit]])ids.forEach(id=>el(id).addEventListener("change",fn));
  const panels = document.querySelectorAll(".research");
  const tabs = document.querySelectorAll(".tabs button");
  function openTab(id) {
    panels.forEach(p=>p.hidden=p.id!==id);
    tabs.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.panel===id)));
  }
  tabs.forEach(button=>{
    const panel = button.dataset.panel;
    button.setAttribute("aria-controls",panel);
    button.addEventListener("click",()=>{
      if (!el(panel).hidden) return;
      openTab(panel);
      history.replaceState(null,"","#"+panel);
      window.NYCGrid.reveal(el(panel));
    });
  });
  openTab("forecasts");
  function followFragment(event) {
    const query = new URLSearchParams(location.search);
    const [panel, studyKey] = location.hash.length > 1 ? location.hash.slice(1).split("/") :
      [query.get("panel") || (liveSearch ? "forecasts" : null), query.get("study")];
    if (!document.getElementById(panel)?.classList.contains("research")) return;
    openTab(panel);
    if (panel === "comparisons" && studyKey) chooseComparison(studyKey);
    // A true bookmark can precede asynchronous household records. In-page
    // navigation is already moving toward this section, so never restart it.
    if (!event && !el("experiments").dataset.navigated) {
      const position = () => document.fonts.ready.then(() => {
        if (location.hash.slice(1).split("/")[0]===panel || !location.hash)
          window.NYCGrid.moveTo(el("experiments"),null,false);
      });
      if (document.readyState==="complete") position();
      else window.addEventListener("load",position,{once:true});
    }
    if (panel === "housing" && window.HOUSING.some(s => s.key === studyKey)) {
      el("housingStudy").value = studyKey;
      showHousingStudy();
    }
  }
  window.addEventListener("hashchange", followFragment);
  window.addEventListener("grid-route", followFragment);
  followFragment();

  el("card").addEventListener("change",()=>evidence(currentCards().find(q=>q.id===el("card").value)));
  if(liveSearch){
    const form=el("freeForm");form.hidden=false;form.addEventListener("submit",async event=>{
      event.preventDefault();const submit=form.querySelector("button");submit.disabled=true;el("answer").textContent="Retrieving evidence…";
      try{const response=await fetch("/api/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question:el("question").value,scope:el("evidenceScope").value})});if(!response.ok)throw new Error("Unable to reach the local evidence service.");const a=await response.json();evidence(a.evidence,a.mode,a.reason);}
      catch(err){el("answer").textContent=err.message;}finally{submit.disabled=false;}
    });
  }
  el("study").addEventListener("change",studyYears);el("studyYear").addEventListener("change",renderStudy);studyYears();
  const studies=Object.keys(challengeStudies).filter(k=>(k!=="domain"||d.domain_scenarios?.length)&&(k!=="partitions"||d.partition_times?.length)&&(k!=="dflGrid"||d.dfl_zone?.length)&&(k!=="electrification"||d.electrification?.length));
  options("challengeStudy",studies,"grid",k=>challengeStudies[k]);
  el("challengeStudy").addEventListener("change",changeChallengeStudy);
  el("challengeYear").addEventListener("change",renderChallenge);changeChallengeStudy();
  plotInterval();plotRisk();transfer();audit();evidence(d.cards.find(q=>q.id==="procurement"));
}
init();
el("experiments").dataset.ready="true";
})();
