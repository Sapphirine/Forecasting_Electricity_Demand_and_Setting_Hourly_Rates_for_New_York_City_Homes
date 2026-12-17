(() => {
"use strict";
const $ = id => document.getElementById(id);
const number = (v, digits = 1) => Number(v).toLocaleString("en-US", {minimumFractionDigits: digits, maximumFractionDigits: digits});
const money = v => Number(v).toLocaleString("en-US", {style: "currency", currency: "USD"});
const signed = (v, f) => (v > 0 ? "+" : v < 0 ? "−" : "") + f(Math.abs(v));
const names = {
  risk1_price:"Receipt-targeted peak tariff", challenger:"Enriched weather model", incumbent:"Original weather model", optimized:"Optimized", flat:"Flat", tou:"Time of use", wholesale:"Capped wholesale",
  no_peak:"No peak penalty", weather:"With weather", no_weather:"History only",
  standard:"Standard", lower_participation:"Low participation", high_inconvenience:"High inconvenience",
  perfect_weather:"Perfect weather (oracle)", warm_bias:"Forecast +3 °C", response_feedback:"Demand feedback", rebate_aware:"Rebate-aware", lower_flexibility:"Low flexibility", narrow_window:"Narrow window", zero:"Zero response", all:"All households"
};
const label = v => names[v] || String(v).replaceAll("_"," ").replace(/^./, a => a.toUpperCase());
function options(id, values, selected, display = label) {
  const node = $(id), old = selected ?? node.value;
  node.replaceChildren(...values.map(value => new Option(display(value), value)));
  if (values.includes(old)) node.value = old;
}
function table(titles, rows) {
  const t = document.createElement("table"), head = t.createTHead().insertRow(), body = t.createTBody();
  titles.forEach(title => {const th=document.createElement("th"); th.scope="col"; th.textContent=title; head.append(th);});
  rows.forEach(row => {const tr=body.insertRow();row.forEach((x,i)=>{const cell=tr.insertCell();cell.textContent=x;if(i)cell.dataset.label=titles[i];});});
  return t;
}
const colors = {base:"#455b6c", actual:"#015ea9", forecast:"#b92f45", rate:"#015ea9", da:"#b92f45", rt:"#122a41"};
let active, generation=0;
window.replayDays = {};
const loading = new Map();
const recent = new Map();
function loadDay(day) {
  if (recent.has(day)) return Promise.resolve(recent.get(day));
  if (loading.has(day)) return loading.get(day);
  const task = new Promise((resolve,reject) => {
    const script=document.createElement("script");
    script.src="data/"+day+".js";
    function finish(ok) {
      script.remove();
      const data=window.replayDays[day];
      delete window.replayDays[day];
      if (!ok || !data?.cases || !data?.hours?.length || !data?.base?.all) {
        reject(new Error("Could not read "+day+". Select this day again to retry."));
        return;
      }
      if (recent.size >= 8) recent.delete(recent.keys().next().value);
      recent.set(day,data);
      resolve(data);
    }
    script.onload=()=>finish(true);
    script.onerror=()=>finish(false);
    document.head.append(script);
  }).finally(()=>loading.delete(day));
  loading.set(day,task);
  return task;
}
// The two plots share one delivery-hour cursor. Their energy and price axes
// remain independent, including on 23- and 25-hour days.
const charts = new Map();
function lineChart(id, series, hours, details, readout="detail") {
  const div = $(id);
  charts.get(id)?.observer.disconnect();
  const state = {readout,position:0,inspected:false};
  charts.set(id,state);
  div.tabIndex = 0;
  div.setAttribute("role","slider");
  div.setAttribute("aria-label",div.closest("article").querySelector("h3").textContent+" by delivery hour");
  div.setAttribute("aria-valuemin",1);
  div.setAttribute("aria-valuemax",hours.length);
  div.setAttribute("aria-valuenow",1);
  div.setAttribute("aria-valuetext",details(0));
  function inspect(index) {
    const i = Math.max(0,Math.min(hours.length-1,index));
    for (const peer of charts.values()) {
      if (peer.readout!==readout) continue;
      peer.position = i;
      peer.inspected = true;
      peer.move?.(i);
    }
    $(readout).textContent = details(i);
  }
  div.onkeydown = e => {
    const i = state.position;
    const next = {ArrowRight:i+1,ArrowLeft:i-1,ArrowUp:i+1,ArrowDown:i-1,
      PageUp:i+4,PageDown:i-4,Home:0,End:hours.length-1}[e.key];
    if (Number.isFinite(next)) { e.preventDefault(); inspect(next); }
  };
  div.onfocus = () => inspect(state.position);
  function draw() {
    const W = div.clientWidth;
    if (!W) return;
    const H = W<400 ? 191 : 207, m={l:47,t:12,r:18,b:28};
    const vals = series.flatMap(s=>s.v).filter(Number.isFinite);
    const x = d3.scaleLinear([0,hours.length-1],[m.l,W-m.r]);
    const y = d3.scaleLinear([Math.min(0,d3.min(vals)),Math.max(.01,d3.max(vals))],[H-m.b,m.t]).nice(4);
    div.replaceChildren();
    const svg = d3.select(div).append("svg").attr("viewBox",[0,0,W,H]).attr("aria-hidden","true");
    svg.append("g").attr("class","grid").attr("transform","translate("+m.l+",0)")
      .call(d3.axisLeft(y).ticks(4).tickSize(-(W-m.l-m.r)).tickFormat(""));
    const spacing = W<400 ? 6 : 4;
    const ticks = d3.range(0,hours.length,spacing);
    if (hours.length-1-ticks.at(-1)>=spacing*.65) ticks.push(hours.length-1);
    svg.append("g").attr("class","axis").attr("transform","translate(0,"+(H-m.b)+")")
      .call(d3.axisBottom(x).tickValues(ticks).tickFormat(i=>hours[i].slice(0,5)).tickSize(3));
    svg.append("g").attr("class","axis").attr("transform","translate("+m.l+",0)")
      .call(d3.axisLeft(y).ticks(4).tickSize(0).tickPadding(6));
    const line = d3.line().defined(Number.isFinite).x((_,i)=>x(i)).y(v=>y(v));
    for (const s of series) {
      svg.append("path").datum(s.v).attr("d",line).attr("fill","none").attr("stroke",s.c)
        .attr("stroke-width",2.4).attr("stroke-dasharray",s.d||null);
    }
    const marker = svg.append("g").attr("visibility","hidden");
    marker.append("line").attr("y1",m.t).attr("y2",H-m.b).attr("stroke","#60768b").attr("stroke-dasharray","3 3");
    const dots = marker.selectAll("circle").data(series).join("circle").attr("r",4)
      .attr("stroke","white").attr("stroke-width",1.4).attr("fill",s=>s.c);
    state.move = i => {
      marker.attr("transform","translate("+x(i)+",0)").attr("visibility","visible");
      dots.attr("cy",s=>y(s.v[i]));
      div.setAttribute("aria-valuenow",i+1);
      div.setAttribute("aria-valuetext",details(i));
    };
    if (state.inspected) state.move(state.position);
    const point = e => inspect(Math.round(x.invert(d3.pointer(e,svg.node())[0])));
    svg.on("pointerdown",point).on("pointermove",e=>{ if(e.pointerType!=="touch") point(e); });
  }
  state.observer = new ResizeObserver(draw);
  state.observer.observe(div);
  draw();
  $(id+"Legend").replaceChildren(...series.map(s=>{
    const b=document.createElement("b"), i=document.createElement("i");
    i.style.borderColor=s.c;
    if(s.d) i.style.borderTopStyle="dashed";
    b.append(i,document.createTextNode(s.n));
    return b;
  }));
}
function selectedKey(forecast) { return [$("policy").value,$("response").value,forecast].join("|"); }
function renderDay(d) {
  const f=$("forecast").value, key=selectedKey(f), group=$("group").value, allowance=$("allowance").value;
  const s=d.cases[key], a=s.groups[group], h=d.hours;
  const g=d.base[group], full=group==="all", fmtKW=v=>number(v)+" kW";
  const day=$("day").value, month=day.slice(0,7);
  const ledger=REPLAY.monthly[month][key][allowance];
  const entry=ledger.groups[group], all=ledger.groups.all;
  $("daystamp").textContent=day+" · "+label(d.weatherClass)+" · "+h.length+" delivery hours";
  $("monthstamp").textContent=new Date(month+"-15T12:00:00Z").toLocaleDateString("en-US",{month:"long",year:"numeric",timeZone:"UTC"})+" · "+(full?"all households":"group "+group);
  const basePeak=d3.max(g), shiftedPeak=d3.max(a.load), peakDiff=shiftedPeak-basePeak;
  const orderMae=d3.mean(s.order,(v,i)=>Math.abs(v-d.base.all[i]));
  const avgRetail=d3.mean(s.rate), minRetail=d3.min(s.rate), maxRetail=d3.max(s.rate);
  const maxRt=d3.max(d.rt), maxDa=d3.max(d.da);
  const tempF=d.temp*9/5+32;
  const kpis=[
    ["Maximum demand",fmtKW(shiftedPeak),(full?"Portfolio":"Selected group")+" · vs "+fmtKW(basePeak)+" flat"],
    ["Peak demand change",signed(peakDiff,fmtKW),(full?"Portfolio":"Selected group")+" · after shifting"],
    ["Energy rescheduled",number(a.shift)+" kWh",(full?"Portfolio":"Selected group")+" · shifted between hours"],
    ["Wholesale cost",money(s.cost),"Portfolio · day-ahead + real-time"],
    ["Order error",fmtKW(orderMae),"Hourly MAE vs unshifted portfolio"],
    ["Posted retail price",number(avgRetail,2)+" ¢/kWh","Avg · range "+number(minRetail,1)+"–"+number(maxRetail,1)+" ¢"],
    ["Peak wholesale price",number(maxRt,2)+" ¢/kWh","Real-time max · DA max "+number(maxDa,2)+" ¢"],
    ["Mean air temperature",number(d.temp)+" °C ("+number(tempF,0)+" °F)",d.forecastTemp==null?"Observed · delivery day":"Forecast "+number(d.forecastTemp)+" °C at 4 a.m."]
  ];
  $("kpis").replaceChildren(...kpis.map(([title,v,scope])=>{const div=document.createElement("div");div.className="metric";for(const [tag,txt] of [["small",title],["strong",v],["span",scope]]){const n=document.createElement(tag);n.textContent=txt;div.append(n);}return div;}));
  const hourly=i=>h[i]+" New York · baseline "+fmtKW(g[i])+" · scheduled "+fmtKW(a.load[i])+" · retail "+number(s.rate[i],2)+" ¢/kWh · day-ahead "+number(d.da[i],2)+" ¢/kWh · real-time "+number(d.rt[i],2)+" ¢/kWh";
  const series=[{n:"Baseline",v:g,c:colors.base,d:"4 3"},{n:"After response",v:a.load,c:colors.actual}];
  if(full)series.push({n:"Scheduled purchase",v:s.order,c:colors.forecast,d:"7 3"});
  lineChart("demand",series,h,hourly);
  lineChart("price",[{n:"Posted retail",v:s.rate,c:colors.rate},{n:"Day-ahead",v:d.da,c:colors.da},{n:"Real-time",v:d.rt,c:colors.rt,d:"4 3"}],h,hourly);
  $("detail").textContent="Local delivery time · point, tap or use the arrow keys on either chart. "+(d.forecastTemp==null?"":"Mean forecast temperature "+number(d.forecastTemp)+" °C.");
  const revised=$("policy").value==="risk1_price";
  $("pairTitle").textContent=revised?"How does this design compare?":"What did weather change?";
  $("pairDescription").textContent=revised?"The selected purchase and receipt-targeted tariff face the same households and prices as the original weather model and optimized tariff. Difference is selected minus original.":"Both forecasts face the same delivery day, tariff rule and response assumptions. Differences below use weather minus history-only. Settlement and peak cover the whole portfolio.";
  const w=revised?s:d.cases[selectedKey("weather")],n=revised?d.cases["optimized|standard|weather"]:d.cases[selectedKey("no_weather")];
  if(w&&n){
    const metrics=[["Wholesale cost",w.cost,n.cost,money],["Maximum demand",Math.max(...w.groups.all.load),Math.max(...n.groups.all.load),fmtKW],["Order MAE vs unshifted demand",d3.mean(w.order,(v,i)=>Math.abs(v-d.base.all[i])),d3.mean(n.order,(v,i)=>Math.abs(v-d.base.all[i])),fmtKW]];
    $("pair").replaceChildren(table(["Portfolio",revised?"Selected":"Weather",revised?"Original design":"History only","Difference"],metrics.map(([t,w,n,fmt])=>[t,fmt(w),fmt(n),signed(w-n,fmt)])));
  } else $("pair").textContent="This sensitivity run has one forecast configuration. Select the standard response for the paired comparison.";
  $("bills").replaceChildren(table(["Household energy charges","Selected cohort"],[
    ["Flat reference",money(entry.ref)],["Gross charges",money(entry.gross)],["Supplier-funded rebates",money(entry.rebate)],["Net customer charges",money(entry.net)],["Households receiving rebates",entry.recipients+" / "+entry.count],["Median / 90th pct. net bill change",number(entry.median,2)+"% / "+number(entry.p90,2)+"%"]
  ]));
  const explanation=document.createElement("p");explanation.textContent="A "+Number(allowance)*100+"% allowance caps each household’s monthly energy charge against its own flat-rate reference. The ledger covers every delivery day in the month.";
  const margin=document.createElement("p");margin.textContent="Portfolio revenue after rebates totals "+money(all.net)+". Subtracting "+money(ledger.cost)+" in wholesale purchases gives an energy margin of "+money(all.net-ledger.cost)+".";
  $("billNote").replaceChildren(explanation,margin);
  active={day, rows:h.map((local_hour,i)=>({delivery_date:day,local_hour,group,forecast:f,policy:$("policy").value,response:$("response").value,baseline_kw:g[i],after_response_kw:a.load[i],portfolio_purchase_kwh:s.order[i],retail_cents_kwh:s.rate[i],da_cents_kwh:d.da[i],rt_cents_kwh:d.rt[i]}))};
}
async function refresh() {
  const rev=++generation, day=$("day").value;
  const content=$("content"), status=$("status");
  const retry=$("day-retry"), download=$("download");
  active=null;
  content.setAttribute("aria-busy","true");
  download.disabled=true;
  retry.hidden=true;
  delete status.dataset.error;
  status.textContent="Loading delivery day…";
  try {
    const d=await loadDay(day);
    if (rev!==generation) return;
    content.hidden=false;
    renderDay(d);
    download.disabled=false;
    status.textContent="";
  } catch(e) {
    if (rev!==generation) return;
    content.hidden=true;
    status.dataset.error="";
    status.textContent="Unable to display this selection. "+e.message;
    retry.hidden=false;
  } finally {
    if (rev===generation) {
      content.setAttribute("aria-busy","false");
      window.dispatchEvent(new Event("household-layout"));
    }
  }
}
function setupForecast(){const c=REPLAY.cases.filter(x=>x[0]===$("policy").value&&x[1]===$("response").value);const values=c.map(x=>x[2]), current=$("forecast").value;
  options("forecast",values,values.includes(current)?current:values.includes("challenger")?"challenger":"weather");}
function setupResponse(){const c=REPLAY.cases.filter(x=>x[0]===$("policy").value);options("response",[...new Set(c.map(x=>x[1]))],$("response").value||"standard");setupForecast();}
function setupDays(initial){const filtered=REPLAY.dates.filter(x=>$("weatherClass").value==="any"||x[1]===$("weatherClass").value);options("day",filtered.map(x=>x[0]),initial||$("day").value,v=>v);}
function initModernAndWaterfall(){
  const T=window.TODAY_2026;
  if(!T)throw new Error("Missing market and thermostat replay data");
  const usd=v=>"$"+number(Math.abs(v),0);
  const signedCost=v=>signed(v,usd);
  function renderPeaks(){
    const largest=d3.max(Object.values(window.NYC_PRICING.thermal),r=>r.total);
    const rows=[["cooling","Original equipment"],["upgrade12","Heat pumps"]].map(([code,label])=>{
      const cuts=window.NYC_PRICING.thermal[code];
      const row=document.createElement("div");
      row.className="peak-row";
      const name=document.createElement("span"), bar=document.createElement("div"), total=document.createElement("strong");
      name.textContent=label;
      bar.className="peak-bar";
      for(const [key,title] of [["controller","Thermostat"],["dynamic_both","Hourly pricing"]]){
        const part=document.createElement("span");
        part.style.width=100*cuts[key]/largest+"%";
        part.textContent=number(cuts[key]);
        part.setAttribute("aria-label",title+" reduced the peak by "+number(cuts[key])+" kW");
        bar.append(part);
      }
      total.textContent=number(cuts.total)+" kW";
      row.append(name,bar,total);
      return row;
    });
    $("peakSplit").replaceChildren(...rows);
  }
  function renderWaterfall(){
    const pilot = window.NYC_PRICING.thermal[$("waterfallScale").value];
    const names = [
      ["flat_deadband", "Conventional control · flat"],
      ["flat_control", "Smart control · flat"],
      ["joint_ramp", "Smart control · hourly"]
    ];
    const rows = names.map(([key,title])=>{
      const x=pilot.accounts[key];
      return [title,number(x.mean_peak_kw,1)+" kW",money(x.cost_usd),money(x.monthly_rebates_usd),money(x.monthly_margin_usd)];
    });
    const report=table(["Same morning order","Mean daily peak","Wholesale cost","Monthly credits","Energy margin"],rows);
    report.className="wf-table";
    $("waterfallTable").replaceChildren(report);
    const range=number(pilot.lo)+" to "+number(pilot.hi)+" kW";
    $("scaleNote").textContent="Hourly pricing reduced the average daily peak by "+number(pilot.dynamic_both)+
      " kW relative to smart control at a flat price. The 28-day block interval spans "+range+
      ". Daily peaks rose on "+pilot.worse+" days. At the statewide peak, demand "+
      (pilot.nyca>=0?"fell":"rose")+" by "+number(Math.abs(pilot.nyca))+
      " kW. With fitted equipment limits in place of the design floor, at least one home left the comfort band in "+
      number(pilot.stress,0)+" of 4,417 hours under flat smart control.";
  }
  function renderMarket(){
    const period=$("marketPeriod").value;
    const {mae,savings,gain,hours,days}=T.periods[period];
    const clocks=window.NYC_PRICING.operator[{"historical":"2022-Oct26","2026-Jan-Oct":"Jan-Oct26","2026-Nov":"Nov26"}[period]];
    $("marketErrors").replaceChildren(table(["Forecast · prior day","Mean absolute error"],
      [["P-7 before 04:00",mae.operator_mw],["Two-model baseline",mae.neural_combined],
       ["Three-model blend",mae.blend],["P-7 at 08:15 · after close",clocks.later_mw],
       ["P-7 at 16:00 · after close",clocks.post_mw]]
      .map(([name,value])=>[name,number(value,2)+" MW"])));
    $("marketSavings").replaceChildren(table(["Policy","Net saving","95% interval"],
      [["single5","Single zone"],["graph5","11-zone graph"]].map(([key,name])=>{
        const b=savings[key];
        return [name,signedCost(b.net_saving),signedCost(b.ci_lo)+" to "+signedCost(b.ci_hi)];
      })));
    const note=period==="2026-Nov"?
      "Both buying rules increased costs. One month leaves the forecast ranking uncertain.":
      "The two trading rules also differ in architecture and inputs. The later P-7 rows are descriptive and cannot enter the 04:00 order.";
    $("marketDetail").textContent=number(days,0)+" days · "+number(hours,0)+" hours. The three-model blend had "+
      number(Math.abs(gain[0]),2)+" MW "+(gain[0]>0?"less":"more")+" error than the baseline. The 95% interval for baseline minus blend is "+number(gain[1],2)+" to "+number(gain[2],2)+" MW. "+note;
  }
  function renderToday(){
    const dayKey=$("todayDay").value, share=Number($("todayAdoption").value);
    const d=T.days[dayKey];
    const h=d.hours;
    const change=d.shift_shape.map(f=>f*d.max_city_cut_mw*share);
    const shiftedLoad=d.load_mw.map((mw,i)=>mw+change[i]);
    const origPeak=d3.max(d.load_mw), newPeak=d3.max(shiftedLoad);
    // q stays fixed. The change in settlement is the change in delivery times RT.
    const hvacSaving=-d3.sum(change,(v,i)=>v*d.rt_usd_mwh[i]);
    const totalSaving=d.graph_saving_usd+hvacSaving;
    const kpis=[
      ["Net wholesale saving",signedCost(totalSaving),"Graph trade plus assumed shift"],
      ["Graph trade",signedCost(d.graph_saving_usd),"After "+money(d.fee_usd)+" in movement fees"],
      ["Assumed shift",signedCost(hvacSaving),number(d.shifted_mwh_full*share,1)+" MWh moved · real-time prices"],
      ["Scenario peak",number(newPeak,1)+" MW",signed(newPeak-origPeak,v=>number(v,1)+" MW")+" vs historical load"]
    ];
    $("todayKpis").replaceChildren(...kpis.map(([title,v,scope])=>{
      const div=document.createElement("div");div.className="metric";
      for(const [tag,txt] of [["small",title],["strong",v],["span",scope]]){const n=document.createElement(tag);n.textContent=txt;div.append(n);}
      return div;
    }));
    const readToday=i=>dayKey+" "+h[i]+" New York · historical "+number(d.load_mw[i],1)+" MW · scenario "+number(shiftedLoad[i],1)+" MW · graph order "+number(d.graph_buy_mw[i],1)+" MW · DA $"+number(d.da_usd_mwh[i],2)+"/MWh · RT $"+number(d.rt_usd_mwh[i],2)+"/MWh";
    const series=[{n:"Historical Zone J load",v:d.load_mw,c:colors.base,d:"4 3"}];
    if(share>0)series.push({n:"Assumed load",v:shiftedLoad,c:colors.actual});
    series.push({n:"Archived graph order",v:d.graph_buy_mw,c:colors.forecast,d:"7 3"});
    lineChart("todayLoadChart",series,h,readToday,"todayDetail");
    lineChart("todayPriceChart",[
      {n:"Day-ahead",v:d.da_usd_mwh,c:colors.da},
      {n:"Real-time",v:d.rt_usd_mwh,c:colors.rt,d:"4 3"}
    ],h,readToday,"todayDetail");
    $("todayDetail").textContent=dayKey+" · "+(share?"Assumed "+d.season+" demand shift":"No change to historical demand")+
      ". Point, tap or use the arrow keys on either chart for hourly values.";
  }
  options("todayDay",Object.keys(T.days),T.defaultDay,k=>T.days[k].label);
  $("waterfallScale").addEventListener("change",renderWaterfall);
  $("marketPeriod").addEventListener("change",renderMarket);
  $("todayDay").addEventListener("change",renderToday);
  $("todayAdoption").addEventListener("change",renderToday);
  renderPeaks();
  renderWaterfall();
  renderMarket();
  renderToday();
}
function start(){
  if(!window.REPLAY){$("status").textContent="The replay data are missing. Build the dashboard from the project guide.";return;}
  initModernAndWaterfall();
  const query=new URLSearchParams(location.search);
  options("weatherClass",["any",...new Set(REPLAY.dates.map(x=>x[1]))],"any",v=>v==="any"?"All weather":label(v));setupDays(REPLAY.dates.some(row=>row[0]===query.get("date"))?query.get("date"):REPLAY.defaultDate);
  const policies=[...new Set(REPLAY.cases.map(x=>x[0]))];
  options("policy",policies,policies.includes(query.get("policy"))?query.get("policy"):"optimized");setupResponse();
  options("group",REPLAY.groups,"all",v=>v==="all"?"All households":label(v));
  options("allowance",REPLAY.allowances,REPLAY.defaultAllowance,v=>number(Number(v)*100,0)+"%");
  function validAllowance(){
    const month=$("day").value.slice(0,7), choices=Object.keys(REPLAY.monthly[month][selectedKey($("forecast").value)]);
    const prior=$("allowance").value;
    options("allowance",choices,choices.includes(prior)?prior:REPLAY.defaultAllowance,v=>number(Number(v)*100,0)+"%");
  }
  validAllowance();
  for(const id of ["weatherClass","day","policy","forecast","group","response","allowance"])$(id).addEventListener("change",()=>{if(id==="weatherClass")setupDays();if(id==="policy")setupResponse();if(id==="response")setupForecast();validAllowance();refresh();});
  $("day-retry").addEventListener("click",refresh);
  $("download").addEventListener("click",()=>{if(!active)return;const a=document.createElement("a"), url=URL.createObjectURL(new Blob([d3.csvFormat(active.rows)],{type:"text/csv"}));a.href=url;a.download="portfolio-"+active.day+".csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});refresh();
}
start();
})();
