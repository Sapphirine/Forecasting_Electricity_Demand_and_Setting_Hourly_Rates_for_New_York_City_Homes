(() => {
  "use strict";
  const {NYC_PRICING: data,d3} = window;
  const node = key => document.getElementById("pc-" + key);
  if (!data || !d3) {
    node("figures").textContent = "Open the complete website folder to load the pricing records.";
    return;
  }
  const counts = d3.format(",.0f");
  const fmt = (v,k=2)=> d3.format(",."+k+"f")(Math.abs(v)<.5*10**(-k)?0:v);
  const usd = (v,k=2) => (v<-.5*10**(-k)?"−":"")+"$"+fmt(Math.abs(v),k);
  const signed = (v,k=2) => (v>.5*10**(-k)?"+":"")+usd(v,k);
  const kW = (v,k=2) => fmt(v,k)+" kW";
  const roster = ()=>data[node("size").value];
  const precision = ()=>node("size").value==="100"?3:2;
  const red="#b92f45", blue="#015ea9";
  const model = ()=>roster().purchase[node("model").value];
  const whole = ()=>node("round").value==="whole";
  const initial = new URLSearchParams(location.search).get("comparison");
  let view=["tariffs","weight"].includes(initial) ? initial : "orders", position=183;
  function switchSource(path) {
    node("source").href="../outputs/validation/nested/"+node("size").value+"/"+path;
  }
  function metrics(id, values) {
    node(id).replaceChildren(...values.map(([key,value,note,sign])=>{
      const group=document.createElement("div");
      for (const [kind,txt] of [["span",key],["strong",value],["small",note]]) {
        const part=document.createElement(kind);
        part.textContent=txt;
        if(kind==="strong" && sign) part.dataset.dir=sign<0?"down":"up";
        group.append(part);
      }
      return group;
    }));
  }
  function table(id,columns,records) {
    const t=document.createElement("table");
    function insert(parent,row,heading) {
      const tr=parent.insertRow();
      row.forEach((value,i)=>{
        const cell=document.createElement(heading || i===0?"th":"td");
        if (cell.tagName==="TH") cell.scope=heading?"col":"row";
        cell.textContent=value;
        tr.append(cell);
      });
    }
    if (columns) insert(t.createTHead(),columns,true);
    const body=t.createTBody();
    for (const row of records) insert(body,row,false);
    node(id).replaceChildren(t);
  }
  function series() {
    let running=0;
    return model().daily.map(([order,response,rounded,switches,before,after],i)=>{
      const amount=whole()?rounded:order;
      running+=amount;
      return {day:roster().dates[i],purchase_usd:amount,cumulative_usd:running,
        prior_mae_kwh:before,weather_mae_kwh:after,switched_hours:switches,
        fractional_purchase_usd:order,modeled_delivery_usd:response};
    });
  }
  function surface(id,height) {
    const div=node(id);
    div.replaceChildren();
    const width=div.clientWidth;
    const svg=d3.select(div).append("svg").attr("viewBox",[0,0,width,height]).attr("aria-hidden","true");
    return {svg,width};
  }
  function grid(svg,y,width,offset=54) {
    const ticks=y.ticks(4);
    if(y.domain()[0]<=0 && !ticks.includes(0)) ticks.push(0);
    for(const tick of ticks) {
      svg.append("line").attr("x1",offset).attr("x2",width-9).attr("y1",y(tick)).attr("y2",y(tick))
        .attr("stroke",tick===0?"#6e757f":"#dce0e3").attr("stroke-dasharray",tick===0?"3 3":"none");
      svg.append("text").attr("x",offset-7).attr("y",y(tick)+4).attr("text-anchor","end").text(usd(tick,0));
    }
  }
  function timeline() {
    if (view!=="orders" || !node("plot").clientWidth) return;
    const {svg,width}=surface("plot",199);
    const values=series();
    const x=d3.scaleLinear().domain([0,values.length-1]).range([54,width-10]);
    const extent=d3.extent(values,v=>v.cumulative_usd);
    const allZero=extent[0]===0 && extent[1]===0;
    const y=d3.scaleLinear().domain(allZero?[-1,1]:[Math.min(0,extent[0]),Math.max(0,extent[1])]).nice(4).range([170,10]);
    grid(svg,y,width);
    const month=d3.utcFormat("%b");
    values.forEach((v,i)=>{
      if(v.day.endsWith("-01") && (width>359 || [0,62,123].includes(i))) {
        svg.append("text").attr("x",x(i)).attr("y",191).text(month(new Date(v.day)));
      }
    });
    const fill=svg.append("defs").append("linearGradient").attr("id","pc-shade")
      .attr("x1",0).attr("x2",0).attr("y1",0).attr("y2",1);
    fill.append("stop").attr("offset","0%").attr("stop-color",blue).attr("stop-opacity",.2);
    fill.append("stop").attr("offset","100%").attr("stop-color",blue).attr("stop-opacity",.03);
    svg.append("path").datum(values).attr("fill","url(#pc-shade)")
      .attr("d",d3.area().x((d,i)=>x(i)).y0(y(0)).y1(d=>y(d.cumulative_usd)));
    svg.append("path").datum(values).attr("d",d3.line().x((d,i)=>x(i)).y(d=>y(d.cumulative_usd)))
      .attr("fill","none").attr("stroke",blue).attr("stroke-width",2.25);
    if(allZero) svg.append("text").attr("x",(width+44)/2).attr("text-anchor","middle").attr("y",y(0)-12).text("No order changes");
    const line=svg.append("line").attr("stroke","#777e85").attr("y1",10).attr("y2",170);
    const dot=svg.append("circle").attr("fill",red).attr("r",4.6).attr("stroke","white");
    const div=node("plot");
    function show(i) {
      position=Math.max(0,Math.min(values.length-1,i));
      const v=values[position];
      line.attr("x1",x(position)).attr("x2",x(position));
      dot.attr("cx",x(position)).attr("cy",y(v.cumulative_usd));
      const label=d3.utcFormat("%b %-d")(new Date(v.day))+"  ·  "+signed(v.purchase_usd)+" for this day  ·  "+
        signed(v.cumulative_usd)+" to date";
      node("cursor").textContent=label;
      div.setAttribute("aria-valuenow",position+1);
      div.setAttribute("aria-valuetext",label);
    }
    const point=e=>show(Math.round(x.invert(d3.pointer(e,svg.node())[0])));
    div.onpointermove=e=>{ if (e.pointerType!=="touch") point(e); };
    div.onpointerdown=point;
    div.onkeydown=e=>{
      const i={ArrowLeft:position-1,ArrowRight:position+1,ArrowUp:position+1,ArrowDown:position-1,PageUp:position+7,PageDown:position-7,Home:0,End:values.length-1}[e.key];
      if(i!==undefined) { e.preventDefault();show(i); }
    };
    show(position);
  }
  function orders() {
    const {effects:e,grid:g,hours,order,interval}=model();
    const gain=whole()?order:e.purchase_usd;
    const matched=node("model").value==="PF";
    const [a,b]=node("model").value;
    const [left,right]=matched?["Past weather","Issued"]:["History","Weather"];
    metrics("figures",[
      ["Initial error",fmt(e.mae_first_kwh)+" kWh","Hourly MAE · "+left],
      ["With guidance",fmt(e.mae_second_kwh)+" kWh","Hourly MAE · "+right],
      ["Purchase savings",signed(gain),"Fixed delivery",gain],
      whole()?["Changed orders",counts(hours),"out of 4,417 hours"]:
        ["Response savings",signed(e.response_usd,precision()),"From changed delivery",e.response_usd]
    ]);
    node("ledger-title").textContent=whole()?"What survives rounding?":"Cross the two decisions";
    node("ledger-caption").textContent=whole()?"Purchase savings at the same delivered load.":
       "Total cost by morning order (row) and afternoon demand estimate (column).";
    if(whole()) {
      table("matrix",null,[["Within a larger book",signed(e.purchase_usd)],["Nearest whole MW",signed(order)],
        ["Difference",signed(order-e.purchase_usd)]]);
      node("explain").textContent=hours===0?"Both schedules round to zero for every hour. The fractional benefit requires a broader portfolio.":
        "Rounding can amplify or reduce savings. The two rounded schedules differ in "+counts(hours)+" hours. Forecast errors above refer to the continuous forecasts.";
    } else {
      const cell=v=>usd(v,precision());
      table("matrix",["Order ↓",left,right],[[left,cell(g[a+a]),cell(g[a+b])],[right,cell(g[b+a]),cell(g[b+b])]]);
      node("explain").textContent="Changing both decisions saved "+usd(e.combined_usd)+". The 95% block interval for the purchase alone is "+
        usd(interval[0])+" to "+usd(interval[1])+". The order also changed the rate in "+counts(e.screen_post_hours)+" hours with the original demand estimate held fixed.";
    }
    timeline();
    switchSource("effects.csv");
  }
  const names={peak:"Peak-aware",cost:"Cost only",tou:"Time of use",wholesale:"Capped wholesale",
    tou_matched:"Time of use · matched receipts",wholesale_matched:"Wholesale · matched receipts",
    pooled:"Peak-aware · shared capacity",pooled_cost:"Cost only · shared capacity",
    pooled_tou:"Matched time of use · shared capacity",pooled_wholesale:"Matched wholesale · shared capacity",flat:"Flat"};
  function recovery(account, allowance) {
    const mode=node("reference").value, q=account.recovery;
    const flat=100*roster().flat, months=q.months[mode];
    const ref=mode==="prior"?q.prior:mode==="reset"?q.needed:flat;
    const adder=mode==="prior"?q.prior-flat:mode==="actual"?0:q.rise;
    const total=d3.sum(months), lost=months.filter(m=>m< -1e-7).length;
    const cents=v=>fmt(v,4)+" ¢/kWh";
    table("receipts",null,[
      ["Hourly rate increase",cents(adder)],
      ["Bill reference",cents(ref)],
      ["Six-month margin",usd(total)],
      ["Bills above original 102% limit",counts(q.above[mode])+" of "+counts(+node("size").value*6)]
    ]);
    const caveat=allowance==="none"?"Without a cap the bill reference does not change payments.":
      mode==="fixed"?"Credits still use the original flat price. The supplier refunds charges above the selected ceiling.":
      mode==="reset"?"The selected allowance now applies to a higher flat price. Households fund the shortfall.":
      mode==="prior"?"The reference here uses the previous July–December day-ahead prices. It was available before the study.":
        "This is the original account above, broken down by billing month.";
    node("credit-note").textContent="Original flat price "+cents(flat)+". "+caveat;
    const scale=d3.max(Object.values(q.months).flat(),Math.abs) || 1;
    const labels=["Jul","Aug","Sep","Oct","Nov","Dec"];
    node("months").replaceChildren(...months.map((value,i)=>{
      const row=document.createElement("div"), month=document.createElement("span"),
          track=document.createElement("span"), bar=document.createElement("i"),
          amount=document.createElement("span");
      month.textContent=labels[i];
      amount.textContent=signed(value);
      const width=50*Math.abs(value)/scale;
      bar.style.width=width+"%";
      bar.style.left=(value<0?50-width:50)+"%";
      bar.style.background=value<0?red:blue;
      track.append(bar);
      row.append(month,track,amount);
      return row;
    }));
    node("month-note").textContent=lost+" of 6 months at a loss. The scale stays fixed when the bill reference changes.";
    for(const [id,file] of [["price","prices"],["month","months"]])
      node(id+"-source").href="../outputs/validation/nested/"+node("size").value+"/rates/recovery_"+file+".csv";
  }
  function incentives(account) {
    const scenarios=account.incentives;
    node("incentives").hidden=!scenarios;
    if(!scenarios) return;
    const rules=[scenarios.gross,scenarios.to_date,scenarios.full_month];
    table("choice-table",["Six months","Gross","To date","Full month"],[
      ["Shifted (kWh)",...rules.map(d=>fmt(d.shifted_kwh,1))],
      ["Mean daily peak cut (kW)",...rules.map(d=>fmt(d.average_cut_kw,precision()))],
      ["Energy cost saved ($)",...rules.map(d=>fmt(d.saving_usd))],
      ["Household gain ($)",...rules.map(d=>fmt(d.net_gain_usd))],
      ["Household months with a loss",...rules.map(d=>counts(d.worse_than_passive))]
    ]);
    node("choice-source").href="../outputs/validation/nested/"+node("size").value+"/rates/incentives.csv";
  }
  function tariffs() {
    const r=roster();
    const rate=node("rate"), current=rate.value || "peak";
    rate.replaceChildren(...Object.keys(names).filter(k=>r.rates[k]).map(k=>new Option(names[k],k)));
    rate.value=r.rates[current]?current:"peak";
    const choice=rate.value;
    const k=r.rates[choice], allowance=node("cap").value, account=r.budgets[choice][allowance];
    const ref=r.budgets.flat[allowance].net_usd;
    metrics("outcomes",[
      ["Mean daily peak cut",kW(k.average_cut_kw,precision()),counts(k.worse_days)+" days with higher peaks"],
      ["Procurement savings",signed(k.saving_usd),"Weather order fixed",k.saving_usd],
      ["Net bills vs flat",signed(account.net_usd-ref),counts(account.credited)+" bills credited"],
      ["Energy margin",usd(account.margin_usd),"After all credits",account.margin_usd]
    ]);
    const total=6*Number(node("size").value);
    const bands=[[account.paying_less,"lower",blue],[total-account.paying_less-account.paying_more,"unchanged","#828a91"],
                 [account.paying_more,"higher",red]];
    const bar=document.createElement("div");
    const legend=bands.map(([count,label,color])=>{
      const value=document.createElement("i"), desc=document.createElement("span");
      value.style.width=(100*count/total)+"%";value.style.background=color;
      bar.append(value);
      desc.textContent=counts(count)+" "+label;desc.style.setProperty("--band",color);
      return desc;
    });
    node("incidence").replaceChildren(bar,...legend);
    node("impact").textContent="This schedule moved "+fmt(k.shifted_kwh,1)+" kWh. The cut at the annual statewide peak was "+
      kW(k.nyca_annual_kw)+" and at the NYC peak it was "+kW(k.nyc_annual_kw)+".";
    node("ceiling").textContent="With the study’s 2% cap, even moving every eligible appliance load to the cheapest hour of its day could save at most "+
      usd(r.ceiling_gain)+". The remaining shortfall would be at least "+usd(-r.ceiling)+".";
    table("money",null,[["Flat household charges",usd(ref)],["Gross at selected rates",usd(account.net_usd+account.rebate_usd)],
      ["Credits paid",usd(account.rebate_usd)],["Net household charges",usd(account.net_usd)],
      ["Wholesale cost",usd(k.cost_usd??(r.flat_cost-k.saving_usd))],["Energy margin",usd(account.margin_usd)]]);
    incentives(account);
    recovery(account,allowance);
    switchSource("rates/caps.csv");
  }
  function scatter() {
    if(view!=="weight" || !node("scatter").clientWidth) return;
    const {svg,width}=surface("scatter",222);
    const points=roster().frontier;
    const ix=+node("lambda").value;
    const x=d3.scaleLinear().domain(d3.extent(points,p=>p.average_cut_kw)).nice(4).range([54,width-27]);
    const y=d3.scaleLinear().domain([0,d3.max(points,p=>p.saving_usd)]).nice(4).range([175,12]);
    grid(svg,y,width);
    for(const tick of x.ticks(width<430?3:5)) {
      svg.append("text").attr("x",x(tick)).attr("y",194).attr("text-anchor","middle").text(fmt(tick,precision()));
    }
    svg.append("text").attr("x",width/2+14).attr("y",216).attr("text-anchor","middle").text("Mean daily peak cut (kW)");
    const marks=svg.selectAll("circle").data(points).join("circle").attr("cx",v=>x(v.average_cut_kw)).attr("cy",v=>y(v.saving_usd))
      .attr("r",(v,i)=>i===ix?7:5).attr("fill",(v,i)=>i===ix?red:blue).attr("stroke","white").attr("stroke-width",1.5);
    marks.each(function(point,index) {
      d3.select(this).on("click",()=>{
        node("lambda").value=index;
        weights();
        node("lambda").focus({preventScroll:true});
      }).append("title").text(usd(point.weight)+" per kW · "+kW(point.average_cut_kw,precision())+" · "+usd(point.saving_usd));
    });
    marks.filter((v,i)=>i===ix).raise();
  }
  function weights() {
    const rows=roster().frontier;
    const item=rows[+node("lambda").value];
    const weight=usd(item.weight)+" per kW";
    node("lambda").setAttribute("aria-valuetext",weight);
    node("weight-value").textContent=weight;
    const entries=[["Mean daily peak cut",kW(item.average_cut_kw,precision())],
      ["Daily peaks increased",item.worse_days+" of 184 days"],["Procurement savings",usd(item.saving_usd)],
      ["Shifted energy",fmt(item.shifted_kwh,1)+" kWh"],["Energy margin",usd(item.net_usd-roster().flat_cost+item.saving_usd)]];
    table("frontier",null,entries);
    node("scatter").setAttribute("aria-label",weight+". "+entries.map(row=>row.join(" ")).join(". "));
    node("rebound").textContent="Without a peak penalty, demand exceeded the flat plan’s daily peak on "+rows[0].worse_days+
        " days. The study used $0.12 per kW. The 2% monthly allowance stays fixed here.";
    switchSource("balanced/summary.csv");
    scatter();
  }
  function render() {
    for (const button of node("tabs").children) {
      const key=button.dataset.compare;
      button.setAttribute("aria-controls","pc-"+key);
      button.setAttribute("aria-pressed",String(key===view));
      node(key).hidden=key!==view;
    }
    ({orders,tariffs,weight:weights})[view]();
  }
  node("export").onclick=()=>{
    const records=series().map(row=>({homes:node("size").value,model:node("model").value,
      purchase_rule:node("round").value,...row}));
    const link=document.createElement("a");
    link.download="nyc-purchases-"+node("size").value+"-"+node("model").value+"-"+node("round").value+".csv";
    link.href=URL.createObjectURL(new Blob([d3.csvFormat(records),"\n"],{type:"text/csv;charset=utf-8"}));
    link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
  for(const button of node("tabs").children) {
    button.onclick=()=>{
      if (view===button.dataset.compare) return;
      view=button.dataset.compare;
      render();
      window.NYCGrid.saveSelection({comparison:view==="orders"?null:view},"pricing");
      window.NYCGrid.reveal(node(view));
    };
  }
  for(const key of ["model","size","round","rate","cap","reference"]) {
    node(key).onchange=()=>{
      render();
      const updated = key==="reference" ? "receipts" :
        {orders:"figures",tariffs:"outcomes",weight:"frontier"}[view];
      window.NYCGrid.reveal(node(updated));
    };
  }
  node("lambda").oninput=weights;
  new ResizeObserver(timeline).observe(node("plot"));
  new ResizeObserver(scatter).observe(node("scatter"));
  render();
})();
