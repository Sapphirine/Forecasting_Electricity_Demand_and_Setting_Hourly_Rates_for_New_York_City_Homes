/* NYISO Zone J. Runs under file:// using the packaged test ledger and D3. */
(() => {
  "use strict";
  const root = document.getElementById("marketExplorer");
  if (!root) { snapshot(); return; }
  const node = id => root.querySelector("#mx-" + id);
  const history = window.ZONE_J_HISTORY;
  const d3 = window.d3;
  if (!history || !d3) {
    node("message").textContent = "The market data or chart library is missing. Open the complete dashboard folder.";
    for (const input of root.querySelectorAll("input,select,button")) input.disabled=true;
    return;
  }

  const days = history.days.slice().sort();
  const date = node("date"), event = node("event"), order = node("order"), plot = node("plot");
  const params = new URLSearchParams(location.search);
  const initial = params.get("marketDate");
  const orderNames = Array.from(order.options,option=>option.value);
  if (orderNames.includes(params.get("order"))) order.value = params.get("order");
  const dateLabel = d3.utcFormat("%b %-d, %Y");
  const shortDate = d3.utcFormat("%b %-d");
  const time = new Intl.DateTimeFormat("en-US", {
    timeZone: history.timeZone, hourCycle: "h23", hour: "2-digit", minute: "2-digit", timeZoneName: "short"
  });
  const hourLabel = timestamp => time.format(timestamp).replace(/\s+/g, " ");
  const currency = d3.format("$,.0f"), price = d3.format("$,.2f"), integer = d3.format(",.0f");
  const mw = value => integer(value) + " MW";
  const dollars = value => (value > 0 ? "+" : "") + currency(value);
  const signedAmount = (cell, value) => {
    cell.textContent = dollars(value);
    cell.dataset.sign = value < 0 ? "negative" : value > 0 ? "positive" : "zero";
  };
  const strategy = Object.fromEntries(history.columns.map((name, i) => [name, i]));
  const shifting = key => key.startsWith("blend_");
  const colors = {red:"#b92f45", blue:"#015ea9", charcoal:"#122a41", gray:"#566f86"};
  const demand = [
    {key:"load", label:"Actual demand", color:colors.charcoal},
    {key:"p7", label:"NYISO P-7", color:colors.blue, dash:"5 4"},
    {key:"buy", label:"Selected order", color:colors.red}
  ];
  const prices = [
    {key:"da", label:"Day-ahead", color:colors.blue, dash:"5 4"},
    {key:"rt", label:"Real-time", color:colors.red}
  ];
  const net = [{key:"running", label:"Net savings vs. P-7", color:colors.blue}];
  const series = {demand, prices, savings:net};
  const plotKeys = ["load", "p7", "buy", "da", "rt"];
  let day = days.includes(initial) ? initial : days.includes(date.value) ? date.value : days.at(-1);
  if (!day) {
    node("message").textContent="This release contains no complete market day.";
    return;
  }
  let ytd = params.get("period") === "ytd";
  let view = Object.hasOwn(series, params.get("chart")) ? params.get("chart") : ytd ? "savings" : "demand";
  let rows = [], points = [], cursor = 0;
  const result = root.querySelector(".mx-result");
  const hint = node("hint");
  const pinNote = document.createElement("span");
  pinNote.textContent = " Pinned. Select the same point or press Escape to resume tracking.";
  pinNote.hidden = true;
  function pin(on) {
    plot.toggleAttribute("data-pinned",on);
    pinNote.hidden = !on;
  }
  function complete(day) {
    const bundle = history.years[day.slice(0,4)]?.[day];
    if (!Array.isArray(bundle)) return false;
    const [epoch, values] = bundle;
    // A truncated 24-hour day must not pass as the spring clock change.
    return Number.isFinite(epoch) && Math.abs(epoch - Date.parse(day)/1000) < 86400 &&
      Array.isArray(values) && values.length>=23 && values.length<=25 &&
      hourLabel(epoch * 1000).startsWith("00:00") &&
      hourLabel((epoch + 3600 * values.length) * 1000).startsWith("00:00") &&
      values.every(r=>Array.isArray(r) && r.length===history.columns.length && r.every(Number.isFinite));
  }

  function loadSeason(year, ready) {
    if (!/^202[2-5]$/.test(year)) return Promise.reject(new Error("Year unavailable"));
    return window.NYCAssets.load("data/market-"+year+".js", ready);
  }

  const chartStart = () => ytd ? day.slice(0, 4) + "-01-01" : day;
  function coverage(first, last) {
    // Count calendar dates separately from the variable number of delivery hours.
    const expected = 1 + d3.utcDay.count(new Date(first), new Date(last));
    const range = days.filter(k => k >= first && k <= last && complete(k));
    return {range, expected};
  }

  function settleHour(record, key) {
    const [load, p7, da, rt] = record;
    const buy = record[strategy[key]];
    const shift = shifting(key) ? buy - record[strategy.blend] : 0;
    // $1/MWh moved, allocated equally to the source and destination hours.
    const fee = Math.abs(shift) / 2;
    const baseline = p7 * da + (load - p7) * rt;
    const cost = buy * da + (load - buy) * rt + fee;
    const saved = (buy - p7) * (rt - da) - fee;
    const trading = shift * (rt - da) - fee;
    return {load, p7, da, rt, buy, fee, baseline, cost, saved, trading};
  }

  function settle({range, expected}) {
    const available = history.years[day.slice(0,4)];
    if (ytd && range.length !== expected) {
      node("message").textContent = "This year is missing " + (expected-range.length) + " day(s). Showing available dates only.";
    } else if (node("message").textContent.startsWith("This year")) {
      node("message").textContent = "";
    }
    rows = [];
    points = [];
    let running = 0;
    for (const localDay of range) {
      const [start, records] = available[localDay];
      const hours = records.map((record, i) => {
        const hour = settleHour(record, order.value);
        running += hour.saved;
        return {...hour, day:localDay, timestamp:(start + i * 3600) * 1000, running};
      });
      rows.push(...hours);
      if (ytd) {
        const daily = {day:localDay, saved:d3.sum(hours, row => row.saved), running};
        for (const key of plotKeys) daily[key] = d3.mean(hours, row => row[key]);
        points.push(daily);
      }
    }
    if (!ytd) points = rows;
    const start = ytd && range.length > 1 ? shortDate(new Date(range[0])) + " – " : "";
    const scope = ytd && range.length > 1 ? range.length + " days · " : "";
    node("range").textContent = start + dateLabel(new Date(day)) + " · " + scope + integer(rows.length) + " hours · New York time";
    signedAmount(node("saved"), running);
    node("baseline").textContent = currency(d3.sum(rows, row => row.baseline));
    node("cost").textContent = currency(d3.sum(rows, row => row.cost));
    node("fees").textContent = currency(d3.sum(rows, row => row.fee));
    node("peak").textContent = mw(d3.max(rows, row => row.load));
    node("shift").hidden = !shifting(order.value);
    node("shift").textContent = "The shift alone contributed " + dollars(d3.sum(rows, row => row.trading))
      + " after fees, compared with buying the unshifted blend.";
  }

  const form = node("compare"), start = node("start"), end = node("end"), sync = node("sync");
  const table = node("orders"), body = table.tBodies[0], status = node("coverage");
  for (const input of [start, end]) {
    input.min = date.min;
    input.max = date.max;
  }
  let custom = false, comparisonRequest = 0;

  function comparisonStatus(message, warning=false) {
    table.hidden = node("compare-note").hidden = true;
    body.replaceChildren();
    status.toggleAttribute("data-warning", warning);
    status.textContent = message;
  }

  function compare({range, expected}) {
    const totals = Object.fromEntries(orderNames.map(key =>
      [key, {saved:0, fees:0, worst:Infinity}]));
    let hours = 0;
    for (const localDay of range) {
      const records = history.years[localDay.slice(0,4)][localDay][1];
      hours += records.length;
      for (const key of orderNames) {
        const total = totals[key];
        let daily = 0;
        for (const record of records) {
          const {saved, fee} = settleHour(record, key);
          total.saved += saved;
          total.fees += fee;
          daily += saved;
        }
        if (daily < total.worst) {
          total.worst = daily;
          total.day = localDay;
        }
      }
    }
    const missing = expected - range.length;
    const span = integer(range.length) + (missing ? " of " + integer(expected) : "") + (expected === 1 ? " day" : " days");
    const note = !missing ? "" : range.length ? " · Missing days excluded for every order." : " · No complete days available.";
    comparisonStatus((custom ? "Custom dates" : "Chart dates") + " · " + span + " · " + integer(hours)
      + " hours · New York time" + note, missing > 0);
    if (!range.length) return;
    for (const option of order.options) {
      const total = totals[option.value], row = body.insertRow();
      const label = document.createElement("th");
      label.scope = "row";
      label.textContent = option.text;
      row.append(label);
      signedAmount(row.insertCell(), total.saved);
      signedAmount(row.insertCell(), total.saved - totals.blend.saved);
      row.insertCell().textContent = currency(total.fees);
      const worst = row.insertCell(), when = document.createElement("time");
      signedAmount(worst, total.worst);
      when.dateTime = total.day;
      when.textContent = dateLabel(new Date(total.day));
      worst.append(" ", when);
      for (const cell of row.querySelectorAll("td")) {
        cell.dataset.label = table.tHead.rows[0].cells[cell.cellIndex].textContent;
      }
    }
    table.hidden = node("compare-note").hidden = false;
  }

  // Follow the replay until a range is edited. A custom comparison never changes
  // the chart, its URL or the hourly export.
  function followChart(period) {
    if (custom) return;
    start.value = chartStart();
    end.value = day;
    if (period) compare(period);
    else comparisonStatus("Loading chart dates…");
  }
  sync.onclick = () => {
    ++comparisonRequest;
    custom = false;
    sync.disabled = true;
    followChart(coverage(chartStart(), day));
  };
  form.oninput = () => {
    ++comparisonRequest;
    custom = true;
    sync.disabled = false;
    comparisonStatus("Select Compare to apply these dates.");
  };
  form.onsubmit = async e => {
    e.preventDefault();
    const generation = ++comparisonRequest;
    const first = start.value, last = end.value;
    if (first > last) {
      comparisonStatus("Choose an end date on or after the start date.", true);
      return;
    }
    const years = new Set(days.filter(k => k >= first && k <= last).map(k => k.slice(0,4)));
    const missing = [...years].filter(year => !history.years[year]);
    if (missing.length) {
      comparisonStatus("Loading market records…");
      await Promise.allSettled(missing.map(year => loadSeason(year, () => !!history.years[year])));
      if (generation !== comparisonRequest) return;
    }
    compare(coverage(first, last));
  };

  function inspect(index) {
    cursor = Math.max(0, Math.min(index, points.length - 1));
    const p = points[cursor];
    const label = ytd ? dateLabel(new Date(p.day)) : hourLabel(p.timestamp);
    node("time").textContent = label;
    for (const [id, key] of [["actual", "load"], ["p7", "p7"], ["buy", "buy"]]) {
      node(id).textContent = mw(p[key]);
    }
    node("da").textContent = price(p.da) + "/MWh";
    node("rt").textContent = price(p.rt) + "/MWh";
    signedAmount(node("slice"), p.saved);
    signedAmount(node("cumulative"), p.running);
    plot.setAttribute("aria-valuenow", cursor + 1);
    plot.setAttribute("aria-valuetext", [label, ...series[view].map(s => {
      const value = view === "demand" ? mw(p[s.key]) : view === "prices" ? price(p[s.key]) + " per MWh" : dollars(p[s.key]);
      return s.label + " " + value;
    })].join(", "));
  }

  function chart() {
    const width = plot.clientWidth, height = plot.clientHeight;
    if (!width || !points.length) return;
    const active = series[view];
    const legend = d3.select(node("legend"));
    legend.selectAll("*").remove();
    for (const s of active) {
      const entry = legend.append("span");
      entry.append("i").style("border-color", s.color).style("border-top-style", s.dash ? "dashed" : "solid");
      entry.append("span").text(s.label);
    }
    const unit = {demand:"MW", prices:"$/MWh", savings:"USD"}[view];
    legend.append("strong").text((view === "savings" ? "Running total" : ytd ? "Daily mean" : "Hourly") + " · " + unit);
    const left = width < 450 ? 50 : 61, right = width - 21, top = 13, bottom = height - 30;
    const values = points.flatMap(p => active.map(s => p[s.key]));
    if (view === "savings") values.push(0);
    const [lo, hi] = d3.extent(values);
    const margin = (hi - lo || 1) * .055;
    const y = d3.scaleLinear([lo - margin, hi + margin], [bottom, top]).nice(6);
    const x = d3.scaleLinear([0, points.length - 1], [left, right]);
    const svg = d3.select(plot).selectAll("svg").data([null]).join("svg")
      .attr("aria-hidden", "true").attr("viewBox", [0, 0, width, height].join(" "));
    svg.selectAll("*").remove();
    const yAxis = d3.axisLeft(y).ticks(6).tickSize(-(right - left)).tickPadding(8);
    if (view === "savings") yAxis.tickFormat(d3.format("~s"));
    const grid = svg.append("g").attr("transform", "translate(" + left + ",0)").call(yAxis);
    grid.select(".domain").remove();
    grid.selectAll("line").attr("stroke", d => d === 0 ? "#878d91" : "#dce0e3");
    const spacing = Math.ceil(points.length / Math.max(2, Math.floor((right - left) / (ytd ? 68 : 46))));
    const ticks = d3.range(0, points.length, spacing);
    const monthTicks = points.map((p,i) => p.day.endsWith("-01") ? i : -1).filter(i => i >= 0);
    const monthly = ytd && monthTicks.length > 3;
    const tickValues = monthly ? monthTicks.filter((i,j) =>
      j % Math.max(1, Math.ceil(45 * monthTicks.length / (right - left))) === 0) : ticks;
    const xAxis = d3.axisBottom(x).tickValues(tickValues).tickSize(4).tickPadding(7).tickFormat(i => {
      const p = points[i];
      if (ytd) return (monthly ? d3.utcFormat("%b") : shortDate)(new Date(p.day));
      const label = hourLabel(p.timestamp);
      return points.length === 25 && label.startsWith("01") ? "01 " + label.slice(-3) : label.slice(0, 5);
    });
    const axis = svg.append("g").attr("transform", "translate(0," + bottom + ")").call(xAxis);
    axis.selectAll("path,line").attr("stroke", "#a7afb5");
    if (view === "savings") {
      const fill = svg.append("defs").append("linearGradient").attr("id","mx-shade")
        .attr("x1",0).attr("x2",0).attr("y1",0).attr("y2",1);
      fill.append("stop").attr("offset","0%").attr("stop-color",colors.blue).attr("stop-opacity",.21);
      fill.append("stop").attr("offset","100%").attr("stop-color",colors.blue).attr("stop-opacity",.035);
      svg.append("path").datum(points).attr("fill","url(#mx-shade)")
        .attr("d",d3.area().x((p,i)=>x(i)).y0(y(0)).y1(p=>y(p.running)));
    }
    for (const s of active) {
      const line = d3.line().x((p,i) => x(i)).y(p => y(p[s.key]));
      svg.append("path").datum(points).attr("d", line).attr("fill", "none")
        .attr("stroke", s.color).attr("stroke-width", points.length > 90 ? 1.85 : 2.35)
        .attr("stroke-dasharray", s.dash || null).attr("stroke-linejoin", "round");
    }
    const marker = svg.append("g");
    marker.append("line").attr("stroke", colors.gray).attr("y1", top).attr("y2", bottom).attr("stroke-dasharray", "3 3");
    const dots = marker.selectAll("circle").data(active).join("circle")
      .attr("r", 4.5).attr("stroke-width", 1.5).attr("stroke", "#fff").attr("fill", s => s.color);
    function move(index) {
      inspect(index);
      marker.attr("transform", "translate(" + x(cursor) + ",0)");
      dots.attr("cy", s => y(points[cursor][s.key]));
    }
    const pointAt = e => Math.max(0,Math.min(points.length-1,Math.round(x.invert(d3.pointer(e,svg.node())[0]))));
    svg.on("pointerdown",e=>{
      const next = pointAt(e);
      pin(pinNote.hidden || next!==cursor);
      move(next);
      plot.focus({preventScroll:true});
    }).on("pointermove",e=>{
      if (e.pointerType!=="touch" && pinNote.hidden) move(pointAt(e));
    });
    plot.onkeydown = e => {
      if (e.key==="Escape") { pin(false); return; }
      if (e.key==="Enter" || e.key===" ") {
        e.preventDefault();
        pin(pinNote.hidden);
        return;
      }
      const actions = {ArrowRight:cursor+1, ArrowLeft:cursor-1, ArrowUp:cursor+1,
        ArrowDown:cursor-1, Home:0, End:points.length-1, PageUp:cursor+7, PageDown:cursor-7};
      if (Object.hasOwn(actions, e.key)) {
        e.preventDefault();
        move(actions[e.key]);
      }
    };
    move(cursor);
  }

  let request = 0;
  function clearResults() {
    rows = points = [];
    for (const el of root.querySelectorAll(".mx-result dd, .mx-tooltip dd")) {
      el.textContent = "—";
      el.removeAttribute("data-sign");
    }
    node("legend").replaceChildren();
    node("shift").hidden = node("drill").hidden = true;
    node("time").textContent = "—";
    hint.replaceChildren();
    plot.replaceChildren();
    plot.onkeydown = null;
    plot.setAttribute("aria-disabled","true");
    plot.setAttribute("aria-valuetext","Unavailable");
    plot.setAttribute("aria-valuenow","1");
    plot.tabIndex = -1;
  }

  async function render({save=false, push=false, keepCursor=false}={}) {
    const generation = ++request;
    const year = day.slice(0,4);
    const keepPinned = keepCursor && !pinNote.hidden;
    pin(keepPinned);
    if (save) {
      window.NYCGrid.saveSelection({
        marketDate:day,period:ytd?"ytd":null,
        chart:view===(ytd?"savings":"demand")?null:view,
        order:order.value==="blend"?null:order.value
      }, "marketExplorer", push);
    }
    node("retry").hidden = true;
    node("message").textContent = "";
    date.value = day;
    event.value = day;
    if (!event.value) event.value = "";
    node("prev").disabled = day === days[0];
    node("next").disabled = day === days[days.length - 1];
    for (const b of root.querySelectorAll("[data-period]")) {
      b.setAttribute("aria-pressed", String((b.dataset.period === "ytd") === ytd));
    }
    for (const b of root.querySelectorAll("[data-view]")) b.setAttribute("aria-pressed", String(b.dataset.view === view));
    node("export").disabled = true;
    if (!complete(day)) {
      const key = day;
      clearResults();
      followChart();
      result.setAttribute("aria-busy","true");
      node("range").textContent = "Loading market records for "+key+"…";
      try {
        await loadSeason(year, () => complete(key));
        if (generation !== request) return;
        if (!complete(key)) throw new Error("No data for "+key);
      } catch {
        if (generation === request) {
          result.setAttribute("aria-busy","false");
          node("range").textContent = "No market records for "+key;
          node("message").textContent = "The records for this day are incomplete. Choose a different day or retry.";
          node("retry").hidden = false;
          followChart(coverage(chartStart(), day));
        }
        return;
      }
    }
    const period = coverage(chartStart(), day);
    settle(period);
    followChart(period);
    node("export").disabled = false;
    plot.removeAttribute("aria-disabled");
    plot.tabIndex = 0;
    result.setAttribute("aria-busy","false");
    node("drill").hidden = !ytd;
    node("actual-label").textContent = ytd ? "Mean demand" : "Demand";
    node("slice-label").textContent = ytd ? "Daily savings" : "Hourly savings";
    const note = ytd ? "Each point shows one local day. Demand, orders and prices are daily means."
      : rows.length === 23 ? "The clocks moved forward, skipping 02:00."
      : rows.length === 25 ? "The clocks moved back. Both 01:00 hours are included."
      : "Times mark the start of each hour in New York.";
    const wins = points.filter(p => p.saved > 0).length;
    const finding = !ytd && rows.every(p => p.buy > p.p7 && p.da < p.rt)
      ? "In every hour, the selected order exceeded P-7 and day-ahead power was cheaper than real-time power."
      : points.length === 1 ? ""
      : "The selected order cost less than P-7 in " + wins + " of " + points.length + (ytd ? " days." : " hours.");
    const takeaway = document.createElement("strong");
    takeaway.textContent = finding;
    hint.replaceChildren(takeaway, " " + note + " Point, tap or use the arrow keys on the chart to inspect values.",pinNote);
    plot.setAttribute("aria-valuemax", points.length);
    cursor = keepCursor ? Math.min(cursor,points.length-1) : ytd || view === "savings" ? points.length - 1
      : view === "demand" ? d3.maxIndex(points, p => p.load)
      : day === "2026-05-12" ? d3.minIndex(points, p => p.rt)
      : day === "2026-01-28" ? d3.maxIndex(points, p => p.da)
      : d3.maxIndex(points, p => p.rt);
    chart();
    if (save) window.NYCGrid.reveal(plot);
  }

  function choose(value, push=false) {
    if (!days.includes(value)) {
      date.value = day;
      node("message").textContent = "Choose a date between Jan 1, 2022 and Nov 30, 2026.";
      return;
    }
    day = value;
    render({save:true,push});
  }

  node("retry").onclick = () => render();
  node("prev").onclick = () => choose(days[days.indexOf(day) - 1]);
  node("next").onclick = () => choose(days[days.indexOf(day) + 1]);
  date.onchange = () => {
    if (date.validity.valid) choose(date.value);
  };
  date.onblur = () => {
    if (!date.validity.valid) choose(date.value);
  };
  event.onchange = () => {
    if (!event.value) return;
    view = event.selectedOptions[0].dataset.chart || "demand";
    ytd = false;
    choose(event.value);
  };
  // Keep the selected strategy when comparing notable periods in the same session.
  for (const link of root.querySelectorAll(".events a")) {
    link.addEventListener("click", e => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || e.button !== 0) return;
      e.preventDefault();
      const q = new URL(link.href).searchParams;
      ytd = q.get("period") === "ytd";
      view = q.get("chart") || (ytd ? "savings" : "demand");
      choose(q.get("marketDate"),true);
      window.NYCGrid.moveTo(root,date);
    });
  }
  order.onchange = () => render({save:true,keepCursor:true});
  for (const b of root.querySelectorAll("[data-period]")) {
    b.onclick = () => {
      if (b.getAttribute("aria-pressed")==="true") return;
      ytd = b.dataset.period === "ytd";
      if (ytd) view = "savings";
      render({save:true});
    };
  }
  for (const b of root.querySelectorAll("[data-view]")) {
    b.onclick = () => {
      if (view===b.dataset.view) return;
      view = b.dataset.view;
      render({save:true,keepCursor:!pinNote.hidden});
    };
  }
  node("drill").onclick = () => {
    if (!points.length) return;
    ytd = false;
    choose(points[cursor].day,true);
    plot.focus({preventScroll:true});
  };
  node("export").onclick = () => {
    const csv = d3.csvFormat(rows.map(p => ({
      timestamp_utc:new Date(p.timestamp).toISOString(), date_ny:p.day, hour_ny:hourLabel(p.timestamp),
      zone_load_mw:p.load, nyiso_p7_mw:p.p7, order:order.value, selected_mw:p.buy,
      day_ahead_usd_mwh:p.da, real_time_usd_mwh:p.rt, included_fee_usd:p.fee,
      p7_cost_usd:p.baseline, selected_cost_usd:p.cost, savings_vs_p7_usd:p.saved,
      cumulative_savings_usd:p.running
    })));
    const anchor = document.createElement("a");
    anchor.href = URL.createObjectURL(new Blob([csv, "\n"], {type:"text/csv;charset=utf-8"}));
    anchor.download = "zone-j-" + day + (ytd ? "-ytd-" : "-") + order.value + ".csv";
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(anchor.href), 1000);
  };

  window.addEventListener("popstate", () => {
    if (location.hash && !["#marketExplorer", "#mx-comparison"].includes(location.hash)) return;
    const q = new URLSearchParams(location.search);
    day = days.includes(q.get("marketDate")) ? q.get("marketDate") : date.defaultValue;
    order.value = orderNames.includes(q.get("order")) ? q.get("order") : "blend";
    ytd = q.get("period")==="ytd";
    view = Object.hasOwn(series,q.get("chart")) ? q.get("chart") : ytd?"savings":"demand";
    render();
  });
  render();
  new ResizeObserver(chart).observe(plot);
  // Use the same historical Zone J rows on the overview and in the full replay.
  function snapshot() {
    const plot = document.getElementById("snapshot-chart");
    if (!plot) return;
    const d3 = window.d3, rows = window.ZONE_J_HISTORY?.years?.["2026"]?.["2026-11-26"]?.[1];
    if (!d3 || !rows?.length) { plot.hidden = true; return; }
    const caption = document.querySelector("#snapshot figcaption");
    const integer = d3.format(",.0f");
    let hour = 13;
    function draw() {
      const width = plot.clientWidth, height = plot.clientHeight;
      if (!width || !height) return;
      plot.replaceChildren();
      const svg = d3.select(plot).append("svg").attr("viewBox",[0,0,width,height]).attr("aria-hidden","true");
      const x = d3.scaleLinear([0,23],[45,width-20]);
      const y = d3.scaleLinear(d3.extent(rows.flatMap(row=>row.slice(0,2))),[height-29,14]).nice(4);
      const grid = svg.append("g").attr("transform","translate(45,0)")
        .call(d3.axisLeft(y).ticks(4).tickSize(65-width).tickPadding(6));
      grid.select(".domain").remove();
      grid.selectAll("line").attr("stroke","#d0dce6");
      const axis = svg.append("g").attr("transform","translate(0,"+(height-29)+")")
        .call(d3.axisBottom(x).tickValues([0,6,12,18,23]).tickSize(4)
          .tickFormat(h=>String(h).padStart(2,"0")+":00"));
      axis.selectAll("path,line").attr("stroke","#94aabd");
      const colors = ["#015ea9","#a95700"];
      svg.append("path").datum(rows).attr("fill","#015ea9").attr("opacity",.07)
        .attr("d",d3.area().x((r,i)=>x(i)).y0(height-29).y1(r=>y(r[0])));
      colors.forEach((color,key)=>{
        svg.append("path").datum(rows).attr("fill","none").attr("stroke",color)
          .attr("stroke-width",2.45).attr("stroke-dasharray",key?"5 4":null)
          .attr("d",d3.line().x((r,i)=>x(i)).y(r=>y(r[key])));
      });
      const marker = svg.append("g");
      marker.append("line").attr("y1",12).attr("y2",height-29)
        .attr("stroke","#50657a").attr("stroke-dasharray","3 3");
      const dots = marker.selectAll("circle").data(colors).join("circle")
        .attr("r",4.5).attr("fill",v=>v).attr("stroke","white").attr("stroke-width",1.5);
      function show(i) {
        hour = Math.max(0,Math.min(23,i));
        const [actual, forecast] = rows[hour];
        marker.attr("transform","translate("+x(hour)+",0)");
        dots.attr("cy",(_,k)=>y(rows[hour][k]));
        const text = String(hour).padStart(2,"0")+":00 EST · Demand "+integer(actual)+" MW · P-7 "+
          integer(forecast)+" MW. Demand exceeded the forecast by "+integer(actual-forecast)+" MW.";
        caption.textContent = text;
        plot.setAttribute("aria-valuenow",hour+1);
        plot.setAttribute("aria-valuetext",text);
      }
      const inspect = event => show(Math.round(x.invert(d3.pointer(event,svg.node())[0])));
      svg.on("pointerdown",inspect).on("pointermove",e=>{ if(e.pointerType!=="touch") inspect(e); });
      plot.onkeydown = e => {
        const next = {Home:0, End:23, ArrowLeft:hour-1, ArrowRight:hour+1,
          ArrowUp:hour+1, ArrowDown:hour-1}[e.key];
        if (Number.isFinite(next)) { e.preventDefault(); show(next); }
      };
      show(hour);
    }
    new ResizeObserver(draw).observe(plot);
  }
})();
