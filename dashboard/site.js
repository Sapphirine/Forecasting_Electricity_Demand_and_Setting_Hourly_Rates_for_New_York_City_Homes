// Shared offline navigation, search and interaction helpers. No network requests.
(() => {
  "use strict";
  if (document.documentElement.hidden) return; // An old bookmark redirects on load.
  const page = document.body.dataset.page;
  const pages = {index:"Overview", datasets:"Data", methods:"Methods", technology:"Technology", demo:"Interactive demo"};
  const pdf = '<svg aria-hidden="true" width="15" height="17" viewBox="0 0 16 18" fill="none" stroke="currentColor" stroke-width="1.4"><path d="M2 1h8l4 4v12H2zM10 1v5h4M5 9h6m-6 3h6"/></svg>';
  const lens = '<svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="10" cy="10" r="7.5"/><path d="m16 16 6 6"/></svg>';
  const wordmark = '<a class="brand" href="index.html" aria-label="NYC Grid home"><img src="assets/grid.svg" alt="" width="36" height="36">NYC<span>Grid</span></a>';
  const links = Object.entries(pages).map(([id,name]) =>
    '<a href="'+id+'.html"'+(id===page?' aria-current="page"':'')+'>'+name+'</a>').join("");
  const header = document.getElementById("site-header");
  header.innerHTML = `
    <a class="skip" href="#main">Skip to content</a>
    <div class="frame mainbar">
      ${wordmark}
      <nav class="primary" aria-label="Main navigation" id="sections">${links}</nav>
      <button class="find" aria-label="Search the site" aria-haspopup="dialog" aria-keyshortcuts="/ Control+k Meta+k">${lens}<span>Search</span><kbd>/</kbd></button>
      <a class="report-link" href="../deliverables/report.pdf">${pdf} <span>Report</span><span class="file-type">PDF</span></a>
      <button class="menu-button" aria-label="Menu" aria-expanded="false" aria-controls="sections"><span></span></button>
    </div>
    <dialog class="site-search" aria-label="Site search">
      <form method="dialog">
        <label for="site-query">${lens}</label>
        <input type="search" id="site-query" placeholder="Search studies, data and tools" autocomplete="off" aria-label="Search the project">
        <button aria-label="Close search">×</button>
      </form>
      <p role="status"></p><div class="hits"></div>
    </dialog>`;
  document.getElementById("site-footer").innerHTML = `
    <div class="frame">
      <div class="foot-row">${wordmark}<nav aria-label="Footer">${links}</nav><a class="to-top" href="#site-header">Back to top ↑</a></div>
      <div class="foot-row">
        <div>Calvin Chou, Rayna Liu and Grace Yao<br>EECS E6893 Big Data Analytics · Columbia University · Fall 2026</div>
        <div class="resources"><a href="../deliverables/report.pdf">Report (PDF)</a><a href="../docs/reproduction.md">Replication guide</a><a href="assets/CREDITS.txt">Credits</a></div>
      </div>
    </div>`;

  const menu = header.querySelector(".menu-button");
  const nav = header.querySelector(".primary");
  const dialog = header.querySelector("dialog");
  const input = dialog.querySelector("input");
  const hits = dialog.querySelector(".hits");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  function setMenu(open) {
    menu.setAttribute("aria-expanded", open);
    nav.classList.toggle("is-open", open);
    if (open) nav.querySelector("a[aria-current]").focus({preventScroll:true});
  }
  menu.addEventListener("click", () => setMenu(menu.getAttribute("aria-expanded") !== "true"));
  document.addEventListener("click", e => { if (!menu.contains(e.target)) setMenu(false); });
  header.addEventListener("focusout", e => { if (!header.contains(e.relatedTarget)) setMenu(false); });
  window.matchMedia("(max-width:875px)").addEventListener("change", () => setMenu(false));

  // Match phrases across punctuation and rank title hits ahead of body mentions.
  const normalize = text => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu," ").trim();
  const index = (window.GRID_INDEX || []).map(([url,title,terms]) => {
    const section = pages[url.split(".")[0]] || "Interactive demo";
    return {url, title, section, heading:normalize(title), body:normalize([section,title,terms].join(" "))};
  });
  function search() {
    const text = normalize(input.value);
    const words = text.split(" ");
    const results = index.filter(r => words.every(word => r.body.includes(word)));
    if (text) {
      const score = r => (r.heading.includes(text) ? 10 : 0) +
        words.filter(word => r.heading.includes(word)).length;
      results.sort((a,b) => score(b) - score(a));
    }
    hits.replaceChildren();
    dialog.querySelector("p").textContent = !text ? "Browse project sections" : results.length
      ? results.length + " matching section" + (results.length===1 ? "" : "s")
      : "No matches. Try a shorter term such as “order”, “weather” or “thermostat”.";
    for (const {url,title,section} of results) {
      const link = document.createElement("a");
      const sectionName = document.createElement("span");
      sectionName.textContent = section;
      link.href = url;
      link.append(sectionName, title);
      link.addEventListener("click", () => dialog.close());
      hits.append(link);
    }
    hits.scrollTop = 0;
  }
  function openSearch() {
    setMenu(false);
    search();
    dialog.showModal();
    input.focus();
    input.select();
  }
  header.querySelector(".find").addEventListener("click", openSearch);
  input.addEventListener("input", search);
  dialog.addEventListener("keydown", e => {
    if (e.target===input && e.key==="Enter") {
      e.preventDefault();
      hits.querySelector("a")?.click();
    } else if (e.key==="ArrowDown" || e.key==="ArrowUp") {
      const link = e.target.closest(".hits a");
      const next = e.key==="ArrowDown" ? (link?.nextElementSibling || hits.firstElementChild)
        : link ? link.previousElementSibling || input : hits.lastElementChild;
      if (next) { e.preventDefault(); next.focus(); }
    }
  });
  dialog.addEventListener("click", e => { if (e.target===dialog) dialog.close(); });
  document.addEventListener("keydown", e => {
    if (e.key==="Escape" && nav.classList.contains("is-open")) {
      setMenu(false);
      menu.focus({preventScroll:true});
    }
    if (dialog.open || e.defaultPrevented || e.isComposing || e.altKey || e.target.isContentEditable ||
        e.target.matches("input, textarea, select")) return;
    const mod = e.ctrlKey || e.metaKey;
    if ((!mod && e.key==="/") || (mod && e.key.toLowerCase()==="k")) {
      e.preventDefault();
      openSearch();
    }
  });

  // Only animate an explicit in-document action. Browser history and initial
  // bookmarks retain their native restoration, even in a file:// deployment.
  let animation = 0;
  function cancelMove() {
    cancelAnimationFrame(animation);
    animation = 0;
  }
  for (const name of ["wheel","touchstart","pointerdown","keydown","popstate"]) {
    window.addEventListener(name, cancelMove, {passive:true, capture:true});
  }
  function moveTo(target, focus = target, smooth = true) {
    cancelMove();
    if (!target) return;
    if (focus) {
      if (!focus.matches("button,input,select,a,[tabindex]")) focus.tabIndex = -1;
      focus.focus({preventScroll:true});
    }
    const start = scrollY;
    const offset = parseFloat(getComputedStyle(target).scrollMarginTop) || 0;
    const destination = () => Math.max(0, Math.min(document.documentElement.scrollHeight-innerHeight,
      scrollY + target.getBoundingClientRect().top - offset));
    const distance = Math.abs(destination() - start);
    if (!smooth || reducedMotion.matches || distance < 4) {
      scrollTo(0, destination());
      return;
    }
    const duration = Math.min(480, 190 + Math.sqrt(distance)*4);
    const began = performance.now();
    function step(now) {
      const t = Math.max(0, Math.min(1, (now-began)/duration));
      const progress = t*t*(3-2*t);
      scrollTo(0, start + (destination()-start)*progress);
      animation = t<1 ? requestAnimationFrame(step) : 0;
    }
    animation = requestAnimationFrame(step);
  }

  function saveSelection(values, hash, push = false) {
    const url = new URL(location.href);
    for (const [key,value] of Object.entries(values)) {
      if (value == null) url.searchParams.delete(key);
      else url.searchParams.set(key,value);
    }
    url.hash = hash;
    if (url.href===location.href) return;
    const method = push ? "pushState" : "replaceState";
    try { history[method](null,"",url); }
    catch (error) {
      // Some browsers allow only fragment changes on a local file.
      if (location.protocol!=="file:" || error.name!=="SecurityError") throw error;
      history[method](null,"",url.hash);
    }
  }
  function reveal(element) {
    if (!element || reducedMotion.matches || !element.animate) return;
    element.animate([{opacity:.66},{opacity:1}], {duration:165,easing:"ease-out"});
  }
  window.NYCGrid = Object.freeze({moveTo, saveSelection, reveal});
  document.addEventListener("click", e => {
    if (e.defaultPrevented || e.button || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    const a = e.target.closest("a[href]");
    if (!a || !a.hash || a.target || a.hasAttribute("download") ||
        a.origin!==location.origin || a.pathname!==location.pathname ||
        (a.search!==location.search && !a.closest(".hits"))) return;
    const section = document.getElementById(a.hash.slice(1).split("/")[0]);
    if (!section) return;
    e.preventDefault();
    if (location.hash !== a.hash) history.pushState(null,"",a.hash);
    window.dispatchEvent(new Event("grid-route"));
    const target = section.closest(".research") ? document.getElementById("experiments") : section;
    moveTo(target);
  });

  // Keep the active link in step with manual scrolling, resizing and late data.
  const local = document.querySelector(".contents, .demo-nav");
  if (local) {
    const targets = Array.from(local.querySelectorAll('a[href^="#"]')).map(a =>
      [a,document.getElementById(a.hash.slice(1))]);
    let current;
    const update = () => {
      const end = scrollY + innerHeight >= document.documentElement.scrollHeight - 3;
      const top = targets.filter(([,s]) => end || s.getBoundingClientRect().top <= 130).pop() || targets[0];
      if (top === current) return;
      current?.[0].removeAttribute("aria-current");
      top[0].setAttribute("aria-current","location");
      current = top;
    };
    update();
    window.addEventListener("scroll", update, {passive:true});
    window.addEventListener("resize", update);
    new ResizeObserver(update).observe(document.querySelector("main"));
  }

  // Give horizontally scrolling tables a keyboard stop only when needed.
  for (const wrap of document.querySelectorAll(".table-scroll,.waterfall-wrap,.labgrid article,.ledger>div,#pair")) {
    const fit = () => {
      const overflow = wrap.clientWidth>0 && wrap.scrollWidth > wrap.clientWidth+1;
      wrap.classList.toggle("has-overflow", overflow);
      if (overflow) {
        wrap.tabIndex = 0;
        wrap.setAttribute("role","region");
        wrap.setAttribute("aria-label", wrap.querySelector("caption,h3")?.textContent ||
          wrap.closest("section")?.querySelector("h2")?.textContent || "Data table");
      } else {
        for (const key of ["tabindex","role","aria-label"]) wrap.removeAttribute(key);
      }
    };
    new ResizeObserver(fit).observe(wrap);
    new MutationObserver(fit).observe(wrap,{childList:true,subtree:true});
  }
})();
