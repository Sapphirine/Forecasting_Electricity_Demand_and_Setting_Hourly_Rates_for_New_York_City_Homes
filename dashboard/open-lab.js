(() => {
  "use strict";
  const lab = document.getElementById("experiments");
  const status = document.getElementById("lab-state");
  const retry = document.getElementById("lab-retry");
  const {load} = window.NYCAssets;
  let opening = false;
  async function enter() {
    if (opening || lab.dataset.ready) return;
    opening = true;
    lab.setAttribute("aria-busy","true");
    retry.hidden = true;
    status.textContent = "Loading the study tables…";
    try {
      await Promise.all([
        load("data/lab.js", () => window.EXPERIMENTS?.study_tables),
        load("data/evidence-housing.js", () => window.HOUSING_EVIDENCE_CARDS?.length),
        load("data/housing.js", () => window.HOUSING?.length),
        load("comparisons.js", () => window.NYCComparisonViews)
      ]);
      await load("lab.js", () => lab.dataset.ready === "true");
      status.textContent = "";
      observer.disconnect();
    } catch (error) {
      status.textContent = error.message + " Check that the full website is available.";
      retry.hidden = false;
    } finally {
      opening = false;
      lab.setAttribute("aria-busy","false");
    }
  }
  retry.addEventListener("click", enter);
  const observer = new IntersectionObserver(entries => {
    if (entries.some(item => item.isIntersecting)) enter();
  }, {rootMargin:"420px"});
  // The bill viewer immediately above the lab expands after its first file
  // arrives. Measure proximity only when that section has its final height.
  if (document.getElementById("content").hidden && window.REPLAY)
    window.addEventListener("household-layout", () => observer.observe(lab), {once:true});
  else observer.observe(lab);
  function linked(event) {
    const id = location.hash.slice(1).split("/")[0];
    const params = new URLSearchParams(location.search);
    if (id === "experiments" || document.getElementById(id)?.classList.contains("research") ||
        params.has("panel") || params.get("ask") === "1") {
      if (event?.type === "grid-route") lab.dataset.navigated = "true";
      enter();
    }
  }
  window.addEventListener("hashchange", linked);
  window.addEventListener("grid-route", linked);
  linked();
})();
