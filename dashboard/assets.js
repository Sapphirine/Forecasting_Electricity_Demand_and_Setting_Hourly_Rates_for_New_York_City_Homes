// Small local bundles work under file://, including a fully offline class demo.
(() => {
  "use strict";
  const pending = new Map();
  function load(src, ready) {
    if (ready()) return Promise.resolve();
    if (pending.has(src)) return pending.get(src);
    const request = new Promise((resolve, reject) => {
      const tag = document.createElement("script");
      function finish(ok) {
        tag.remove();
        if (ok && ready()) resolve();
        else reject(new Error("Could not read " + src + "."));
      }
      tag.onload = () => finish(true);
      tag.onerror = () => finish(false);
      tag.src = src;
      document.head.append(tag);
    }).finally(() => pending.delete(src));
    pending.set(src, request);
    return request;
  }
  window.NYCAssets = Object.freeze({load});
})();
