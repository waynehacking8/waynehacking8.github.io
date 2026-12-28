// Every page of the sitemap and the 404 page, opened by every kind of reader: computer, phone, less motion, no JavaScript.
// It knows nothing about single features, so a new page or feature is covered the day it is added.
// Run through drive.sh (it fills __BASE__). Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__";
const sitemap = await (await fetch(`${BASE}/sitemap.xml?nc=${Date.now()}`)).text();
const paths = [...sitemap.matchAll(/<loc>https?:\/\/[^/]+(\/[^<]*)<\/loc>/g)].map((m) => m[1]).concat("/404.html");
const READERS = [
  { name: "computer", width: 1470, height: 830 },
  { name: "phone", width: 390, height: 664 },
  { name: "phone, less motion", width: 390, height: 664, motion: "reduce" },
  { name: "computer, no JavaScript", width: 1470, height: 830, noScript: true },
].filter(({ width }) => !task.phone || width < 600);
const checks = [];
// A file that a script asks for and does not get raises no error on the page. The build names the live address in its links,
// so what it asks for there is looked up in the build.
const own = [new URL(BASE).host, new URL(sitemap.match(/<loc>([^<]+)/)[1]).host], answers = new Map();
const missing = async (urls) => {
  const paths = [...new Set(urls.map((u) => new URL(u)).filter((u) => own.includes(u.host)).map((u) => u.pathname))];
  for (const p of paths) if (!answers.has(p)) answers.set(p, fetch(BASE + p, { method: "HEAD" }).then((r) => r.status));
  const status = await Promise.all(paths.map((p) => answers.get(p)));
  return paths.filter((_, i) => status[i] >= 400).map((p) => `asks for a file that is not there: ${p}`);
};

const visit = async (page, { name, width, height, motion = "", noScript = false }, left) => {
  await page.cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
  await page.cdp("Emulation.setEmulatedMedia", { features: motion ? [{ name: "prefers-reduced-motion", value: motion }] : [] });
  if (noScript) await page.cdp("Emulation.setScriptExecutionDisabled", { value: true });
  else await page.cdp("Page.addScriptToEvaluateOnNewDocument", { source: `
    window.__wrong = [];
    // A browser reports this one when a size is handed on a frame later. Nothing is wrong or missing then.
    addEventListener("error", (e) => /^ResizeObserver loop/.test(e.message) || __wrong.push(e.target?.src || e.target?.href ? "did not load: " + (e.target.src || e.target.href) : "error: " + e.message), true);
    addEventListener("unhandledrejection", (e) => __wrong.push("error: " + (e.reason?.stack || e.reason)));
    const say = console.error; console.error = (...a) => { __wrong.push("console: " + a.join(" ").slice(0, 200)); say.apply(console, a); };
  ` });
  for (let path; (path = left.shift());) {
    await page.goto(`${BASE}${path}?nc=${Date.now()}`, { timeout: 90000 });
    const { out: wrong, asked } = await page.evaluate(async ({ noScript, phone }) => {
      const wait = (ms) => new Promise((r) => setTimeout(r, ms)), out = [];
      // What waits for the reader to scroll down or to open a box is asked for now.
      if (!noScript) {
        for (const i of document.images) i.loading = "eager";
        for (const d of document.querySelectorAll("details")) d.open = true;
        for (let n = 0; n < 40 && [...document.images].some((i) => !i.complete); n++) await wait(100);
        await wait(500);
      }
      const shown = (e) => { const b = e.getBoundingClientRect(); return b.width > 0 && b.height > 0 && getComputedStyle(e).visibility !== "hidden"; };
      const root = document.documentElement;
      if (![...document.querySelectorAll("h1")].some((h) => h.textContent.trim())) out.push("no title (h1)");
      // .md-container clips: what is too wide is cut off and the page never scrolls sideways. So ask every box and every text
      // whether it passes the edge. A box that scrolls holds what is in it; a box that hides may hold a drawing, but no text.
      const edge = root.clientWidth + 1;
      const held = (e, text) => { for (let p = e; p && !p.matches(".md-container, body"); p = p.parentElement) { const s = getComputedStyle(p); if (/auto|scroll/.test(s.overflowX) || s.clip !== "auto" || s.opacity === "0" || s.textOverflow === "ellipsis" || (!text && s.overflowX !== "visible")) return true; } };
      const says = (e, end) => out.push(`cut off at the right edge: <${e.tagName.toLowerCase()} class="${e.getAttribute("class") || ""}"> ${e.textContent.trim().slice(0, 40)} ends at ${Math.round(end)} of ${root.clientWidth}`);
      const box = [...document.querySelectorAll(".md-container *")].find((e) => shown(e) && e.getBoundingClientRect().right > edge && getComputedStyle(e).clip === "auto" && !e.closest("svg svg, svg *") && !held(e.parentElement));
      if (box) says(box, box.getBoundingClientRect().right);
      const texts = document.createTreeWalker(document.querySelector(".md-container") || document.body, NodeFilter.SHOW_TEXT), range = document.createRange();
      for (let t; !box && (t = texts.nextNode());) {
        if (!t.data.trim() || t.parentElement.closest("svg, script, style, noscript")) continue;
        range.selectNodeContents(t);
        const { right } = range.getBoundingClientRect();
        if (right > edge && shown(t.parentElement) && !held(t.parentElement, true)) { says(t.parentElement, right); break; }
      }
      // Nobody looks for a formula that scrolls: its end just seems to be missing.
      if (!noScript) for (const f of document.querySelectorAll(".arithmatex")) if (shown(f) && f.scrollWidth > f.clientWidth + 1 && getComputedStyle(f).overflowX !== "visible") out.push(`formula wider than its column: ${f.textContent.trim().slice(0, 40)} ${f.scrollWidth} of ${f.clientWidth}`);
      for (const e of document.querySelectorAll("mjx-merror")) out.push(`MathJax cannot read a formula: ${e.textContent.trim().slice(0, 40)}`);
      if (![...document.querySelectorAll(".pb-nav-link")].some(shown)) out.push("no way to the other pages");
      for (const i of document.images) if (i.complete && !i.naturalWidth && i.currentSrc) out.push(`empty image: ${i.currentSrc}`);
      if (!noScript) for (const f of document.querySelectorAll("[data-scene]")) if (!f.classList.contains("is-live")) out.push(`the opening picture ${f.dataset.scene} did not start`);
      for (const b of phone ? document.querySelectorAll(".pb-main button, .pb-nav a") : []) {
        const { width, height } = b.getBoundingClientRect();
        if (shown(b) && Math.max(width, height) < 24) out.push(`too small for a finger (WCAG 2.5.8): ${b.textContent.trim() || b.getAttribute("aria-label")} ${Math.round(width)}x${Math.round(height)}`);
      }
      return { out: out.concat(window.__wrong || []), asked: performance.getEntriesByType("resource").map((e) => e.name).filter((u) => u.startsWith("http")) };
    }, { noScript, phone: width < 600 });
    wrong.push(...await missing(asked));
    checks.push({ name: `${name}: ${path}`, ok: !wrong.length, detail: [...new Set(wrong)].join("; ") });
  }
};

// Most of a visit is waiting, so the readers go at the same time.
await Promise.all(READERS.map(async (reader, i) => visit(i ? await task.newPage() : task.page("p1"), reader, [...paths])));
checks.push({ name: "the sitemap lists the pages", ok: paths.length > 10, detail: String(paths.length) });
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
