// Display math wider than its column, for one page at desktop and phone width.
// Runs in ego-browser (Ego Lite). The script cannot read argv or env, so substitute the base URL
// and the page path when piping it in:
//   sed -e 's#__BASE__#http://127.0.0.1:8793#' -e 's#__PATH__#/blog/agentic-kv-cache-on-ssd/#' \
//     tools/math_overflow.mjs | ego-browser nodejs
// Prints one JSON array, one entry per width: { width, display, clipped, errors }.
// clipped lists display equations whose MathJax box is wider than its parent column. At 1470 px the
// list must be empty: the parent scrolls with no visible scrollbar, so the end of the equation is
// cut off (the agentic KV chain equation, 2026-12-15). At 390 px a wide equation scrolls sideways,
// which the site accepts. errors counts MathJax error nodes and must be 0 at both widths.
const BASE = "__BASE__";
const PATH = "__PATH__";
const WIDTHS = [1470, 390];

const task = await taskSpace("math overflow check");
try {
const page = task.page("p1");
const out = [];
for (const width of WIDTHS) {
  await page.cdp("Emulation.setDeviceMetricsOverride", {
    width, height: 900, deviceScaleFactor: 1, mobile: width < 600,
  });
  await page.goto(`${BASE}${PATH}?nc=${Date.now()}`, { timeout: 30000 });
  await new Promise((r) => setTimeout(r, 4000));
  const r = await page.evaluate(() => {
    const disp = [...document.querySelectorAll('mjx-container[display="true"]')];
    const clipped = disp
      .filter((m) => m.scrollWidth > m.parentElement.clientWidth + 1 || m.parentElement.scrollWidth > m.parentElement.clientWidth + 1)
      .map((m) => m.textContent.replace(/\s+/g, " ").slice(0, 60));
    return { display: disp.length, clipped, errors: document.querySelectorAll("mjx-merror").length };
  });
  out.push({ width, ...r });
}
console.log(JSON.stringify(out));
} finally {
  await task.finish({ keep: [] });
}
