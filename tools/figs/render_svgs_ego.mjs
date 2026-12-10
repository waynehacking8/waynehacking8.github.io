// Render served SVG figures to 2x PNGs with ego-browser (ego lite), next to their SVG sources.
// The SVGs must be reachable over HTTP, e.g. a local build served from site/:
//   mkdocs build -d /tmp/site && python3 -m http.server 8765 --bind 127.0.0.1 -d /tmp/site
// Then:
//   sed -e 's#__BASE__#http://127.0.0.1:8765#' -e "s#__REPO__#$PWD#" \
//       -e 's#__FILES__#fig_tiers,fig_page_fit#' tools/figs/render_svgs_ego.mjs | ego-browser nodejs
// __FILES__ is a comma list of names under docs/assets/blog/mflashkv/ without the extension.
const BASE = "__BASE__";
const REPO = "__REPO__";
const FILES = "__FILES__".split(",").filter(Boolean);
const DIR = "assets/blog/mflashkv";

const task = await taskSpace("render blog svg figures");
const page = task.page("p1");
const out = [];
for (const name of FILES) {
  const svg = await (await fetch(`${BASE}/${DIR}/${name}.svg?nc=${Date.now()}`)).text();
  const [, w, h] = svg.match(/width="(\d+)" height="(\d+)"/).map(Number);
  await page.cdp("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: false });
  await page.goto(`${BASE}/${DIR}/${name}.svg?nc=${Date.now()}`);
  await page.waitForLoadState();
  const path = `${REPO}/docs/${DIR}/${name}.png`;
  // page.screenshot() returns CSS-pixel size; the CDP capture keeps deviceScaleFactor 2.
  const { data } = await page.cdp("Page.captureScreenshot", { format: "png", clip: { x: 0, y: 0, width: w, height: h, scale: 2 } });
  await (await import("node:fs/promises")).writeFile(path, Buffer.from(data, "base64"));
  out.push({ name, w: 2 * w, h: 2 * h, path });
}
await page.cdp("Emulation.clearDeviceMetricsOverride", {});
await task.finish({ keep: [] });
console.log(JSON.stringify(out, null, 1));
