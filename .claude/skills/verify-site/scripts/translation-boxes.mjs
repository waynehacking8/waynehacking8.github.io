// Bilingual posts: every 中譯 box is collapsed when the page loads and opens when its title is
// clicked, showing Chinese text. Run through drive.sh (it fills __BASE__ and __OUT__).
// Prints one JSON line: { pass, checks }.
const BASE = "__BASE__";
const OUT = "__OUT__";
const POST = "/blog/inference-engines-talked-about/";

const task = await taskSpace("verify-site translation boxes");
const page = task.page("p1");
const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

await page.cdp("Emulation.setDeviceMetricsOverride", { width: 1470, height: 900, deviceScaleFactor: 1, mobile: false });
await page.goto(`${BASE}${POST}?nc=${Date.now()}`, { timeout: 30000 });
await wait(1500);
const boxes = await page.evaluate(() => {
  const all = [...document.querySelectorAll(".md-typeset details")].filter((d) => d.querySelector("summary")?.textContent.trim() === "中譯");
  return { count: all.length, open: all.filter((d) => d.open).length };
});
check("post has 中譯 boxes", boxes.count > 0, String(boxes.count));
check("all 中譯 boxes start collapsed", boxes.open === 0, `${boxes.open} open`);

const opened = await page.evaluate(async () => {
  const d = [...document.querySelectorAll(".md-typeset details")].find((x) => x.querySelector("summary")?.textContent.trim() === "中譯");
  d.scrollIntoView({ block: "center" });
  d.querySelector("summary").click();
  await new Promise((r) => setTimeout(r, 400));
  const body = [...d.children].filter((c) => c.tagName !== "SUMMARY").map((c) => c.textContent).join(" ");
  return { open: d.open, height: Math.round(d.getBoundingClientRect().height), cjk: /[一-鿿]{4,}/.test(body) };
});
check("clicking 中譯 opens the box", opened.open && opened.height > 60, JSON.stringify(opened));
check("opened box shows Chinese text", opened.cjk, JSON.stringify(opened));
await page.screenshot({ path: `${OUT}/translation-open.png` });

await page.cdp("Emulation.clearDeviceMetricsOverride", {});
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
