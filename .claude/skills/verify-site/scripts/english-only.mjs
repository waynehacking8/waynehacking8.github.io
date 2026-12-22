// English-only posts (Wayne, 2026-12-15: 「把中譯都拿掉」): no blog post shows a 中譯 box, and the
// article text holds no Chinese except the cited names that tools/post_copy.py allows (CJK_NAMES).
// Run through drive.sh (it fills __BASE__ and __OUT__). Prints one JSON line: { pass, checks }.
const BASE = "__BASE__";
const OUT = "__OUT__";
// 邱偉誠 is the author name the theme prints on every page; the others are CJK_NAMES.
const NAMES = ["邱偉誠", "云八云", "轩辕的编程宇宙", "GPU被卡脖子，MiniMax把KV Cache放到硬盘，绝地反击，一个动画彻底搞懂！"];
const POST = "/blog/forward-deployed-engineering/";

const task = await taskSpace("verify-site english only");
const page = task.page("p1");
const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const sitemap = await (await fetch(`${BASE}/sitemap.xml?nc=${Date.now()}`)).text();
const posts = [...sitemap.matchAll(/<loc>https?:\/\/[^/]+(\/blog\/[^<]+\/)<\/loc>/g)].map((m) => m[1]);
check("sitemap lists posts", posts.length > 0, String(posts.length));

await page.cdp("Emulation.setDeviceMetricsOverride", { width: 1470, height: 900, deviceScaleFactor: 1, mobile: false });
const found = [];
for (const path of posts) {
  await page.goto(`${BASE}${path}?nc=${Date.now()}`, { timeout: 30000 });
  await wait(800);
  const r = await page.evaluate((names) => {
    const art = document.querySelector("article") || document.body;
    let text = art.innerText;
    for (const n of names) text = text.split(n).join("");
    const zh = [...art.querySelectorAll("details summary, .admonition-title")].filter((s) => s.textContent.trim() === "中譯").length;
    const hits = text.match(/[㐀-鿿][^\n]{0,30}/g) || [];
    return { zh, hits: hits.slice(0, 3), count: hits.length };
  }, NAMES);
  if (r.zh || r.count) found.push({ path, ...r });
}
check("no 中譯 boxes and no Chinese text in any post", found.length === 0, JSON.stringify(found).slice(0, 600));

await page.goto(`${BASE}${POST}?nc=${Date.now()}`, { timeout: 30000 });
await wait(1000);
await page.screenshot({ path: `${OUT}/fde-post-top.png` });
await page.cdp("Emulation.clearDeviceMetricsOverride", {});
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
await task.finish({ keep: [] });
