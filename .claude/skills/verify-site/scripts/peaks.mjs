// The drawings of Yushan sway by themselves, stand still for readers who ask for less motion, and
// leave nothing behind after a page change. Run through drive.sh (it fills __BASE__ and __OUT__).
// Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__";
const OUT = "__OUT__";
const page = task.page("p1");
const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail: typeof detail === "string" ? detail : JSON.stringify(detail) });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const size = (width, height) => page.cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
const motion = (value) => page.cdp("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value }] });
// A background window draws no frames while nothing on the page changes; a flickering pixel keeps them coming.
const open = async (path) => {
  await page.goto(`${BASE}${path}?nc=${Date.now()}`, { timeout: 30000 });
  await page.evaluate(() => {
    const dot = document.createElement("i"); dot.style.cssText = "position:fixed;left:0;top:0;width:1px;height:1px";
    document.documentElement.append(dot); setInterval(() => { dot.style.opacity = Math.random(); }, 16);
  });
};
// How much the canvas changes in 1.5 s, and how many times it was drawn.
const watch = (selector) => page.evaluate(async (selector) => {
  for (let i = 0; i < 60 && !document.querySelector(selector); i++) await new Promise((r) => setTimeout(r, 100));
  const canvas = document.querySelector(selector);
  if (!canvas) return { canvas: false };
  const small = new OffscreenCanvas(400, 216).getContext("2d", { willReadFrequently: true });
  const gl = canvas.getContext("webgl"), draw = gl.drawArrays; let draws = 0, want = null;
  gl.drawArrays = (...a) => { draws++; draw.apply(gl, a); want?.(); };  // the picture is readable only right after a draw
  const grab = () => new Promise((r) => { want = () => { want = null; small.drawImage(canvas, 0, 0, 400, 216); r(small.getImageData(0, 0, 400, 216).data); }; });
  const a = await grab(); draws = 0; const from = performance.now();
  await new Promise((r) => setTimeout(r, 1500));
  const fps = Math.round(draws / (performance.now() - from) * 1000), b = await grab();
  let moved = 0; for (let i = 0; i < a.length; i += 4) if (Math.abs(a[i] - b[i]) > 12) moved++;
  const box = canvas.getBoundingClientRect(), img = canvas.parentElement.querySelector("picture img").getBoundingClientRect();
  return { canvas: true, moved, fps, over: Math.abs(box.x - img.x) + Math.abs(box.y - img.y) + Math.abs(box.width - img.width) + Math.abs(box.height - img.height), wide: document.documentElement.scrollWidth - innerWidth };
}, selector);
const good = (s) => s.canvas && s.moved > 200 && s.fps >= 15 && s.over < 1 && s.wide <= 0;

for (const [w, h] of [[1470, 830], [390, 800]]) {
  await size(w, h);
  for (const path of ["/", "/experiences/", "/patches/", "/blog/", "/404.html"]) {
    await open(path);
    const s = await watch(":is(.pb-peak, .pb-open) > canvas");
    check(`${w}px ${path} sways by itself`, good(s), s);
    await page.screenshot({ path: `${OUT}/${w}${path.replace(/\W/g, "-")}.png` });
  }
  await open("/");
  await page.evaluate(() => document.querySelector(".pb-night").scrollIntoView({ block: "center" }));
  const night = await watch(".pb-night > canvas");
  check(`${w}px night drawing sways`, good(night), night);
  await page.screenshot({ path: `${OUT}/${w}-night.png` });
}

await size(1470, 830);
const clicks = [];
for (const [path, scene] of [["/", ".pb-peak"], ["/", ".pb-night"], ["/blog/", ".pb-open"]]) {
  await open(path);
  const at = await page.evaluate((scene) => {
    const el = document.querySelector(scene); el.scrollIntoView({ block: "center", behavior: "instant" });
    const box = el.getBoundingClientRect(); return { x: box.x + box.width * .7, y: box.y + box.height * .6 };
  }, scene);
  for (const type of ["mousePressed", "mouseReleased"]) await page.cdp("Input.dispatchMouseEvent", { type, ...at, button: "left", clickCount: 1 });
  await wait(300);
  clicks.push(await page.evaluate(([scene, { x, y }]) => ({ scene, opened: !!document.querySelector("dialog[open]"), hit: document.elementsFromPoint(x, y).some((e) => e.matches("img, canvas")) }), [scene, at]));
}
check("a click on a drawing does nothing", clicks.every((c) => !c.opened && !c.hit), clicks);

await open("/");
await watch(".pb-peak > canvas");
await page.evaluate(() => { document.documentElement.dataset.kept = "1"; });
const trail = [];
for (const path of ["/experiences/", "/blog/", "/"]) {
  await page.evaluate((path) => [...document.querySelectorAll("a[href]")].find((a) => a.pathname === path && a.origin === location.origin && a.checkVisibility()).click(), path);
  for (let i = 0; i < 40 && await page.evaluate((path) => location.pathname !== path || document.body.classList.contains("pb-is-navigating"), path); i++) await wait(100);
  const s = await watch(":is(.pb-peak, .pb-open) > canvas");
  trail.push({ path, ...s, ...await page.evaluate(() => ({ soft: document.documentElement.dataset.kept === "1", twice: !!document.querySelector("canvas ~ canvas") })) });
}
check("sways after each page change, without a reload", trail.every((s) => good(s) && s.soft && !s.twice), trail);

await motion("reduce");
await open("/");
await wait(2000);
const still = await page.evaluate(() => ({ canvas: document.querySelectorAll("canvas").length, img: document.querySelector(".pb-peak img").complete }));
check("stands still with reduced motion", still.canvas === 0 && still.img, still);
await motion("");
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
