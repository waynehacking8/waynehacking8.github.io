// The drawings of Yushan turn by themselves at the standard speed, stop for the button and for readers who want less motion,
// turn under a finger or the mouse, let the page scroll, come back after the graphics memory is lost, and leave nothing behind after a page change. Run through drive.sh (it fills __BASE__ and __OUT__).
// Prints one JSON line: { pass, checks: [{ name, ok, detail, standard }] }. The standard says whose behaviour it is and where peaks.js sets it.
const BASE = "__BASE__";
const OUT = "__OUT__";
const { writeFileSync } = await import("node:fs");
const page = task.page("p1");
const checks = [];
const check = (name, ok, detail, standard) => checks.push({ name, ok: !!ok, detail: typeof detail === "string" ? detail : JSON.stringify(detail), standard });
const STANDARD = {
  speed: "model-viewer DEFAULT_ROTATION_SPEED, https://github.com/google/model-viewer/blob/master/packages/model-viewer/src/features/staging.ts; TURNTABLE",
  rest: "model-viewer AUTO_ROTATE_DELAY_DEFAULT, https://github.com/google/model-viewer/blob/master/packages/model-viewer/src/features/staging.ts; REST",
  button: "WCAG 2.2.2, https://www.w3.org/WAI/WCAG22/Understanding/pause-stop-hide.html; button()",
  calm: "https://web.dev/articles/prefers-reduced-motion; playing()",
  restore: "three.js WebGLRenderer and MapLibre map.ts: preventDefault on webglcontextlost, build again on webglcontextrestored",
  rescue: "our own: Safari has had releases that never gave the memory back, https://bugs.webkit.org/show_bug.cgi?id=262628; RESCUE",
  size: "model-viewer SCALE_STEPS, https://github.com/google/model-viewer/blob/master/packages/model-viewer/src/three-components/Renderer.ts; SIZES and pacer()",
};
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const size = (width, height) => page.cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
const motion = (value) => page.cdp("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value }] });
// A background window draws no frames while nothing on the page changes; a flickering pixel keeps them coming.
const open = async (path) => {
  await page.goto(`${BASE}${path}?nc=${Date.now()}`, { timeout: 90000 });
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
  const gl = canvas.getContext("webgl2"), draw = Object.getPrototypeOf(gl).drawArrays; let draws = 0, want = null;
  gl.drawArrays = (...a) => {  // the picture is readable only right after the last pass, the one onto the canvas
    draw.apply(gl, a); if (!gl.getParameter(gl.FRAMEBUFFER_BINDING)) { draws++; want?.(); }
  };
  const grab = () => new Promise((r) => { want = () => { want = null; small.drawImage(canvas, 0, 0, 400, 216); r(small.getImageData(0, 0, 400, 216).data); }; });
  const a = await grab(); draws = 0; const from = performance.now();
  let given = 0, on = true; const count = () => { given++; if (on) requestAnimationFrame(count); }; requestAnimationFrame(count);
  await new Promise((r) => setTimeout(r, 1500));
  const passed = (performance.now() - from) / 1000, fps = Math.round(draws / passed), offered = Math.round(given / passed), b = await grab();
  on = false; let moved = 0; for (let i = 0; i < a.length; i += 4) if (Math.abs(a[i] - b[i]) > 12) moved++;
  const box = canvas.getBoundingClientRect(), img = canvas.parentElement.querySelector("picture img").getBoundingClientRect();
  return { canvas: true, moved, fps, offered, over: Math.abs(box.x - img.x) + Math.abs(box.y - img.y) + Math.abs(box.width - img.width) + Math.abs(box.height - img.height), wide: document.documentElement.scrollWidth - innerWidth };
}, selector);
// What the script says about itself, twice, ms apart: its states() is the same module the page runs.
const states = (ms = 1500) => page.evaluate(async (ms) => {
  const find = () => performance.getEntriesByType("resource").find((e) => /javascripts\/peaks\.js/.test(e.name))?.name;
  for (let i = 0; i < 80 && !(find() && document.querySelector(":is(.pb-peak, .pb-open) > canvas")); i++) await new Promise((r) => setTimeout(r, 100));
  const { states } = await import(find()), a = states()[0], from = performance.now();
  await new Promise((r) => setTimeout(r, ms));
  const b = states()[0];
  return { state: b?.state, turned: +(b?.angle - a?.angle).toFixed(2), perSecond: +((b?.angle - a?.angle) / (performance.now() - from) * 1000).toFixed(2), drawn: b?.draws - a?.draws, restored: b?.restored,
    canvases: document.querySelectorAll(":is(.pb-peak, .pb-open) > canvas").length, shown: !!document.querySelector(":is(.pb-peak, .pb-open) > canvas:not([hidden])"),
    button: document.querySelector(".pb-turn")?.getAttribute("aria-label") };
}, ms);
const press = () => page.evaluate(() => document.querySelector(".pb-turn").click());
const at = (scene) => page.evaluate((scene) => {
  const el = document.querySelector(scene); el.scrollIntoView({ block: "center", behavior: "instant" });
  const box = el.getBoundingClientRect(); return { x: Math.round(box.x + box.width * .7), y: Math.round(box.y + box.height * .6) };
}, scene);
const mouse = (type, x, y) => page.cdp("Input.dispatchMouseEvent", { type, x, y, button: "left", buttons: type === "mouseReleased" ? 0 : 1, clickCount: 1 });
const touch = (type, x, y) => page.cdp("Input.dispatchTouchEvent", { type, touchPoints: type === "touchEnd" ? [] : [{ x, y }] });
// Keeps the last picture as 200 x 108 grey values: it is readable only in the frame it is drawn.
const keep = () => page.evaluate(async () => {
  for (let i = 0; i < 60 && !document.querySelector(".pb-peak > canvas"); i++) await new Promise((r) => setTimeout(r, 100));
  const canvas = document.querySelector(".pb-peak > canvas"), gl = canvas.getContext("webgl2"), draw = Object.getPrototypeOf(gl).drawArrays;
  const small = new OffscreenCanvas(200, 108).getContext("2d", { willReadFrequently: true });
  window.kept = { draws: 0 };
  gl.drawArrays = (...a) => {
    draw.apply(gl, a); if (gl.getParameter(gl.FRAMEBUFFER_BINDING)) return;
    small.drawImage(canvas, 0, 0, 200, 108); kept.draws++;
    kept.grey = [...small.getImageData(0, 0, 200, 108).data].filter((_, i) => i % 4 === 0);
    if (kept.want) { kept.want = false; kept.url = canvas.toDataURL("image/png"); }
  };
});
const see = async () => { await wait(80); return page.evaluate(() => kept.grey); };
const differ = (a, b) => a && b ? a.filter((v, i) => Math.abs(v - b[i]) > 25).length : -1;
// The browser gives a window in the background as few as 10 frames a second; the drawing then takes them all.
const good = (s) => s.canvas && s.moved > 200 && s.fps >= Math.min(50, s.offered * .8) && s.over < 1 && s.wide <= 0;

for (const [w, h] of [[1470, 830], [390, 800]]) {
  await size(w, h);
  for (const path of ["/", "/experiences/", "/patches/", "/blog/", "/404.html"]) {
    await open(path);
    const s = await watch(":is(.pb-peak, .pb-open) > canvas");
    check(`${w}px ${path} turns by itself`, good(s), s);
    await page.screenshot({ path: `${OUT}/${w}${path.replace(/\W/g, "-")}.png` });
  }
  await open("/");
  await page.evaluate(() => document.querySelector(".pb-night").scrollIntoView({ block: "center" }));
  const night = await watch(".pb-night > canvas");
  check(`${w}px night drawing turns`, good(night), night);
  await page.screenshot({ path: `${OUT}/${w}-night.png` });
}

// The standard of a turntable: model-viewer turns 180/32 = 5.6 degrees a second and waits 3 s after a drag.
await size(390, 800); await open("/");
let s = await states(3000);
check("turns at the standard speed", s.state === "turning" && s.perSecond > 4.8 && s.perSecond < 6.2, s, STANDARD.speed);
const spot = await page.evaluate(() => {
  const b = document.querySelector(".pb-peak > .pb-turn"), box = b.getBoundingClientRect(); b.scrollIntoView({ block: "center" });
  const now = b.getBoundingClientRect(), links = [...document.querySelectorAll(".pb-peak a, .pb-night a")].map((a) => a.getBoundingClientRect());
  return { width: box.width, height: box.height, all: document.querySelectorAll(".pb-turn").length, x: now.x + now.width / 2, y: now.y + now.height / 2,
    onTop: document.elementFromPoint(now.x + now.width / 2, now.y + now.height / 2) === b, over: links.some((l) => l.right > now.left && l.left < now.right && l.bottom > now.top && l.top < now.bottom), wide: document.documentElement.scrollWidth - innerWidth };
});
check("the button is 44 px wide and high and covers nothing", spot.width >= 44 && spot.height >= 44 && spot.onTop && !spot.over && spot.wide <= 0, spot, STANDARD.button);
for (const type of ["mousePressed", "mouseReleased"]) await mouse(type, spot.x, spot.y);
await wait(1500); s = await states();
check("the button stops it, and no frame is drawn", s.state === "paused" && !s.turned && !s.drawn && /^Turn/.test(s.button), s, STANDARD.button);
await press(); await wait(500); s = await states();
check("the button starts it again", s.state === "turning" && s.turned > 3 && /^Pause/.test(s.button), s, STANDARD.button);

// The system setting, before and while the page is open, and a reader who presses play all the same.
await motion("reduce");
await open("/"); s = await states();
check("stands still for readers who ask for less motion", s.state === "paused" && !s.turned && !s.drawn && s.shown && /^Turn/.test(s.button), s, STANDARD.calm);
await press(); await wait(500); s = await states();
check("the button moves it for them too", s.state === "turning" && s.turned > 3, s, STANDARD.calm);
await open("/"); await states(300); await motion(""); await wait(500); s = await states();
check("starts when the setting goes off, without a reload", s.state === "turning" && s.turned > 3, s, STANDARD.calm);
await open("/"); await states(300); await motion("reduce"); await wait(1500); s = await states();
check("stops when the setting goes on, without a reload", s.state === "paused" && !s.turned, s, STANDARD.calm);
await motion("");

await open("/");
const hold = await at(".pb-peak"); await states(300);
await mouse("mousePressed", hold.x, hold.y); await mouse("mouseMoved", hold.x - 40, hold.y); await wait(200); await mouse("mouseReleased", hold.x - 40, hold.y);
await wait(700); const rest = await states(1200); await wait(3500); s = await states();
check("rests 3 s after a drag, then goes on", rest.state === "resting" && !rest.turned && s.state === "turning" && s.turned > 3, { rest, then: s }, STANDARD.rest);

await size(1470, 830);
const clicks = [];
for (const [path, scene] of [["/", ".pb-peak"], ["/", ".pb-night"], ["/blog/", ".pb-open"]]) {
  await open(path);
  const { x, y } = await at(scene);
  await wait(1500);
  for (const type of ["mousePressed", "mouseReleased"]) await mouse(type, x, y);
  await wait(300);
  clicks.push(await page.evaluate(([scene, x, y]) => ({
    scene, opened: !!document.querySelector("dialog[open]"), hit: document.elementFromPoint(x, y)?.tagName,
    covered: [...document.querySelectorAll("header a, .pb-peak a, .pb-night a, .pb-open a")].filter((a) => {
      const b = a.getBoundingClientRect(), e = document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2);
      return e && b.width && !a.contains(e);
    }).length,
  }), [scene, x, y]));
}
check("a click on a drawing opens nothing, the links stay on top", clicks.every((c) => !c.opened && c.hit === "CANVAS" && !c.covered), clicks);

// One whole turn with the mouse, a picture every 30 degrees; 0.22 degrees a pixel.
const round = async () => {
  await open("/"); await keep();
  const { y } = await at(".pb-peak"), sides = []; let x = 700;
  await mouse("mousePressed", x, y);
  for (let i = 0; i <= 12; i++) {
    await mouse("mouseMoved", x += i ? 68 : 1, y);
    await page.evaluate(() => { kept.want = true; });
    await mouse("mouseMoved", x += i ? i === 12 ? 72 : 68 : -1, y);
    sides.push(await see());
    writeFileSync(`${OUT}/turn-${i * 30}.png`, Buffer.from((await page.evaluate(() => kept.url)).split(",")[1], "base64"));
    if (i % 3 === 0) { await mouse("mouseReleased", x, y); await mouse("mousePressed", x = 700, y); }
  }
  await mouse("mouseReleased", x, y);
  return sides;
};
await motion("reduce");  // no glide after the drag, so a full turn ends where it began
const sides = await round();
const ink = sides.map((s) => s ? s.filter((v) => v < 200).length : -1), steps = sides.slice(1).map((s, i) => differ(s, sides[i]));
check("the mouse turns it all the way round", steps.every((n) => n > 1000) && ink.every((n) => n > 1500 && n < 14000), { steps, ink });
check("a whole turn ends at the first picture", differ(sides[0], sides[12]) >= 0 && differ(sides[0], sides[12]) < 1000, differ(sides[0], sides[12]));

await motion("");

await size(390, 800);
await page.cdp("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 1 });
await open("/"); await keep();
const { y } = await at(".pb-peak"), top = await page.evaluate(() => scrollY), before = await see();
await touch("touchStart", 320, y);
for (let i = 1; i <= 15; i++) { await touch("touchMove", 320 - i * 15, y + i); await wait(16); }
const after = await see();
await page.screenshot({ path: `${OUT}/390-dragged.png` });
await touch("touchEnd"); await wait(800);
check("a finger moving sideways turns it, the page stays", differ(before, after) > 1500 && await page.evaluate(() => scrollY) === top, { changed: differ(before, after) });
await page.evaluate(() => scrollTo({ top: 0, behavior: "instant" }));
await touch("touchStart", 200, 600);
for (let i = 1; i <= 15; i++) { await touch("touchMove", 200, 600 - i * 15); await wait(16); }
await touch("touchEnd"); await wait(400);
const scrolled = await page.evaluate(() => scrollY);
check("a finger moving up scrolls the page", scrolled > 100, scrolled);
await page.cdp("Emulation.setTouchEmulationEnabled", { enabled: false });

// The graphics memory goes: the browser may give it back (same canvas) or never (a new one after 3 s). The <img> shows meanwhile.
const lose = (back) => page.evaluate((back) => {
  const c = document.querySelector(".pb-peak > canvas"), gl = c.getContext("webgl2"), x = gl.getExtension("WEBGL_lose_context");
  c.dataset.old = "1"; x.loseContext(); if (back) setTimeout(() => x.restoreContext(), 600);
}, back);
await open("/"); await states(300); await lose(true); await wait(300);
const gone = await states(100); await wait(1500);
const kept = await watch(".pb-peak > canvas[data-old]"), given = await states();
check("goes on in the same canvas when the graphics memory comes back", gone.state === "lost" && !gone.shown && good(kept) && given.restored === 1, { gone, kept, given }, STANDARD.restore);
await lose(false); await wait(5000);
const back = await watch(".pb-peak > canvas:not([data-old])");
check("gets a new canvas when it does not come back", good(back) && (await states(100)).canvases === 1, back, STANDARD.rescue);
// The browser refuses the new canvas as well: the <img> stays, and the next visit to the tab tries again.
await open("/"); await states(300);
await page.evaluate(() => {
  const real = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (type, ...rest) { return type === "webgl2" && window.refuse && !this.isConnected ? null : real.call(this, type, ...rest); };
  window.refuse = true;
});
await lose(false); await wait(4000);
const refused = await states(100);
await page.evaluate(() => { window.refuse = false; document.dispatchEvent(new Event("visibilitychange")); }); await wait(1500);
const retried = await watch(".pb-peak > canvas");
check("tries again in the next visit when the new canvas is refused", refused.canvases === 0 && good(retried), { refused, retried }, STANDARD.rescue);
// Back and forth between tabs, with a finger left on the drawing, and with the graphics memory taken away on every second one.
await open("/"); await states(300);
const tabs = await page.evaluate(async () => {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms)), all = () => document.querySelectorAll(".pb-peak > canvas");
  const hide = (hidden) => { Object.defineProperty(document, "hidden", { value: hidden, configurable: true }); document.dispatchEvent(new Event("visibilitychange")); };
  let most = 0, bare = 0;
  for (let i = 0; i < 12; i++) {
    const canvas = all()[0], x = canvas?.getContext("webgl2").getExtension("WEBGL_lose_context");
    canvas?.dispatchEvent(new PointerEvent("pointerdown", { pointerId: 1, clientX: 100 }));
    hide(true); await wait(50);
    if (i % 2) x?.loseContext();
    await wait(50); hide(false); await wait(50);
    if (i % 2) x?.restoreContext();
    await wait(600);
    most = Math.max(most, all().length); if (!all().length || all()[0].hidden) bare++;
  }
  return { most, bare };
});
await wait(3500);
const again = await watch(".pb-peak > canvas"); s = await states();
check("turns after twelve changes of the browser tab", good(again) && tabs.most === 1 && !tabs.bare && s.state === "turning", { ...tabs, ...again, ...s });

// How the size follows the device, on a clock of our own: a window in the background gives busy frames no true time.
// Each stage is [frames, ms a full-size frame takes, ms the screen waits at least].
for (const [name, stages, wanted] of [
  ["a slow phone gets a smaller picture", [[300, 45, 16.7]], (w) => w < 880],
  ["a phone held at 30 frames a second keeps the full picture", [[300, 5, 33.4]], (w) => w === 880],
  ["a phone that slows down later gets a smaller picture", [[300, 5, 33.4], [300, 90, 33.4]], (w) => w < 880],
  ["a fast phone keeps the full picture", [[300, 8, 16.7]], (w) => w === 880],
]) {
  await open("/");
  const got = await page.evaluate(async (stages) => {
    const real = window.requestAnimationFrame, find = () => document.querySelector(".pb-peak > canvas");
    for (let i = 0; i < 100 && !find(); i++) await new Promise((r) => setTimeout(r, 50));
    const canvas = find();
    const small = Object.assign(document.createElement("canvas"), { width: 60, height: 60 }).getContext("2d");
    let queue = [], now = performance.now() + 100, bare = 0;
    window.requestAnimationFrame = (f) => queue.push(f);
    await new Promise((r) => real(() => real(r)));
    for (const [frames, full, least] of stages) for (let n = 0; n < frames; n++) {
      const cost = full * (canvas.width / 880) ** 2;
      now += Math.max(least, Math.ceil(cost / 16.7) * 16.7);
      const calls = queue; queue = []; calls.forEach((f) => f(now));
      if (n % 20 < 2) {
        small.drawImage(canvas, 0, 0, 60, 60);
        if (new Set(small.getImageData(0, 0, 60, 60).data).size < 40) bare++;
      }
      if (n % 20 === 0) await new Promise((r) => setTimeout(r));
    }
    window.requestAnimationFrame = real; queue.forEach((f) => real(f));
    return { width: canvas.width, bare };
  }, stages);
  check(name, wanted(got.width) && !got.bare, got, STANDARD.size);
}
await size(1470, 830);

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
check("turns after each page change, without a reload", trail.every((s) => good(s) && s.soft && !s.twice), trail);

console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
