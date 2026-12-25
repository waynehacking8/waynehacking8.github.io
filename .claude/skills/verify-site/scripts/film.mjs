// Opening pictures that are films (scene-film.js): nothing large loads before the reader starts one; every step is reached by
// mouse, by finger and by key; the page still scrolls past it; it rests off screen; without WebGL2 or JavaScript the list stays.
// Run through drive.sh (it fills __BASE__ and __OUT__).
// Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__", OUT = "__OUT__";
const FILMS = [{ post: "vllm-b12x-fc2-input-scale", steps: 11 }];

const page = task.page("p1");
const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail: typeof detail === "string" ? detail : JSON.stringify(detail) });
const size = (width, height) => page.cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
const until = (fn, arg, timeout = 14000) => page.waitForFunction(fn, arg, { timeout }).then(() => true, () => false);
const open = (post) => page.goto(`${BASE}/blog/${post}/?nc=${Date.now()}`, { timeout: 90000 });
const frames = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
const state = () => page.evaluate(() => {
  const root = document.querySelector(".scene--film"), b = root.querySelector(".scene__stage").getBoundingClientRect(), lines = root.querySelector(".scene__text").getBoundingClientRect();
  const film = root.querySelector("iframe")?.contentWindow, fold = (s) => (s || "").replace(/\s+/g, " ").trim(), li = [...root.querySelectorAll("li.is-on")];
  return {
    step: film?.film?.step ?? -1, on: li.length === 1 ? [...root.querySelectorAll("li")].indexOf(li[0]) : -1, marked: [...root.querySelectorAll("li")].findIndex((li) => li.querySelector("button")?.getAttribute("aria-current")),
    list: fold([...(li[0]?.querySelectorAll("p") || [])].map((p) => p.textContent).join(" ")), film: fold([...(film?.document.querySelectorAll("#cap b, #cap span") || [])].map((p) => p.textContent).join(" ")),
    x: b.left + b.width / 2, y: b.top + b.height / 2, top: b.top, tall: b.height, lines: lines.top, y0: Math.round(scrollY), high: innerHeight, wide: document.documentElement.scrollWidth - innerWidth,
  };
});
// The film's list and count follow at its next drawn frame, which a machine without a graphics chip takes a second for.
const reach = async (n) => { await until((n) => {
  const root = document.querySelector(".scene--film"), inside = root.querySelector("iframe").contentWindow, li = root.querySelectorAll("li")[n];
  return inside.film.step === n && li.classList.contains("is-on") && inside.document.querySelector("#cap b").textContent === li.querySelector(".scene__title").textContent;
}, n); return state(); };
const start = async () => { await page.click(".scene--film [data-start]", { label: "start the film" }); return until(() => document.querySelector(".scene--film .is-started")); };
const finger = async (from, to = from) => {
  if (task.phone) return page.touchscreen.tap(from.x, from.y);
  const say = (type, p) => page.cdp("Input.dispatchTouchEvent", { type, touchPoints: p ? [p] : [] });
  await say("touchStart", from);
  for (let i = 1; i <= 12 && to !== from; i++) { await say("touchMove", { x: from.x, y: from.y + (to.y - from.y) * i / 12 }); await frames(); }
  await say("touchEnd");
};
const middle = () => page.evaluate(() => document.querySelector(".scene--film .scene__stage").scrollIntoView({ block: "center", behavior: "instant" }));
// Walk to the end with one way of asking for the next step; report the first step that does not come or says something else.
const walk = async (name, steps, next) => {
  const wrong = [];
  for (let n = 1; n < steps && !wrong.length; n++) {
    await next();
    const s = await reach(n);
    if (s.step !== n || s.on !== n || s.marked !== n || s.list !== s.film) wrong.push(s);
  }
  check(`${name} reaches every step, list and film say the same`, !wrong.length, wrong[0] || `${steps} steps`);
};

// The film paints its words on sheets that it lays on the plates. Remember each sheet with its word, to look at the letters later.
await page.cdp("Page.addScriptToEvaluateOnNewDocument", { source: "if (location.pathname.includes('/assets/films/')) { const fill = CanvasRenderingContext2D.prototype.fillText; window.inked = new Map(); CanvasRenderingContext2D.prototype.fillText = function (s, ...a) { inked.set(this.canvas, s); return fill.call(this, s, ...a); }; }" });
const words = () => page.evaluate(() => [...document.querySelector(".scene--film iframe").contentWindow.inked].filter(([, s]) => s.trim()).map(([c, s]) => {
  const { width: w, height: h } = c, d = c.getContext("2d").getImageData(0, 0, w, h).data, x = [w, -1], y = [h, -1];
  for (let i = 3; i < d.length; i += 4) if (d[i] > 60) { const k = (i - 3) / 4, a = k % w, b = (k - a) / w; x[0] = Math.min(x[0], a); x[1] = Math.max(x[1], a); y[0] = Math.min(y[0], b); y[1] = Math.max(y[1], b); }
  return { s, cut: x[0] < 1 || y[0] < 1 || x[1] > w - 2 || y[1] > h - 2, off: /^[\d.]+$/.test(s) ? Math.abs(y[0] + y[1] + 1 - h) / 2 / h : 0 };
}));

for (const { post, steps } of FILMS) {
  const large = `/assets/films/`;
  for (const [w, h] of [[1470, 830], [390, 700]].filter(([w]) => !task.phone || w < 600)) {
    await size(w, h);
    if (w < 600 && !task.phone) await page.cdp("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 1 });
    await open(post);
    await until(() => document.querySelector(".scene--film.is-live img").naturalWidth);
    const first = await page.evaluate((large) => {
      return { asked: performance.getEntriesByType("resource").map((r) => r.name).filter((n) => n.includes(large) && n.endsWith(".html")), frames: document.querySelectorAll("iframe").length };
    }, large);
    check(`${w}px the film waits for its start button`, !first.asked.length && !first.frames, first);
    // The first picture has the shape of its place, or its sides are cut off.
    const cut = await page.evaluate(() => { const i = document.querySelector(".scene--film img"), b = i.getBoundingClientRect(); return 1 - (b.width / b.height) / (i.naturalWidth / i.naturalHeight); });
    check(`${w}px the first picture is whole from side to side`, cut < 0.05, cut);
    check(`${w}px starts`, await start(), await state());
    let s = await reach(0);
    await middle(); s = await state();
    check(`${w}px picture and lines fit one screen`, s.tall > 300 && s.top + s.tall - s.lines <= s.high && s.wide <= 0, s);

    await walk(`${w}px ${w < 600 ? "a finger" : "the mouse"} on the picture`, steps, async () => { const { x, y } = await state(); await (w < 600 ? finger({ x, y }) : page.mouse.click(x, y, { label: "next step" })); });
    const inked = await words(), bad = inked.filter((t) => t.cut || t.off > 0.04);
    check(`${w}px every word is whole and in the middle of its plate`, inked.length > 20 && !bad.length, bad.length ? bad.slice(0, 6) : `${inked.length} words`);
    await page.click(".scene--film li:nth-child(1) button", { label: "back to the first step" });
    s = await reach(0);
    check(`${w}px goes back to the first step`, s.step === 0 && s.on === 0, s);
    let line = 1;
    await walk(`${w}px the lines`, steps, () => page.click(`.scene--film li:nth-child(${++line}) button`, { label: "next step" }));
    await page.click(`.scene--film li:nth-child(${steps - 1}) button`, { label: "one step back" });
    s = await reach(steps - 2);
    check(`${w}px one line back`, s.step === steps - 2 && s.on === steps - 2, s);
    await page.screenshot({ path: `${OUT}/${post}-${w}.png` });

    // Past the picture with the wheel or a finger that begins on it: the page moves, the step stays.
    if (!task.phone) {
      await middle(); await frames();
      const a = await state();
      if (w < 600) await finger({ x: a.x, y: a.y + 150 }, { x: a.x, y: a.y - 150 });
      else { await page.mouse.move(a.x, a.y); await page.mouse.wheel(0, 500, { label: "scroll past the film" }); }
      await until((y) => scrollY > y + 80, a.y0, 4000);
      const b = await state();
      check(`${w}px the page scrolls past it`, b.y0 > a.y0 + 80 && b.step === a.step, [a.y0, b.y0, a.step, b.step]);
    }
    const drawn = await page.evaluate(async () => {
      const inside = document.querySelector(".scene--film iframe").contentWindow, gl = inside.WebGL2RenderingContext.prototype, draw = gl.drawElements;
      let n = 0; gl.drawElements = function (...a) { n++; return draw.apply(this, a); };
      const count = async () => { await new Promise((r) => setTimeout(r, 1500)); n = 0; inside.film.next(); await new Promise((r) => setTimeout(r, 2500)); return n; };
      document.querySelector(".scene__stage").scrollIntoView({ block: "center", behavior: "instant" }); inside.film.start(); const seen = await count();
      scrollTo({ top: document.documentElement.scrollHeight, behavior: "instant" }); const away = await count();
      gl.drawElements = draw; return { seen, away };
    });
    check(`${w}px draws only while it is on the screen`, drawn.seen > 0 && drawn.away === 0, drawn);
  }
  if (!task.phone) { await page.cdp("Emulation.setTouchEmulationEnabled", { enabled: false }); await size(1470, 830); }

  for (const motion of ["", "reduce"]) {
    await page.cdp("Emulation.setEmulatedMedia", { features: motion ? [{ name: "prefers-reduced-motion", value: motion }] : [] });
    await open(post); await until(() => document.querySelector(".scene--film.is-live"));
    await page.evaluate(() => document.querySelector("[data-start]").focus());
    await page.keyboard.press("Enter"); await until(() => document.querySelector(".scene--film .is-started")); await reach(0);
    await walk(`the keyboard${motion && ", with less motion,"}`, steps, () => page.keyboard.press("ArrowRight"));
    await page.keyboard.press("ArrowLeft");
    const s = await reach(steps - 2);
    check(`the keyboard${motion && ", with less motion,"} goes back`, s.step === steps - 2, s);
  }
  await page.cdp("Emulation.setEmulatedMedia", { features: [] });

  const plain = async (name) => {
    await open(post);
    await until(() => !document.querySelector(".scene--film.is-live"));
    const p = await page.evaluate(() => {
      const root = document.querySelector(".scene--film"), h = (e) => e.getBoundingClientRect().height;
      return { live: root.classList.contains("is-live"), texts: [...root.querySelectorAll("li")].filter((e) => h(e) > 20).length, bar: root.querySelectorAll("li button").length + h(root.querySelector(".scene__stage")) };
    });
    check(`${name}: the texts of all steps, no dead buttons`, !p.live && p.texts === steps && !p.bar, p);
    await page.screenshot({ path: `${OUT}/${post}-${name.replace(/ /g, "-")}.png` });
  };
  await page.cdp("Emulation.setScriptExecutionDisabled", { value: true });
  try { await plain("no script"); } finally { await page.cdp("Emulation.setScriptExecutionDisabled", { value: false }); }
  // Last, because the page keeps this script.
  await page.cdp("Page.addScriptToEvaluateOnNewDocument", { source: "const get = HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext = function (kind, ...a) { return kind === 'webgl2' ? null : get.call(this, kind, ...a); };" });
  await plain("no WebGL2");
}

await page.cdp("Emulation.clearDeviceMetricsOverride", {});
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
