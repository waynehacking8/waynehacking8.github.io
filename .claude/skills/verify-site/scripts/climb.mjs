// Opening of the FDE textbook: the drawn climb follows the scroll position, plays by itself, can be
// skipped, and gives way to a still and a plain chapter list without motion or without JavaScript.
// Run through drive.sh (it fills __BASE__ and __OUT__).
// Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__";
const OUT = "__OUT__";
const POST = "/blog/forward-deployed-engineering/";

const page = task.page("p1");
const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail: typeof detail === "string" ? detail : JSON.stringify(detail) });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const size = (width, height) => page.cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
// Wait until the page answers yes; the check that follows reports what it saw if it never does.
const until = (fn, arg, timeout = 14000) => page.waitForFunction(fn, arg, { timeout }).catch(() => {});
const drawn = () => until(() => document.querySelector(".climb.is-drawn"));
const at = (path) => until((path) => location.pathname === path && !document.body.classList.contains("pb-is-navigating"), path);
const open = async (path) => { await page.goto(`${BASE}${path}?nc=${Date.now()}`, { timeout: 30000 }); };
const state = () => page.evaluate(() => {
  const root = document.querySelector(".climb"), stage = root.querySelector(".climb__stage").getBoundingClientRect();
  const vis = (e) => { const c = getComputedStyle(e), b = e.getBoundingClientRect(); return b.height > 0 && c.visibility !== "hidden" && +c.opacity > 0.5 && b.bottom > 0 && b.top < innerHeight; };
  return {
    live: root.classList.contains("is-live"), drawn: root.classList.contains("is-drawn"), playing: root.classList.contains("is-playing"),
    y: Math.round(scrollY), end: root.offsetTop + root.offsetHeight, stage: Math.round(stage.top),
    lines: [...root.querySelectorAll(".climb__lines > li")].map((li, i) => vis(li.querySelector(".climb__say")) ? i : -1).filter((i) => i >= 0),
    still: vis(root.querySelector(".climb__still")), wide: document.documentElement.scrollWidth - innerWidth,
  };
});

for (const [w, h] of [[1470, 830], [390, 800]]) {
  await size(w, h);
  await open(POST);
  await drawn();
  // Before the first drawn frame nothing has a place yet, so walker and flags must be invisible by themselves.
  const early = await page.evaluate(() => [...document.querySelectorAll(".climb__walker, .climb__flag")].map((e) => {
    const set = e.style.opacity; e.style.opacity = ""; const o = getComputedStyle(e).opacity; e.style.opacity = set; return o;
  }));
  check(`${w}px walker and flags hidden until placed`, early.length === 7 && early.every((o) => o === "0"), early);
  let s = await state();
  check(`${w}px drawn, from the top edge`, s.live && s.drawn && s.stage === 0 && !s.still && s.wide <= 0, s);
  for (let i = 0; i < 7; i++) {
    await page.evaluate((i) => document.querySelectorAll(".climb__steps button")[i].click(), i);
    await until((i) => {
      // a line that is off keeps its last opacity, so ask only the ones that are on
      const on = [...document.querySelectorAll(".climb__lines > li")].map((li, k) => li.classList.contains("is-on") ? k : -1).filter((k) => k >= 0);
      return on.length === 1 && on[0] === i && +document.querySelectorAll(".climb__lines > li")[i].style.getPropertyValue("--more") > 0.95;
    }, i);
    s = await state();
    check(`${w}px step ${i} shows its line alone`, s.lines.length === 1 && s.lines[0] === i, s.lines);
  }
}

await size(1470, 830);
await open(POST);
await drawn();
await page.click("[data-play]", { label: "start auto-play" });
await until(() => scrollY > 100);
let s = await state();
check("auto-play moves the page", s.playing && s.y > 100, s);
await page.click("[data-play]", { label: "pause auto-play" });
await wait(500);
const y = (await state()).y;
await wait(800);
s = await state();
check("pause holds it", !s.playing && Math.abs(s.y - y) < 3, `${y} ${s.y}`);
await page.evaluate(() => { document.querySelector("[data-play]").focus(); });
await page.keyboard.press("Enter");
await until(() => document.querySelector(".climb").classList.contains("is-playing"));
await wait(500);
const started = await state();
await page.keyboard.press("Enter");
await wait(500);
const held = await state();
await wait(800);
s = await state();
check("the keyboard starts and pauses it", started.playing && !held.playing && !s.playing && Math.abs(s.y - held.y) < 3, `${started.playing} ${held.playing} ${held.y} ${s.y}`);
await page.click("[data-skip]", { label: "skip to the text" });
await wait(800);
s = await state();
check("skip lands on the text", Math.abs(s.y - s.end) < 5, s);

// Soft navigation: to the list, back through the card, and a chapter from the map.
await page.evaluate(() => { window.__kept = true; document.querySelector(".pb-back--end").click(); });
await at("/blog/");
await page.evaluate((post) => document.querySelector(`a.pb-post-card[href$="${post.split("/").filter(Boolean).pop()}/"]`).click(), POST);
await at(POST);
await drawn();
s = await state();
check("soft navigation draws the climb again", s.live && s.drawn && s.stage === 0 && s.y === 0 && await page.evaluate(() => window.__kept), s);
await page.evaluate(() => document.querySelector(".climb__flag--1").click());
await at("/blog/fde/1-prioritize/");
const next = await page.evaluate(() => ({ path: location.pathname, climb: !!document.querySelector(".climb"), title: document.querySelector("h1").textContent.trim() }));
check("a flag opens its chapter", next.path === "/blog/fde/1-prioritize/" && !next.climb, next);

// Less motion, and no JavaScript: the still and the plain list.
const plain = async (name) => {
  await open(POST);
  await wait(500);
  const p = await page.evaluate(() => {
    const root = document.querySelector(".climb"), h = (q) => root.querySelector(q).getBoundingClientRect().height;
    return { live: root.classList.contains("is-live"), still: h(".climb__still"), canvas: h("canvas"), controls: h(".climb__controls"),
      links: [...root.querySelectorAll(".climb__lines a")].filter((a) => a.getBoundingClientRect().height > 0).length, tall: root.offsetHeight / innerHeight };
  });
  check(`${name}: still and six chapter links`, !p.live && p.still > 200 && !p.canvas && !p.controls && p.links === 6 && p.tall < 3, p);
  await page.screenshot({ path: `${OUT}/climb-${name.replace(/ /g, "-")}.png` });
};
await page.cdp("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
await plain("less motion");
await page.cdp("Emulation.setEmulatedMedia", { features: [] });
await page.cdp("Emulation.setScriptExecutionDisabled", { value: true });
try { await plain("no script"); } finally { await page.cdp("Emulation.setScriptExecutionDisabled", { value: false }); }

await page.cdp("Emulation.clearDeviceMetricsOverride", {});
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
