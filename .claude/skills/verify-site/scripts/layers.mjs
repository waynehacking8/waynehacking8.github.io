// Opening picture of the poteto post: eight plates, one opens at each step and plays its own scene once.
// Run through drive.sh (it fills __BASE__ and __OUT__).
// Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__";
const OUT = "__OUT__";
const POST = "/blog/poteto-seven-layers/";

const page = task.page("p1");
const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail: typeof detail === "string" ? detail : JSON.stringify(detail) });
const size = (width, height) => page.cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
const until = (fn, arg, timeout = 9000) => page.waitForFunction(fn, arg, { timeout }).catch(() => {});
const drawn = () => until(() => document.querySelectorAll(".layers .layer").length === 8);
const open = async () => { await page.goto(`${BASE}${POST}?nc=${Date.now()}`, { timeout: 30000 }); };
const motion = (value) => page.cdp("Emulation.setEmulatedMedia", { features: value ? [{ name: "prefers-reduced-motion", value }] : [] });
const state = () => page.evaluate(() => {
  const root = document.querySelector(".layers"), svg = root.querySelector("svg"), box = svg.getBoundingClientRect();
  const on = [...root.querySelectorAll("li")].map((li, i) => li.getBoundingClientRect().height > 0 ? i : -1).filter((i) => i >= 0);
  const scenes = [...root.querySelectorAll(".layer > g, svg > g:not(.layer)")].filter((g) => g.innerHTML);
  // Words of the drawing must stay inside the page at every step.
  const out = [...svg.querySelectorAll("text")].filter((t) => { const b = t.getBoundingClientRect(); return b.left < 0 || b.right > innerWidth; }).map((t) => t.textContent);
  return { on, count: root.querySelector("output").value, scenes: scenes.length, picture: scenes.map((g) => g.innerHTML).join(""), out,
    drawing: Math.round(box.height), steps: Math.round(root.querySelector(".layers__steps").getBoundingClientRect().top + scrollY),
    foot: Math.round(root.querySelector(".layers__steps").getBoundingClientRect().bottom - box.top), wide: document.documentElement.scrollWidth - innerWidth };
});
// A page that was swapped a moment ago may miss its first capture.
const shot = (name) => page.screenshot({ path: `${OUT}/${name}.png` }).catch(() => page.screenshot({ path: `${OUT}/${name}.png` }));
const brief = ({ picture, ...rest }) => rest;

// Less motion shows the end picture of each step at once, so every step can be read without waiting.
await motion("reduce");
for (const [w, h] of [[1470, 830], [1024, 700], [390, 664]]) {
  await size(w, h);
  await open();
  await drawn();
  const seen = [], pictures = new Set();
  for (let i = 0; i < 10; i++) {
    if (i) await page.evaluate(() => document.querySelector(".layers [data-next]").click());
    await until((i) => i === 0 || [...document.querySelectorAll(".layers .layer > g, .layers svg > g:not(.layer)")].some((g) => g.innerHTML), i);
    const s = await state();
    seen.push(brief(s));
    if (i) pictures.add(s.picture);
    if (i === 4) await shot(`layers-${w}`);
  }
  check(`${w}px ten steps, one text and one scene at a time`, seen.every((s, i) => s.on.length === 1 && s.on[0] === i && s.count === `${i + 1} of 10` && s.scenes === (i ? 1 : 0)), seen);
  check(`${w}px every step has its own picture`, pictures.size === 9, `${pictures.size} of 9`);
  check(`${w}px the buttons stay in place`, new Set(seen.map((s) => s.steps)).size === 1, seen.map((s) => s.steps));
  check(`${w}px drawing, text and buttons fit one screen`, seen.every((s) => s.drawing > 300 && s.foot <= h), seen.map((s) => [s.drawing, s.foot]));
  check(`${w}px nothing runs off the page`, seen.every((s) => s.wide <= 0 && !s.out.length), seen.map((s) => [s.wide, s.out]));
}

// With motion: the scene moves, ends, and a click on a plate opens it.
await motion("");
await size(1470, 830);
await open();
await drawn();
await page.evaluate(() => {
  const g = document.querySelectorAll(".layers .layer > g"); window.__frames = new Set();
  new MutationObserver(() => window.__frames.add([...g].map((e) => e.innerHTML).join(""))).observe(document.querySelector(".layers svg"), { childList: true, subtree: true });
});
await page.click(".layers [data-next]", { label: "open the first layer" });
await until(() => window.__frames.size > 20);
const frames = await page.evaluate(() => window.__frames.size);
check("a step plays", frames > 20, `${frames} pictures`);
await page.click(".layers .name[data-step='4']", { label: "open the fourth layer" });
await until(() => document.querySelector(".layers output").value === "5 of 10");
let s = await state();
check("a click on a layer opens it", s.count === "5 of 10" && s.on[0] === 4, brief(s));

// The arrow keys belong to the picture only while the focus is in it.
await page.evaluate(() => document.querySelector(".layers [data-next]").focus());
await page.keyboard.press("ArrowRight");
const inside = (await state()).count;
await page.evaluate(() => document.activeElement.blur());
await page.keyboard.press("ArrowRight");
const outside = (await state()).count;
check("arrow keys work inside the picture only", inside === "6 of 10" && outside === "6 of 10", `${inside}, ${outside}`);

// Soft navigation: to the list and back through the card.
const at = (path) => until((path) => location.pathname === path && !document.body.classList.contains("pb-is-navigating"), path);
await page.evaluate(() => { window.__kept = true; document.querySelector(".pb-back--end").click(); });
await at("/blog/");
await page.evaluate((post) => document.querySelector(`a.pb-post-card[href$="${post.split("/").filter(Boolean).pop()}/"]`).click(), POST);
await at(POST);
await drawn();
s = await state();
check("soft navigation draws it again", s.count === "1 of 10" && s.drawing > 300 && await page.evaluate(() => window.__kept), brief(s));

// Without JavaScript the ten texts are a plain list.
await page.cdp("Emulation.setScriptExecutionDisabled", { value: true });
try {
  await open();
  const p = await page.evaluate(() => {
    const root = document.querySelector(".layers"), h = (e) => e.getBoundingClientRect().height;
    return { texts: [...root.querySelectorAll("li")].filter((e) => h(e) > 20).length, stage: h(root.querySelector(".layers__stage")), buttons: h(root.querySelector(".layers__steps")) };
  });
  check("no script: ten texts, no empty drawing", p.texts === 10 && !p.stage && !p.buttons, p);
  await shot("layers-no-script");
} finally { await page.cdp("Emulation.setScriptExecutionDisabled", { value: false }); }

await page.cdp("Emulation.clearDeviceMetricsOverride", {});
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
