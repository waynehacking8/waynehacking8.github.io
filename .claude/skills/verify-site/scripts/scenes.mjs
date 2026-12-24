// Opening pictures of the posts: every step has one text and its own picture, fits one screen, and says the post's numbers.
// Run through drive.sh (it fills __BASE__ and __OUT__).
// Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__";
const OUT = "__OUT__";

const page = task.page("p1");
const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail: typeof detail === "string" ? detail : JSON.stringify(detail) });
const size = (width, height) => page.cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
const until = (fn, arg, timeout = 9000) => page.waitForFunction(fn, arg, { timeout }).catch(() => {});
const motion = (value) => page.cdp("Emulation.setEmulatedMedia", { features: value ? [{ name: "prefers-reduced-motion", value }] : [] });
// A page that was swapped a moment ago may miss its first capture.
const shot = (name) => page.screenshot({ path: `${OUT}/${name}.png` }).catch(() => page.screenshot({ path: `${OUT}/${name}.png` }));
const open = (post) => page.goto(`${BASE}/blog/${post}/?nc=${Date.now()}`, { timeout: 30000 });
const drawn = () => until(() => document.querySelector(".scene.is-live svg")?.childElementCount > 1);
const settled = () => page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(done)))));
const next = async () => { await page.evaluate(() => document.querySelector(".scene [data-next]").click()); await settled(); };
const state = () => page.evaluate(() => {
  const root = document.querySelector(".scene"), svg = root.querySelector("svg"), box = svg.getBoundingClientRect(), steps = root.querySelector(".scene__steps").getBoundingClientRect();
  const words = [...svg.querySelectorAll("text")].filter((t) => t.textContent).map((t) => ({ words: t.textContent, b: t.getBoundingClientRect() }));
  const over = [];
  words.forEach((p, i) => words.slice(i + 1).forEach((q) => {
    if (Math.min(p.b.right, q.b.right) - Math.max(p.b.left, q.b.left) > 2 && Math.min(p.b.bottom, q.b.bottom) - Math.max(p.b.top, q.b.top) > 5) over.push(`${p.words} / ${q.words}`);
  }));
  return { on: [...root.querySelectorAll("li")].flatMap((li, i) => li.getBoundingClientRect().height > 0 ? [i] : []), count: root.querySelector("output").value,
    picture: svg.innerHTML, words: words.map((w) => w.words).join(" | "), over, out: words.filter(({ b }) => b.left < 0 || b.right > innerWidth).map((w) => w.words),
    drawing: Math.round(box.height), steps: Math.round(steps.top + scrollY), foot: Math.round(steps.bottom - box.top), wide: document.documentElement.scrollWidth - innerWidth };
});
const slide = async (value) => { await page.evaluate((v) => { const i = document.querySelector(".scene input"); i.value = v; i.dispatchEvent(new Event("input", { bubbles: true })); }, value); await settled(); };
// Pulls a part of the picture by so many pixels, the way a hand does.
const pull = async (part, dx, dy) => {
  const [x, y] = await page.evaluate((part) => {
    document.querySelector(".scene svg").scrollIntoView({ block: "center" });
    const b = document.querySelector(`.scene [data-drag="${part}"] circle:not(.reach)`).getBoundingClientRect(); return [b.x + b.width / 2, b.y + b.height / 2];
  }, part);
  await page.mouse.move(x, y); await page.mouse.down(); await page.mouse.move(x + dx / 2, y + dy / 2); await page.mouse.move(x + dx, y + dy); await page.mouse.up(); await settled();
};

// What each step has to say, and what the reader's own hand does. `has` is one list of words for each step.
const SCENES = [
  { post: "poteto-seven-layers", steps: 10, async own() {
    await page.evaluate(() => document.querySelector(".scene svg").scrollIntoView()); await page.click(".scene .name[data-step='4']", { label: "open the fourth layer" }); await settled();
    const s = await state(); check("poteto: a click on a layer opens it", s.count === "5 of 10" && s.on[0] === 4, s.count);
  } },
  { post: "nccl-nvlink-bandwidth", steps: 5, has: [["launch 23.1 μs", "One all-reduce: 23.1 μs"], ["One all-reduce: 23.1 μs", "nothing saved"], ["One all-reduce: 13.7 μs", "was 23.1 μs"], ["launch 23.1 μs", "data 45.8 μs"], ["data 1.47 ms", "was 2.96 ms"]], async own() {
    const said = await page.evaluate(() => document.querySelector(".scene ol").textContent);
    check("nccl: 160 launches a token", said.includes(`${(160 * 23.1 / 1000).toFixed(2)} ms`) && said.includes(`${(160 * 13.7 / 1000).toFixed(2)} ms`), "3.70 and 2.19 ms");
    await slide(24); const s = await state(); check("nccl: the size moves the text", s.on[0] === 3, s.count);
  } },
  { post: "agentic-kv-cache-on-ssd", steps: 3, has: [["for 5 min", "$12,000", "about $59,000"], ["for 31 min", "$76,000"], ["for a day", "$3.5 million"]], async own() {
    const late = async () => ((await state()).words.match(/7\.7 s/g) || []).length;
    const seen = [await late()]; await next(); seen.push(await late()); await next(); seen.push(await late());
    check("kv: 3, 2 and 0 sessions come back too late", String(seen) === "3,2,0", seen);
    await pull("end", -90, -45); const s = await state(); check("kv: pulling the belt end shortens it", !s.words.includes("for a day") && await late() > 0, s.words);
  } },
  { post: "rag-groundedness-guardrail", steps: 5, has: [["96 made up", "104 sound"], ["70 made up", "97 sound"], ["53 made up", "89 sound"], ["41 made up", "73 sound"], ["29 made up", "61 sound"]], async own() {
    await page.click(".scene .sieve[data-gate='1'] .reach", { label: "switch on the second gate" }); await settled();
    const s = await state(); check("rag: a gate can be switched on alone", s.words.includes("39 made up, 14 sound"), s.words);
  } },
  { post: "notes-federated-learning-dp", steps: 5, has: [["Settles on"], ["Settles beside"], ["Settles on"], ["Settles beside"], ["Settles beside"]], async own() {
    const goal = () => page.evaluate(() => document.querySelector(".scene .goal").getAttribute("d")), before = await goal();
    await pull("3", 60, 60); check("fedavg: pulling a client moves the best point", await goal() !== before, before);
  } },
  { post: "mflashkv-ssd-sparse-kv", steps: 5, has: [["GPU waits 600 µs"], ["guess ℓ", "Waits for a second pick and fix reads"], ["GPU never waits", "window 812 µs"], ["polls", "GPU waits 600 µs"], ["GPU waits 288 µs"]], async own() {
    await slide(1100); let s = await state(); check("mflashkv: a long read shows as waiting", s.words.includes("GPU waits 1100 µs"), s.words);
    await page.click(".scene [data-lead='2']", { label: "pick two layers early" }); await settled(); s = await state(); check("mflashkv: two layers early hides one layer of it", s.words.includes("GPU waits 288 µs") && s.on[0] === 4, s.words);
    await pull("read", -200, 0); s = await state(); check("mflashkv: pulling the read shorter ends the wait", s.words.includes("GPU never waits") && s.on[0] === 2, s.words);
  } },
  { post: "inkling-975b-architecture", steps: 5, has: [["Seen through a global layer", "work: 100%"], ["Seen after 4 local layers", "work: 10%"], ["Out of sight", "work: 10%"], ["Seen through a global layer", "work: 25%"], ["work: 17.5%"]], async own() {
    await next(); await next();
    await page.click(".scene [data-layer='2']", { label: "make one layer global" }); await settled();
    let s = await state(); check("inkling: one global layer brings the fact back", s.words.includes("Seen through a global layer") && s.words.includes("work: 25%"), s.words);
    await page.click(".scene [data-layer='2']", { label: "make it local again" }); await settled();
    await pull("fact", 150, 0); s = await state(); check("inkling: pulling the fact closer brings it into reach", /Seen after [1-6] local layers/.test(s.words), s.words);
  } },
];

// Less motion shows the end picture of each step at once, so every step can be read without waiting.
await motion("reduce");
for (const { post, steps, has, own } of SCENES) {
  const name = post.split("-")[0];
  await size(1470, 830);
  await open(post);
  await drawn();
  for (const [w, h] of [[1470, 830], [1024, 700], [390, 664]]) {
    await size(w, h);
    const seen = [];
    for (let i = 0; i < steps; i++) {
      await settled();
      seen.push(await state());
      if (i === Math.min(4, steps - 2)) { await page.evaluate(() => document.querySelector(".scene").scrollIntoView()); await shot(`${name}-${w}`); }
      await next();  // the last one starts again
    }
    const at = `${name} ${w}px`;
    check(`${at}: one text a step`, seen.every((s, i) => s.on.length === 1 && s.on[0] === i && s.count === `${i + 1} of ${steps}`), seen.map((s) => s.count));
    check(`${at}: every step has its own picture`, new Set(seen.map((s) => s.picture)).size === steps, `${new Set(seen.map((s) => s.picture)).size} of ${steps}`);
    check(`${at}: the buttons stay in place`, new Set(seen.map((s) => s.steps)).size === 1, seen.map((s) => s.steps));
    check(`${at}: drawing, text and buttons fit one screen`, seen.every((s) => s.drawing > 200 && s.foot <= h), seen.map((s) => [s.drawing, s.foot]));
    check(`${at}: nothing runs off the page or over other words`, seen.every((s) => s.wide <= 0 && !s.out.length && !s.over.length), seen.map((s) => [s.wide, s.out, s.over]));
    if (has && w === 1470) check(`${name}: every step says the post's numbers`, has.every((words, i) => words.every((x) => seen[i].words.includes(x))), seen.map((s) => s.words));
  }
  await size(1470, 830);
  await own();
}

// With motion a step plays.
await motion("");
for (const { post } of SCENES) {
  await open(post);
  await drawn();
  await page.evaluate(() => {
    window.__frames = new Set(); const svg = document.querySelector(".scene svg");
    new MutationObserver(() => window.__frames.add(svg.innerHTML)).observe(svg, { childList: true, subtree: true, attributes: true, characterData: true });
    document.querySelector(".scene [data-next]").click();
  });
  await until(() => window.__frames.size > 20);
  const frames = await page.evaluate(() => window.__frames.size);
  check(`${post.split("-")[0]}: a step plays`, frames > 20, `${frames} pictures`);
}

// The arrow keys belong to the picture only while the focus is in it.
const count = async () => (await state()).count;
await page.evaluate(() => document.querySelector(".scene [data-next]").focus());
await page.keyboard.press("ArrowRight");
const inside = await count();
await page.evaluate(() => document.activeElement.blur());
await page.keyboard.press("ArrowRight");
const outside = await count();
check("arrow keys work inside the picture only", inside === "3 of 5" && outside === "3 of 5", `${inside}, ${outside}`);

// Soft navigation: to the list and back through the card.
const post = SCENES[4].post, at = (path) => until((path) => location.pathname === path && !document.body.classList.contains("pb-is-navigating"), path);
await page.evaluate(() => { window.__kept = true; document.querySelector(".pb-back--end").click(); });
await at("/blog/");
await page.evaluate((post) => document.querySelector(`a.pb-post-card[href$="${post}/"]`).click(), post);
await at(`/blog/${post}/`);
await drawn();
const again = await state();
check("soft navigation draws it again", again.count === "1 of 5" && again.drawing > 200 && await page.evaluate(() => window.__kept), again.count);

// Without JavaScript the texts are a plain list.
await page.cdp("Emulation.setScriptExecutionDisabled", { value: true });
try {
  for (const { post, steps } of SCENES) {
    await open(post);
    const p = await page.evaluate(() => {
      const root = document.querySelector(".scene"), h = (e) => e.getBoundingClientRect().height;
      return { texts: [...root.querySelectorAll("li")].filter((e) => h(e) > 20).length, stage: h(root.querySelector(".scene__stage")), buttons: h(root.querySelector(".scene__steps")) };
    });
    check(`${post.split("-")[0]}, no script: ${steps} texts, no empty drawing`, p.texts === steps && !p.stage && !p.buttons, p);
  }
  await shot("scenes-no-script");
} finally { await page.cdp("Emulation.setScriptExecutionDisabled", { value: false }); }

await page.cdp("Emulation.clearDeviceMetricsOverride", {});
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
