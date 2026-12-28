// Pictures to try (scene--try): each state a reader can set gives the numbers the post states, at every width.
// Run through drive.sh (it fills __BASE__ and __OUT__).
// Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__";
const OUT = "__OUT__";

const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail: typeof detail === "string" ? detail : JSON.stringify(detail) });

// `states` are what the reader sets, the numbers that follow, and whether the goal is then met. `plain` stands in the text without JavaScript.
const TRIES = [
  { post: "fde/6-field-practice", hero: "pilot", plain: ["11 of 12 weeks", "7 weeks earlier"], states: [
    [{ wait: 11, length: 12 }, ["1 week", "92%", "week 4"]],
    [{ wait: 5, length: 12 }, ["7 weeks", "42%", "week 4"]],
    [{ wait: 4, length: 12 }, ["8 weeks", "33%", "week 4"], true],
    [{ wait: 12, length: 8 }, ["0 weeks", "100%", "week 3"]],
    [{ wait: 0, length: 8 }, ["8 weeks", "0%", "week 3"], true],
  ] },
  { post: "manager-agent-attention", hero: "returns", plain: ["190 minutes", "39%"], states: [
    [{ seconds: 0, speed: 200 }, ["264 min", "229 min", "0%"]], [{ seconds: 5, speed: 200 }, ["278 min", "229 min", "30%"]], [{ seconds: 15, speed: 200 }, ["307 min", "229 min", "56%"], true], [{ seconds: 30, speed: 200 }, ["351 min", "229 min", "72%"], true], [{ seconds: 60, speed: 200 }, ["438 min", "229 min", "83%"], true],
    [{ seconds: 0, speed: 300 }, ["176 min", "153 min", "0%"]], [{ seconds: 5, speed: 300 }, ["190 min", "153 min", "39%"]], [{ seconds: 15, speed: 300 }, ["219 min", "153 min", "65%"], true], [{ seconds: 30, speed: 300 }, ["263 min", "153 min", "79%"], true], [{ seconds: 60, speed: 300 }, ["350 min", "153 min", "88%"], true],
    [{ seconds: 0, speed: 500 }, ["105 min", "92 min", "0%"]], [{ seconds: 5, speed: 500 }, ["120 min", "92 min", "51%"], true], [{ seconds: 15, speed: 500 }, ["149 min", "92 min", "76%"], true], [{ seconds: 30, speed: 500 }, ["192 min", "92 min", "86%"], true], [{ seconds: 60, speed: 500 }, ["279 min", "92 min", "93%"], true]] },
  { post: "learn-cuda-matmul", hero: "tilesize", plain: ["8,192", "1,024"], states: [
    [{ tile: 1 }, ["8,192", "2 of 128"]], [{ tile: 4 }, ["2,048", "32 of 128"]], [{ tile: 8 }, ["1,024", "128 of 128"], true], [{ tile: 16 }, ["512", "512 of 128"]]] },
  { post: "learn-cuda-matmul", scene: "segments", plain: ["4 segments", "8 segments"], states: [
    [{ stride: 1, start: 0 }, ["4", "128", "100%"]], [{ start: 1 }, ["5", "160", "80%"], true], [{ stride: 2, start: 0 }, ["8", "256", "50%"]], [{ stride: 3 }, ["12", "384", "33.3%"]], [{ start: 7 }, ["13", "416", "30.8%"]], [{ stride: 8, start: 0 }, ["32", "1024", "12.5%"]]] },
  { post: "learn-cuda-matmul", scene: "banks", plain: ["8 turns", "12.5%", "no extra memory"], states: [
    [{ pad: 0, swizzle: 0 }, ["8", "4 of 32", "none"]], [{ pad: 16 }, ["1", "32 of 32", "12.5%"]], [{ pad: 32 }, ["2", "16 of 32", "25%"]], [{ pad: 48 }, ["1", "32 of 32", "37.5%"]], [{ pad: 64 }, ["4", "8 of 32", "50%"]],
    [{ swizzle: 1 }, ["1", "32 of 32", "none"], true], ...[1, 2, 3, 4, 5, 6, 7].map((column) => [{ column }, ["1", "32 of 32", "none"], true])] },
  { post: "learn-cuda-matmul", scene: "pipeline", plain: ["take 8", "take 4"], states: [
    [{ load: 4, compute: 4, buffers: 1 }, ["8", "50%", "1 piece"]], [{ buffers: 2 }, ["4", "100%", "2 pieces"], true], [{ load: 6, compute: 3 }, ["6", "50%", "2 pieces"]], [{ buffers: 1 }, ["9", "33%", "1 piece"]]] },
];

const page = task.page("p1");
await page.cdp("Emulation.setFocusEmulationEnabled", { enabled: true });
for (const { post, hero, scene = hero, plain, states } of TRIES) {
  const at = `[data-scene*="/scene-${scene}.js"]`;
  for (const [width, height] of [[1470, 830], [768, 1024], [390, 664]]) {
    await page.cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
    await page.goto(`${BASE}/blog/${post}/?nc=${Date.now()}`, { timeout: 90000 });
    await page.evaluate((at) => document.querySelector(at).scrollIntoView(), at);
    await page.waitForFunction((at) => document.querySelector(at).trial, at, { timeout: 30000 }).catch(() => {});
    const seen = await page.evaluate(async ([at, states]) => {
      await document.fonts.ready;
      const root = document.querySelector(at), wrong = [], spill = new Set(), heights = new Set();
      if (!root.trial) return { wrong: ["the picture never started"] };
      for (const [change, read, done = false] of states) {
        root.trial.set(change);
        await document.fonts.ready;  // a weight that is used for the first time loads only now
        const got = [...root.querySelectorAll("dd")].map((d) => d.textContent), met = root.querySelector(".try__goal").classList.contains("is-done");
        if (String(got) !== String(read) || met !== done) wrong.push(`${JSON.stringify(change)}: ${got.join(" | ")}${met ? ", goal met" : ""}`);
        const edge = root.getBoundingClientRect();
        heights.add(edge.height);
        for (const e of root.querySelectorAll("*")) {
          const b = e.getBoundingClientRect();
          if (b.width && (b.left < edge.left - 1 || b.right > edge.right + 1)) spill.add(`${e.className || e.tagName}`);
          if (e.scrollWidth > e.clientWidth + 1 && e.clientWidth && getComputedStyle(e).display !== "inline") spill.add(`cut: ${e.textContent.trim().slice(0, 20)}`);
        }
      }
      const fonts = [...root.querySelectorAll("*")].filter((e) => [...e.childNodes].some((n) => n.nodeType === 3 && n.data.trim()) && e.getClientRects().length)
        .map((e) => getComputedStyle(e).fontFamily.split(",").map((f) => f.replace(/"/g, "").trim()).find((f) => f !== "PB Digits")).filter((f) => !["Mulish", "Marcellus"].includes(f));
      return { wrong, spill: [...spill], heights: [...heights], fonts: [...new Set(fonts)], wide: document.documentElement.scrollWidth - innerWidth };
    }, [at, states]);
    const name = `${scene} at ${width}`;
    check(`${name}: every state gives its numbers`, !seen.wrong.length, seen.wrong);
    check(`${name}: nothing leaves the picture`, seen.spill && !seen.spill.length && seen.wide <= 0, [seen.spill, seen.wide]);
    check(`${name}: the page below stays in place`, seen.heights && Math.max(...seen.heights) - Math.min(...seen.heights) < 1, seen.heights);
    check(`${name}: fonts of the site`, seen.fonts && !seen.fonts.length, seen.fonts);
    await page.screenshot({ path: `${OUT}/try-${scene}-${width}.png` }).catch(() => {});
    if (width !== 1470) continue;
    const moved = await page.evaluate((at) => {
      const root = document.querySelector(at), read = () => root.querySelector(".scene__stage").innerHTML + root.querySelector(".try__say").textContent, dead = [];
      for (const i of root.querySelectorAll("input")) { const before = read(); i.value = i.value === i.max ? i.min : i.max; i.dispatchEvent(new Event("input", { bubbles: true })); if (read() === before) dead.push(i.name); }
      for (const b of root.querySelectorAll("button[aria-pressed=false]")) { b.click(); if (b.getAttribute("aria-pressed") !== "true") dead.push(b.textContent); }
      return dead;
    }, at);
    check(`${scene}: every control changes the picture`, !moved.length, moved);
  }
  await page.cdp("Emulation.setScriptExecutionDisabled", { value: true });
  await page.goto(`${BASE}/blog/${post}/?nc=${Date.now()}`, { timeout: 90000 });
  await page.cdp("Emulation.setScriptExecutionDisabled", { value: false });
  const said = await page.evaluate((at) => document.querySelector(at).innerText, at);
  check(`${scene}: without JavaScript its text says the same`, plain.every((w) => said.includes(w)) && !said.includes("Try it"), said.slice(0, 200));
}
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
