/* The opening picture of the foundations chapter: one receipt read by a model, passed by a second one, caught by code
   and settled by a person, then 100 receipts through 20 steps, and who does which step. LINES holds what the paper
   says and what the model wrote, both from the Cookbook's example. White: a receipt and its copy. Gold: a model.
   Green: code. Rust: wrong. `left` is 100 x 0.95^k after k steps by a model, the table of section 3.3. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", GOLD = "#f2b452", RUST = "#d98a62", GREEN = "#b7cb9d";
const LINES = [["LLS SPRT ×2", "28.28"], ["EC LINTR", "6.67"], ["SCRUBBER ×2", "6.24", "12.70"], ["FLOUR SACK", "9.58", "0.77"], ["SUBTOTAL", "50.77"], ["TAX", "4.19"], ["TOTAL", "54.96"]];
const SECONDS = [5, 8, 7.6, 8, 8.4, 11, 9], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, READ, SECOND, CODE, PERSON, RACE, SPLIT] = STARTS;
const NAME = 2.75, PRICE = 1.35, PAPER = -2.35, COPY = 2.35, BACK = -1.5, PITCH = 0.66, SUM = 4.75, OUT = 0.4;
const PATHS = [{ x: -3.1, code: () => false }, { x: 3.1, code: (i) => i % 4 !== 3 }], GRID = 0.44;
const PARTS = [{ x: -3.1, tone: GOLD, who: "a model", cards: ["read the photo", "is it travel?"] }, { x: 0, tone: GREEN, who: "code", cards: ["does it add up?", "over $50?", "handwritten X?"] }, { x: 3.1, tone: WHITE, who: "a person", cards: ["unclear cases", "a sample"] }];

const VIEWS = {
  wide: [[50, PAPER, 0, 0.95, 10.6], [50, 0, 0, 0.95, 11.4], [50, COPY, 0, 1.1, 12], [50, COPY, 0, 1.1, 12], [50, 0, 0, 0.85, 11.8], [50, 0, 0, 1.35, 12.6], [48, 0, 0, -0.3, 10.6]],
  tall: [[54, PAPER, 0, 0.8, 9.4], [54, 0, 0, 0.8, 10], [54, COPY, 0, 0.55, 10.6], [54, COPY, 0, 0.55, 10.6], [54, 0, 0, 0.5, 10.4], [54, 0, 0, 1.4, 12.2], [54, 0, 0, -0.3, 9.8]],
};

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 50], at: [PAPER, 0, 1], wide: 11 }),
    { cast: ["/assets/toys/rag-people.glb", "/assets/toys/routing.glb", "/assets/toys/routing-people.glb", "/assets/toys/sample-slips.glb", "/assets/toys/errors.glb"], reach: 10 });
  await document.fonts.load("600 20px Mulish");
  const card = (words, w, tone) => { const o = world.card(words, { w, d: 0.64, size: 0.33 }); o.paint({ tone }); return o; };
  const pair = (name, price) => ({ name: card(name, NAME, WHITE), price: card(price, PRICE, WHITE) });
  const paper = LINES.map(([name, price]) => pair(name, price)), copy = LINES.map(([name, price, wrote]) => pair(name, wrote ?? price));
  const passed = pair("subtotal + tax", "54.96"), caught = pair("items + tax", "52.61");
  const roles = PARTS.map(({ cards, tone }) => cards.map((words) => card(words, 2.9, tone)));
  const people = { employee: world.actor("reader", [PAPER, 0, BACK]), model: world.actor("judge", [COPY, 0, BACK]), other: world.actor("judge", [COPY, 0, BACK]), person: world.actor("accountant", [0, 0, BACK]) };
  const screen = world.put("code", [COPY, 0, BACK], { turn: Math.PI });
  const slips = world.many("slip", 200), lost = world.many("slip-wrong", 200), tiles = [world.many("base-model", 40), world.many("base-code", 40)];

  const place = (o, at, size = 1) => { o.visible = size > 0.01; o.position.set(...at); o.scale.setScalar(Math.max(size, 0.01)); };
  const lay = (row, x, y, z, k) => { place(row.name, [x - PRICE / 2 * k, y, z], k); place(row.price, [x + NAME / 2 * k, y, z], k); };
  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), during = (t, from, to, soft = 0.5) => ramp(t, from, soft) * (1 - ramp(t, to - soft, soft)), hop = (t, from) => Math.sin(ramp(t, from, 0.9) * Math.PI) * 0.22;
  const left = (k) => Math.round(100 * 0.95 ** k), order = Array.from({ length: 100 }, (_, i) => i);
  for (let i = 99, seed = 7; i > 0; i--) { seed = seed * 48271 % 2147483647; const j = seed % (i + 1); [order[i], order[j]] = [order[j], order[i]]; }

  function draw(t) {
    const tall = root.clientWidth <= 700, views = VIEWS[tall ? "tall" : "wide"];
    const [up, x, y, z, wide] = track(t, views.flatMap((v, i) => (i === 0 ? [[0, v]] : STARTS[i] >= RACE ? [[STARTS[i] + OUT, views[i - 1]], [STARTS[i] + OUT + 0.01, v]] : [[STARTS[i], views[i - 1]], [STARTS[i] + 1.2, v]])));
    world.look({ from: [0, up], at: [x, y, z], wide: !tall && toy.clientWidth <= 700 ? wide * 1.08 : wide });

    // The paper on the left, and the model's copy of it on the right, line by line. The second model and the code get only the copy.
    const gone = 1 - ramp(t, RACE, OUT), shown = gone * (1 - ramp(t, SECOND, 0.5) + ramp(t, PERSON, 0.6));
    LINES.forEach(([, , wrote], i) => {
      const line = i * PITCH - 1.95, z = 1.6 + line * gone, k = ramp(t, 0.3 + i * 0.12, 0.5) * shown, from = READ + 1.2 + i * 0.7, f = ramp(t, from, 0.8), found = ramp(t, PERSON + 2.4 + (i - 2) * 1.1, 0.5);
      const looks = wrote ? hop(t, PERSON + 2.4 + (i - 2) * 1.1) : 0, lifts = (i >= 4 ? hop(t, SECOND + 2 + (i - 4) * 0.6) : 0) + (i < 4 ? hop(t, CODE + 1.8 + i * 0.4) : i === 5 ? hop(t, CODE + 3.4) : 0) + looks;
      lay(paper[i], PAPER, (1 - ramp(t, 0.3 + i * 0.12, 0.5)) * 0.6 + looks, 1.6 + line * shown, k);
      place(copy[i].name, [COPY - PRICE / 2 * gone, lifts, z], ramp(t, from, 0.4) * gone);
      place(copy[i].price, [track(t, [[from, PAPER], [from + 0.8, COPY]]) + NAME / 2 * gone, Math.sin(f * Math.PI) * 0.9 + 0.14 * (1 - f) + lifts, z], t < from ? 0 : gone);
      const clash = i === 6 ? ramp(t, CODE + 5, 0.4) * (1 - ramp(t, PERSON, 0.4)) : 0;
      copy[i].price.paint({ tone: WHITE, fill: RUST, over: wrote ? found : clash });
    });
    lay(passed, COPY, 0, SUM, ramp(t, SECOND + 3.8, 0.4) * (1 - ramp(t, CODE, 0.4))); passed.price.paint({ tone: WHITE });
    lay(caught, COPY, 0, SUM, ramp(t, CODE + 4.2, 0.4) * (1 - ramp(t, PERSON, 0.4))); caught.price.paint({ tone: WHITE, fill: RUST, over: ramp(t, CODE + 5, 0.4) });

    const size = (o, full, k, at) => { o.visible = k > 0.01; o.scale.setScalar(Math.max(0.01, full * k)); if (at) o.position.set(...at); }, last = ramp(t, SPLIT + OUT, 0.5), split = t >= RACE + OUT;
    size(people.employee, 2, during(t, -1, READ + OUT, OUT));
    size(people.model, 2, split ? last : during(t, READ + OUT, SECOND + OUT, OUT), [split ? PARTS[0].x : COPY, 0, BACK]);
    size(people.other, 2, during(t, SECOND + OUT, CODE + OUT, OUT));
    size(screen, 1.6, split ? last : during(t, CODE + OUT, PERSON + OUT, OUT), [split ? 0 : COPY, 0, BACK]);
    size(people.person, 2, split ? last : during(t, PERSON + OUT, RACE + OUT, OUT), [split ? PARTS[2].x : 0, 0, BACK]);
    const busy = { model: during(t, READ + 0.8, READ + 6.4, 0.3), other: during(t, SECOND + 1.6, SECOND + 4, 0.3), person: during(t, PERSON + 1.6, PERSON + 4.6, 0.3) };
    for (const [key, o] of Object.entries(people)) { const b = busy[key] ?? 0; if (key !== "employee") o.act("interact-right", b); o.act("idle", 1 - b); }

    // The same 100 receipts through 20 steps, twice, at the same speed.
    const race = during(t, RACE + OUT, SPLIT + OUT, OUT), done = Math.max(0, Math.min(20, (t - RACE - 2.2) / 0.3));
    [slips, lost, ...tiles].forEach((m) => m.begin());
    const counts = PATHS.map(({ x: at, code }) => {
      let model = 0;
      for (let i = 0; i < 20; i++) {
        const by = code(i), on = Math.max(0, Math.min(1, done - i)); if (done >= i + 1 && !by) model++;
        if (race > 0.01) tiles[by ? 1 : 0].add([at + (i % 10 - 4.5) * GRID, on * 0.16, -1.35 + Math.floor(i / 10) * 0.5], 0, race * (0.36 + on * 0.2));
      }
      const ok = left(model);
      if (race > 0.01) for (let i = 0; i < 100; i++) (order[i] < ok ? slips : lost).add([at + (i % 10 - 4.5) * GRID, 0, 0.45 + Math.floor(i / 10) * GRID], 0, 0.42 * race);
      return ok;
    });
    [slips, lost, ...tiles].forEach((m) => m.end());

    roles.forEach((cards, n) => cards.forEach((o, i) => { const k = ramp(t, SPLIT + 1 + n * 1.5 + i * 0.35, 0.5); place(o, [PARTS[n].x, (1 - k) * 0.7, i * 0.78], k); }));

    const say = (key, words, at, kind) => world.say(key, words, at, kind), on = (from, to) => t > from && t < to;
    say("paper", on(0.8, SECOND) || on(PERSON + 0.8, RACE) ? "the receipt" : "", [PAPER, 0, 4.2], "toy__below");
    say("copy", on(READ + 2, SECOND) || on(PERSON + 0.8, RACE) ? "the model's copy" : "", [COPY, 0, 4.2], "toy__below");
    say("employee", on(0.5, READ) ? "an employee" : "", [PAPER, 1.85, BACK - 0.4]);
    say("model", on(READ + 0.8, SECOND) ? "a model" : "", [COPY, 1.85, BACK - 0.4]);
    say("other", on(SECOND + 0.6, CODE) ? `a second model<br><small>${t > SECOND + 4.6 ? "says the math is right" : "checks the math"}</small>` : "", [COPY, 1.85, BACK - 0.4]);
    say("code", on(CODE + 0.6, PERSON) ? `code<br><small>${t > CODE + 5.2 ? "52.61 is not 54.96" : "adds up every line"}</small>` : "", [COPY, 2, BACK - 0.4]);
    say("person", on(PERSON + 0.6, RACE) ? `a person<br><small>${t > PERSON + 4.6 ? "finds two misread prices" : "compares"}</small>` : "", [0, 1.85, BACK - 0.4]);
    PATHS.forEach(({ x: at }, n) => { say("path" + n, on(RACE + 0.8, SPLIT) ? (n ? "code does 15 of 20 steps" : "a model does all 20 steps") : "", [at, 0, -1.8]); say("left" + n, on(RACE + 0.8, SPLIT) ? `${counts[n]} of 100<br><small>still right</small>` : "", [at, 0, 4.7], "toy__below"); });
    PARTS.forEach(({ x: at, who }, n) => say("part" + n, t > SPLIT + 0.8 ? who : "", [at, n === 1 ? 2 : 1.85, BACK - 0.4]));
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; Object.values(people).forEach((o) => o.live(dt)); });
}
