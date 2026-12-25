/* The picture in section 6.4 of the prioritize chapter: a year of today's cost and a year of the new system's, each a stack
   of coins. Five people still paid for the labor stand at a long table, and five places for other work wait behind it.
   The labor coins of the new system leave only as the people walk over.
   Constants and the cost formula are those of section 6 of the chapter. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const N = 1e6, AUDITS = 100000, FP = 1.9e6, FN = 1.4e6, LABOR = 0.2 * N, MODEL = 0.003 * N, RUN = 40000;
const TODAY = FP * 0.02 + FN * 0.03, NEW = FP / 12;  // yearly cost of the mistakes
const BEFORE = AUDITS + TODAY + LABOR;
const EVEN = (AUDITS + NEW + MODEL + LABOR - BEFORE) / LABOR, EVEN_RUN = EVEN + RUN / LABOR;  // share of labor to recover
const STEPS = [[0, false], [1, false], [EVEN, false], [EVEN_RUN, true]];
const COIN = 20000, PEOPLE = 5, APART = 0.92, TRIP = 2.2, LEAD = 0.25;  // a walk in seconds, and how far into it the next may start
const usd = (n) => Math.round(n).toLocaleString("en");
/* x of the color names, the stacks and the first place; z of the table, of other work behind it and of the names in
   front; and how far the camera looks down. The stacks stand left of two rows of five, so each person is as large as
   the stage allows. The color names keep their size in pixels, so a phone's canvas needs more room around them. */
const view = (w) => ({ from: [0, AT.up], at: w < 500 ? [0.05, 0.4, -0.9] : [0.4, 0.15, -0.9], wide: w < 500 ? 10.8 : 10 });
const AT = { legend: -3.05, before: -2.55, after: -1.1, first: 0.35, z: 0, away: -3, front: 1.55, coin: 2.1, up: 31 };

export async function mount(root) {
  const slider = root.querySelector("input"), out = root.querySelector("[data-share]"), running = root.querySelector("button[data-run]"), said = root.querySelector("dd");
  // On a phone the models fill only the middle of the usual canvas, and the controls under it need the room.
  const phone = matchMedia("(max-width: 759px)"), low = () => { root.querySelector(".toy").style.height = phone.matches ? "min(62vw, 31svh)" : ""; };
  phone.addEventListener("change", low); low();
  const world = await stage(root.querySelector(".toy"), view,
    { cast: ["/assets/toys/savings.glb", "/assets/toys/routing-people.glb", "/assets/toys/routing-desk.glb", "/assets/toys/lock.glb"], reach: 8 });
  // Each person has a seat along the table and a place straight behind it in other work, so nobody crosses another.
  const seat = (i) => AT.first + i * APART, here = (i) => [seat(i), 0, AT.z], there = (i) => [seat(i), 0.05, AT.away];
  // Two desks end to end make the long table.
  for (const side of [-1.12, 1.12]) world.put("desk", [seat(2) + side, 0, AT.z + 0.7], { scale: 0.66 });
  for (let i = 0; i < PEOPLE; i++) world.put("path-end", [seat(i), 0, AT.away + 0.1], { scale: 1.08 });
  const walk = (i, k) => here(i).map((v, c) => mix(v, there(i)[c], k));
  // Coins are taken from a pile of each color and put back before the stacks are built again.
  const coins = Object.fromEntries(["audit", "miss", "labor", "model", "run"].map((k) => [k, { all: [], used: 0 }]));
  const coin = (kind, at, scale) => {
    const c = coins[kind], o = c.all[c.used] || (c.all[c.used] = world.put(`coin-${kind}`, at));
    c.used++; o.visible = true; o.position.set(...at); o.scale.setScalar(scale);
  };
  const people = Array.from({ length: PEOPLE }, (_, i) => ({ i, k: 0, to: 0, who: world.actor(i % 2 ? "clerk-travel" : "clerk-rules", here(i), { scale: 1.6, tap: `p${i}` }) }));

  let share = 0, run = false, extra = 0, order = [4, 3, 2, 1, 0];  // order: who moves first
  const moved = () => Math.round(share * PEOPLE);
  const gain = () => BEFORE - (AUDITS + NEW + MODEL + LABOR * (1 - share) + RUN * run);
  // The share of the labor that has left the books: as set, less the walks still to be made.
  const shown = () => Math.max(0, Math.min(1, share - (moved() - people.reduce((n, p) => n + p.k, 0)) / PEOPLE));

  /* One stack from the table up; the last coin of a part is as large as its share. The camera looks down, which would
     lean an upright stack outward, so each coin is set in by as much. */
  function stack(x, blocks) {
    const box = world.canvas, { from, at: [ax, ay, az], wide } = view(box.clientWidth), up = from[1] * Math.PI / 180;
    const far = wide / 2 / Math.tan(11 * Math.PI / 180) / (box.clientWidth / box.clientHeight || 2);
    const deep = (y) => far - (y - ay) * Math.sin(up) + az * Math.cos(up);
    let y = 0;
    for (const [kind, cost] of blocks) for (let left = cost / COIN; left > 0.01; left--) {
      const size = left < 1 ? 0.35 + 0.65 * left : 1;
      coin(kind, [ax + (x - ax) * deep(y) / deep(0), y, 0], AT.coin * size); y += 0.05 * AT.coin * size;
    }
    return y;
  }
  let tall = 0;  // height of the new stack
  function show() {
    for (const c of Object.values(coins)) c.used = 0;
    stack(AT.before, [["audit", AUDITS], ["miss", TODAY], ["labor", LABOR]]);
    tall = stack(AT.after, [["audit", AUDITS], ["miss", NEW], ["model", MODEL], ["run", RUN * extra], ["labor", LABOR * (1 - shown())]]);
    for (const c of Object.values(coins)) c.all.forEach((o, i) => { o.visible = i < c.used; });
    for (const p of people) {
      const k = part(p.k, 0, 1), going = p.k !== p.to;
      p.who.position.set(...walk(p.i, k));
      // Turns its back to the reader to walk away, and faces the reader again when it stands.
      p.who.rotation.y = going && p.to ? Math.PI * Math.min(1, 8 * Math.min(p.k, 1 - p.k)) : 0;
      p.who.act("walk", going ? 1 : 0); p.who.act("interact-right", going || p.k ? 0 : 1); p.who.act("idle", !going && p.k ? 1 : 0);
    }
    name();
  }
  function name() {
    const today = AUDITS + TODAY + LABOR, now = BEFORE - gain(), below = "toy__below", gone = moved();
    const narrow = world.canvas.clientWidth < 700;  // a narrow canvas has no room between the stacks for the long name
    world.say("today", `today<br><small>${usd(today)}</small>`, [AT.before, 0, AT.front], below);
    world.say("new", `${narrow ? "new" : "new system"}<br><small>${usd(now)}</small>`, [AT.after, 0, AT.front], below);
    // On a phone other work is the row behind, so its name stands above it.
    world.say("here", gone < PEOPLE ? `still paid<br><small>${usd(LABOR * (1 - share))}</small>` : "", [seat(2), 0, AT.front], below);
    // Other work is the row behind, so its name stands above it.
    world.say("away", "other work", [seat(2), 1.45, AT.away]);
    // The names of the colors, flush against today's stack, which never changes. The camera looks down, so a height
    // changes where an x lands on the screen: each name is moved until all of them end at one place.
    const px = (x, y) => world.spot([x, y, 0])[0] * world.canvas.clientWidth, end = px(AT.legend, 0.65);
    for (const [key, words, y] of [["audit", "audits", 0.1], ["miss", "mistakes", 0.65], ["labor", "labor", 1.45]]) {
      const half = widths.get(words) || 0, hot = key === "miss" ? "toy__hot" : "", unit = px(AT.legend + 1, y) - px(AT.legend, y);
      world.say(key, words, [AT.legend + (unit ? (end - half - px(AT.legend, y)) / unit : 0), y, 0], hot);
      if (!half) { const n = [...root.querySelectorAll(".toy__notes span")].find((e) => e.textContent === words); if (n?.offsetWidth) widths.set(words, n.offsetWidth / 2); }
    }
    world.say("run", run ? `running<br><small>${usd(RUN)}</small>` : "", [AT.after, tall + 0.32, 0]);
  }
  const widths = new Map();  // half the width of each color name, in pixels

  function words() {
    slider.value = (share * 100).toFixed(1); out.textContent = `${(share * 100).toFixed(share === 0 || share === 1 ? 0 : 1)}%`;
    slider.setAttribute("aria-valuetext", out.textContent); running.setAttribute("aria-pressed", run);
    const g = gain();
    said.textContent = Math.abs(g) < 500 ? (run ? "Level, running cost in" : "Level with today") : g > 0 ? `Saves USD ${usd(g)}` : `Costs USD ${usd(-g)} more`;
    if (world.still.matches) settle();
    world.wake();
  }
  const target = (p) => +(order.indexOf(p.i) < moved());
  const settle = () => { extra = +run; for (const p of people) p.k = p.to = target(p); };
  const go = steps(root, (step) => { [share, run] = STEPS[step]; words(); });
  // The text follows what the reader has set: the running cost, then how far the labor gets.
  const follow = () => go(run ? 3 : share >= 0.999 ? 1 : share >= EVEN - 0.001 ? 2 : 0, true);
  slider.oninput = () => { share = +slider.value / 100; follow(); words(); };
  running.onclick = () => { run = !run; follow(); words(); };

  const { canvas } = world, who = (e) => { const t = world.under(e); return t ? +t.slice(1) : -1; };
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = who(e) >= 0 ? "pointer" : ""; });
  canvas.addEventListener("click", (e) => {
    const i = who(e); if (i < 0) return;
    // The one tapped is the next to move, or the one to come back.
    const gone = moved(), back = order.indexOf(i) < gone, to = back ? gone - 1 : gone;
    order = order.filter((v) => v !== i); order.splice(to, 0, i);
    share = (back ? gone - 1 : gone + 1) / PEOPLE; follow(); words();
  });

  go(0); settle();
  /* A walk once begun is finished. The next sets out when everyone on the way goes the same way, ahead of it. */
  function move(dt) {
    extra = Math.abs(+run - extra) < 0.002 ? +run : mix(extra, +run, 1 - Math.exp(-dt * 4));
    const out = people.filter((p) => p.k === p.to && !p.to && target(p)).reverse(), home = people.filter((p) => p.k === p.to && p.to && !target(p));
    for (const p of [...out, ...home]) {
      const to = 1 - p.to, ahead = (q) => q.to === to && (to ? q.i > p.i && q.k >= LEAD : q.i < p.i && q.k <= 1 - LEAD);
      if (people.every((q) => q.k === q.to || ahead(q))) p.to = to;
    }
    for (const p of people) p.k += Math.sign(p.to - p.k) * Math.min(Math.abs(p.to - p.k), dt / TRIP);
  }
  const frame = (dt) => { if (dt) move(dt); for (const p of people) p.who.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ share, run, shown: shown() }), frame: (seconds = 1 / 60) => { for (let t = 0; t < seconds; t += 1 / 60) move(1 / 60); frame(1 / 60); world.draw(); } };
}
