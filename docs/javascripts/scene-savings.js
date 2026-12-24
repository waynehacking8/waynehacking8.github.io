/* The opening picture of the prioritize chapter: a year of today's cost and a year of the new system's, each a stack
   of coins. The people still paid for the labor stand behind their desk. The labor coins of the new system leave only as
   they walk over to other work, on ground of its own.
   Constants and the cost formula are those of section 6 of the chapter. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const N = 1e6, AUDITS = 100000, FP = 1.9e6, FN = 1.4e6, LABOR = 0.2 * N, MODEL = 0.003 * N, RUN = 40000;
const TODAY = FP * 0.02 + FN * 0.03, NEW = FP / 12;  // yearly cost of the mistakes
const BEFORE = AUDITS + TODAY + LABOR;
const EVEN = (AUDITS + NEW + MODEL + LABOR - BEFORE) / LABOR, EVEN_RUN = EVEN + RUN / LABOR;  // share of labor to recover
const STEPS = [[0, false], [1, false], [EVEN, false], [EVEN_RUN, true]];
const COIN = 20000, SIZE = 2.4, HIGH = 0.05 * SIZE, PEOPLE = 5;
const usd = (n) => Math.round(n).toLocaleString("en");
// The desk of those still paid and the ground of other work, clear of each other.
// A phone sets the stacks further apart, for their names, and the two places closer.
const WIDE = { before: -3, after: -1.35, desk: 0.55, pad: 3.65, legend: 1.2 };
const NARROW = { before: -3.2, after: -1.3, desk: 0.7, pad: 3.35, legend: 1.5 };
let BEFORE_AT, AFTER_AT, LEGEND, DESK, PAD;  // the two stacks, the color names left of them, and the two places
const PAD_HIGH = 0.11, BEHIND = -1.7;  // BEHIND: the way from one to the other
// Where a person holds labor, and where the same person stands after moving to other work.
const HERE = (i) => [DESK[0] - 0.84 + i * 0.42, 0, i % 2 ? -1.05 : -0.55];
const AWAY = (i) => [PAD[0] + [-0.65, 0, 0.65, -0.34, 0.34][i], PAD_HIGH, [-0.8, -0.8, -0.8, 0.45, 0.45][i]];
/* The walk between them, round behind the desk, and where `k` of it is. */
function walk(i, k) {
  const a = HERE(i), b = AWAY(i), points = [a, [a[0], 0, BEHIND], [b[0], 0, BEHIND], b];
  const legs = points.slice(1).map((q, n) => Math.hypot(q[0] - points[n][0], q[2] - points[n][2]));
  let left = k * legs.reduce((x, y) => x + y, 0), n = 0;
  while (n < 2 && left > legs[n]) left -= legs[n++];
  const [p, q] = [points[n], points[n + 1]], t = Math.min(1, left / legs[n]);
  return { at: [0, 1, 2].map((c) => mix(p[c], q[c], t)), heading: Math.atan2(q[0] - p[0], q[2] - p[2]) };
}

export async function mount(root) {
  const slider = root.querySelector("input"), out = root.querySelector("[data-share]"), running = root.querySelector("button[data-run]"), said = root.querySelector("dd");
  // On a phone the models fill only the middle of the usual canvas, and the controls under it need the room.
  const phone = matchMedia("(max-width: 759px)"), low = () => { root.querySelector(".toy").style.height = phone.matches ? "min(62vw, 31svh)" : ""; };
  phone.addEventListener("change", low); low();
  const lay = phone.matches ? NARROW : WIDE;
  [BEFORE_AT, AFTER_AT, LEGEND, DESK, PAD] = [lay.before, lay.after, lay.legend, [lay.desk, 0, 0.15], [lay.pad, 0, 0]];
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [3, 30], at: [0, 1.05, -0.1], wide: 9.6 } : { from: [0, 32], at: [-0.5, 1, -0.1], wide: 11 },
    { cast: ["/assets/toys/savings.glb", "/assets/toys/routing-people.glb", "/assets/toys/routing-desk.glb", "/assets/toys/lock.glb"], reach: 7 });
  world.put("desk", DESK, { scale: 0.62 }); world.put("path-end", PAD, { scale: 2.6 });
  // Coins are taken from a pile of each color and put back before the stacks are built again.
  const coins = Object.fromEntries(["audit", "miss", "labor", "model", "run"].map((k) => [k, { all: [], used: 0 }]));
  const coin = (kind, at, scale) => {
    const c = coins[kind], o = c.all[c.used] || (c.all[c.used] = world.put(`coin-${kind}`, at));
    c.used++; o.visible = true; o.position.set(...at); o.scale.setScalar(scale);
  };
  const people = Array.from({ length: PEOPLE }, (_, i) => ({ i, k: 0, who: world.actor(i % 2 ? "clerk-travel" : "clerk-rules", HERE(i), { scale: 1.6, tap: `p${i}` }) }));

  let share = 0, run = false, shown = 0, extra = 0, order = [0, 1, 2, 3, 4];  // order: who moves first
  const moved = () => Math.round(share * PEOPLE);
  const gain = () => BEFORE - (AUDITS + NEW + MODEL + LABOR * (1 - share) + RUN * run);

  /* One stack from the table up; the last coin of a part is as large as its share. */
  function stack(x, blocks) {
    let y = 0;
    for (const [kind, cost] of blocks) for (let left = cost / COIN; left > 0.01; left--) {
      const size = Math.min(1, left);
      coin(kind, [x, y, 0], SIZE * (size < 1 ? 0.35 + 0.65 * size : 1)); y += HIGH * (size < 1 ? 0.35 + 0.65 * size : 1);
    }
  }
  function show() {
    for (const c of Object.values(coins)) c.used = 0;
    stack(BEFORE_AT, [["audit", AUDITS], ["miss", TODAY], ["labor", LABOR]]);
    stack(AFTER_AT, [["audit", AUDITS], ["miss", NEW], ["model", MODEL], ["run", RUN * extra], ["labor", LABOR * (1 - shown)]]);
    for (const c of Object.values(coins)) c.all.forEach((o, i) => { o.visible = i < c.used; });
    for (const p of people) {
      const k = part(p.k, 0, 1), going = p.k > 0 && p.k < 1, { at, heading } = walk(p.i, k);
      p.who.position.set(...at);
      // Turns the way it walks, and to the reader again when it stands.
      const way = heading + (order.indexOf(p.i) < moved() ? 0 : Math.PI);
      p.who.rotation.y = going ? Math.atan2(Math.sin(way), Math.cos(way)) * Math.min(1, 8 * Math.min(p.k, 1 - p.k)) : 0;
      p.who.act("walk", going ? 1 : 0); p.who.act("interact-right", going || p.k ? 0 : 1); p.who.act("idle", !going && p.k ? 1 : 0);
    }
    name();
  }
  function name() {
    const today = AUDITS + TODAY + LABOR, now = BEFORE - gain(), below = "toy__below", gone = moved();
    world.say("today", `Today<br><small>${usd(today)}</small>`, [BEFORE_AT, 0, 0.6], below);
    world.say("new", `${phone.matches ? "New" : "New system"}<br><small>${usd(now)}</small>`, [AFTER_AT, 0, 0.6], below);
    // The names of the colors, beside today's stack, which never changes.
    for (const [key, words, y] of [["audit", "Audits", 0.2], ["miss", "Mistakes", 0.8], ["labor", "Labor", 1.55]]) world.say(key, words, [BEFORE_AT - LEGEND, y, 0], key === "miss" ? "toy__hot" : "");
    world.say("run", run ? `Running<br><small>${usd(RUN)}</small>` : "", [AFTER_AT + 1.35, 2.3, 0]);
    world.say("here", gone < PEOPLE ? `Still paid<br><small>${usd(LABOR * (1 - share))}</small>` : "", [DESK[0], 0, 0.95], below);
    world.say("away", "Other work", [PAD[0], 0, 1.25], below);
  }

  function words() {
    slider.value = (share * 100).toFixed(1); out.textContent = `${(share * 100).toFixed(share === 0 || share === 1 ? 0 : 1)}%`;
    slider.setAttribute("aria-valuetext", out.textContent); running.setAttribute("aria-pressed", run);
    const g = gain();
    said.textContent = Math.abs(g) < 500 ? (run ? "Level, running cost in" : "Level with today") : g > 0 ? `Saves USD ${usd(g)}` : `Costs USD ${usd(-g)} more`;
    if (world.still.matches) settle();
    world.wake();
  }
  const target = (p) => +(order.indexOf(p.i) < moved());
  const settle = () => { shown = share; extra = +run; for (const p of people) p.k = target(p); };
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
  function move(dt) {
    const near = (a, b) => Math.abs(b - a) < 0.002 ? b : mix(a, b, 1 - Math.exp(-dt * 4));
    shown = near(shown, share); extra = near(extra, +run);
    for (const p of people) p.k += Math.sign(target(p) - p.k) * Math.min(Math.abs(target(p) - p.k), dt / 2.2);
  }
  const frame = (dt) => { if (dt) move(dt); for (const p of people) p.who.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ share, run, shown }), frame: (seconds = 1 / 60) => { for (let t = 0; t < seconds; t += 1 / 60) move(1 / 60); frame(1 / 60); world.draw(); } };
}
