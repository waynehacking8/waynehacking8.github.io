/* The picture inside the post on one engineer with many agents: the same average times, once steady and once irregular.
   Every agent and you have a belt, and each five minutes put one box on it: brown for work alone, light for the time
   you spend on a change, rust for waiting, none while you are idle. The printed numbers are long-run averages of the
   queue with one server and a finite number of sources (M/M/1//N); the belts show one run of it. */
import { steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const WORK = 30, MINE = 10, SLOT = 5, SEEN = 120, PACE = 4;  // minutes, and minutes in a second
const STEPS = [[4, false], [4, true], [2, true], [6, true], [8, true]];
const LEFT = -3.9, LONG = 8.6, BELT = 0.5, FRONT = 2.75;

/* Changes in an hour and minutes of waiting for each. */
function average(n, uneven) {
  if (!uneven) { const round = Math.max(WORK + MINE, n * MINE); return { rate: 60 * n / round, wait: round - WORK - MINE }; }
  let term = 1, sum = 1;
  for (let k = 0; k < n; k++) { term *= (n - k) * MINE / WORK; sum += term; }
  const rate = 60 / MINE * (1 - 1 / sum);
  return { rate, wait: 60 * n / rate - WORK - MINE };
}

export async function mount(root) {
  const pick = [...root.querySelectorAll("[data-agents]")], kind = [...root.querySelectorAll("[data-uneven]")], [rate, wait, idle] = root.querySelectorAll("dd");
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 48], at: [0, 0.2, 0.25], wide: 14.4 } : { from: [0, 52], at: [0, 0.2, 0.2], wide: 12 },
    { cast: ["/assets/toys/frame.glb", "/assets/toys/rag-people.glb", "/assets/toys/agent-waits.glb", "/assets/toys/kimi.glb", "/assets/toys/expert-b.glb"], reach: 8 });
  const robots = Array.from({ length: 8 }, () => ({ busy: world.actor("judge", [0, 0, 0], { turn: 0.5, scale: 1.25 }), waits: world.actor("agent-waits", [0, 0, 0], { turn: 0.5, scale: 1.25 }) }));
  const you = world.actor("expert-b", [LEFT - 0.75, 0, FRONT], { turn: 0.5, scale: 1.45 });
  const belt = world.many("belt", 9 * Math.ceil(LONG / BELT + 1)), alone = world.many("box", 220), served = world.many("box-checked", 90), waiting = world.many("mark", 220);
  let agents = 4, uneven = false, s;
  const row = (i) => { const gap = Math.min(1.15, 5 / agents); return FRONT - 1.05 - (agents - 1 - i) * gap; };

  const random = () => { s.seed = (s.seed + 0x6D2B79F5) | 0; let t = Math.imul(s.seed ^ (s.seed >>> 15), 1 | s.seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const time = (mean) => uneven ? -mean * Math.log(1 - random()) : mean;
  function clear() {
    s = { seed: 11, t: 0, queue: [], now: null, mine: [], all: [] };
    for (let i = 0; i < agents; i++) s.all.push({ left: uneven ? time(WORK) : WORK - i * MINE, state: "alone", past: [] });
    while (s.t < 6 * SEEN) move(0.25);
  }
  function move(min) {
    const slot = Math.floor(s.t / SLOT); s.t += min;
    s.all.forEach((a, i) => { if (a.state === "alone" && (a.left -= min) <= 1e-6) { a.state = "waiting"; s.queue.push(i); } });
    if (s.now && (s.now.left -= min) <= 1e-6) { const a = s.all[s.now.i]; a.state = "alone"; a.left = time(WORK); s.now = null; }
    if (!s.now && s.queue.length) { const i = s.queue.shift(); s.all[i].state = "served"; s.now = { i, left: time(MINE) }; }
    // The middle of the five minutes decides on the box.
    if (Math.floor(s.t / SLOT - 0.5) >= slot && s.seenSlot !== slot) {
      s.seenSlot = slot; const old = (b) => (slot - b.slot) * SLOT < SEEN + 2 * SLOT;
      for (const a of s.all) a.past = [...a.past.filter(old), { slot, state: a.state }];
      s.mine = [...s.mine.filter(old), { slot, state: s.now ? "served" : "" }];
    }
  }

  function show() {
    const kinds = { alone, served, waiting }, wide = LONG / SEEN;
    for (const k of [belt, alone, served, waiting]) k.begin();
    const lane = (z, past) => {
      for (let x = 0; x < LONG; x += BELT) belt.add([LEFT + BELT / 2 + x, 0, z], 0, 1);
      for (const b of past) {
        const age = s.t - (b.slot + 0.5) * SLOT, x = LEFT + age * wide;
        if (b.state && x < LEFT + LONG - 0.12) kinds[b.state].add([x, 0.2, z], 0, 0.6 * Math.max(0.01, Math.min(1, age / 2, (LEFT + LONG - 0.12 - x) / 0.15)));
      }
    };
    robots.forEach((r, i) => {
      const a = s.all[i], z = a ? row(i) : 0;
      r.busy.visible = !!a && a.state !== "waiting"; r.waits.visible = !!a && a.state === "waiting";
      for (const o of [r.busy, r.waits]) { o.position.set(LEFT - 0.7, 0, z); o.scale.setScalar(agents > 4 ? 0.95 : 1.25); }
      if (!a) return;
      const works = +(a.state === "alone"); r.busy.act("interact-right", works); r.busy.act("idle", 1 - works); r.waits.act("idle", 1);
      lane(z, a.past);
    });
    lane(FRONT, s.mine); you.act("interact-right", +!!s.now); you.act("idle", +!s.now);
    for (const k of [belt, alone, served, waiting]) k.end();
    world.say("agents", `agents<br><small>${agents}</small>`, [LEFT - 0.7, 1.35, row(0)]);
    world.say("you", "you", [LEFT - 0.75, 0, FRONT + 0.62], "toy__below");
    world.say("now", "now", [LEFT + 0.25, 0, FRONT + 0.62], "toy__below");
    world.say("ago", "2 hours ago", [LEFT + LONG - 0.7, 0, FRONT + 0.62], "toy__below");
  }

  const words = () => {
    const c = average(agents, uneven), spare = 1 - c.rate * MINE / 60;
    pick.forEach((b) => b.setAttribute("aria-pressed", +b.dataset.agents === agents)); kind.forEach((b) => b.setAttribute("aria-pressed", !!+b.dataset.uneven === uneven));
    rate.textContent = c.rate.toFixed(2).replace(/\.?0+$/, ""); wait.textContent = `${c.wait.toFixed(1).replace(/\.0$/, "")} min`; wait.classList.toggle("is-hot", c.wait > 5); idle.textContent = `${Math.round(spare * 100)}%`; world.wake();
  };
  const text = () => !uneven ? 0 : STEPS.findIndex(([n, u]) => u && n === agents);
  const go = steps(root, (step) => { [agents, uneven] = STEPS[step]; clear(); words(); });
  const set = (n, u) => { agents = n; uneven = u; clear(); go(text(), true); words(); };
  for (const b of pick) b.onclick = () => set(+b.dataset.agents, uneven);
  for (const b of kind) b.onclick = () => set(agents, !!+b.dataset.uneven);
  go(0);
  const frame = (dt) => { if (dt) move(dt * PACE); for (const r of robots) { r.busy.live(dt); r.waits.live(dt); } you.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ agents, uneven, waiting: s.queue.length }), frame: (seconds = 1 / 60) => { for (let t = 0; t < seconds; t += 1 / 60) move(PACE / 60); frame(1 / 60); world.draw(); } };
}
