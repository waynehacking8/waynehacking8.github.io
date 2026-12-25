/* Picture in the section on the three loops of the software factory post: a trigger starts an agent, and every run ends in a pull request, a
   box on the belt. Boxes nobody has checked (brown) are put beside you, and you read one at a time. Boxes the agent
   has checked itself (light) pass you and are merged. Every speed here is made up. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const RATE = [["when you ask", 2.6], ["often", 0.85], ["all the time", 0.5]];  // words, seconds between runs
const STEPS = [[0, 0, 5], [2, 0, 22], [0, 1, 6], [2, 1, 11]];  // rate, the agent checks itself, seconds already played
const TOP = 0.4, START = -2.6, GATE = -0.95, OFF = 0.55, YOU = 2.35, END = 4.5, SPEED = 1.25, SIZE = 0.72, H = 0.55 * SIZE;
const WORK = 0.55, LIFT = 0.45, READ = 1.3, HOP = 0.42;  // seconds for a box, to lift and to read it, to leave the belt
const jitter = (i) => ((i * 7919) % 17 - 8) / 8;
/* The i-th waiting box: stacks behind the belt, beside you, the nearest to you first and highest. */
const STACKS = [[1.35, -1.2], [0.83, -1.25], [1.32, -1.68], [0.3, -1.2], [0.8, -1.72], [-0.22, -1.24], [0.28, -1.7], [1.3, -2.16], [0.78, -2.2], [-0.25, -1.72], [0.26, -2.18]];
const HEAP = [];
for (let row = 0; row < STACKS.length + 5; row++) STACKS.forEach(([x, z], i) => {
  const high = row - i, n = HEAP.length;
  if (high >= 0 && high < 6) HEAP.push({ at: [x + jitter(n) * 0.03, high * H, z + jitter(n + 4) * 0.03], turn: jitter(n + 2) * 0.14 });
});
const MOST = HEAP.length;
const arc = (a, b, k, high) => a.map((v, i) => mix(v, b[i], k) + (i === 1 ? high * Math.sin(k * Math.PI) : 0));

export async function mount(root) {
  const rate = root.querySelector("input"), out = root.querySelector("[data-rate]"), own = root.querySelector("[aria-pressed]");
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [10, 26], at: [0.12, 0.72, -0.2], wide: 12.5 } : { from: [30, 32], at: [0.15, 0.8, -0.3], wide: 11.5 }, { cast: ["/assets/toys/factory.glb", "/assets/toys/robot.glb", "/assets/toys/worker.glb"], reach: 7.5 });
  const belt = world.many("belt", 15); belt.begin(); for (let i = 0; i < 15; i++) belt.add([START + i / 2, 0, 0]); belt.end();
  const press = world.put("piston-thin-round", [-4.95, 1.62, 0.35], { scale: 0.95 }), arch = world.put("scanner-low", [-4.95, 0, 0.35], { scale: 1.45 }), button = world.put("button-floor-round", [-4.95, 0, 0.35], { scale: 2, tap: "trigger" });
  press.rotation.x = Math.PI;
  const shop = world.put("machine-window", [START, 0, 0]), hopper = world.put("hopper-high-round", [START, 1.18, 0], { scale: 0.62 });
  const gate = world.put("scanner-high", [GATE, 0, 0], { tap: "gate" }); world.put("machine-fortified", [END, 0, 0]);
  const agent = world.actor("robot", [-3.72, 0, 0.42], { turn: 1.15, scale: 1.6, tap: "agent" }), you = world.actor("worker", [YOU, 0, -1.12], { scale: 1.75 });
  const open = world.many("box", MOST + 40), sound = world.many("box-checked", 40);
  let often = 0, checks = 0, s;
  const clear = () => { s = { t: 0, next: 0.2, runs: [], heap: 0, hand: null, merged: 0, push: 0, gate: checks, auto: +(often > 0), belt: 0 }; };
  const begin = () => { s.runs.push({ born: s.t, x: START }); s.push = 1; };
  const near = (v, to, by) => v + Math.sign(to - v) * Math.min(Math.abs(to - v), by);

  function move(dt) {
    s.t += dt; s.push = Math.max(0, s.push - dt * 3.4); s.gate = near(s.gate, checks, dt * 2.2); s.auto = near(s.auto, +(often > 0), dt * 2.2);
    if (s.t >= s.next) { begin(); s.next = s.t + RATE[often][1]; }
    for (const r of s.runs) {
      if (s.t < r.born + WORK) continue;
      if (r.hop !== undefined) { r.hop += dt / HOP; if (r.hop >= 1) { r.gone = true; s.heap++; } continue; }
      r.x += dt * SPEED;
      if (!r.ok && s.gate > 0.95 && Math.abs(r.x - GATE) < 0.04) r.ok = true;
      if (!r.ok && r.x >= OFF) { r.hop = 0; r.slot = Math.min(MOST - 1, s.heap + s.runs.filter((q) => q !== r && q.hop !== undefined && !q.gone).length); }
      if (r.x > END) { r.gone = true; s.merged++; }
    }
    s.runs = s.runs.filter((r) => !r.gone);
    if (s.hand) { s.hand.k += dt; if (s.hand.k > 2 * LIFT + READ) { s.runs.push({ born: -9, x: YOU + 0.35, ok: true }); s.hand = null; } }
    else if (s.heap) { s.heap--; s.hand = { k: 0, from: HEAP[Math.min(s.heap, MOST - 1)] }; }
  }

  const HOLD = [YOU - 0.02, 0.44, -0.6];
  function show() {
    const last = s.runs.reduce((a, r) => Math.max(a, r.born), -9), work = Math.min(1, (s.t - last) / WORK), busy = Math.sin(work * Math.PI);
    open.begin(); sound.begin();
    for (const r of s.runs) {
      if (s.t < r.born + WORK) continue;
      if (r.hop !== undefined) { const to = HEAP[r.slot]; open.add(arc([OFF, TOP, 0], to.at, part(r.hop, 0, 1), 0.35 + Math.max(0, to.at[1] - TOP) * 0.5), to.turn * r.hop, SIZE); }
      else (r.ok ? sound : open).add([r.x, TOP, 0], 0, SIZE);
    }
    for (let i = 0; i < Math.min(s.heap, MOST); i++) open.add(HEAP[i].at, HEAP[i].turn, SIZE);
    let held = 0, turn = 0;
    if (s.hand) {
      const { k, from } = s.hand, up = part(k, 0, LIFT), down = part(k, LIFT + READ, 2 * LIFT + READ), ok = k > LIFT + READ * 0.85; held = up - down; turn = -0.9 * (1 - up);
      const at = down ? arc(HOLD, [YOU + 0.35, TOP, 0], down, 0.06) : arc(from.at, HOLD, up, 0.3); (ok ? sound : open).add(at, from.turn * (1 - up), SIZE, 0.35 * held);
    }
    open.end(); sound.end();
    you.rotation.y = turn; you.act("holding-both", s.hand ? 1 : 0); you.act("idle", s.hand ? 0 : 1);
    agent.act("idle", 1 - busy); agent.act("interact-right", busy);
    shop.scale.set(1 + busy * 0.02, 1 - busy * 0.035, 1 + busy * 0.02); hopper.position.y = 1.18 - busy * 0.045;
    // The trigger: you press the button, or the press over it does.
    const a = part(s.auto, 0, 1), hit = part(s.push, 0, 1); press.visible = arch.visible = a > 0.01;
    arch.position.y = (a - 1) * 1.7; press.position.y = 1.5 + (a - 1) * 1.7; for (const j of ["arm", "top"]) press.slide(j, "y", hit * 0.23);
    button.slide("button", "y", -0.045 * hit);
    const g = part(s.gate, 0, 1); gate.visible = g > 0.01; gate.position.y = (g - 1) * 1.4;
    world.say("trigger", often ? "trigger" : "you ask", [-4.95, often ? 1.85 : 1.1, 0.1]);
    world.say("agent", "agent", [-3.72, 0, 0.95], "toy__below");
    world.say("gate", g > 0.9 ? "checks itself" : "", [GATE + 0.75, 1.5, -0.7]);
    world.say("you", "you", [YOU, 1.62, -1.12]);
    const top = HEAP.slice(0, s.heap).reduce((h, q) => Math.max(h, q.at[1]), 0);
    world.say("heap", s.heap > 1 ? `waiting for you<br><small>${s.heap}</small>` : "", [0.75, top + H + 0.1, -1.6], "toy__hot");
    world.say("merged", `merged<br><small>${s.merged}</small>`, [END, 1.56, -0.3]);
  }
  const words = () => { rate.value = often; out.textContent = RATE[often][0]; rate.setAttribute("aria-valuetext", RATE[often][0]); own.setAttribute("aria-pressed", !!checks); world.wake(); };
  const run = (seconds) => { for (let t = 0; t < seconds; t += 1 / 60) move(1 / 60); };
  const go = steps(root, (step) => { let played; [often, checks, played] = STEPS[step]; clear(); run(played + (world.still.matches ? 4 : 0)); words(); });
  const set = (a, b) => { often = a; checks = b; s.next = Math.min(s.next, s.t + 0.3); go(checks * 2 + +(often > 0), true); if (world.still.matches) { clear(); run(26); } words(); };
  rate.oninput = () => set(+rate.value, checks);
  own.onclick = () => set(often, 1 - checks);
  world.canvas.addEventListener("click", (e) => { const what = world.under(e); if (what === "trigger" || what === "agent") { begin(); world.wake(); } if (what === "gate") set(often, 0); });
  world.canvas.addEventListener("pointermove", (e) => { world.canvas.style.cursor = world.under(e) ? "pointer" : ""; });
  go(0);
  const frame = (dt) => { if (dt) move(dt); agent.live(dt * 1.6); you.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => s, frame: (seconds = 1 / 60) => { run(seconds); frame(1 / 60); world.draw(); } };
}
