/* Picture in the section on the stack of the seven-layers post: one workshop line, one machine for each layer that can stop a mistake, the
   note that only asks, and the person at the end. The rust box is the mistake. The reader taps a layer to send the
   mistake into it, or drags the note onto a layer to turn it into a check there.
   The words are in overrides/partials/scenes/layers.html. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const NAMES = ["", "codebase shape", "static analysis", "testing", "formal methods", "runtime", "feedback loop", "agent judgment"];
const TOP = 0.4, BACK = -1.15, FRONT = 1.05, SIZE = 0.62, SPEED = 3.6;
// Where each layer stands: four on the back belt, running right, and three on the front one, running left.
const AT = [null, [-1.65, BACK], [-0.55, BACK], [0.55, BACK], [1.65, BACK], [1.55, FRONT], [0.05, FRONT], [-1.05, FRONT]];
const AGENT = [-3.15, 0, BACK], PERSON = [-2.95, 0, FRONT], HANDS = [-2.7, 0.62, BACK + 0.15], END = [-1.9, TOP, FRONT];
const PILE = [[-2.3, TOP, FRONT], [-1.72, TOP, FRONT], [-2.3, TOP + 0.34, FRONT]];

/* The route from the agent to a place on the line, the turn at the right end taken as a hop. */
const route = (x, z, at) => z === BACK || at[2] === FRONT ? [{ to: [x, TOP, z] }] : [{ to: [2.35, TOP, BACK] }, { to: [2.35, TOP, FRONT], arc: 0.8 }, { to: [x, TOP, z] }];

/* What happens in one step, as boxes on their ways. Each leg: look, from, to, start, length, and what it does. */
function story(step, home) {
  const legs = [];
  let t = 0.25, at = HANDS;
  const leg = (look, to, takes, more = {}) => { legs.push({ look, from: at, to, t, takes, ...more }); at = to; t += takes; };
  const stay = (look, takes, more) => leg(look, at, takes, more);
  const ride = (look, x, z, more = {}) => route(x, z, at).forEach((p) => leg(look, p.to, p.arc ? 0.5 : Math.max(0.2, Math.abs(p.to[0] - at[0]) / SPEED), { arc: p.arc, ...more }));
  let hit = null, fly = null;
  const k = step === 9 ? home : step;
  if (step === 9) { fly = { t, takes: 1.3 }; t += 1.4; }
  if (k >= 1 && k <= 7) {
    const [x, z] = AT[k], lead = z === BACK ? -1 : 1;  // the side the box comes from
    if (k === 1) {
      ride("box-over", x + lead * 0.55, z); hit = t;
      leg("box-over", [x + lead * 0.3, TOP, z], 0.18); leg("box-over", [x + lead * 0.75, TOP, z], 0.35);
    } else if (k === 2) {
      ride("box-over", x, z); hit = t; stay("box-over", 0.8);
      leg("box-checked", [x - 0.55, TOP, z], 0.45);  // handed back fixed, clear of the machines beyond
    } else if (k === 3) {
      ride("box", x, z, { gone: true }); hit = t; t += 0.7;
      leg("box-over", [x + 0.62, TOP, z], 0.45);
    } else if (k === 4) {
      ride("box-over", x - 0.45, z); hit = t; t += 0.5;
      leg("box-over", [x - 0.5, 0, -0.15], 0.8, { arc: 0.7 });
    } else if (k === 5) {
      ride("box-over", x, z); hit = t; stay("box-over", 0.35);
      leg("box-over", [x + 0.1, 0, z + 0.85], 0.45, { falls: true });
      at = [2.35, TOP, FRONT]; t += 0.2; leg("box-checked", [x - 0.6, TOP, z], 0.8);
    } else if (k === 6) {
      ride("box-over", x + 0.42, z); hit = t;
      leg("box-over", [x + 1.3, TOP, z], 0.5); stay("box-over", 0.2); leg("box-over", [x + 0.42, TOP, z], 0.45);
    } else {
      ride("box-over", x, z); hit = t; ride("box-over", END[0], FRONT);
    }
  }
  if (step === 8) for (let i = 0; i < 3; i++) {
    at = HANDS; t = 0.25 + i * 1.5;
    ride("box-over", END[0], FRONT, { n: i }); hit = t; leg("box-over", PILE[i], 0.4, { n: i, arc: 0.45 });
  }
  if (step === 0) stay("box-over", 0.1);
  return { legs, hit, fly, ends: t + (step === 6 ? 0.2 : 0.7) };
}

export async function mount(root) {
  const [layerCell, howCell] = [...root.querySelectorAll("dd")];
  let step = 0, home = 2, T = 0, run = story(0, home), held = null, clock = 0;
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [13, 44], at: [-0.2, 0.62, 0.2], wide: 9 } : { from: [12, 50], at: [-0.25, 0.7, 0.2], wide: 8.4 }, { cast: ["/assets/toys/layers.glb", "/assets/toys/courier.glb", "/assets/toys/worker.glb"], reach: 6 });

  for (const z of [BACK, FRONT]) {
    for (let x = -2; x < 2.1; x += 0.5) world.put("belt", [x, 0, z]);
    world.put("belt-end", [2.5, 0, z]); world.put("belt-end", [-2.5, 0, z], { turn: Math.PI });
  }
  const station = (name, k, more = {}, off = [0, 0, 0]) => world.put(name, [AT[k][0] + off[0], off[1], AT[k][1] + off[2]], { tap: String(k), ...more });
  const door = station("door", 1, { scale: 0.82 }), scan = station("scan", 2, { scale: 0.8 }), test = station("test", 3, { scale: 0.82 });
  const arm = station("arm", 4, { scale: 0.6 }, [0, 0, -0.85]), piston = station("piston", 5, { scale: 1.1 }, [0, 0, -0.8]);
  // The gate is a boom on a post: it stands up while a change passes and drops across the belt on a known mistake.
  station("hinge", 6, { scale: 0.75 }, [0, 0, -0.62]);
  const boom = station("boom", 6, { scale: 0.85 }, [0, 0.74, -0.62]);
  const note = world.put("note", [0, 0, 0], { turn: Math.PI, tap: "7" }), NOTE = [AT[7][0], 0, FRONT + 0.85];
  // The note is written: the kit's striped plate, turned so its stripes read as lines of text.
  const lines = world.put("lines", [0, 0.65, 0.004], { scale: 0.27 });
  lines.rotation.set(-1.37, Math.PI / 4, 0); note.add(lines);
  const agent = world.actor("courier", AGENT, { scale: 1.75, turn: 0.45 }), person = world.actor("worker", PERSON, { scale: 1.75, turn: 0.55, tap: "8" });
  const pools = Object.fromEntries(["box", "box-checked", "box-over"].map((name) => [name, world.many(name, 6)]));
  const s = { note: [...NOTE], size: 1, gate: 0 };

  function advance(dt, snap) {
    clock += dt; T = snap ? run.ends : Math.min(run.ends, T + dt);
    if (held) return;
    // On the last step the note flies to the layer that now holds its rule, and becomes part of it.
    let to = NOTE, size = 1, high = 0;
    if (step === 9) {
      const k = part(T, run.fly.t, run.fly.t + run.fly.takes), end = [AT[home][0], 0.4, AT[home][1]];
      to = NOTE.map((v, i) => mix(v, end[i], k)); high = Math.sin(k * Math.PI) * 1.5; size = 1 - part(k, 0.75, 1);
    }
    const rate = snap || step === 9 ? 1 : 1 - Math.exp(-dt * 9);
    s.note = s.note.map((v, i) => mix(v, to[i] + (i === 1 ? high : 0), rate)); s.size = mix(s.size, size, rate);
  }

  function show() {
    const { legs, hit, ends } = run, done = T >= ends, a = hit === null ? -1 : T - hit, k = step === 9 ? home : step;
    for (const pool of Object.values(pools)) pool.begin();
    // Of each box only the leg it is on now is drawn; a box that has arrived stays where its last leg ended.
    const now = new Map();
    for (const l of legs) if (T >= l.t) now.set(l.n ?? 0, l);
    if (step === 0) now.set(0, legs[0]);
    for (const l of now.values()) {
      const q = Math.min(1, (T - l.t) / l.takes);
      if (l.gone && q >= 1) continue;
      const spot = l.from.map((v, i) => mix(v, l.to[i], Math.max(0, q)));
      let tip = 0;
      if (l.arc) spot[1] += Math.sin(q * Math.PI) * l.arc;
      if (l.falls) { spot[1] = mix(l.from[1], 0, q * q); tip = q * Math.PI / 2; spot[1] += Math.sin(tip) * 0.16; }
      pools[l.look].add(spot, 0, SIZE, tip);
    }
    for (const pool of Object.values(pools)) pool.end();

    const acting = (n, long = 0.8) => k === n && a >= 0 && a < long ? a / long : 0;
    door.rotation.z = Math.sin(acting(1, 0.5) * Math.PI * 4) * 0.05;
    scan.position.y = -Math.sin(acting(2) * Math.PI) * 0.22;
    test.position.y = Math.abs(Math.sin(acting(3, 0.7) * Math.PI * 4)) * 0.06;
    const reach = k === 4 && a >= -0.4 ? part(a, -0.4, 0.4) * (1 - part(a, 1.4, 2)) : 0;
    ["element-b", "element-d", "element-f"].forEach((n, i) => { arm.joint(n).rotation.x = mix([-0.5, 1.5, 0.9][i], [0.75, 1.1, 0.5][i], reach); });
    arm.joint("element-a").rotation.y = mix(0, -0.6, k === 4 ? part(a, 0.5, 1.3) : 0);
    piston.slide("top", "y", Math.sin(acting(5, 0.7) * Math.PI) * 0.35);
    s.gate = mix(s.gate, +(k === 6 && a > -0.5), world.still.matches ? 1 : 0.15);
    boom.rotation.x = s.gate * Math.PI / 2;
    note.position.set(...s.note); note.scale.setScalar(Math.max(0.001, s.size)); note.visible = s.size > 0.02;

    const caught = step === 8 ? [...now.values()].filter((l) => PILE.includes(l.to)).length : 0;
    agent.act("holding-both", +(step === 0)); agent.act("idle", +(step !== 0));
    const lifts = step === 8 && !done && hit !== null;
    person.act("pick-up", +lifts); person.act("idle", +!lifts);

    // The names behind the back belt stand on one line of the screen, and so do the names in front of the front one.
    const phone = root.clientWidth <= 600, high = world.spot([AT[4][0], 2.2, BACK - 0.2])[1], low = world.spot([AT[5][0], 0, FRONT + (phone ? 0.83 : 0.75)])[1];
    const above = (x) => { const a = world.spot([x, 1, BACK - 0.2])[1], b = world.spot([x, 2, BACK - 0.2])[1]; return [x, 1 + (high - a) / (b - a), BACK - 0.2]; };
    const below = (x) => { const a = world.spot([x, 0, FRONT])[1], b = world.spot([x, 0, FRONT + 1])[1]; return [x, 0, FRONT + (low - a) / (b - a)]; };
    world.say("agent", "agent<br><small>&nbsp;</small>", above(AGENT[0]));
    world.say("person", step === 8 ? `human review<br><small>${caught ? `caught ${caught}` : "waiting"}</small>` : "human review", below(PERSON[0] + 0.1), step === 8 ? "toy__late toy__below" : "toy__below");
    const n = step === 8 ? 0 : k, front = n && AT[n][1] === FRONT;
    const where = !n ? [0, 0, 0] : front ? below(AT[n][0] + (n === 7 ? 1.1 : 0)) : above(AT[n][0] + (n === 1 ? (phone ? 0.65 : 0.4) : 0));
    world.say("layer", n ? `${NAMES[n]}<br><small>layer ${n}</small>` : "", where, front ? "toy__below" : "");
    const layer = step === 0 ? "all seven" : step === 8 ? "none" : `${k} of 7`;
    const how = step === 0 ? "a mistake" : step === 7 ? "only if it is read" : step === 8 ? "a person, each time" : done ? "by itself" : "checking";
    if (layerCell.textContent !== layer) layerCell.textContent = layer;
    if (howCell.textContent !== how) howCell.textContent = how;
  }

  const go = steps(root, (to) => { step = to; run = story(step, home); T = 0; if (step !== 9) home = 2; world.wake(); });
  // The note goes where the finger goes; dropped on a layer it becomes that layer's check. A tap on a layer tries it.
  const { canvas } = world;
  const tapped = (e) => { const tag = world.under(e); return tag ? +tag : 0; };
  canvas.addEventListener("pointerdown", (e) => { const k = tapped(e); if (k) { held = { k, x: e.clientX, y: e.clientY, moved: false }; canvas.setPointerCapture(e.pointerId); e.preventDefault(); world.wake(); } });
  canvas.addEventListener("pointermove", (e) => {
    const k = tapped(e);
    canvas.style.cursor = held?.moved ? "grabbing" : k === 7 ? "grab" : k ? "pointer" : "";
    if (!held || held.k !== 7 || Math.hypot(e.clientX - held.x, e.clientY - held.y) < 8) return;
    held.moved = true;
    const p = world.world(e, { y: 0 });
    if (p) { s.note = [Math.max(-2.6, Math.min(2.4, p[0])), 0.25, Math.max(-1.6, Math.min(2, p[2]))]; s.size = 1; }
    world.wake();
  });
  canvas.addEventListener("pointerup", () => {
    if (!held) return;
    const { k, moved } = held; held = null;
    if (!moved) return go(k);
    const near = [1, 2, 3, 4, 5, 6].map((n) => [Math.hypot(s.note[0] - AT[n][0], s.note[2] - AT[n][1]), n]).sort((a, b) => a[0] - b[0])[0];
    if (near[0] < 0.9) { home = near[1]; go(9); } else world.wake();
  });
  canvas.addEventListener("pointercancel", () => { held = null; world.wake(); });
  canvas.addEventListener("touchstart", (e) => { if (tapped(e.touches[0])) { e.preventDefault(); e.stopPropagation(); } }, { passive: false });

  go(0);
  const frame = (dt) => { advance(dt, world.still.matches); agent.live(dt); person.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ step, home, T, ends: run.ends }), frame: (seconds = 1 / 60) => { for (let t = 0; t < seconds; t += 1 / 60) { advance(1 / 60); agent.live(1 / 60); person.live(1 / 60); } show(); world.draw(); } };
}
