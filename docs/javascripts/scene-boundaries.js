/* The picture in section "Execution boundaries" of the three-runtimes post: one repair task walks the same loop through a workshop, and each part
   is named after what owns it. The reader breaks the loop with a cone and puts a fence, the sandbox, around the tool. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const RUNTIMES = [
  { owner: "TypeScript host", loop: "Python kernel", gate: "extension gate", weak: true, runs: "your OS account", boxed: "external sandbox",
    kept: ["Python namespace", "session artifact", "Continual Harness"], check: { loop: ["kernel state"], kept: ["child registry"], runs: ["file side effects"] } },
  { owner: "One personal service", loop: "AIAgent loop", gate: "command approval", runs: "local terminal", boxed: "container backend",
    kept: ["session database", "MEMORY.md", "skills"], check: { kept: ["session write", "index", "memory scope"], runs: ["terminal backend"] } },
  { owner: "Gateway", loop: "embedded runtime", gate: "exec policy", runs: "Gateway host", boxed: "sandbox",
    kept: ["transcript", "workspace files", "memory index"], check: { owner: ["session routing"], kept: ["transcript", "memory provenance", "plugin state"] } },
];
// The loop is an ellipse on the floor; an angle in degrees says where on it. Model at 180, gate 270, tool 360, saved 90.
const MID = -0.8, CZ = 0.15, RX = 1.4, RZ = 0.8;
const at = (deg, y = 0, out = 1) => [MID + out * RX * Math.cos(deg * Math.PI / 180), y, CZ + out * RZ * Math.sin(deg * Math.PI / 180)];
// The gate stands inside the loop, so that the carrier passes behind it and never hides it.
// Where the carrier rests on its round, in degrees.
const RESTS = [0, 90, 180, 240];
// The four handoffs: where the cone stands, where the carrier stops short of it, and what has happened by then.
const STOPS = [
  { cone: 180, out: 1.55, stop: 135, name: "model call", files: "unchanged", record: "no result" },
  { cone: 20, out: 1.2, stop: 320, name: "tool", files: "half done?", record: "no result" },
  { cone: 38, out: 1.5, stop: 345, name: "result", files: "changed", record: "not written" },
  { cone: 166, out: 1.7, stop: 116, name: "next context", files: "changed", record: "written" },
];
const PARK = [-2.95, 0, 0.95], ARM = [1.84, 0, 0], GATE = [MID - 0.1, 0, 0.02];
// Where the files, the network pipe and the credentials stand, the three things a tool can reach.
const REACH = [[2.95, 0, -1.2], [3.55, 0, -0.1], [3.05, 0, 1.1]];
// The three places of the saved state: earlier turns fill two, this turn's record the third.
const SLOTS = [-1.1, -0.45, 0.2].map((x) => [MID + x, 0, 1.7]), PAD = 0.06;
// Shoulder, elbow and wrist of the arm, folded over its own foot, at work beside it, and stretched out.
const FOLDED = [-0.25, 1.2, 1.1], WORK = [0.35, 1.0, 0.8], HELD = [-0.4, 0.9, 1.7], OUT = [0.85, 0.75, 0.55];

// A label place on one screen line across the stage, against the camera's small turn of 6 degrees.
const level = (x) => [x, 2.05, -0.3 - x * Math.tan(6 * Math.PI / 180)];

const ease = (from, to, dt, rate = 5) => Math.abs(to - from) < 0.002 ? to : mix(from, to, 1 - Math.exp(-dt * rate));
const turn = (from, to, dt, rate = 8) => from + ease(0, Math.atan2(Math.sin(to - from), Math.cos(to - from)), dt, rate);

const write = (node, words) => { if (node.textContent !== words) node.textContent = words; };

export async function mount(root) {
  const picks = [...root.querySelectorAll("[data-run]")], wall = root.querySelector("[data-box]"), move = root.querySelector("[data-stop]");
  const cells = [...root.querySelectorAll("dl > div")].map((d) => [...d.children]);
  const named = root.querySelector("[data-ask]"), weak = root.querySelector("[data-weak]");
  let run = 0, step = 0, stop = 2, boxed = false, held = false, clock = 0;
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [6, 38], at: [0.05, 0.65, 0.25], wide: 9 } : { from: [6, 44], at: [0.05, 0.6, 0.25], wide: 8.1 }, { cast: ["/assets/toys/boundaries.glb", "/assets/toys/courier.glb"], reach: 6 });

  world.put("screen", [-2.75, 0, -0.2], { turn: 0.5, scale: 1.35 });
  const lever = world.put("gate", GATE, { scale: 2.3 });
  const arm = world.put("arm", ARM, { scale: 0.78 });
  SLOTS.forEach((at) => world.put("store", at, { scale: 0.58 }));
  const records = SLOTS.map(([x, , z]) => world.put("box-checked", [x, PAD, z], { scale: 0.66 }));
  for (const [x, y, z] of [[0, 0, -0.16], [0.03, 0, 0.34], [0.01, 0.46, 0.07]]) world.put("box", [REACH[0][0] + x, y, REACH[0][2] + z], { scale: 0.82 });
  world.put("pipe", REACH[1], { scale: 0.65, turn: Math.PI / 2 });
  world.put("secret", REACH[2], { scale: 0.85, turn: -0.5 });
  const fences = [[ARM[0] - 0.74, 0, 0], [ARM[0] + 0.74, 0, 0], [ARM[0], -0.74, Math.PI / 2], [ARM[0], 0.74, Math.PI / 2]].map(([x, z, t]) => world.put("fence", [x, 0, z], { turn: t }));
  const cone = world.put("cone", PARK, { scale: 2.1, tap: "break" });
  const courier = world.actor("courier", at(180), { scale: 1.9 }), box = world.put("box-checked", [0, 0, 0], { scale: 0.75 });

  const s = { deg: 180, face: 0, walk: 0, carry: 1, lever: 0, fence: 0, saved: 0, yaw: -1.9, pose: [...FOLDED], cone: [...PARK] };
  const target = () => step === 1 ? STOPS[stop].stop : step >= 2 ? 325 : null;

  function advance(dt, snap) {
    clock += dt;
    const k = snap ? 1e3 : dt, goal = target(), before = s.deg;
    // Forward only, the way the task runs. On the first step it goes round, resting a moment at each station,
    // at the gate a little short of it so that the lever is in view.
    if (goal === null) { if (snap) s.deg = 180; else s.deg = (s.deg + dt * 62 * (0.25 + 0.75 * Math.min(1, Math.min(...RESTS.map((r) => Math.abs(((s.deg - r + 540) % 360) - 180))) / 22))) % 360; }
    else {
      // To the break it walks forward, as the task runs; to the tool after an approval, the short way.
      const left = step === 1 ? (goal - s.deg + 360) % 360 : (goal - s.deg + 540) % 360 - 180, far = Math.abs(left), by = snap ? far : Math.min(far, dt * 140 * Math.min(1, 0.2 + far / 40));
      s.deg = (s.deg + Math.sign(left) * by + 360) % 360;
    }
    s.walk = ease(s.walk, +(Math.abs(s.deg - before) > 0.05 && !snap), k, 10);
    const a = s.deg * Math.PI / 180;
    const way = Math.sign(((s.deg - before + 540) % 360) - 180) || 1;
    s.face = turn(s.face, s.walk > 0.5 ? Math.max(-0.9, Math.min(0.9, Math.atan2(-RX * Math.sin(a) * way, RZ * Math.cos(a) * way))) : 0.1, k);
    s.carry = ease(s.carry, +(step < 2), k, 6);
    s.lever = ease(s.lever, +(step >= 2 || goal === null && s.deg > 225 && s.deg < 345), k);
    s.fence = ease(s.fence, +boxed, k, 4);
    s.saved = ease(s.saved, +(step === 1 ? STOPS[stop].record === "written" && s.walk < 0.5 : step === 0 && s.deg > 95 && s.deg < 300), k, 6);
    // The arm: at work when the task is there, and after the approval it goes to whatever it can touch.
    let aim = -1.9, pose = FOLDED;
    if (goal === null && (s.deg > 325 || s.deg < 35) || step === 1 && stop === 1) { pose = WORK; aim = -1.57 + (snap || step === 1 ? 0 : Math.sin(clock * 5) * 0.25); }
    if (step >= 2) {
      const i = snap ? 2 : Math.min(2, Math.floor(s.since / 0.9)), [x, , z] = REACH[i];
      aim = boxed ? 1.2 : Math.atan2(x - ARM[0], z - ARM[2]); pose = boxed ? HELD : OUT;
    }
    s.since = (s.since || 0) + dt;
    s.yaw = turn(s.yaw, aim, k, 6); s.pose = s.pose.map((v, i) => ease(v, pose[i], k, 6));
    if (!held) { const to = step === 1 ? at(STOPS[stop].cone, 0, STOPS[stop].out) : PARK; s.cone = s.cone.map((v, i) => ease(v, to[i], k, 8)); }
  }

  function show() {
    const now = RUNTIMES[run], halted = step === 1, reach = step >= 2;
    const [x, , z] = at(s.deg);
    courier.position.set(x, 0, z); courier.rotation.y = s.face;
    courier.act("walk", s.walk * (1 - s.carry)); courier.act("holding-both", s.carry); courier.act("idle", (1 - s.walk) * (1 - s.carry));
    const bob = s.walk * Math.abs(Math.sin(clock * 9)) * 0.05;
    courier.position.y = bob;
    // Carried in the hands, then handed to the tool and set down at its foot.
    const k = 1 - s.carry;
    box.position.set(mix(x + Math.sin(s.face) * 0.52, ARM[0] - 0.05, k), mix(0.5 + bob, 0, k) + Math.sin(k * Math.PI) * 0.45, mix(z + Math.cos(s.face) * 0.52, 0.3, k));
    box.rotation.y = s.face * s.carry;
    lever.joint("handle").rotation.z = mix(0.6, -0.6, s.lever);
    arm.joint("element-a").rotation.y = s.yaw;
    ["element-b", "element-d", "element-f"].forEach((n, i) => { arm.joint(n).rotation.x = s.pose[i]; });
    fences.forEach((o, i) => { const g = part(s.fence, i * 0.12, 0.64 + i * 0.12); o.visible = g > 0.01; o.scale.set(g, 0.85 * g, 1.36 * g); });
    const third = records[2], [sx, , sz] = SLOTS[2];
    third.visible = s.saved > 0.01; third.scale.setScalar(0.66 * s.saved); third.position.set(sx, PAD + (1 - s.saved) * 0.7, sz);
    cone.position.set(...s.cone);

    picks.forEach((b, i) => b.setAttribute("aria-pressed", i === run));
    wall.setAttribute("aria-pressed", boxed);
    // Each part under the name the runtime gives it. Only the label of the cone, which the reader drags, moves.
    world.say("loop", `loop<br><small>${now.loop}</small>`, level(-2.85));
    world.say("gate", `gate<br><small>${now.gate}</small>`, level(GATE[0]));
    world.say("tool", `tool<br><small>${boxed ? now.boxed : now.runs}</small>`, level(ARM[0]), reach && !boxed ? "toy__late" : "");
    world.say("store", `saved state<br><small>${now.kept[0]}</small>`, [SLOTS[0][0] + 0.3, 0, 2.05], "toy__below");
    world.say("break", halted && !held ? `break<br><small>${STOPS[stop].name}</small>` : "break", [s.cone[0], 0, s.cone[2] + 0.45], "toy__hot toy__below");
    world.say("reach", "files<br><small>credentials</small>", [3.05, 0, 1.6], "toy__below");

    // Under the canvas, what belongs to the whole run, and the names that change inside the step texts.
    const rows = halted ? [["Files", STOPS[stop].files], ["Record", STOPS[stop].record]]
      : [step === 0 ? ["Owner", now.owner] : ["Reach", boxed ? "mount and allow" : "files, credentials"], ["Sandbox", boxed ? "on" : "off"]];
    rows.forEach(([name, value], i) => { const [dt, dd] = cells[i]; write(dt, name); write(dd, value); });
    const ask = ["owner", "loop", "kept", "runs"].flatMap((where) => now.check[where] || []);
    write(named, `${ask.slice(0, -1).join(", ")} and ${ask.at(-1)}`);
    write(weak, now.weak ? "Prime’s gate is not proven on by default." : "");
  }

  const go = steps(root, (to) => { step = to; stop = 2; boxed = to === 3; s.since = 0; world.wake(); });
  const set = (to) => { go(to, true); step = to; s.since = 0; world.wake(); };
  const halt = (i) => { if (step !== 1) set(1); stop = i; world.wake(); };
  picks.forEach((b, i) => { b.onclick = () => { run = i; s.since = 0; world.wake(); }; });
  wall.onclick = () => { boxed = !boxed; set(boxed ? 3 : 2); };
  move.onclick = () => halt(step === 1 ? (stop + 1) % STOPS.length : stop);

  // The cone under the finger goes where the finger goes, and lands on the nearest handoff.
  const { canvas } = world, over = (e) => world.under(e) === "break";
  const drop = (e) => {
    const p = world.world(e, { y: 0 }); if (!p) return;
    s.cone = [Math.max(-3.2, Math.min(2, p[0])), 0.15, Math.max(-1.3, Math.min(1.6, p[2]))];
    const far = STOPS.map(({ cone: c, out }) => { const [x, , z] = at(c, 0, out); return Math.hypot(p[0] - x, p[2] - z); });
    halt(far.indexOf(Math.min(...far)));
  };
  canvas.addEventListener("pointerdown", (e) => { if (over(e)) { held = true; canvas.setPointerCapture(e.pointerId); e.preventDefault(); world.wake(); } });
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = held ? "grabbing" : over(e) ? "grab" : ""; if (held) drop(e); });
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { held = false; world.wake(); });
  canvas.addEventListener("touchstart", (e) => { if (over(e.touches[0])) { e.preventDefault(); e.stopPropagation(); } }, { passive: false });

  go(0);
  const frame = (dt) => { advance(dt, world.still.matches); courier.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ step, stop, boxed, run, deg: s.deg }), frame: (seconds = 1 / 60) => { for (let t = 0; t < seconds; t += 1 / 60) { advance(1 / 60); courier.live(1 / 60); } show(); world.draw(); } };
}
