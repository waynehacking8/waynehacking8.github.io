/* The opening picture of the TensorRT-LLM post: each operation of a step drives to the GPU on its own small truck, and a
   barrier stands for the launch a truck needs. With a CUDA Graph one lorry carries the whole step under one lift. The
   reader sets the load: more requests are more crates and longer work. The timing is a schematic; the speeds are
   measured (repo README, study 2). */
import { steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const OPS = 4, LAUNCH = .9, WORK = [.25, 2.4], SPEEDUP = 5;  // operations in a step; seconds of a launch, of an operation; units a second
const STEPS = [[0, 0], [1, 0], [0, 1], [1, 1]];  // graph, many
const SPEED = [[374, 300], [13802, 22783]];  // tokens a second at 1 and at 128 requests: TensorRT-LLM with CUDA Graphs, vLLM
const DEPOT = -4.2, GPU = 4.2, FACE = 2.5, SHED = 1.4, GAP = .2;  // places along the road; a shed is two machines long
const KIND = [{ part: "car", scale: .55, long: 1.51, ops: 1, at: [-.45] }, { part: "lorry", scale: .65, long: 2.11, ops: OPS, at: [-.78, -.42, -.06, .3] }];
const BED = .42, CRATE = .55, HINGE = [0, .8, -1.3], CUBE = .3;

export async function mount(root) {
  const [many, graph] = root.querySelectorAll("[aria-pressed]");
  const out = Object.fromEntries(["ours", "theirs", "at"].map((n) => [n, root.querySelector(`[data-${n}]`)]));
  const box = root.querySelector(".toy");
  const world = await stage(box, (wide) => wide > 600 ? { from: [-12, 36], at: [0, .5, .3], wide: 13.2 } : { from: [-28, 44], at: [-.25, .3, .2], wide: 13 },
    { cast: ["/assets/toys/trtllm.glb", "/assets/toys/trtllm-road.glb", "/assets/toys/factory.glb", "/assets/toys/kimi.glb"], reach: 8 });

  // Long enough to hide a whole lorry, so that nothing appears or vanishes in the open.
  for (const x of [-.6 * SHED, .6 * SHED]) {
    world.put("machine-window", [DEPOT + x, 0, 0], { scale: SHED, tap: "load" });
    world.put("machine-window", [GPU + x, 0, 0], { scale: SHED });
  }
  const road = world.many("road", 6);
  road.begin(); for (let x = -4; x <= 4; x += 2) road.add([x, 0, 0], 0, 2); road.end();
  world.put("piston-thin-round", [HINGE[0], 0, HINGE[2]], { scale: .8, tap: "bar" });
  const stripes = world.many("mark", 4, "bar"), plain = world.many("box", 4, "bar"), crates = world.many("box-checked", 40);
  const pool = KIND.map((k, i) => Array.from({ length: i ? 3 : 6 }, () => { const o = world.put(k.part, [0, 0, 0], { turn: Math.PI / 2, scale: k.scale });
    for (let w = 1; w <= 4; w++) { const wheel = world.put(`${k.part}00${w}`); o.add(wheel.children[0]); wheel.removeFromParent(); }  // the kit's wheels are parts beside the body
    o.visible = false; return o;
  }));

  let now = [0, 0], fleet = [], busy = 0, clock = 0, lift = 0, load = 0;
  function reset() { fleet = []; busy = clock = 0; lift = 0; load = now[1]; }

  function move(dt) {
    load += (now[1] - load) * (1 - Math.exp(-dt * 5));
    busy = Math.max(0, busy - dt);
    const gone = fleet.find((v) => v.launched), front = fleet.find((v) => !v.launched && !v.back);
    // A truck of the other kind that has not left yet backs into the depot.
    for (const v of fleet) if (!v.launched && v.kind !== now[0]) v.back = true;
    const last = fleet.at(-1), kind = KIND[now[0]];
    if (!last || (!last.back && last.x - KIND[last.kind].long / 2 - GAP > DEPOT + kind.long / 2)) fleet.push({ kind: now[0], x: DEPOT, v: 0, launched: false, back: false });
    let ahead = Infinity;
    for (const v of fleet) {
      const { long } = KIND[v.kind];
      let to = v.back ? DEPOT : v.launched ? (busy > 0 ? FACE - long / 2 - .15 : GPU) : -.3 - long / 2;
      if (!v.back) to = Math.min(to, ahead - long / 2 - GAP);
      const d = to - v.x, speed = Math.sign(d) * Math.min(SPEEDUP, Math.abs(d) * 5 + .4);
      v.x = Math.abs(speed * dt) >= Math.abs(d) ? to : v.x + speed * dt;
      v.rest = v.x === to;
      ahead = v.back ? ahead : v.x - long / 2;
    }
    // The launch: the barrier's wait, then it lifts for one truck.
    if (!gone && front && front.rest && front.x > -.35 - KIND[front.kind].long / 2 && lift < .05) { clock += dt; if (clock >= LAUNCH) { front.launched = true; clock = 0; } }
    const open = fleet.some((v) => v.launched && v.x - KIND[v.kind].long / 2 < .2);
    lift += (+open - lift) * (1 - Math.exp(-dt * 12));
    fleet = fleet.filter((v) => {
      if (v.launched && v.x >= GPU) { busy = WORK[now[1]] * KIND[v.kind].ops; return false; }
      return !(v.back && v.x <= DEPOT);
    });
  }

  const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
  function show() {
    stripes.begin(); plain.begin(); crates.begin();
    const angle = lift * 1.25;
    for (let i = 0; i < 7; i++) {
      const d = i * CUBE + .15;
      (i % 2 ? plain : stripes).add([HINGE[0], HINGE[1] + Math.sin(angle) * d, HINGE[2] + Math.cos(angle) * d], 0, .66, -angle);
    }
    const used = [0, 0];
    for (const v of fleet) {
      const k = KIND[v.kind], o = pool[v.kind][used[v.kind]++];
      if (!o) continue;
      o.visible = true; o.position.set(v.x, .04, 0);
      for (const at of k.at) for (let j = 0; j < 3; j++) {
        const size = CRATE * (j ? load : 1);
        if (size > .05) crates.add([v.x + at, BED + j * .55 * CRATE * load, 0], 0, size);
      }
    }
    pool.forEach((list, i) => list.forEach((o, n) => { if (n >= used[i]) o.visible = false; }));
    stripes.end(); plain.end(); crates.end();

    const [on, heavy] = now, waits = busy <= 0, speed = SPEED[heavy];
    world.say("launch", `launch<br><small>${on ? 1 : OPS} a step</small>`, [HINGE[0], 0, 1.35], "toy__below");
    world.say("gpu", `GPU<br><small>${waits ? "waits" : "works"}</small>`, [GPU, 0, 1.35], waits ? "toy__below toy__late" : "toy__below");
    world.say("load", `${heavy ? "many" : "few"} requests${heavy ? "<br><small>more waiting</small>" : ""}`, [DEPOT, 0, 1.6], "toy__below");
    put(out.ours, on ? speed[0].toLocaleString("en") : "no data");
    put(out.theirs, on ? speed[1].toLocaleString("en") : "no data");
    put(out.at, on ? `tokens a second at ${heavy ? "128 requests" : "1 request"}` : "speeds measured with the graph on");
  }

  const set = (to) => {
    now = to.slice(); many.setAttribute("aria-pressed", !!now[1]); graph.setAttribute("aria-pressed", !!now[0]);
    clock = 0;
    // At rest without motion: one moment of the run that tells the step apart.
    if (world.still.matches) { reset(); for (let t = 0; t < (now[0] ? 4.6 : 4.2); t += 1 / 60) move(1 / 60); }
    world.wake();
  };
  const go = steps(root, (step) => set(STEPS[step]));
  // The two switches name a step, and the text follows.
  const flip = (g, m) => { go(STEPS.findIndex(([a, b]) => a === g && b === m), true); set([g, m]); };
  graph.onclick = () => flip(1 - now[0], now[1]);
  many.onclick = () => flip(now[0], 1 - now[1]);
  world.canvas.addEventListener("click", (e) => { const what = world.under(e); if (what === "bar") graph.click(); if (what === "load") many.click(); });
  world.canvas.addEventListener("pointermove", (e) => { world.canvas.style.cursor = world.under(e) ? "pointer" : ""; });

  go(0);
  reset();
  const frame = (dt) => { if (dt && !world.still.matches) move(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ now, busy, fleet: fleet.length }), frame: (seconds = 1 / 60) => { for (let t = 0; t < seconds; t += 1 / 60) move(1 / 60); show(); world.draw(); } };
}
