/* The opening picture of the agentic KV post: the pool is a belt, and its size decides how long a block rides on it.
   Four sessions come back after their pause. Each takes its block from the belt, or finds that it fell off the end. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const RATE = 3.5, DAY = 1440;  // TB written an hour; minutes
const DRAM = 42150, NVME = 59000;  // dollars a TB; dollars for the writes of five years, for any pool up to a day
const PAUSES = [[1, "tool call", "a tool call"], [10, "build", "a build"], [60, "meeting", "a meeting"], [900, "next morning", "the next morning"]];
const STEPS = [5, 1.8 / RATE * 60, DAY];
const SHORT = 0.36, LEFT = -3.9, RIGHT = 4.1;  // the time axis: its first minute and its ends on the stage
const TOP = 0.4, SIZE = 0.72, SPEED = 0.8, GAP = 0.86, BACK = -1.3, FALL = 1.3;

const span = (m) => m < 1.5 ? "a minute" : m < 59.5 ? `${Math.round(m)} minutes` : m < 1439 ? `${(m / 60).toFixed(m < 600 ? 1 : 0)} hours` : "a day";
const money = (d) => d >= 1e6 ? `$${(d / 1e6).toFixed(1)} million` : `$${(Math.round(d / 1000) * 1000).toLocaleString("en")}`;
const pool = (m) => { const tb = RATE * m / 60; return tb < 1 ? `${Math.round(tb * 1000)} GB` : `${tb < 10 ? tb.toFixed(1) : Math.round(tb)} TB`; };
const where = (m) => LEFT + (RIGHT - LEFT) * Math.log(m / SHORT) / Math.log(DAY / SHORT), when = (x) => SHORT * (DAY / SHORT) ** ((x - LEFT) / (RIGHT - LEFT));

export async function mount(root) {
  const size = root.querySelector("input"), out = root.querySelector("[data-size]"), dram = root.querySelector("[data-dram]"), nvme = root.querySelector("[data-nvme]");
  const texts = [...root.querySelectorAll("li")], parts = texts.map((li) => li.querySelectorAll("p")), written = parts.map((ps) => [...ps].map((p) => p.textContent));
  const say = (step, ...words) => words.forEach((w, i) => { parts[step][i].textContent = w; });
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [12, 33], at: [0.1, 1.0, -0.1], wide: 11.2 } : { from: [24, 38], at: [0.05, 1.15, -0.1], wide: 11 }, { cast: ["/assets/toys/kv.glb", "/assets/toys/robot.glb"], reach: 7.5 });
  world.put("machine-window", [LEFT - 0.45, 0, 0]);
  const belt = world.many("belt", 20, "end"), tail = world.put("belt-end", [0, 0, 0], { tap: "end" }), boxes = world.many("box", 24), taken = world.many("box-checked", PAUSES.length);
  const pull = [-1, 1].map((s) => world.put("arrow", [0, 0, 0], { turn: s < 0 ? 0 : Math.PI, scale: 0.62, tap: "end" }));
  const sessions = PAUSES.map(([m]) => ({ m, x: where(m), robot: world.actor("robot", [where(m), 0, BACK], { scale: 1.5 }), has: 0, sad: 0 }));
  let keep = STEPS[0], end = 0, ride = 20, spill = [], held = null;  // spill: the blocks that fell off the end, with their age in seconds; held: from the finger to the end of the belt

  const goal = () => where(keep) + 0.12;
  function move(dt) {
    const before = end, old = ride;
    end = Math.abs(goal() - end) < 0.002 ? goal() : mix(end, goal(), 1 - Math.exp(-dt * 6)); ride += dt * SPEED;
    // Every block whose place passed the end in this step falls: the belt carried it there, or the end came in.
    const from = Math.ceil((LEFT + old - before) / GAP - 1e-6), to = Math.ceil((LEFT + ride - end) / GAP - 1e-6);
    for (let i = to - 1; i >= Math.max(from, to - 10); i--) spill.push({ i, x: Math.max(end, LEFT + old - i * GAP), age: 0 });
    for (const s of spill) { s.age += dt; s.x = Math.max(s.x, end); }  // a belt that grows pushes them along
    spill = spill.filter((s) => s.age < FALL);
    for (const s of sessions) { const to = +(s.m <= keep && end > s.x); s.has += Math.sign(to - s.has) * Math.min(Math.abs(to - s.has), dt / 0.55); }
  }

  function show() {
    belt.begin(); for (let x = end - 0.5; x > LEFT - 0.5; x -= 0.5) belt.add([x, 0, 0]); belt.end();
    tail.position.x = end; pull.forEach((o, i) => { o.position.set(end + (i ? 0.3 : -0.3), 0, 0.98); o.scale.setScalar(held !== null ? 0.7 : 0.62); });
    boxes.begin(); taken.begin();
    for (let i = Math.floor(ride / GAP); ; i--) { const x = LEFT + ride - i * GAP; if (x > end) break; boxes.add([x, TOP, 0], 0, SIZE); }
    for (const s of spill) {
      // Over the edge, down to the floor, and gone.
      const t = s.age, fall = Math.max(0, t - 0.1), y = Math.max(0, TOP - 4.2 * fall * fall), tip = -Math.min(Math.PI / 2, t * 3.6), gone = part(t, FALL - 0.35, FALL), h = 0.55 * SIZE;
      const lift = Math.abs(Math.sin(tip)) * h / 2;  // a box turns about the middle of its base, so a tipped one is raised to lie on the floor
      boxes.add([s.x + Math.min(t, 0.45) * 1.05 + 0.1, y + lift, 0], 0, SIZE * (1 - gone), 0, tip);
    }
    for (const s of sessions) {
      const k = part(s.has, 0, 1);
      if (k > 0.01) taken.add([s.x, mix(TOP, 0.3, k) + Math.sin(k * Math.PI) * 0.5, mix(-0.3, BACK + 0.45, k)], 0, mix(SIZE, 0.62, k) * Math.min(1, k * 8));
      s.robot.act("holding-both", k); s.robot.act("emote-no", 1 - k);
    }
    boxes.end(); taken.end();
    for (const s of sessions) { const [, name] = PAUSES.find(([m]) => m === s.m), ok = s.has > 0.5; world.say(name, `${name}<br><small>${ok ? "0.84 s" : "7.7 s"}</small>`, [s.x, 1.5, BACK], ok ? "" : "toy__late"); }
    world.say("pool", "KV blocks", [LEFT - 0.45, 1.72, 0]);
    world.say("end", `kept ${span(keep)}`, [end, 0, 1.2], "toy__hot toy__below");
  }

  const words = () => {
    size.value = Math.round(Math.log(keep) / Math.log(DAY) * 1000); out.textContent = pool(keep);
    size.setAttribute("aria-valuetext", `${out.textContent}, keeps a block ${span(keep)}`);
    dram.textContent = money(DRAM * RATE * keep / 60); nvme.textContent = `about ${money(NVME)}`;
    if (world.still.matches) { end = goal(); spill = []; for (const s of sessions) s.has = +(s.m <= keep); }
    world.wake();
  };
  const go = steps(root, (step) => { say(step, ...written[step]); keep = STEPS[step]; words(); });
  /* The reader's own size: the text beside the picture is about that size, until a step is chosen again. */
  const set = (minutes) => {
    keep = Math.min(DAY, Math.max(1, minutes));
    const at = keep < 10 ? 0 : keep < 900 ? 1 : 2, reached = PAUSES.filter(([m]) => m <= keep).at(-1)[2];
    say(at, `${pool(keep)} covers ${reached}`, `A block stays for ${span(keep)}. ${DRAM * RATE * keep / 60 < NVME ? "A pool this small costs less in DRAM." : "From about 24 minutes on, NVMe costs less than DRAM."}`);
    go(at, true); words();
  };
  size.oninput = () => set(DAY ** (size.value / 1000));

  const { canvas } = world, over = (e) => world.under(e) === "end";
  canvas.addEventListener("pointerdown", (e) => { if (over(e)) { held = goal() - world.world(e, { y: TOP })[0]; canvas.setPointerCapture(e.pointerId); e.preventDefault(); world.wake(); } });
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = held !== null ? "grabbing" : over(e) ? "grab" : ""; if (held !== null) { const p = world.world(e, { y: TOP }); if (p) set(when(p[0] + held - 0.12)); } });
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { held = null; world.wake(); });
  canvas.addEventListener("touchstart", (e) => { if (over(e.touches[0])) { e.preventDefault(); e.stopPropagation(); } }, { passive: false });

  go(0); end = goal(); for (const s of sessions) s.has = +(s.m <= keep);
  const run = (seconds) => { for (let t = 0; t < seconds; t += 1 / 60) move(1 / 60); };
  const frame = (dt) => { if (dt) move(dt); for (const s of sessions) s.robot.live(dt * 0.8); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ keep, end, spill }), frame: (seconds = 1 / 60) => { run(seconds); frame(1 / 60); world.draw(); } };
}
