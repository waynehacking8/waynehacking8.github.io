/* The picture in the section on the five-step frame of the harness interview post: one flight booking on a workshop floor. The request rides the back
   belt through the booking tool into the database, and the reply rides the front belt back to the agent. The reader puts
   a cone on the reply belt, places the control and says whether the model follows it. The post gives no rates, so a run
   is one story and nothing is counted but its rows. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const FRAME = ["1 Task", "2 Parts", "3 Failures", "4 Controls", "5 Eval"];  // the post's five steps
const FRAME_AT = [0, 2, 3, 3, 4];  // which of them each step of the picture is about
const PRESET = [{ lost: false, control: 0, skips: false }, { lost: true, control: 0, skips: false }, { lost: true, control: 1, skips: true },
  { lost: true, control: 2, skips: true }, { lost: true, control: 2, skips: true }];

// Places on the floor: the back belt takes the request and the front one the reply.
const TOP = 0.4, BACK = -0.9, FRONT = 1.4, PAD = 0.1, SIZE = 0.68;
const HOME = [-2.85, 0, 0.05], HANDS = [-2.4, 0.6, 0.1], MACHINE = [-0.3, TOP, BACK], GATE = [1.25, 0, -0.2];
const ROWS = [[2.55, PAD, BACK], [3.35, PAD, BACK]];
const SHUT = [GATE[0] - 0.55, TOP, BACK], ASIDE = [0.65, 0, -0.05], DONE = [-1.3, TOP, FRONT];  // where the key stops a retry and a reply arrives
const WAY = [HOME, [-2.7, 0, -1.8], [2.55, 0, -1.8]];  // the agent's walk to look at the database, behind the belts
const PARK = [2.95, 0, 1.6], CUT = [-1.35, 0, 2.08], FALLEN = [-0.55, 0, 2.05];

// Where the lost reply leaves the belt, beside the cone.
const EDGE = [-0.55, TOP, FRONT];

const ease = (from, to, dt, rate = 5) => Math.abs(to - from) < 0.002 ? to : mix(from, to, 1 - Math.exp(-dt * rate));
/* The point a share k of the way along a line of points. */
const along = (points, k) => {
  const long = points.slice(1).map((p, i) => Math.hypot(p[0] - points[i][0], p[2] - points[i][2]));
  let left = k * long.reduce((a, b) => a + b, 0), i = 0;
  while (i < long.length - 1 && left > long[i]) left -= long[i++];
  const f = long[i] ? Math.min(1, left / long[i]) : 1;
  return { at: points[i].map((v, j) => mix(v, points[i + 1][j], f)), way: Math.atan2(points[i + 1][0] - points[i][0], points[i + 1][2] - points[i][2]) };
};

/* One run as what moves and when: boxes on their ways, and the walk to the database if the agent goes to look. */
function story({ lost, control, skips }, over) {
  const boxes = [], sent = over ? "box-over" : "box";
  let t = 0.3, walk = null;
  const go = (look, points, takes, more = {}) => { boxes.push({ look, points, from: t, takes, ...more }); t += takes; };
  const book = () => go(sent, [HANDS, [-2, TOP, BACK], MACHINE], 0.9, { gone: true });
  const write = (look, row) => go(look, [MACHINE, [1.9, TOP, BACK], ROWS[row]], 0.9);
  // A reply leaves the database in one throw onto the front belt, then rides it.
  const hop = () => go("box-checked", [[ROWS[0][0], 0.5, BACK], [1.8, TOP, FRONT]], 0.5, { gone: true, arc: 0.7 });
  const ride = (points, takes, more) => go("box-checked", points, takes, { rides: true, ...more });
  const reply = () => { hop(); ride([[1.8, TOP, FRONT], DONE], 1, {}); };
  book(); write(sent, 0);
  if (!lost) reply();
  else {
    hop(); ride([[1.8, TOP, FRONT], EDGE], 0.6, { gone: true });
    go("box-checked", [EDGE, FALLEN], 0.45, { falls: true });
    if (control === 1 && !skips) { walk = { from: t + 0.2, takes: 1.7, look: 0.7 }; t += 0.2 + 2 * walk.takes + walk.look; }
    else {
      t += 0.4; book();
      if (control === 2) { go(sent, [MACHINE, SHUT], 0.7, { gone: true }); go(sent, [SHUT, ASIDE], 0.6, { arc: 0.35, refused: true }); reply(); }
      else { write("box-over", 1); reply(); }
    }
  }
  return { boxes, walk, ends: t };
}

export async function mount(root) {
  const lose = root.querySelector("[data-lose]"), controls = [...root.querySelectorAll("[data-control]")], skip = root.querySelector("[data-skip]");
  const [frameCell, checkCell] = [...root.querySelectorAll("dd")];
  let step = 0, set = { ...PRESET[0] }, T = 0, run = story(set, false), held = null, clock = 0;
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [6, 46], at: [-0.1, 0.72, 0.4], wide: 9 } : { from: [4, 50], at: [-0.05, 0.85, 0.4], wide: 8.3 }, { cast: ["/assets/toys/frame.glb", "/assets/toys/courier.glb"], reach: 6 });

  for (const z of [BACK, FRONT]) {
    for (let x = -1.5; x < 1.6; x += 0.5) world.put("belt", [x, 0, z]);
    world.put("belt-end", [2, 0, z]); world.put("belt-end", [-2, 0, z], { turn: Math.PI });
  }
  world.put("machine-window", [MACHINE[0], 0, BACK]);
  for (const [x, , z] of ROWS) world.put("pad", [x, 0, z], { scale: 0.75 });
  const note = world.put("note", [-3.3, 0, 1.1], { turn: Math.PI + 0.45, scale: 1.1 }), key = world.put("key", GATE, { scale: 1.7 });
  // The rule is a written notice: the kit's striped plate, turned so its stripes read as lines of text.
  const lines = world.put("lines", [0, 0.65, 0.004], { scale: 0.27 });
  lines.rotation.set(-1.37, -Math.PI / 4, 0); note.add(lines);
  const cone = world.put("cone", PARK, { scale: 1.6, tap: "lose" });
  const agent = world.actor("courier", HOME, { scale: 1.9 });
  const pools = Object.fromEntries(["box", "box-checked", "box-over"].map((name) => [name, world.many(name, 5)]));
  const s = { note: 0, key: 0, cone: [...PARK], face: 0.5, walk: 0 };

  function advance(dt, snap) {
    clock += dt; T = snap ? run.ends : Math.min(run.ends, T + 1.4 * dt);
    const k = snap ? 1e3 : dt;
    s.note = ease(s.note, +(set.control === 1), k, 8);
    s.key = ease(s.key, +(set.control === 2), k, 8);
    if (held === null) { const to = set.lost ? CUT : PARK; s.cone = s.cone.map((v, i) => ease(v, to[i], k, 8)); }
  }

  function show() {
    const { boxes, walk, ends } = run, done = T >= ends;
    // The agent: at home, or on its way to the database and back.
    let at = HOME, face = 0.5, walking = 0;
    if (walk && T > walk.from && T < walk.from + 2 * walk.takes + walk.look) {
      const t = T - walk.from, back = t > walk.takes + walk.look, k = back ? 1 - part(t, walk.takes + walk.look, 2 * walk.takes + walk.look) : part(t, 0, walk.takes);
      const spot = along(WAY, k);
      at = spot.at; walking = t > walk.takes && !back ? 0 : 1;
      face = walking ? spot.way + (back ? Math.PI : 0) : 0;
    }
    s.walk = walking;
    agent.position.set(...at); agent.rotation.y = face;

    for (const pool of Object.values(pools)) pool.begin();
    let rows = 0;
    for (const b of boxes) {
      const k = Math.min(1, (T - b.from) / b.takes);
      if (k <= 0 || b.gone && k >= 1) continue;
      const spot = along(b.points, b.falls || b.rides || b.arc ? k : part(k, 0, 1)).at;
      let tip = 0, size = SIZE * (b.look === "box-over" && step === 4 ? 1.6 : 1) * (b.rides || b.arc ? 1 : Math.min(1, 0.4 + k * 5));
      if (b.arc) spot[1] += Math.sin(k * Math.PI) * b.arc;
      if (b.falls) { spot[1] = TOP * (1 - k * k); tip = k * Math.PI / 2; spot[1] += Math.abs(Math.sin(tip)) * 0.17; }
      if (b.points.at(-1) === ROWS[0] && k >= 1 || b.points.at(-1) === ROWS[1] && k >= 1) rows++;
      pools[b.look].add(spot, 0, size, tip);
    }
    for (const pool of Object.values(pools)) pool.end();

    const over = step === 4, passes = rows === 1 && !over, verdict = over ? "fails: budget" : passes ? "passes: 1 row" : `fails: ${rows} rows`;
    agent.act("walk", s.walk); agent.act("emote-no", +(done && !passes)); agent.act("idle", s.walk || done && !passes ? 0 : 1);
    note.visible = s.note > 0.01; note.scale.setScalar(1.1 * s.note);
    const refusing = boxes.some((b) => b.refused && T >= b.from - 0.3);
    key.joint("handle").rotation.z = mix(0.6, -0.6, s.key);
    key.position.y = refusing && !done ? 0.04 * Math.abs(Math.sin(clock * 10)) : 0;
    cone.position.set(...s.cone); cone.position.y += Math.sin(Math.min(1, Math.abs(s.cone[0] - PARK[0]) / (PARK[0] - CUT[0])) * Math.PI) * 1.2;

    lose.setAttribute("aria-pressed", set.lost);
    controls.forEach((b, i) => b.setAttribute("aria-pressed", set.control === i + 1));
    skip.setAttribute("aria-pressed", set.control === 1 && set.skips);
    skip.disabled = set.control !== 1;

    const rule = set.control !== 1 ? "" : set.skips ? "skips the rule" : "prompt rule";
    // The three names along the top stand on one line of the screen, whatever their depth.
    const line = world.spot([MACHINE[0], 1.75, BACK])[1];
    const level = (x, z) => { const low = world.spot([x, 1, z])[1], high = world.spot([x, 2, z])[1]; return [x, 1 + (line - low) / (high - low), z]; };
    world.say("agent", `agent<br><small>${rule || "&nbsp;"}</small>`, level(HOME[0], 0), set.control === 1 && set.skips ? "toy__late" : "");
    world.say("tool", "booking tool<br><small>&nbsp;</small>", [MACHINE[0], 1.75, BACK]);
    const count = `${rows} ${rows === 1 ? "row" : "rows"}`;
    world.say("database", `database<br><small>${over && rows ? `${count}, over budget` : set.control === 2 ? `${count}, key K` : count}</small>`, level(2.85, BACK), rows > 1 || over && rows ? "toy__late" : "");
    world.say("key", `key check<br><small>${set.control === 2 ? "on" : "off"}</small>`, root.clientWidth > 600 ? [3.0, 0, -0.1] : [3.2, 0, -0.3], "toy__below");
    const fell = boxes.find((b) => b.falls);
    const lost = fell && T >= fell.from + fell.takes;
    world.say("reply", lost ? "reply lost" : "reply", [0.7, 0, FALLEN[2] + 0.1], lost ? "toy__hot toy__below" : "toy__below");
    const frame = over && done ? "back to 3" : FRAME[FRAME_AT[step]];
    if (frameCell.textContent !== frame) frameCell.textContent = frame;
    const said = done ? verdict : "running";
    if (checkCell.textContent !== said) checkCell.textContent = said;
  }

  const restart = () => { run = story(set, step === 4); T = 0; world.wake(); };
  const go = steps(root, (to) => { step = to; set = { ...PRESET[to] }; restart(); });
  // The text follows what the reader set; a new failure stays on the last step.
  const change = (what) => {
    Object.assign(set, what);
    if (step !== 4) step = !set.lost ? 0 : set.control + 1;
    go(step, true); restart();
  };
  lose.onclick = () => change({ lost: !set.lost });
  controls.forEach((b, i) => { b.onclick = () => change({ control: set.control === i + 1 ? 0 : i + 1 }); });
  skip.onclick = () => change({ skips: !set.skips });

  // The cone goes where the finger goes. Let go by the reply belt it loses the reply; a tap moves it there and back.
  const { canvas } = world, over = (e) => world.under(e) === "lose";
  canvas.addEventListener("pointerdown", (e) => { if (over(e)) { held = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); e.preventDefault(); world.wake(); } });
  canvas.addEventListener("pointermove", (e) => {
    canvas.style.cursor = held ? "grabbing" : over(e) ? "grab" : "";
    if (!held || Math.hypot(e.clientX - held[0], e.clientY - held[1]) < 8) return;
    const p = world.world(e, { y: 0 }); if (p) s.cone = [Math.max(-2, Math.min(3, p[0])), 0.15, Math.max(-0.2, Math.min(2.1, p[2]))];
    world.wake();
  });
  canvas.addEventListener("pointerup", (e) => {
    if (!held) return;
    const tap = Math.hypot(e.clientX - held[0], e.clientY - held[1]) < 8, lost = tap ? !set.lost : s.cone[0] < 2.2 && s.cone[2] > -0.3;
    held = null;
    if (lost !== set.lost) change({ lost }); else world.wake();
  });
  canvas.addEventListener("pointercancel", () => { held = null; world.wake(); });
  canvas.addEventListener("touchstart", (e) => { if (over(e.touches[0])) { e.preventDefault(); e.stopPropagation(); } }, { passive: false });

  go(0);
  const frame = (dt) => { advance(dt, world.still.matches); agent.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ step, ...set, T, ends: run.ends }), frame: (seconds = 1 / 60) => { for (let t = 0; t < seconds; t += 1 / 60) { advance(1 / 60); agent.live(1 / 60); } show(); world.draw(); } };
}
