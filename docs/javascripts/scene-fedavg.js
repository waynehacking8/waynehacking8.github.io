/* The opening picture of the federated learning post: one robot is the shared model, four people hold their own data.
   Each round a copy of the robot walks toward each person, and the server moves the model to the average of the four.
   A small simulation in two dimensions, run in the page: every client has a quadratic loss around its own best point.
   The reader drags the people apart. */
import { stage } from "/javascripts/toys.js";
import { mix, part, steps } from "/javascripts/scene.js";

const RATE = .3, START = [44, 262], CLIP = 46;
const SHAPE = [[1, .1, .5], [.12, 1, .2], [.9, .16, -.7], [.2, .8, 1.1]];  // how steep each loss is along its two axes, and their turn
const NEAR = [[240, 134], [293, 174], [352, 132], [298, 88]], FAR = [[118, 52], [338, 74], [196, 232], [352, 226]];
const STEPS = [[0, 30, ""], [100, 30, ""], [100, 1, ""], [100, 30, "noise"], [100, 30, "mask"]];  // how far apart, local steps, protection
const NAMES = ["a", "b", "c", "d"], ROOM = [[-.6, -.1], [1.15,1.6], [.45, .5], [1.75, -.35]], AWAY = [[-.3, 0], [0, 0], [-1.1, .15], [0, 0]], RING = .62, ASIDE = .6, SLOW = 1.6, REST = 2.4, FLAG = 1.9, HOLD = .4;

const matrix = ([a, b, turn]) => { const c = Math.cos(turn), s = Math.sin(turn); return [a * c * c + b * s * s, (a - b) * c * s, a * s * s + b * c * c]; };
const LOSS = SHAPE.map(matrix);
const pull = ([a, b, c], x, y) => [a * x + b * y, b * x + c * y];
// The same noise every time, so a picture can be compared with the next one.
const noise = (i) => { const u = (Math.sin(i * 127.1) * 43758.5 % 1 + 1) % 1, v = (Math.sin(i * 311.7) * 24634.6 % 1 + 1) % 1; return Math.sqrt(-2 * Math.log(u + 1e-9)) * Math.cos(2 * Math.PI * v); };
const apart = (share) => NEAR.map((near, i) => near.map((n, k) => mix(n, FAR[i][k], share / 100)));
// Masks add up to nothing, so the server can still take the average.
const mask = (r, i) => [0, 1].map((k) => 45 * (noise(r * 9 + i * 2 + k + 3) - [0, 1, 2, 3].reduce((s, j) => s + noise(r * 9 + j * 2 + k + 3), 0) / 4));

/* The point where the four losses together are lowest. */
export function best(homes) {
  let [a, b, c, x, y] = [0, 0, 0, 0, 0];
  homes.forEach(([p, q], i) => { const m = LOSS[i], [u, v] = pull(m, p, q); a += m[0]; b += m[1]; c += m[2]; x += u; y += v; });
  const d = a * c - b * b;
  return [(c * x - b * y) / d, (a * y - b * x) / d];
}
/* Each round: the shared point, the four updates, and the next shared point. */
export function train(homes, local, mode) {
  const rounds = []; let at = START;
  for (let r = 0; r < (local < 5 ? 40 : 14); r++) {  // small steps need more rounds
    const moves = homes.map((home, i) => {
      let [x, y] = at;
      for (let k = 0; k < local; k++) { const [u, v] = pull(LOSS[i], x - home[0], y - home[1]); x -= RATE * u; y -= RATE * v; }
      let move = [x - at[0], y - at[1]];
      if (mode === "noise") { const cut = Math.min(1, CLIP / Math.hypot(...move)); move = move.map((n, k) => n * cut + 15 * noise(r * 8 + i * 2 + k + 1)); }
      return move;
    });
    const next = [0, 1].map((k) => at[k] + moves.reduce((sum, m) => sum + m[k], 0) / 4);
    rounds.push({ at, moves, next }); at = next;
  }
  return rounds;
}

export async function mount(root) {
  const size = root.querySelector("[data-local]"), far = root.querySelector("[data-apart]");
  const [outSize, outApart, outRound, outEnd] = ["[data-l]", "[data-f]", "[data-round]", "[data-end]"].map((q) => root.querySelector(q));
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [6, 31], at: [0, 0.75, 0], wide: 11 } : { from: [4, 40], at: [0, 0.75, 0], wide: 10 },
    { cast: ["/assets/toys/fed-model.glb", ...NAMES.map((n) => `/assets/toys/fed-${n}.glb`), "/assets/toys/fed-dot.glb", "/assets/toys/sampling-flag.glb"], reach: 7 });
  // The map of the simulation on the floor of the stage. A narrow canvas has room for more depth.
  const small = () => world.canvas.clientWidth <= 600;
  const across = () => small() ? 46 : 40, deep = () => small() ? 40 : 56;
  const floor = ([x, y]) => [(x - 212) / across(), 0, (y - 157) / deep()];
  const model = world.actor("model", [0, 0, 0], { scale: 1.55 });
  const copies = NAMES.map(() => world.actor("model", [0, 0, 0], { scale: 0.95 }));
  const people = NAMES.map((n) => world.actor(n, [0, 0, 0], { scale: 1.55, tap: n }));
  const flag = world.put("flag"), dots = world.many("dot", 42);
  let homes = NEAR, local = 30, mode = "", rounds, goal, clock = 0;
  // The first two rounds in full, the others fast, then the last one stands.
  const each = () => REST / (rounds.length - 2);
  const begins = (r) => r < 2 ? r * SLOW : 2 * SLOW + (r - 2) * each();
  const total = () => begins(rounds.length - 1) + SLOW;

  const remake = () => { rounds = train(homes, local, mode); goal = best(homes); };
  /* Where the model and the four copies belong at this moment, in units of the simulation; a copy also has its share out. */
  function aim() {
    const last = rounds.length - 1, r = clock >= begins(last) ? last : clock >= 2 * SLOW ? 2 + Math.floor((clock - 2 * SLOW) / each()) : Math.floor(clock / SLOW);
    const full = r < 2 || r === last, t = full ? (clock - begins(r)) / SLOW : (clock - begins(r)) / each();
    const { at, next } = rounds[r];
    // In the fast rounds the copies stay out where they were, so that nothing flickers.
    const shown = full ? r : 1, { moves } = rounds[shown];
    const out = r === last || !full ? 1 : part(t, 0, 0.4) * (1 - part(t, 0.75, 1));
    const hidden = mode === "mask" ? (r === last || !full ? 1 : part(t, 0.3, 0.55)) : 0;
    const go = full ? part(t, 0.6, 1) : Math.min(1, t);
    const here = [mix(at[0], next[0], go), mix(at[1], next[1], go)];
    const from = r === last ? here : full ? at : here;
    const marks = moves.map((m, i) => { const u = mask(shown, i); return [0, 1].map((k) => from[k] + m[k] + u[k] * hidden); });
    return { r, here, marks, out, done: clock >= total() };
  }

  const place = NAMES.map(() => ({})), centre = {}, stand = NAMES.map(() => ({}));
  /* A walker eases to where it belongs, faces the way it walks, and faces the reader when it stands. */
  function walk(o, spot, state, dt) {
    if (state.x === undefined || !dt) Object.assign(state, { x: spot[0], z: spot[2], turn: 0, gait: 0 });
    else {
      const k = 1 - Math.exp(-dt * 9), dx = (spot[0] - state.x) * k, dz = (spot[2] - state.z) * k, speed = Math.hypot(dx, dz) / dt;
      state.x += dx; state.z += dz;
      state.gait = mix(state.gait, part(speed, 0.15, 0.8), 1 - Math.exp(-dt * 10));
      const want = speed > 0.3 ? Math.atan2(dx, dz) : 0;
      state.turn += Math.atan2(Math.sin(want - state.turn), Math.cos(want - state.turn)) * (1 - Math.exp(-dt * 8));
    }
    o.position.set(state.x, 0, state.z); o.rotation.y = state.turn; o.act("walk", state.gait); o.act("idle", 1 - state.gait);
  }

  function show(dt) {
    // The name of the model is shown while the training is over: on its way the model passes under the other names.
    if (clock < 0) {  // a beat on the last picture, then everyone sets off
      world.say("model"); dots.begin(); dots.end();
      outRound.textContent = `1 of ${rounds.length}`; outEnd.textContent = "Not yet";
      return;
    }
    const now = aim(), middle = floor(now.here);
    walk(model, middle, centre, dt);
    now.marks.forEach((mark, i) => {
      // A copy starts beside the model, on the side it is going to, and never inside it.
      const to = floor(mark), dx = to[0] - middle[0], dz = to[2] - middle[2], d = Math.hypot(dx, dz), a = d > 0.05 ? Math.atan2(dz, dx) : (i - 1.5) * 1.6;
      const length = mix(RING, Math.max(RING, d), now.out);
      walk(copies[i], [middle[0] + Math.cos(a) * length, 0, middle[2] + Math.sin(a) * length], place[i], dt);
    });
    const mean = [0, 1].map((k) => homes.reduce((sum, h) => sum + h[k], 0) / 4);
    homes.forEach((home, i) => {  // a person stands just beyond their own best point, so that their copy arrives in front of them
      const [x, , z] = floor(home), dx = home[0] - mean[0], dy = home[1] - mean[1], d = Math.hypot(dx, dy) || 1;
      // Where the data is alike the points crowd together: the people make room for each other.
      const near = Math.max(0, 1 - Math.hypot(home[0] - NEAR[i][0], home[1] - NEAR[i][1]) / Math.hypot(FAR[i][0] - NEAR[i][0], FAR[i][1] - NEAR[i][1]));
      const [ax, az] = [0, 1].map((k) => mix(AWAY[i][k], ROOM[i][k], near));
      const lower = small() && i === 1 ? near * .4 : 0;  // a phone's labels are wider against the picture
      walk(people[i], [x + ASIDE * dx / d + ax, 0, z + ASIDE * dy / d + az + lower], stand[i], dt);
      world.say(NAMES[i], `client ${NAMES[i].toUpperCase()}`, [people[i].position.x, 1.34, people[i].position.z]);
    });
    const [gx, , gz] = floor(goal);
    flag.position.set(gx, 0, gz - 0.45); flag.scale.setScalar(FLAG);
    world.say("best", "best for all", [gx, FLAG * 1.04, gz - 0.45]);
    // The name goes in front of the model and of every copy that stands close before it.
    const front = copies.map((c) => c.position).filter((p) => Math.abs(p.x - model.position.x) < 1.3 && p.z > model.position.z)
      .sort((p, q) => p.z - q.z).reduce((z, p) => p.z < z + 1.6 ? Math.max(z, p.z) : z, model.position.z);
    world.say("model", now.done && centre.gait < 0.1 ? "shared model" : "", [model.position.x, 0, front + 0.55], "toy__hot toy__below");
    dots.begin();
    for (let r = 0; r <= now.r; r++) dots.add(floor(rounds[r].at), 0, 1);
    dots.end();
    const off = Math.hypot(rounds.at(-1).next[0] - goal[0], rounds.at(-1).next[1] - goal[1]);
    outRound.textContent = `${now.r + 1} of ${rounds.length}`;
    outEnd.textContent = !now.done ? "Not yet" : off < 7 ? "Yes" : "No, beside it";
  }

  const words = (share) => {
    outSize.textContent = local; size.value = local; far.value = share; outApart.textContent = `${share}%`;
    far.setAttribute("aria-valuetext", `${share}% apart`);
  };
  // With reduced motion only the end of the training is shown.
  const start = () => { remake(); clock = world.still.matches ? total() : 0; world.wake(); };
  const go = steps(root, (step) => { let share; [share, local, mode] = STEPS[step]; homes = apart(share); words(share); start(); if (!world.still.matches) clock = -HOLD; });
  size.oninput = () => { local = +size.value; outSize.textContent = local; start(); };
  far.oninput = () => { homes = apart(+far.value); words(+far.value); start(); };

  // A person is dragged over the floor and moves by as much as the finger does.
  let held = null;
  const { canvas } = world;
  canvas.addEventListener("pointerdown", (e) => {
    const name = world.under(e), from = name && world.world(e, { y: 0 });
    canvas.toggleAttribute("data-drag", !!from);
    if (!from) return;
    held = { i: NAMES.indexOf(name), from, home: homes[NAMES.indexOf(name)] }; canvas.setPointerCapture(e.pointerId); e.preventDefault();
  });
  canvas.addEventListener("pointermove", (e) => {
    canvas.style.cursor = held ? "grabbing" : world.under(e) ? "grab" : "";
    if (!held) return;
    const to = world.world(e, { y: 0 }); if (!to) return;
    const moved = [Math.min(372, Math.max(68, held.home[0] + (to[0] - held.from[0]) * across())), Math.min(240, Math.max(50, held.home[1] + (to[2] - held.from[2]) * deep()))];
    homes = homes.map((h, i) => i === held.i ? moved : h);
    remake(); clock = total(); world.wake();
  });
  const drop = () => { if (held) { held = null; start(); } };
  canvas.addEventListener("pointerup", drop);
  canvas.addEventListener("pointercancel", drop);
  canvas.addEventListener("touchstart", (e) => { if (world.under(e.touches[0])) e.preventDefault(); }, { passive: false });

  go(0);
  const tick = (dt) => { clock = Math.min(total(), clock + dt); for (const o of [model, ...copies, ...people]) o.live(dt); show(dt); };
  people.forEach((o) => o.act("idle", 1));
  world.play(tick);
  root.toy = { world, state: () => ({ clock, total: total(), homes, local, mode, best: goal }), frame: (seconds = 1 / 60) => { for (let s = 0; s < seconds; s += 1 / 60) tick(1 / 60); tick(1 / 60); world.draw(); } };
}
