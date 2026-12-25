/* The picture in section 6.2 of FDE chapter 3: a board of possible error rates. A marble is one chance in a hundred that the
   two rates stand where it lies; the green, fenced corner is where the new system is cheaper.
   The cost model and the priors are those of sections 4.1 and 6.2; the shares are integrated, not sampled. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

// Cheaper than today only where 1.9 fp + 1.4 fn <= 0.277 (at $0.003 a receipt).
const FP = 1.9, FN = 1.4, ROOM = .277, TODAY = 380000;  // today's cost a year
const SIZES = [20, 40, 60, 80, 100, 120, 160, 200, 250, 300, 400, 500];  // 40% of them should be audited
const STEPS = [0, 0, 2, 5, 8];  // the size shown at each step, as an index of SIZES
const CELLS = 2000, MARBLES = 100, EDGE = .4;  // the board ends at 40% on both sides
const EACH = 5;  // the receipts a slip stands for
const BOARD = .063, LAWN = BOARD + .032, RIM = .3;  // the ground's two levels, and the board's margin round the rates

// A Beta(a, b) rate on a grid even in its square root, which stays finite for the Jeffreys prior's a = 0.5.
function beta(a, b) {
  const mass = [], upto = [0];
  for (let i = 0; i < CELLS; i++) { const t = (i + .5) / CELLS; mass.push(t ** (2 * a - 1) * (1 - t * t) ** (b - 1)); }
  const all = mass.reduce((s, m) => s + m);
  mass.forEach((m, i) => { mass[i] = m / all; upto.push(upto[i] + mass[i]); });
  const at = (i) => ((i + .5) / CELLS) ** 2;
  const below = (rate) => { const k = Math.sqrt(Math.max(0, rate)) * CELLS, i = Math.min(CELLS - 1, Math.floor(k)); return Math.min(1, upto[i] + (k - i) * mass[i]); };
  const rate = (share) => {  // the rate that so much of the distribution lies under
    let low = 0, high = CELLS;
    while (high - low > 1) { const mid = (low + high) >> 1; if (upto[mid] < share) low = mid; else high = mid; }
    return ((low + (share - upto[low]) / mass[low]) / CELLS) ** 2;
  };
  return { mass, at, below, rate };
}
// What n receipts showed: none missed, one in twelve of the others wrongly flagged (whole receipts).
function seen(n) {
  const audit = .4 * n, rest = n - audit, wrong = Math.floor(n / 20);
  const rates = (prior) => [beta(prior, audit + prior), beta(wrong + prior, rest - wrong + prior)];
  const cheaper = ([fn, fp]) => fn.mass.reduce((s, m, i) => s + m * fp.below((ROOM - FN * fn.at(i)) / FP), 0);
  const uniform = rates(1), [low, high] = [uniform, rates(.5)].map((r) => Math.round(100 * cheaper(r)));
  return { n, audit, rest, wrong, uniform, low, high };
}
// The chance as the reader reads it: the two starting assumptions, or where both round up to 100, over 99%.
const sure = (s) => Math.min(s.low, s.high) >= 100 ? "over 99%" : `${s.low}% to ${s.high}%`;
const halton = (i, base) => { let f = 1, r = 0; for (; i; i = Math.floor(i / base)) { f /= base; r += f * (i % base); } return r; };

export async function mount(root) {
  const slider = root.querySelector("input"), out = root.querySelector("[data-n]");
  const costOut = root.querySelector("[data-cost]"), missedOut = root.querySelector("[data-missed]"), flaggedOut = root.querySelector("[data-flagged]");
  const known = new Map(), read = (index) => known.get(index) || known.set(index, seen(SIZES[index])).get(index);
  // On a wide canvas the receipts stand left of the board, on a phone in front of it.
  // The corner of no errors, the width along the missed rate and depth along the flagged rate, the stacks of slips,
  // a slip's size and height in its stack, how many slips a stack holds, and a marble's diameter.
  const BESIDE = { x0: -1.2, z0: 1.55, w: 7, d: 5.4, stacks: [[-4.17, 1.35], [-3.45, 1.35], [-4.17, 0.25], [-3.45, 0.25], [-4.17, -0.85]], size: 0.9, sheet: 0.055, high: 20, ball: 0.27, person: [-5.2, 1.2], tall: 1.75 };
  const BEFORE = { x0: -2.45, z0: -0.15, w: 5.4, d: 3.8, stacks: [[0.25, 1.2], [0.63, 1.2], [1.01, 1.2], [1.39, 1.2]], size: 0.6, sheet: 0.035, high: 25, ball: 0.23, person: [-2.55, 2.1], tall: 1.45 };
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 33], at: [0, 0.15, -0.35], wide: 13.2 } : { from: [0, 42], at: [-0.12, 0.2, -0.75], wide: 8.8 },
    { cast: ["/assets/toys/sample-yard.glb", "/assets/toys/sample-fence.glb", "/assets/toys/sample-slips.glb", "/assets/toys/worker.glb"], reach: 8 });
  const place = () => world.canvas.clientWidth > 600 ? BESIDE : BEFORE;
  const board = world.put("board"), lawn = world.put("lawn");
  const inside = world.many("ball-in", MARBLES), outside = world.many("ball-out", MARBLES), rails = world.many("rail", 40), wall = world.many("rail", 20);
  wall.mesh.geometry = wall.mesh.geometry.clone().scale(1, 2.2, 1);  // the slanted side stands higher, behind the marbles
  const slips = world.many("slip", 60, "more"), darker = world.many("slip-alt", 60, "more"), ink = world.many("ink", 15);
  const flag = world.put("flag", [0, BOARD, 0], { scale: 1.2 }), person = world.actor("worker", [0, 0, 0], { scale: 1.75, turn: 0.25 }), head = person.getObjectByName("head");
  const shares = Array.from({ length: MARBLES }, (_, i) => [halton(i + 1, 2), halton(i + 1, 3)]);
  const balls = shares.map(() => ({ at: null, from: null, to: null }));
  let open = false, t = 9, sheets = 4, laid = null, home = [0, 0], busy = 0;

  const spot = (fn, fp, p = place()) => [p.x0 + Math.min(fn, EDGE) / EDGE * p.w, p.z0 - Math.min(fp, EDGE) / EDGE * p.d];
  // The fence of the cheaper corner, and how far a point is from it (negative inside).
  const corner = (p) => [spot(ROOM / FN, 0, p), spot(0, ROOM / FP, p)];
  const off = (x, z, p) => { const [[ax, az], [bx, bz]] = corner(p), nx = az - bz, nz = bx - ax, k = Math.hypot(nx, nz); return ((x - ax) * nx + (z - az) * nz) / k * Math.sign((p.x0 - ax) * -nx + (p.z0 - az) * -nz); };
  const normal = (p) => { const [[ax, az], [bx, bz]] = corner(p), nx = bz - az, nz = ax - bx, k = Math.hypot(nx, nz), s = Math.sign(nx * (ax - p.x0) + nz * (az - p.z0)); return [s * nx / k, s * nz / k]; };

  const ground = (x, z, p) => off(x, z, p) < 0 ? LAWN : BOARD;

  /* Where the marbles come to rest: each as near its own rates as it can, rolling off those that lie there already. */
  function heap(targets, pin, p) {
    const done = [], out = new Array(targets.length), [nx, nz] = normal(p), BALL = p.ball, clear = BALL / 2 + 0.03;
    const order = targets.map((q, i) => i).sort((a, b) => Math.hypot(targets[a][0] - pin[0], targets[a][1] - pin[1]) - Math.hypot(targets[b][0] - pin[0], targets[b][1] - pin[1]));
    for (const i of order) {
      let [tx, tz] = targets[i];
      tx = Math.min(Math.max(tx, p.x0 + clear), p.x0 + p.w - 0.25); tz = Math.max(Math.min(tz, p.z0 - clear), p.z0 - p.d + 0.35);
      const side = off(tx, tz, p) < 0 ? -1 : 1, far = off(tx, tz, p) * side;
      if (far < clear) { tx += nx * side * (clear - far); tz += nz * side * (clear - far); }
      let best = null;
      for (let ring = 0; ring < 24; ring++) for (let a = 0, n = ring ? ring * 6 : 1; a < n; a++) {
        const r = ring * BALL * 0.55, x = tx + r * Math.cos(a / n * 2 * Math.PI), z = tz + r * Math.sin(a / n * 2 * Math.PI);
        if (x < p.x0 + clear || x > p.x0 + p.w - 0.2 || z > p.z0 - clear || z < p.z0 - p.d + 0.3 || off(x, z, p) * side < clear - 0.001 || Math.hypot(x - pin[0], z - pin[1]) < BALL * 0.75) continue;
        let y = ground(x, z, p) + BALL / 2;
        for (const q of done) { const h = (x - q[0]) ** 2 + (z - q[2]) ** 2; if (h < BALL * BALL) y = Math.max(y, q[1] + Math.sqrt(BALL * BALL - h)); }
        // Inside, the heap slopes down to the slanted fence behind it, which the reader has to see.
        if (side < 0 && -off(x, z, p) < clear + 1.8 * (y - LAWN - BALL / 2) - 0.001) continue;
        const cost = y + r * 0.18;
        if (!best || cost < best.cost) best = { x, y, z, cost };
      }
      out[i] = best ? [best.x, best.y, best.z] : [tx, ground(tx, tz, p) + BALL / 2, tz]; done.push(out[i]);
    }
    return out;
  }

  function lay() {
    const p = place(), s = read(+slider.value), mean = [0, s.wrong / s.rest];
    home = spot(...mean, p);
    // Before the question is opened there is one marble, beside the flag: the rates read as exact.
    const one = [home[0] + p.ball / 2 + 0.16, LAWN + p.ball / 2, home[1]];
    const rest = open ? heap(shares.map(([u, v]) => spot(s.uniform[0].rate(u), s.uniform[1].rate(v), p)), home, p) : shares.map(() => one);
    balls.forEach((b, i) => { b.from = laid === p && b.at ? [...b.at] : rest[i]; b.to = rest[i]; b.at ||= rest[i]; });
    t = laid === p && !world.still.matches ? 0 : 9; laid = p;
  }

  function move(dt) {
    t += dt; busy = Math.max(0, busy - dt);
    const want = SIZES[+slider.value] / EACH;
    sheets = world.still.matches || Math.abs(want - sheets) < 0.05 ? want : mix(sheets, want, 1 - Math.exp(-dt * 6));
  }

  function show() {
    if (laid !== place()) lay();
    const p = laid, s = read(+slider.value), [a, b] = corner(p), wide = p === BESIDE;
    board.position.set(p.x0 + p.w / 2, 0, p.z0 - p.d / 2); board.scale.set(p.w + 2 * RIM, 1, p.d + 2 * RIM);
    lawn.position.set((p.x0 + a[0]) / 2, BOARD, (p.z0 + b[1]) / 2); lawn.scale.set(a[0] - p.x0, 0.5, p.z0 - b[1]);
    inside.begin(); outside.begin();
    balls.forEach((ball, i) => {
      const k = part(t - i * 0.003, 0, 0.9), far = Math.hypot(ball.to[0] - ball.from[0], ball.to[2] - ball.from[2]);
      ball.at = [0, 1, 2].map((j) => mix(ball.from[j], ball.to[j], k)); ball.at[1] += Math.sin(k * Math.PI) * Math.min(0.5, far * 0.3);
      if (open || !i || k < 1) (off(ball.at[0], ball.at[2], p) < 0 ? inside : outside).add(ball.at, 0, p.ball / .07);
    });
    inside.end(); outside.end();
    rails.begin(); wall.begin();
    for (const [[ax, az], [bx, bz]] of [[[p.x0, p.z0], a], [[p.x0, p.z0], b], [a, b]]) {
      const long = Math.hypot(bx - ax, bz - az), n = Math.round(long / 0.47), turn = Math.atan2(-(bz - az), bx - ax);
      for (let i = 0; i < n; i++) (ax === p.x0 || bx === p.x0 ? rails : wall).add([ax + (bx - ax) * (i + 0.5) / n, BOARD, az + (bz - az) * (i + 0.5) / n], turn, long / n / 0.475);
    }
    rails.end(); wall.end();
    slips.begin(); darker.begin(); ink.begin();
    for (let i = 0; i < Math.ceil(sheets - 0.001); i++) {
      const k = part(sheets - i, 0, 1), [x, z] = p.stacks[Math.floor(i / p.high)], level = i % p.high;
      const at = [x + (level % 3 - 1) * 0.02, level * p.sheet + (1 - k) * 0.5, z + (level % 2) * 0.03], turn = (level % 4 - 1.5) * 0.03;
      (level % 2 ? darker : slips).add(at, turn, p.size * k);
      if (i === Math.ceil(sheets - 0.001) - 1 || level === p.high - 1) for (let line = 0; line < 3; line++) ink.add([at[0], at[1] + 0.046 * p.size, at[2] + (line - 1) * 0.2 * p.size], turn, p.size * k);
    }
    slips.end(); darker.end(); ink.end();
    const k = part(t, 0, 0.9);
    flag.position.set(mix(flag.position.x, home[0], k), BOARD, mix(flag.position.z, home[1], k));
    person.scale.setScalar(p.tall); person.position.set(p.person[0], 0, p.person[1]); person.act("pick-up", Math.min(1, busy * 3)); person.act("idle", 1 - Math.min(1, busy * 3));
    world.say("cheap", `cheaper<br><small>${open ? sure(s) : "fenced in"}</small>`, [(p.x0 + a[0]) / 2 + (wide ? 0 : 0.2), 0, p.z0 + RIM + 0.08], "toy__below");
    world.say("missed", "more missed<br><small>40%</small>", [p.x0 + p.w - (wide ? 0.5 : 0.3), 0, p.z0 + RIM + 0.08], "toy__below");
    world.say("flagged", "more wrong flags<br><small>40%</small>", [p.x0 + (wide ? 1.2 : 1), 0, p.z0 - p.d - RIM - 0.1]);
    world.say("seen", `seen<br><small>0% and ${Math.round(100 * s.wrong / s.rest)}%</small>`, wide ? [p.x0 - RIM - 0.7, 1.35, home[1]] : [p.x0 - RIM - 0.74, 0, home[1]]);
    const columns = p.stacks.slice(0, Math.max(1, Math.ceil(sheets / p.high - 0.001))).map((q) => q[0]), middle = (Math.min(...columns) + Math.max(...columns)) / 2;
    world.say("receipts", `receipts<br><small>${s.n} checked</small>`, [middle, 0, wide ? p.z0 + RIM + 0.08 : p.stacks[0][1] + 0.4], "toy__below");
  }

  const words = () => {
    const s = read(+slider.value);
    out.textContent = s.n; slider.setAttribute("aria-valuetext", `${s.n} receipts`);
    root.querySelectorAll("[data-count]").forEach((e) => { e.textContent = s.n; });
    root.querySelectorAll("[data-sure]").forEach((e) => { e.textContent = sure(s); });
    // The year's cost at the rates seen, read as exact (section 4.1).
    costOut.textContent = "$" + Math.round(TODAY - 1e6 * (ROOM - FP * s.wrong / s.rest)).toLocaleString("en-US");
    missedOut.textContent = `0/${s.audit}`; flaggedOut.textContent = `${s.wrong}/${s.rest}`;
    lay(); if (world.still.matches) sheets = s.n / EACH;
    world.wake();
  };
  const go = steps(root, (step) => { slider.value = STEPS[step]; open = step > 0; words(); });
  // The text follows what the reader sets: the step is the one that says what this many receipts show.
  const said = () => {
    open = true; busy = 0.8;
    const { low } = read(+slider.value);
    go(low >= 95 ? 4 : low >= 80 ? 3 : low >= 60 ? 2 : 1, true);
    words();
  };
  slider.oninput = said;
  // A tap on the slips checks the next batch.
  const { canvas } = world;
  canvas.addEventListener("click", (e) => { if (world.under(e) === "more") { slider.value = (+slider.value + 1) % SIZES.length; said(); } });
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = world.under(e) === "more" ? "pointer" : ""; });

  go(0); sheets = SIZES[0] / EACH;
  const run = (seconds) => { for (let s = 0; s < seconds; s += 1 / 60) move(1 / 60); };
  const frame = (dt) => { if (dt) move(dt); person.live(dt); show(); head.rotation.x = -0.45; };  // the face turns up to the reader, who looks down
  world.play(frame);
  root.toy = { world, state: () => ({ n: read(+slider.value).n, open, balls: balls.map((b) => b.at), sheets }), frame: (seconds = 1 / 60) => { run(seconds); frame(1 / 60); world.draw(); } };
}
