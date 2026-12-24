/* The opening picture of FDE chapter 3: a yard of possible error rates. A marble is one chance in a hundred that the
   two rates stand where it lies; the fenced corner is where the new system is cheaper.
   The cost model and the priors are those of sections 4.1 and 6.2; the shares are integrated, not sampled. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

// Cheaper than today only where 1.9 fp + 1.4 fn <= 0.277 (at $0.003 a receipt).
const FP = 1.9, FN = 1.4, ROOM = .277, TODAY = 380000;  // today's cost a year
const SIZES = [20, 40, 60, 80, 100, 120, 160, 200, 250, 300, 400, 500];  // 40% of them should be audited
const STEPS = [0, 0, 2, 5, 8];  // the size shown at each step, as an index of SIZES
const CELLS = 2000, MARBLES = 100, EDGE = .4;  // the yard ends at 40% on both sides
// A marble's diameter, and a crate's scale, width and height.
const BALL = .16, SCALE = BALL / .07, CRATE = .8, WIDE = .5, HIGH = .44;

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
const halton = (i, base) => { let f = 1, r = 0; for (; i; i = Math.floor(i / base)) { f /= base; r += f * (i % base); } return r; };

export async function mount(root) {
  const slider = root.querySelector("input"), out = root.querySelector("[data-n]");
  const costOut = root.querySelector("[data-cost]"), missedOut = root.querySelector("[data-missed]"), flaggedOut = root.querySelector("[data-flagged]");
  const known = new Map(), read = (index) => known.get(index) || known.set(index, seen(SIZES[index])).get(index);
  // On a wide canvas the receipts stand left of the yard, on a phone in front of it.
  // The yard's corner, its width along the missed rate and depth along the flagged rate; the crates, stacked `up` high.
  const BESIDE = { x0: -0.4, z0: 1.7, w: 5.8, d: 4.4, crates: [-4.2, 1.1], up: 5, size: 0.9, person: [-5.05, 1.45] };
  const BEFORE = { x0: -1.9, z0: 0.25, w: 5.2, d: 3.05, crates: [-1.7, 2.55], up: 3, size: 0.85, person: [-2.75, 2.6] };
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 46], at: [-0.25, 0.2, 0.15], wide: 12.5 } : { from: [0, 50], at: [0, 0.3, 0.55], wide: 7.7 },
    { cast: ["/assets/toys/sample-balls.glb", "/assets/toys/sample-fence.glb", "/assets/toys/kv.glb", "/assets/toys/worker.glb"], reach: 8 });
  const place = () => world.canvas.clientWidth > 600 ? BESIDE : BEFORE;
  const inside = world.many("ball-in", MARBLES), outside = world.many("ball-out", MARBLES), rails = world.many("rail", 40), crates = world.many("box", 25, "more");
  const flag = world.put("flag", [0, 0, 0], { scale: 1.15 }), person = world.actor("worker", [0, 0, 0], { scale: 1.6, turn: 0.2 }), head = person.getObjectByName("head");
  const shares = Array.from({ length: MARBLES }, (_, i) => [halton(i + 1, 2), halton(i + 1, 3)]);
  const balls = shares.map(() => ({ at: null, from: null, to: null }));
  let open = false, t = 9, stack = 1, laid = null, home = [0, 0], busy = 0;

  const spot = (fn, fp, p = place()) => [p.x0 + Math.min(fn, EDGE) / EDGE * p.w, p.z0 - Math.min(fp, EDGE) / EDGE * p.d];
  // The fence of the cheaper corner, and how far a point is from it (negative inside).
  const corner = (p) => [spot(ROOM / FN, 0, p), spot(0, ROOM / FP, p)];
  const off = (x, z, p) => { const [[ax, az], [bx, bz]] = corner(p), nx = az - bz, nz = bx - ax, k = Math.hypot(nx, nz); return ((x - ax) * nx + (z - az) * nz) / k * Math.sign((p.x0 - ax) * -nx + (p.z0 - az) * -nz); };
  const normal = (p) => { const [[ax, az], [bx, bz]] = corner(p), nx = bz - az, nz = ax - bx, k = Math.hypot(nx, nz), s = Math.sign(nx * (ax - p.x0) + nz * (az - p.z0)); return [s * nx / k, s * nz / k]; };

  /* Where the marbles come to rest: each as near its own rates as it can, rolling off those that lie there already. */
  function heap(targets, pin, p) {
    const done = [], out = new Array(targets.length), [nx, nz] = normal(p), clear = BALL / 2 + 0.07;
    const order = targets.map((q, i) => i).sort((a, b) => Math.hypot(targets[a][0] - pin[0], targets[a][1] - pin[1]) - Math.hypot(targets[b][0] - pin[0], targets[b][1] - pin[1]));
    for (const i of order) {
      let [tx, tz] = targets[i];
      tx = Math.max(tx, p.x0 + clear); tz = Math.min(tz, p.z0 - clear);
      const side = off(tx, tz, p) < 0 ? -1 : 1, far = off(tx, tz, p) * side;
      if (far < clear) { tx += nx * side * (clear - far); tz += nz * side * (clear - far); }
      let best = null;
      for (let ring = 0; ring < 7; ring++) for (let a = 0, n = ring ? ring * 6 : 1; a < n; a++) {
        const r = ring * BALL * 0.55, x = tx + r * Math.cos(a / n * 2 * Math.PI), z = tz + r * Math.sin(a / n * 2 * Math.PI);
        if (x < p.x0 + clear || z > p.z0 - clear || off(x, z, p) * side < clear - 0.001 || Math.hypot(x - pin[0], z - pin[1]) < BALL * 0.75) continue;
        let y = BALL / 2;
        for (const q of done) { const h = (x - q[0]) ** 2 + (z - q[2]) ** 2; if (h < BALL * BALL) y = Math.max(y, q[1] + Math.sqrt(BALL * BALL - h)); }
        const cost = y + r * 0.45;
        if (!best || cost < best.cost) best = { x, y, z, cost };
      }
      out[i] = best ? [best.x, best.y, best.z] : [tx, BALL / 2, tz]; done.push(out[i]);
    }
    return out;
  }

  function lay() {
    const p = place(), s = read(+slider.value), mean = [0, s.wrong / s.rest];
    home = spot(...mean, p);
    const rest = heap(shares.map(([u, v]) => spot(...(open ? [s.uniform[0].rate(u), s.uniform[1].rate(v)] : mean), p)), home, p);
    balls.forEach((b, i) => { b.from = laid === p && b.at ? [...b.at] : rest[i]; b.to = rest[i]; b.at ||= rest[i]; });
    t = laid === p && !world.still.matches ? 0 : 9; laid = p;
  }

  function move(dt) {
    t += dt; busy = Math.max(0, busy - dt);
    const want = Math.ceil(SIZES[+slider.value] / 20);
    stack = world.still.matches ? want : Math.abs(want - stack) < 0.05 ? want : mix(stack, want, 1 - Math.exp(-dt * 5));
  }

  function show() {
    if (laid !== place()) lay();
    const p = laid, s = read(+slider.value);
    inside.begin(); outside.begin();
    balls.forEach((b, i) => {
      const k = part(t - i * 0.003, 0, 0.9), far = Math.hypot(b.to[0] - b.from[0], b.to[2] - b.from[2]);
      b.at = [0, 1, 2].map((j) => mix(b.from[j], b.to[j], k)); b.at[1] += Math.sin(k * Math.PI) * Math.min(0.5, far * 0.3);
      (off(b.at[0], b.at[2], p) < 0 ? inside : outside).add(b.at, 0, SCALE);
    });
    inside.end(); outside.end();
    const [a, b] = corner(p), runs = [[[p.x0, p.z0], [p.x0 + p.w, p.z0]], [[p.x0, p.z0 - p.d], [p.x0, p.z0]], [a, b]];
    rails.begin();
    for (const [[ax, az], [bx, bz]] of runs) {
      const long = Math.hypot(bx - ax, bz - az), n = Math.round(long / 0.47), turn = Math.atan2(-(bz - az), bx - ax);
      for (let i = 0; i < n; i++) rails.add([ax + (bx - ax) * (i + 0.5) / n, 0, az + (bz - az) * (i + 0.5) / n], turn, long / n / 0.475);
    }
    rails.end();
    crates.begin();
    for (let i = 0; i < Math.ceil(stack - 0.001); i++) {
      const k = part(stack - i, 0, 1);
      crates.add([p.crates[0] + Math.floor(i / p.up) * WIDE * p.size, i % p.up * HIGH * p.size + (1 - k) * 0.6, p.crates[1]], 0, CRATE * p.size * k);
    }
    crates.end();
    const k = part(t, 0, 0.9);
    flag.position.set(mix(flag.position.x, home[0], k), 0, mix(flag.position.z, home[1], k));
    person.scale.setScalar(p === BESIDE ? 1.6 : 1.3); person.position.set(p.person[0], 0, p.person[1]); person.act("pick-up", Math.min(1, busy * 3)); person.act("idle", 1 - Math.min(1, busy * 3));
    const wide = p === BESIDE, share = `${s.low}% to ${s.high}%`;
    world.say("cheap", `cheaper<br><small>${open ? share : "inside the fence"}</small>`, [p.x0 + 0.9, 0, p.z0 + 0.3], s.low >= 95 && open ? "toy__below toy__hot" : "toy__below");
    world.say("missed", "40% missed", [p.x0 + p.w - 0.5, 0, p.z0 + 0.3], "toy__below");
    world.say("flagged", "40% flagged", [p.x0 + 1.1, 0.2, p.z0 - p.d]);
    world.say("seen", `seen<br><small>0% and ${Math.round(100 * s.wrong / s.rest)}%</small>`, [home[0] - (wide ? 1 : 1.12), 0, home[1]], "toy__hot");
    world.say("receipts", `receipts<br><small>${s.n} checked</small>`, wide ? [p.crates[0] + 1, 0, p.z0 + 0.3] : [p.crates[0] + 4.5, 0.5, p.crates[1]], wide ? "toy__below" : "");
  }

  const words = () => {
    const s = read(+slider.value);
    out.textContent = s.n; slider.setAttribute("aria-valuetext", `${s.n} receipts`);
    root.querySelectorAll("[data-count]").forEach((e) => { e.textContent = s.n; });
    root.querySelectorAll("[data-sure]").forEach((e) => { e.textContent = `${s.low}% to ${s.high}%`; });
    // The year's cost at the rates seen, read as exact (section 4.1).
    costOut.textContent = "$" + Math.round(TODAY - 1e6 * (ROOM - FP * s.wrong / s.rest)).toLocaleString("en-US");
    missedOut.textContent = `0 of ${s.audit}`; flaggedOut.textContent = `${s.wrong} of ${s.rest}`;
    lay(); if (world.still.matches) stack = Math.ceil(s.n / 20);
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
  // A tap on the receipts checks the next batch.
  const { canvas } = world;
  canvas.addEventListener("click", (e) => { if (world.under(e) === "more") { slider.value = (+slider.value + 1) % SIZES.length; said(); } });
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = world.under(e) === "more" ? "pointer" : ""; });

  go(0); stack = 1;
  const run = (seconds) => { for (let s = 0; s < seconds; s += 1 / 60) move(1 / 60); };
  const frame = (dt) => { if (dt) move(dt); person.live(dt); show(); head.rotation.x = -0.45; };  // the face turns up to the reader, who looks down
  world.play(frame);
  root.toy = { world, state: () => ({ n: read(+slider.value).n, open, balls: balls.map((b) => b.at), stack }), frame: (seconds = 1 / 60) => { run(seconds); frame(1 / 60); world.draw(); } };
}
