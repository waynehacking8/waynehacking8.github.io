/* The picture in section 4.2 of the FDE appendix: customers live in a small town. The ones a product feature fits stand on the
   paved road, every other one at the end of a gravel track of its own, and two walls of blocks, one block four
   engineer days, compare doing all by hand with building the feature (section 4.2). */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const BUILD = 40, UPKEEP = 10, YEARS = 2, CUSTOM = 8, CONFIG = 1, MOST = 20;  // the appendix's assumptions
const FIRST = BUILD + UPKEEP * YEARS;
const STEPS = [[3, 100], [9, 100], [12, 60], [15, 60]];  // customers, and the share the feature fits
const FIRSTX = -3.1, LONG = 3.5, BACK = -0.8, FRONT = 0.95, HQ = -4.5;
const HOUSES = ["house-a", "house-q", "house-o"];
const BLOCK = 4, ROW = 5;  // days in a block, blocks in a row: a row is 20 days and the build is three rows
// The two walls stand right of the town on a wide canvas, and in front of it on a phone. LINE is where the names go below them; a phone has no room below, so each name stands beside its wall.
const BESIDE = { cube: 0.55, x: [2.5, 4.75], z: 1.6, line: 1.95, rows: 8 }, BEFORE = { cube: 0.55, x: [-2.9, -0.65], z: 3.4, side: [-4.75, 1.2], rows: 5.5 };
const days = (v) => `${+v.toFixed(1)}`;
const toward = (v, to, by) => v + Math.sign(to - v) * Math.min(Math.abs(to - v), by);

export async function mount(root) {
  const count = root.querySelector("[data-count]"), fit = root.querySelector("[data-fit]");
  const [outN, outH, outNet, outFrom] = ["n", "h", "net", "from"].map((n) => root.querySelector(`[data-${n}]`));
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 46], at: [0.55, 0.4, -0.6], wide: 12.6 } : { from: [0, 52], at: [-1.55, 0.2, 0.55], wide: 9.5 },
    { cast: ["/assets/toys/roads-town.glb", "/assets/toys/roads-street.glb", "/assets/toys/roads-days.glb", "/assets/toys/worker.glb"], reach: 8 });
  const road = world.many("road", 16), cap = world.put("road-end", [0, 0, 0], { turn: Math.PI }), stones = world.many("stones", 700);
  stones.mesh.castShadow = false;  // flat on the ground
  world.put("hq", [HQ, 0, -0.1], { scale: 0.95 });
  for (const [x, z, s] of [[-5.05, -1.15, 1.5], [-4.5, -1.75, 1.15]]) world.put("tree", [x, 0, z], { scale: s });
  const team = world.actor("worker", [HQ, 0, 1.4], { scale: 1.6, turn: 0.15 }), head = team.getObjectByName("head");
  const byHand = world.many("day", 60), built = world.many("day-build", FIRST / BLOCK), setUp = world.many("day-setup", 60), custom = world.many("day", 60);
  const houses = Array.from({ length: MOST }, (_, i) => ({ here: 0, paved: 1, px: 0, pz: BACK, ps: 0.6, gx: 0, gz: -2.75, gs: 0.6, o: world.put(HOUSES[i % 3], [0, 0, 0], { tap: `h${i}` }) }));

  let n = 3, share = 1, chosen = null, hand = 0, feature = FIRST, end = -2.5, gait = 0;
  const paves = () => chosen || Array.from({ length: n }, (_, k) => Math.round((k + 1) * share) > Math.round(k * share));
  const numbers = () => {
    const h = chosen ? chosen.filter(Boolean).length / n : share, all = CUSTOM * n, saved = (CUSTOM - CONFIG) * h * n - FIRST;
    return { h, all, saved, with: all - saved, from: h ? Math.ceil(FIRST / ((CUSTOM - CONFIG) * h)) : Infinity };
  };

  /* Where every house belongs: the paved ones by turns behind and in front of the road, the others behind them. A street
     with many customers gets more rows, so that each house stays big enough to know and to tap. */
  function places() {
    const paved = paves(), on = paved.filter(Boolean).length, far = n - on;
    const per = on > 10 ? 4 : 2, cols = Math.ceil(on / per), apart = Math.min(1.25, (world.canvas.clientWidth > 600 ? LONG : LONG - 0.4) / Math.max(1, cols - 1));  // a phone's road is shorter, clear of its name
    const rows = far > 12 ? 3 : far > 6 ? 2 : 1, gap = Math.min(1.1, 3.4 / Math.max(1, Math.ceil(far / rows) - 1)), first = per > 2 ? -2.75 : -2.1;
    let a = 0, b = 0;
    for (let k = 0; k < n; k++) {
      const o = houses[k];
      o.to = +paved[k];
      if (paved[k]) {
        const j = a % per, row = Math.floor(j / 2);
        o.tpx = FIRSTX + apart * Math.floor(a / per); o.tpz = j % 2 ? FRONT + row * 0.8 - (per > 2 ? 0.2 : 0) : BACK - row * 0.85; o.tps = Math.min(per > 2 ? 0.68 : 0.85, apart * 0.72); a++;
      } else {
        const r = b % rows;
        o.tgx = FIRSTX + 0.9 + gap * (Math.floor(b / rows) + r / rows); o.tgz = first - r * 0.85; o.tgs = Math.min(0.75, gap * 0.8); b++;
      }
    }
    return FIRSTX + apart * Math.max(0, cols - 1);
  }

  function move(dt, at_once = false) {
    const last = places(), k9 = at_once ? 1 : 1 - Math.exp(-dt * 7);
    for (let k = 0; k < MOST; k++) {
      const o = houses[k], wanted = +(k < n);
      if (wanted && !o.here) { o.paved = o.to; o.px = o.tpx ?? o.tgx; o.pz = o.tpz ?? BACK; o.gx = o.tgx ?? o.tpx; o.gz = o.tgz ?? -2.75; o.gs = o.tgs ?? 0.6; o.ps = o.tps ?? 0.6; }
      // New houses rise one after another.
      if (at_once) o.here = wanted; else if (!wanted || !k || houses[k - 1].here > 0.25) o.here = toward(o.here, wanted, dt * 3.2);
      if (!wanted) continue;
      o.paved = at_once ? o.to : toward(o.paved, o.to, dt * 1.5);
      if (o.to) { o.px = mix(o.px, o.tpx, k9); o.pz = mix(o.pz, o.tpz, k9); o.ps = mix(o.ps, o.tps, k9); } else { o.gx = mix(o.gx, o.tgx, k9); o.gz = mix(o.gz, o.tgz, k9); o.gs = mix(o.gs, o.tgs, k9); }
      if (at_once) { o.px = o.tpx ?? o.px; o.pz = o.tpz ?? o.pz; o.gx = o.tgx ?? o.gx; o.gz = o.tgz ?? o.gz; o.gs = o.tgs ?? o.gs; o.ps = o.tps ?? o.ps; }
    }
    const to = last + 0.1, now = numbers();
    end = at_once ? to : mix(end, to, k9); if (Math.abs(end - to) < 0.002) end = to;
    hand = at_once ? now.all : toward(hand, now.all, dt * Math.max(24, Math.abs(now.all - hand) * 2.5));
    feature = at_once ? now.with : toward(feature, now.with, dt * Math.max(24, Math.abs(now.with - feature) * 2.5));
  }

  /* A wall `v` days high, block by block, the top one as thin as the days left over. A new block falls the last bit. */
  function wall(at, x, v, meshOf) {
    const w = 0.6 * at.cube, h = 0.55 * at.cube;  // block on block, no light between
    const used = new Map();
    for (let i = 0; i < v / BLOCK - 1e-6; i++) {
      const share = Math.min(1, v / BLOCK - i), layer = Math.floor(i / ROW), y = layer * h, many = meshOf(i);
      const last = used.get(many) || 0; used.set(many, last + 1);
      many.add([x + (i % ROW - (ROW - 1) / 2) * w, y, at.z], 0, at.cube);
      if (share < 1) {
        const m = many.mesh.matrix.clone();
        many.mesh.getMatrixAt(last, m);
        const e = m.elements, f = Math.max(0.12, share);
        e[1] *= f; e[5] *= f; e[9] *= f; e[13] = y + (e[13] - y) * f;
        many.mesh.setMatrixAt(last, m);
      }
    }
  }

  function show() {
    road.begin(); for (let x = end - 0.4; x > HQ - 0.2; x -= 0.8) road.add([x, 0, 0], 0, 0.8); road.end();
    cap.position.set(end + 0.4, 0, 0); cap.scale.setScalar(0.8);
    stones.begin();
    const off = houses.slice(0, n).filter((o) => !o.to).length, size = Math.min(1, 0.4 + 3.6 / Math.max(1, off));
    houses.forEach((o, k) => {
      const up = part(o.here, 0, 1), p = part(o.paved, 0, 1);
      o.o.visible = up > 0.01;
      if (!o.o.visible) return;
      o.o.position.set(mix(o.gx, o.px, p), Math.sin(p * Math.PI) * 0.6, mix(o.gz, o.pz, p));
      o.o.scale.setScalar(mix(o.gs, o.ps, p) * up);
      // The track of a house off the road, from the team to its door.
      const gravel = up * (1 - part(o.paved, 0, 0.5));
      if (gravel < 0.01) return;
      const a = [HQ + 0.3, -0.55], b = [o.gx, o.gz + 1.3], c = [o.gx, o.gz + 0.5 * o.gs + 0.04];
      const at = (t) => [0, 1].map((i) => (1 - t) * (1 - t) * a[i] + 2 * t * (1 - t) * b[i] + t * t * c[i]);
      const long = Math.hypot(b[0] - a[0], b[1] - a[1]) + Math.hypot(c[0] - b[0], c[1] - b[1]), many = Math.ceil(long / (0.2 * size));
      for (let i = 0; i < many; i++) {
        const t = (i + 0.5) / many, here = part(gravel * many - i, 0, 1);
        if (!here) continue;
        const [x, z] = at(t), [x2, z2] = at(Math.min(1, t + 0.02)), [x1, z1] = at(Math.max(0, t - 0.02));
        stones.add([x, 0.002 + k * 0.0003 + (i % 2) * 0.0002, z], Math.atan2(x2 - x1, z2 - z1), size * here);
      }
    });
    stones.end();

    const now = numbers(), at = world.canvas.clientWidth > 600 ? BESIDE : BEFORE, [left, right] = at.x;
    const tanTo = FIRST / BLOCK + Math.round((1 - now.h) * n * CUSTOM / BLOCK);
    byHand.begin(); built.begin(); setUp.begin(); custom.begin();
    // Tall walls get smaller blocks: on a phone they stay under the town, on a wide canvas inside it.
    const rows = Math.ceil(Math.max(hand, feature) / BLOCK / ROW), blocks = { ...at, cube: at.cube * Math.min(1, at.rows / Math.max(1, rows)) };
    wall(blocks, left, hand, () => byHand);
    wall(blocks, right, feature, (i) => (i < FIRST / BLOCK ? built : i < tanTo ? custom : setUp));
    byHand.end(); built.end(); setUp.end(); custom.end();

    outNet.textContent = now.saved > 0 ? `saves ${days(now.saved)} days` : now.saved < 0 ? `loses ${days(-now.saved)} days` : "even";
    outNet.classList.toggle("is-hot", now.saved < 0);
    outFrom.textContent = now.from > MOST ? "none of 20" : `customer ${now.from}`;

    const wide = at === BESIDE, both = [[hand, now.all], [feature, now.with]];
    both.forEach(([v, last], i) => world.say(["hand", "feature"][i], `${["by hand", "feature"][i]}<br><small>${v === last ? days(v) : Math.round(v)} days</small>`, wide ? [at.x[i], 0, at.line] : [at.side[i], 0.6, at.z],
      (i ? now.saved < 0 : now.saved > 0) ? "toy__below toy__hot" : "toy__below"));
    world.say("team", "team", wide ? [HQ, 0, at.line] : [HQ - 0.3, 0, 2], "toy__below");
    world.say("paved", "paved road<br><small>1 day each</small>", wide ? [-1.3, 0, at.line] : [2.3, 0, -0.1], "toy__below");
    world.say("gravel", off ? "gravel<br><small>8 days each</small>" : "", [-4, 0, -2.6]);
  }

  const words = () => {
    const fits = chosen ? `${chosen.filter(Boolean).length} of ${n}` : `${fit.value}%`;
    outN.textContent = n; outH.textContent = fits; fit.setAttribute("aria-valuetext", fits);
    if (world.still.matches) move(0, true);
    world.wake();
  };
  const go = steps(root, (step) => { [count.value, fit.value] = STEPS[step]; n = +count.value; share = fit.value / 100; chosen = null; words(); });
  // The text follows what the reader sets.
  const said = () => { const now = numbers(); go((now.h < 1 ? 2 : 0) + (now.saved > 0), true); words(); };
  count.oninput = fit.oninput = () => { n = +count.value; share = fit.value / 100; chosen = null; said(); };
  world.canvas.addEventListener("click", (e) => {
    const what = world.under(e);
    if (!what) return;
    chosen = paves().slice(); const k = +what.slice(1); chosen[k] = !chosen[k]; said();
  });
  world.canvas.addEventListener("pointermove", (e) => { world.canvas.style.cursor = world.under(e) ? "pointer" : ""; });

  go(0); move(0, true);
  const run = (seconds) => { for (let t = 0; t < seconds; t += 1 / 60) move(1 / 60); };
  const frame = (dt) => { if (dt) move(dt); team.live(dt); head.rotation.x = -0.45; show(); };  // the face turns up to the reader, who looks down
  team.act("idle", 1);
  world.play(frame);
  root.toy = { world, state: () => ({ n, share, chosen, hand, feature, houses }), frame: (seconds = 1 / 60) => { run(seconds); frame(1 / 60); world.draw(); } };
}
