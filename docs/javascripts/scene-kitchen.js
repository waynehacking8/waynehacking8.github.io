/* The opening picture of the post on one engineer with many agents, as one kitchen with one cook. A pan is an agent, the
   hand with the spoon is the person, a plate is a finished change. A mark on the ring round a pan is one minute. Gold: the agent works
   alone. Green: it has the person. Rust: it waits for the person, and its flame is out. The minutes are the post's example. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const SECONDS = [11, 10, 11, 9, 11, 11, 11], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0));
const OUT = 0.4, ALONE = 30, HOUR = 60, PITCH = 2.25, ROW = 2.3, TOP = 0.42, NEAR = 4;
// the pans of each step in the order of the spoon, and the person's minutes in each change
const SETS = [[[4], 10], [[4, 5, 6, 7], 10], [[0, 1, 2, 3, 7, 6, 5, 4], 10], , , [[0, 1, 2, 3, 7, 6, 5, 4], 4]];
const PARTS = [2, 3, 5], GREENS = ["#e9f2cc", "#a9d470", "#63a03c"], SENT = [[3, 1], [6, 6], [10, 4]];  // which of fourteen plates come back, and to which pan
const SHELF = 0.36, REST = [-6.3, 0.3, -0.9], FRONT = [-0.6, 3.6], BACK = [0.75, -5.45];  // paper in front of the worktop and behind the wall
// height of the camera, middle, units across: the whole kitchen, one pan, and along the pans that wait
const VIEWS = { wide: { all: [54, 0, -0.75, 14.8], low: [33, 0, -0.2, 11.4], pan: [54, -3.95, 1.45, 8], close: [56, -2.9, 1.1, 8.8] }, tall: { all: [54, 0, -0.75, 14], low: [33, 0, -0.2, 11], pan: [54, -4, 1.75, 7.6], close: [56, -2.9, 1.45, 8] } };
const LOOKS = [[0, "pan"], [7.9, "pan"], [9.1, "all"], [STARTS[2] + 2.2, "all"], [STARTS[2] + 3.6, "low"], [STARTS[2] + 7.3, "low"], [STARTS[2] + 8.6, "all"], [STARTS[3] + OUT, "all"], [STARTS[3] + 1.5, "close"], [STARTS[5] + OUT, "close"], [STARTS[5] + 1.5, "all"]];

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 54], at: [0, 0, 0], wide: 12 }), { cast: ["/assets/toys/kitchen.glb"], reach: 9 });
  world.scene.children.find((o) => o.geometry?.type === "PlaneGeometry").position.y = FRONT[0];
  world.put("counter"); world.put("stove"); world.put("shelf", [0, 0, -3.22]); world.put("herbs", [5.95, 0, -1.9]); world.put("mill", [5.6, 0, 0.1]); world.put("mill", [6.15, 0, 0.55], { scale: 0.8 });
  const spoon = world.put("spoon"), ladle = world.put("ladle", [0, 0, 0], { turn: -0.9, scale: 0.9 }), probe = world.put("probe");
  const pools = Object.fromEntries([["pan", 8], ["flame", 8], ["dish-0", 24], ["dish-1", 24], ["dish-2", 24], ["dish-3", 24], ["plate", 16], ["tick", 340], ["tick-cook", 340], ["tick-you", 90], ["tick-0", 8], ["tick-1", 8], ["tick-2", 8], ["tick-wait", 340]].map(([n, most]) => [n, world.many(n, most)]));

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), mix = (a, b, k) => a.map((v, i) => v + (b[i] - v) * k);
  const spot = (i) => [(i % 4 - 1.5) * PITCH, 0, (Math.floor(i / 4) - 0.5) * ROW], slot = (n) => { const back = 1 - Math.floor(n / 7); return [(n % 7 - 3) * 1.28, SHELF + 0.4 * back, -3.22 - 1.08 * back]; }, above = (n) => { const p = slot(n); p[1] += 0.05; return p; };
  const hop = (a, b, k, high) => { const p = mix(a, b, k); p[1] += Math.sin(k * Math.PI) * high; return p; };
  /* Minute n of `all` on the ring round a pan, clockwise from the back. */
  const mark = (kind, [x, , z], n, all) => { const a = 2 * Math.PI * (n + 0.5) / all; pools[kind].add([x + Math.sin(a), TOP - 0.05, z - Math.cos(a)], -a); };
  const dish = (kind, at, big = 1) => big > 0.02 && pools[`dish-${kind % 4}`].add(at, kind * 0.7, big);
  const burn = ([x, , z], i, t) => pools.flame.add([x, TOP - 0.02, z], 0, 1 + 0.035 * Math.sin(t * 17 + i * 2) + 0.025 * Math.sin(t * 29 + i));
  const served = (kind, n, big = 1) => dish(kind, above(n), 0.88 * big);
  /* The dishes on the shelf at the minute `now`: the spoon's nth visit fills the nth plate. */
  const kindOf = (order, n) => order[n % order.length] + Math.floor(n / order.length) + 39;
  const shelved = ([order, mine], now, first, big) => { const many = order.length, gap = Math.max(ALONE + mine, many * mine) / many; for (let n = 0; first + n * gap < HOUR; n++) if (now >= first + n * gap + mine * 0.9) served(kindOf(order, n), n, big); };

  /* The kitchen at the minute `now`. The visits go round, so that every pan has the spoon once in a round. `down` is how far
     a pan has been put on its burner. Returns where the spoon is. */
  function cook([order, mine], now, t, first, down = () => 1) {
    const many = order.length, round = Math.max(ALONE + mine, many * mine), gap = round / many; let hand = null;
    order.forEach((i, turn) => {
      const at = spot(i), begins = first + turn * gap, lap = Math.floor((now - begins) / round), since = now - begins - lap * round, high = (1 - down(i)) * 1.6;
      const food = [at[0], TOP + 0.04 + high, at[2]], visit = since < mine, waits = since >= mine + ALONE, kind = i + lap + 40, all = ALONE + mine, alone = Math.min(ALONE, since - mine);
      if (down(i) < 0.02) return;
      pools.pan.add([at[0], TOP + high, at[2]]); if (!waits && !visit && !high) burn(at, i, t);
      for (let n = 0; n < all; n++) mark(visit ? (n < ALONE ? "tick-cook" : n - ALONE < since ? "tick-you" : "tick") : waits && n < ALONE ? "tick-wait" : n < alone ? "tick-cook" : "tick", at, n, all);
      // Halfway through a visit the finished dish leaves for the shelf and the next one goes in.
      const leaves = Math.max(0, Math.min(1, (since / mine - 0.45) / 0.45)), nth = (l) => Math.round((begins + l * round - first) / gap);
      if (!visit || leaves > 0.5) dish(kind, food, visit ? (leaves - 0.5) * 2 : 1);
      if (visit && leaves < 1) { if (begins + lap * round < HOUR && lap >= 0) dish(kind - 1, hop(food, above(nth(lap)), leaves, 1.3), 1 - 0.12 * leaves); else dish(kind - 1, food, 1 - leaves); }
      if (visit) hand = [i, since / mine, at];
    });
    shelved([order, mine], now, first);
    return hand;
  }

  const stir = (at, t) => [at[0] + 0.2 * Math.cos(t * 5), TOP + 0.16, at[2] + 0.16 * Math.sin(t * 5)], home = spot(NEAR);

  function draw(t) {
    const scene = Math.max(0, STARTS.findLastIndex((s) => t >= s + (s ? OUT : 0))), since = t - STARTS[scene], views = VIEWS[toy.clientWidth <= 480 ? "tall" : "wide"];
    const [up, x, z, wide] = track(t, LOOKS.map(([s, v]) => [s, views[v]])); world.look({ from: [0, up], at: [x, 0, z], wide: wide * (toy.clientWidth > 480 && toy.clientWidth < 700 ? 1.07 : 1) });
    Object.values(pools).forEach((p) => p.begin()); ladle.visible = probe.visible = false;
    if (scene < 6) for (let n = 0; n < 14; n++) pools.plate.add(slot(n));

    // A new hour starts with an empty shelf.
    if (scene > 0 && scene < 4) { const last = scene === 3 ? 2 : scene - 1, big = 1 - ramp(since, OUT, 0.7); if (big > 0) shelved(SETS[last], last ? HOUR - 0.01 : 52, last ? 0 : 30, big); }

    if (scene === 0) {
      const now = track(since, [[0.8, 0], [4.8, 30], [5.6, 30.01], [8.8, 40], [10.6, 52]]), hand = cook(SETS[0], now, t, 30);
      const go = ramp(since, 5, 0.6) * (1 - ramp(since, 8.9, 0.8)); spoon.position.set(...hop(REST, stir(home, hand ? t : 0), go, 0.5));
    } else if (scene === 3 || scene === 4) {
      for (let i = 0; i < 8; i++) { const at = spot(i); pools.pan.add([at[0], TOP, at[2]]); burn(at, i, t); dish(i === NEAR ? 2 : i, [at[0], TOP + 0.04, at[2]]); if (i !== NEAR) for (let n = 0; n < 40; n++) mark(n < 6 + i * 3 ? "tick-cook" : "tick", at, n, 40); }
      let n = 0; PARTS.forEach((count, p) => { for (let j = 0; j < count; j++, n++) {
        const gone = scene === 4 && ((p === 1 && since > 1.8 + j * 0.2) || (p === 2 && j < 3 && since > 4.6 + j * 0.2)), seen = scene === 4 || since > 1.2 + n * 0.25 + p * 0.9;
        const a = (290.6 - n * 28 - p * 26.6) * Math.PI / 180; if (seen) pools[gone ? "tick-cook" : `tick-${p}`].add([home[0] + Math.sin(a) * 1.03, TOP - 0.06, home[2] - Math.cos(a) * 1.03], -a, 2.1);
      } });
      // The hand lies beside the stove, clear of the ring.
      spoon.position.set(...hop(stir(home, t), REST, scene === 3 ? ramp(since, OUT, 0.8) : 1, 0.5));
      if (scene === 4) {
        const a = ramp(since, 1, 0.8), b = ramp(since, 3.8, 0.8), near = (v) => [home[0] + v[0], v[1], home[2] + v[2]]; ladle.visible = a > 0.01; ladle.position.set(...hop(near([-3, 1.8, -1.6]), near([-0.2, TOP + 0.16, 0.05]), a, 0.2));
        probe.visible = b > 0.01; probe.position.set(...hop(near([2.4, 1.8, -2.4]), near([0.22, TOP + 0.1, 0.05]), b, 0.2));
      }
    } else if (scene < 6) {
      const long = scene === 5 ? 8 : 7, now = HOUR * Math.max(0, Math.min(1, (since - 1.7) / long)), order = SETS[scene][0], here = scene === 1 ? [4] : scene === 2 ? [4, 5, 6, 7] : order;
      const hand = cook(SETS[scene], Math.min(now, HOUR - 0.01), t, 0, (i) => (here.includes(i) ? 1 : ramp(since, 0.45 + (i % 4) * 0.12, 0.45)));
      if (hand) { const [i, share, at] = hand, last = order[(order.indexOf(i) + order.length - 1) % order.length], go = Math.min(1, share / 0.3), from = now > 0 ? stir(spot(last), t) : scene === 1 || scene === 5 ? REST : stir(home, t); spoon.position.set(...hop(from, stir(at, t), go * go * (3 - 2 * go), 0.7)); }
    } else {
      const looks = Math.min(13.99, Math.max(0, (since - 1.4) / 0.28)), back = (j) => ramp(since, 5.8 + j * 0.35, 1);
      for (let i = 0; i < 8; i++) {
        const at = spot(i), j = SENT.findIndex(([, p]) => p === i), again = j >= 0 && back(j) > 0.98; pools.pan.add([at[0], TOP, at[2]]);
        if (!again) burn(at, i, t); dish(i, [at[0], TOP + 0.04, at[2]], j < 0 ? 1 : 1 - ramp(since, 5.8 + j * 0.35, 0.6));
        for (let n = 0; n < 34; n++) mark(again ? "tick-wait" : n < 6 + i * 2 ? "tick-cook" : "tick", at, n, 34);
      }
      for (let n = 0; n < 14; n++) {
        const j = SENT.findIndex(([p]) => p === n), here = slot(n), found = j >= 0 && since > 1.6 + n * 0.28; pools.plate.add(here);
        const kind = kindOf(SETS[5][0], n); if (j < 0) { served(kind, n); continue; }
        const pan = spot(SENT[j][1]), k = back(j); dish(kind, hop([here[0], here[1] + (found ? 0.35 : 0.05), here[2]], [pan[0], TOP + 0.04, pan[2]], k, 1.6), 0.88 + 0.12 * k);
      }
      const a = slot(Math.floor(looks)), b = slot(Math.min(13, Math.floor(looks) + 1)), over = hop(a, b, looks % 1, 0.15); over[1] += 0.3;
      spoon.position.set(...hop(hop(stir(home, t), over, ramp(since, 0.5, 0.8), 0.6), stir(spot(SENT[0][1]), t), ramp(since, 7.4, 0.9), 0.8));
    }
    Object.values(pools).forEach((p) => p.end());

    const on = (from, to = SECONDS[scene] + OUT) => since > from && since < to, two = (a, b) => `${a}<br><small>${b}</small>`, low = "toy__below", late = "toy__late";
    const words = {}, front = (key, when, text, x, kind = low) => { if (when) words[key] = [text, [x, ...FRONT], kind]; }, behind = (key, when, text, x, kind) => { if (when) words[key] = [text, [x, ...BACK], kind]; };
    if (scene === 0) {
      front("agent", on(1.2, 4.9), two("an agent", "30 minutes alone"), home[0]); front("with", on(5.8, 7.8), two("the agent", "needs 10 of your minutes"), home[0]);
      front("you", on(0.6, 4.8), two("you", "nothing to do"), -5.7); behind("done", on(9.3), two("a change", "finished"), slot(0)[0]);
    }
    if (scene === 1 || scene === 2 || scene === 5) {
      front("many", on(1.4), `${SETS[scene][0].length} agents`, -3.4); behind("rate", on(scene === 5 ? 9.8 : 8.9), two(`${scene === 5 ? 14 : 6} changes`, scene === 2 ? "still, in an hour" : "in an hour"), scene === 5 ? 0 : -3.2);
      if (scene === 2) front("wait", on(5.4), two("40 minutes waiting", "for each change"), 2.6, `${low} ${late}`); if (scene === 5) front("wait", on(5.4), "nobody waits", 2.6);
    }
    if (scene === 3 || scene === 4) {
      const less = scene === 4, x = (by) => home[0] + by, dot = (p) => `<i class="toy__dot" style="background:${GREENS[p]}"></i>`;
      front("brief", on(less ? 0.6 : 1.8), two(`${dot(0)}the brief`, "2 minutes"), x(-2.3)); front("yes", on(less ? 2.4 : 3.4), two(dot(1) + (less ? "a second model" : "approvals"), less ? "says yes for you" : "3 minutes"), x(0)); front("check", on(less ? 5.4 : 5.9), two(`${dot(2)}the check`, less ? "now 2 minutes" : "5 minutes"), x(2.5));
    }
    if (scene === 6) { behind("done", on(1.4, 5.6), two("14 changes", "you check them"), 0); behind("left", on(8.4), two("11 are done", "of the 14"), 0); front("back", on(8.4), two("3 come back", "and need you again"), 0, `${low} ${late}`); }
    for (const key of ["agent", "with", "you", "done", "many", "wait", "rate", "brief", "yes", "check", "left", "back"]) world.say(key, ...(words[key] ?? ["", [0, 0, 0]]));
  }
  story(root, world, SECONDS, draw);
}
