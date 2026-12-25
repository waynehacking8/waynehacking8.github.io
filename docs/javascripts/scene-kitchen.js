/* The opening picture of the post on one engineer with many agents, as a kitchen with one cook. A pan is an agent, the
   spoon is the person, a plate is a finished change. A mark on the ring round a pan is one minute. Gold: the agent works
   alone. Green: it has the person. Rust: it waits for the person, and its flame is out. The minutes are the post's example. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const SECONDS = [11, 10, 11, 9, 11, 11, 11], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, FOUR, EIGHT, TEN, LESS, AGAIN, WRONG] = STARTS;
const OUT = 0.4, ALONE = 30, HOUR = 60, PITCH = 2.25, ROW = 2.3, TOP = 0.42;
const SETS = { 0: ["stove-1", 1, 10], 1: ["stove-4", 4, 10], 2: ["stove-8", 8, 10], 3: ["stove-1", 1, 10], 4: ["stove-1", 1, 4], 5: ["stove-8", 8, 4], 6: ["stove-8", 8, 4] };
const ROUND = [0, 1, 2, 3, 7, 6, 5, 4];  // the way of the spoon
const PARTS = [2, 3, 5], SENT = [[3, 1], [6, 6], [10, 4]];  // which of twelve plates come back, and to which pan
const BOARD = [-1.4, 0, 4.42], SHELF = 0.16;

// height of the camera, middle, units across
const VIEWS = {
  wide: [[56, 0.15, 0.35, 7.9], [58, 0, 2.2, 12.2], [58, 0, 1.15, 13.4], [60, 0, 0.35, 7.6], [60, 0, 0.35, 7.6], [58, 0, 1.15, 13.6], [58, 0, 1.15, 13.6]],
  tall: [[56, 0.15, 0.35, 7.5], [58, 0, 2.2, 10.9], [58, 0, 1.2, 11.6], [60, 0.1, 0.35, 8], [60, 0.1, 0.35, 8], [58, 0, 1.2, 11.6], [58, 0, 1.2, 11.6]],
};

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 58], at: [0, 0, 0], wide: 12 }), { cast: ["/assets/toys/kitchen.glb"], reach: 9 });
  const stoves = Object.fromEntries(["stove-1", "stove-4", "stove-8"].map((n) => [n, world.put(n)]));
  const spoon = world.put("spoon"), ladle = world.put("ladle", [0, 0, 0], { turn: 1.1, scale: 0.9 }), probe = world.put("probe"), board = world.put("board", BOARD);
  const pools = Object.fromEntries([["pan", 8], ["flame", 8], ["dish-0", 24], ["dish-1", 24], ["dish-2", 24], ["dish-3", 24], ["plate", 16], ["plate-back", 4], ["tick", 340], ["tick-cook", 340], ["tick-you", 90], ["tick-wait", 340]].map(([n, most]) => [n, world.many(n, most)]));

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), mix = (a, b, k) => a.map((v, i) => v + (b[i] - v) * k);
  const spot = (i, columns, rows) => [(i % columns - (columns - 1) / 2) * PITCH, 0, (Math.floor(i / columns) - (rows - 1) / 2) * ROW + (rows === 1 && columns === 4 ? ROW / 2 : 0)];
  const slot = (n) => [BOARD[0] + (n % 7 - 3) * 0.92, SHELF, BOARD[2] + (Math.floor(n / 7) - 0.5) * 0.92];
  const hop = (a, b, k, high) => { const p = mix(a, b, k); p[1] += Math.sin(k * Math.PI) * high; return p; };
  /* Minute n of `all` on the ring round a pan, clockwise from the back. */
  const mark = (kind, [x, , z], n, all, radius = 1.0, big = 1) => { const a = 2 * Math.PI * (n + 0.5) / all; pools[kind].add([x + Math.sin(a) * radius, TOP - 0.05, z - Math.cos(a) * radius], -a, big); };
  const dish = (kind, at, big = 1) => big > 0.02 && pools[`dish-${kind % 4}`].add(at, kind * 0.7, big);

  /* The kitchen at the minute `now`. The visits go round, so that every pan has the spoon once in a round. Returns where the spoon is. */
  function cook(set, now, t, first) {
    const [name, many, mine] = SETS[set], columns = name === "stove-1" ? 1 : 4, rows = many === 8 ? 2 : 1, round = Math.max(ALONE + mine, many * mine), gap = round / many;
    let hand = null, served = 0;
    for (let turn = 0; turn < many; turn++) {
      const i = many === 8 ? ROUND[turn] : turn, at = spot(i, columns, rows), begins = first + turn * gap, lap = Math.floor((now - begins) / round), since = now - begins - lap * round;
      const pan = [at[0], TOP, at[2]], food = [at[0], TOP + 0.04, at[2]], visit = since < mine, waits = since >= mine + ALONE, kind = i + lap + 40;
      pools.pan.add(pan);
      if (!waits && !visit) pools.flame.add([at[0], TOP - 0.02, at[2]], 0, 1 + 0.035 * Math.sin(t * 17 + i * 2) + 0.025 * Math.sin(t * 29 + i));
      const all = ALONE + mine, alone = Math.min(ALONE, since - mine);
      for (let n = 0; n < all; n++) mark(visit ? (n < ALONE ? "tick-cook" : n - ALONE < since ? "tick-you" : "tick") : waits && n < ALONE ? "tick-wait" : n < alone ? "tick-cook" : "tick", at, n, all);
      // Halfway through a visit the finished dish leaves and the next one goes in.
      const leaves = Math.max(0, Math.min(1, (since / mine - 0.45) / 0.45));
      if (!visit || leaves > 0.5) dish(kind, food, visit ? (leaves - 0.5) * 2 : 1);
      if (visit && lap >= 0 && begins + lap * round < HOUR && many > 1) { const n = Math.round((begins + lap * round - first) / gap); dish(kind - 1, hop(food, [slot(n)[0], SHELF + 0.05, slot(n)[2]], leaves, 1.3), 1 - 0.3 * leaves); }
      else if (visit && leaves < 1) { if (many === 1) dish(kind - 1, hop(food, [-2.55, 0.05, 1.35], leaves, 1), 1 - 0.1 * leaves); else dish(kind - 1, food, 1 - leaves); }
      if (visit) hand = [i, since / mine, at];
      if (many === 1 && now >= begins + mine) dish(39 + i, [-2.55, 0.05, 1.35], 0.9);
      if (many > 1) for (let l = 0; begins + l * round < HOUR; l++) if (now >= begins + l * round + mine) { const n = Math.round((begins + l * round - first) / gap), p = slot(n); dish(i + l + 39, [p[0], SHELF + 0.05, p[2]], 0.7); served++; }
    }
    if (many > 1) for (let n = 0; n < 14; n++) pools.plate.add(slot(n), 0, 0.78); else pools.plate.add([-2.55, 0, 1.35], 0, 1.05);
    return { hand, served, at: (i) => spot(i, columns, rows), many, mine, gap };
  }

  const stir = (at, t) => [at[0] + 0.2 * Math.cos(t * 5), TOP + 0.16, at[2] + 0.16 * Math.sin(t * 5)];
  const views = () => (toy.clientWidth <= 480 ? VIEWS.tall : VIEWS.wide);

  function draw(t) {
    const scene = Math.max(0, STARTS.findLastIndex((s) => t >= s + (s ? OUT : 0))), begin = STARTS[scene], since = t - begin, small = toy.clientWidth > 480 && toy.clientWidth <= 700;
    const [up, x, z, wide] = views()[scene]; world.look({ from: [0, up], at: [x, 0, z], wide: small ? wide * 1.02 : wide });
    const [name, many, mine] = SETS[scene]; for (const [n, o] of Object.entries(stoves)) o.visible = n === name; stoves["stove-4"].position.z = ROW / 2;
    Object.values(pools).forEach((p) => p.begin()); board.visible = many > 1; ladle.visible = probe.visible = false; spoon.visible = true;

    if (scene === 0) {
      const now = track(since, [[0.8, 0], [4.8, 30], [5.6, 30.01], [8.4, 40], [10.6, 52]]), k = cook(0, now, t, 30), rest = [2.2, 0.06, -0.5];
      const go = ramp(since, 5, 0.6) * (1 - ramp(since, 8.5, 0.7)); spoon.position.set(...hop(rest, stir([0, 0, 0], k.hand ? t : 0), go, 0.5));
    } else if (scene === 3 || scene === 4) {
      pools.pan.add([0, TOP, 0]); pools.flame.add([0, TOP - 0.02, 0], 0, 1 + 0.03 * Math.sin(t * 17)); dish(2, [0, TOP + 0.04, 0]);
      let n = 0; PARTS.forEach((count, p) => { for (let j = 0; j < count; j++, n++) {
        const gone = scene === 4 && ((p === 1 && since > 1.8 + j * 0.2) || (p === 2 && j < 3 && since > 4.6 + j * 0.2)), seen = scene === 4 || since > 0.6 + n * 0.25 + p * 0.9;
        const a = n * 28 + p * 26.6 + 27; if (seen) pools[gone ? "tick-cook" : "tick-you"].add([Math.sin(a * Math.PI / 180) * 1.03, TOP - 0.06, -Math.cos(a * Math.PI / 180) * 1.03], -a * Math.PI / 180, 2.1);
      } });
      spoon.position.set(...stir([0, 0, 0], t));
      if (scene === 4) {
        const a = ramp(since, 1, 0.8), b = ramp(since, 3.8, 0.8); ladle.visible = a > 0.01; ladle.position.set(...hop([2.6, 1.2, 0.3], [0.3, TOP + 0.16, -0.2], a, 0.2));
        probe.visible = b > 0.01; probe.position.set(...hop([-2.6, 1.2, 0.5], [-0.4, TOP + 0.08, -0.1], b, 0.2)); spoon.position.z += 0.2;
      }
    } else if (scene < 6) {
      const from = 1.4, long = scene === 5 ? 8 : 7, now = HOUR * Math.max(0, Math.min(1, (since - from) / long)), k = cook(scene, Math.min(now, HOUR - 0.01), t, 0);
      if (k.hand) { const [i, share, at] = k.hand, order = many === 8 ? ROUND : [0, 1, 2, 3], last = order[(order.indexOf(i) + many - 1) % many], go = Math.min(1, share / 0.3); spoon.position.set(...hop(stir(k.at(last), t), stir(at, t), go * go * (3 - 2 * go), 0.7)); }
    } else {
      const looks = Math.min(11.99, Math.max(0, (since - 1.2) / 0.28)), back = (j) => ramp(since, 5.6 + j * 0.35, 1);
      for (let i = 0; i < 8; i++) {
        const at = spot(i, 4, 2), j = SENT.findIndex(([, p]) => p === i), again = j >= 0 && back(j) > 0.98; pools.pan.add([at[0], TOP, at[2]]);
        if (j < 0) { pools.flame.add([at[0], TOP - 0.02, at[2]], 0, 1 + 0.035 * Math.sin(t * 17 + i * 2)); dish(i, [at[0], TOP + 0.04, at[2]]); }
        for (let n = 0; n < 34; n++) mark(again ? "tick-wait" : j < 0 && n < 6 + i * 2 ? "tick-cook" : "tick", at, n, 34);
      }
      for (let n = 0; n < 12; n++) {
        const j = SENT.findIndex(([p]) => p === n), home = slot(n);
        if (j < 0) { pools.plate.add(home, 0, 0.78); dish(n, [home[0], SHELF + 0.05, home[2]], 0.7); continue; }
        const pan = spot(SENT[j][1], 4, 2), k = back(j), p = hop(home, [pan[0], TOP + 0.05, pan[2]], k, 1.6), found = since > 1.4 + n * 0.28;
        if (k < 0.98) pools[found ? "plate-back" : "plate"].add(p, 0, 0.78); dish(n, [p[0], p[1] + 0.05, p[2]], 0.7 + 0.2 * k);
      }
      const a = slot(Math.floor(looks)), b = slot(Math.min(11, Math.floor(looks) + 1)), over = hop(a, b, looks % 1, 0.15); over[1] += 0.3;
      const last = spot(SENT[0][1], 4, 2); spoon.position.set(...hop(over, stir(last, t), ramp(since, 7.2, 0.9), 0.8));
    }
    Object.values(pools).forEach((p) => p.end());

    const on = (from, to = SECONDS[scene] + OUT) => since > from && since < to, two = (a, b) => `${a}<br><small>${b}</small>`, low = "toy__below", late = "toy__late";
    const words = {}, put = (key, when, text, at, kind) => { if (when) words[key] = [text, at, kind]; };
    if (scene === 0) {
      put("alone", on(1.2, 4.9), two("an agent", "works 30 minutes alone"), [0, 0.3, -1.75]); put("with", on(5.8, 8.4), two("the agent", "needs 10 of your minutes"), [0, 0.3, -1.75]); put("again", on(8.8), two("the next task", "30 minutes alone again"), [0, 0.3, -1.75]);
      put("you", on(0.6, 4.8) || on(9.3), two("you", "nothing to do"), [2.35, 0, 0.95], low); put("done", on(8.6), two("a change", "finished"), [-2.55, 0, 2.1], low);
    }
    if (scene === 1 || scene === 2 || scene === 5) {
      const top = scene === 1 ? -0.4 : -2.75; put("many", on(1), `${many} agents`, [-3.4, 0.3, top]);
      if (scene === 2) put("wait", on(5), two("40 minutes waiting", "for each change"), [2.6, 0.3, top], late); if (scene === 5) put("wait", on(5), "nobody waits", [2.9, 0.3, top]);
      put("rate", on(scene === 5 ? 9.6 : 8.6), two(`${scene === 5 ? 14 : 6} changes`, scene === 2 ? "still, in an hour" : "in an hour"), [3.55, 0, 4.4]);
    }
    if (scene === 3) { put("brief", on(1.4), two("the brief", "2 minutes"), [2.35, 0, -1.7]); put("yes", on(3), two("approvals", "3 minutes"), [2.4, 0, 1.0], low); put("check", on(5.5), two("the check", "5 minutes"), [-2.55, 0, -0.1]); }
    if (scene === 4) { put("brief", on(0.6), two("the brief", "2 minutes"), [2.35, 0, -1.7]); put("yes", on(2.4), two("a second model", "says yes for you"), [2.72, 0, 1.25], low); put("check", on(5.4), two("the agent", "shows its test"), [-2.6, 0, 0.4]); put("read", on(6.4), two("the check", "now 2 minutes"), [-2.4, 0, -1.35]); }
    if (scene === 6) { put("done", on(1, 5.4), two("12 changes", "you check them"), [3.55, 0, 4.4]); put("left", on(8.2), two("9 are done", "11 an hour"), [3.55, 0, 4.4]); put("back", on(8.2), two("3 come back", "checked twice"), [2.8, 0.3, -2.75], late); }
    for (const key of ["alone", "with", "again", "you", "done", "many", "wait", "rate", "brief", "yes", "check", "read", "left", "back"]) world.say(key, ...(words[key] ?? ["", [0, 0, 0]]));
  }
  story(root, world, SECONDS, draw);
}
