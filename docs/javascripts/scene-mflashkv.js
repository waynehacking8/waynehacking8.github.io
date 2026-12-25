/* The opening story of the MFlashKV post: a train and its line. The train is the model at work on a GPU, the stations are
   its layers, and the depot on the hill is another machine's SSD, which sends the pieces a layer needs down a rope. */
import { mix, part } from "/javascripts/scene.js";
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

/* The measures of tools/figs/toys/railway.py: the stations, the second track, the depot, the ropes from its door to the hooks. */
const PITCH = 8, NEAR = 3.9, FIRST = 16, DEPOT = [30, 4.4, -42], DOOR = [6.5, 3], HOOK = [4.45, 1.45], SAG = 1.5;
const RAIL = 0.18, CAR = 2.78, BIG = 1.5, FLOOR = 0.82, LOW = 0.35, HIGH = 0.2;
/* Units a second, and the seconds of a parcel's way: the order up the rope, the pieces off the shelf, the ride, the lift into the
   wagon. Order to hook takes a station and a half, as in the post. */
const V = 3.2, ORDER = 0.65, GATHER = 0.6, RIDE = 2.25, TRIP = ORDER + GATHER + RIDE, LIFT = 0.55;
const SECONDS = [6, 7, 8.6, 7.2, 9, 8.6];
const GOLD = "#ffd76e", GREEN = "#b9cf8f", RUST = "#e9a184", PAPER = "#fffdf5";

const seeds = (n) => { const v = Math.sin(n * 127.1) * 43758.5453; return v - Math.floor(v); };
const rope = (s, z, k) => {
  const from = [DEPOT[0] + (s - 3) * 1.1, DEPOT[1] + DOOR[0], DEPOT[2] + DOOR[1]], to = [s * PITCH, HOOK[0], z + HOOK[1]];
  return from.map((v, j) => v + (to[j] - v) * k - (j === 1 ? 4 * SAG * k * (1 - k) : 0));
};

/* Where the wagon is at the time t when it rolls in at x and stands at each of the halts [x, seconds]. It takes a second to stop or start. */
function drive(x, halts) {
  const legs = [], leg = (long, way) => { legs.push([time, x, way]); time += long; x += way(long); }; let time = 0;
  const cruise = (u) => V * u, brake = (u) => V * (u - u * u / 2), start = (u) => V * u * u / 2;
  halts.forEach(([to, wait], i) => { if (i) leg(1, start); leg((to - V / 2 - x) / V, cruise); leg(1, brake); leg(wait, () => 0); });
  if (halts.length) leg(1, start);
  legs.push([time, x, cruise]);
  const at = (t) => { const [from, start, way] = legs.findLast(([s]) => s <= t) ?? [0, legs[0][1], cruise]; return start + way(t - from); };
  const when = (to) => { let a = -20, b = 60; for (let i = 0; i < 40; i++) { const m = (a + b) / 2; if (at(m) >= to - 1e-4) b = m; else a = m; } return b; };
  return { at, when };
}

/* One run of the train over some stations, with every parcel ordered `ahead` stations before its own. It stands where the parcel is not there yet. */
function run(x, ahead, stations, z = 0) {
  const halts = [], calls = []; let line = drive(x, halts);
  for (const s of stations) {
    const to = s * PITCH; let order = line.when(to - ahead * PITCH), take = line.when(to);
    if (order + TRIP > take) {
      halts.push([to, 0]); line = drive(x, halts); const here = line.when(to);
      order = ahead ? order : here; take = Math.max(here, order + TRIP); halts.at(-1)[1] = take - here + LIFT / 2; line = drive(x, halts);
      calls.push({ s, order, take, here });
    } else calls.push({ s, order, take, here: take });
  }
  calls.forEach((c, i) => { c.used = calls[i + 1] ? calls[i + 1].here - 0.9 : 99; });
  return { ...line, ahead, z, calls };
}

export async function mount(root) {
  const narrow = () => root.clientWidth <= 700;
  const world = await stage(root.querySelector(".toy"), () => ({ from: [0, 8], at: [16, 2, 0], wide: 15 }), {
    cast: ["/assets/toys/railway.glb", "/assets/toys/railway-train.glb", "/assets/toys/railway-woods.glb", "/assets/toys/railway-town.glb"], reach: 16, sun: [-7, 11, 8],
    outdoors: { sky: ["#c9d6cf", "#f7e6c4"], haze: [34, 150], lens: 34 },
  });
  await document.fonts.load("600 20px Mulish");
  const { canvas } = world, dark = (o) => { o.traverse((m) => { if (m.isMesh) m.castShadow = m.receiveShadow = false; }); return o; };  // the shadow map also draws what only receives
  world.put("land"); world.put("depot", DEPOT);
  const lay = (name, most, spots) => { const all = world.many(name, most); all.begin(); for (const [at, turn, size] of spots) all.add(at, turn, size); all.end(); return all.mesh; };
  const sevens = Array.from({ length: 24 }, (_, i) => (i - 8) * PITCH);
  lay("rails", 48, sevens.flatMap((x) => [[[x, 0, 0]], [[x, 0, NEAR]]])); lay("fence", 24, sevens.map((x) => [[x, 0, 7.4], 0, 1]));
  /* The ground of railway.py, near enough to stand trees and grass on it. */
  const step = (a, b, v) => { const k = Math.min(1, Math.max(0, (v - a) / (b - a))); return k * k * (3 - 2 * k); };
  const ground = (x, z) => {
    const y = -z;
    if (y < 0) return -1.1 * step(5.8, 8.4, -y);
    const roll = 0.9 * Math.sin(x * 0.13 + 0.6) + 0.6 * Math.sin(x * 0.21 - y * 0.12) + 0.35 * Math.sin(x * 0.37 + y * 0.3), far = 6 + 2.6 * Math.sin(x * 0.07 + 1) + 1.6 * Math.sin(x * 0.16 + 2.2);
    const hill = Math.exp(-(((x - DEPOT[0]) / 11) ** 2 + ((y + DEPOT[2]) / 9) ** 2) * 0.8);
    return (roll * step(6, 20, y) + 2.6 * step(8, 34, y) + far * step(38, 74, y)) * (1 - hill) + DEPOT[1] * hill;
  };
  const scatter = (name, spots) => lay(name, spots.length, spots.map(([x, z, size]) => [[x, ground(x, z) - 0.12, z], x * 7, size]));
  /* Rows of poplars between the fields, small woods on the slopes. */
  const rows = [[-30, -15, 8], [-12, -13, 7], [46, -14, 7], [-6, -30, 8], [56, -30, 9]];
  scatter("poplar", rows.flatMap(([x, z, n], r) => Array.from({ length: n }, (_, i) => [x + i * 1.25, z - i * 0.5 + seeds(i + r * 9) * 0.3, 2.9 + seeds(i * 3 + r) * 1.1])));
  const woods = [[-34, -26, 10], [-16, -24, 9], [4, -26, 7], [60, -22, 9], [8, -46, 13], [54, -50, 13], [72, -46, 13], [-14, -46, 12], [58, -66, 13]];
  scatter("tree", woods.flatMap(([x, z, n], r) => Array.from({ length: n }, (_, i) => [x + (seeds(i + r * 17) - 0.5) * n * 0.9, z + (seeds(i * 5 + r) - 0.5) * 5, 1.3 + seeds(i * 7 + r) * 0.9])));
  scatter("bush", Array.from({ length: 28 }, (_, i) => [i * 3.6 - 38 + seeds(i) * 2, -6.6 - seeds(i + 40) * 2.4, 0.7 + seeds(i + 80) * 0.5]));
  dark(scatter("tuft", Array.from({ length: 230 }, (_, i) => [i * 0.42 - 40 + seeds(i) * 0.5, 6.7 + seeds(i + 300) ** 1.5 * 3.4, 0.6 + seeds(i + 600) * 0.45])));
  for (const [x, y, z, scale] of [[-60, 28, -125, 2.8], [-8, 27, -120, 2.6], [38, 30, -130, 3.2], [92, 26, -125, 2.8]]) dark(world.put("cloud", [x, y, z], { scale }));

  /* A board stands upright, its foot at y. */
  const board = (words, size, tone = PAPER) => { const o = world.card(words, size); o.paint({ tone }); o.rotation.x = Math.PI / 2; o.wide = size.w; o.up = (x, y, z) => o.position.set(x, y + size.d / 2, z); return o; };
  const stations = Array.from({ length: 11 }, (_, i) => i - 4), signs = new Map(), arms = [];
  for (const s of stations) {
    world.put("platform", [s * PITCH, 0, 0]); dark(world.put("mast", [s * PITCH, 0, 0])); arms.push(dark(world.put("gantry", [s * PITCH, 0, 0])));
    if (s % 2) world.put("house", [s * PITCH + 3.9, ground(s * PITCH + 3.9, -5.2), -5.2], { scale: 1.5 });
    const sign = board(`layer ${FIRST + s}`, { w: 4.05, d: 1.28, h: 0.09, size: 0.95 }); sign.up(s * PITCH - 2.18, HOOK[0] + 0.05, -1.4); signs.set(s, sign);
  }
  const chat = board("the whole chat", { w: 15.4, d: 2.9, h: 0.3, size: 2.15 }); chat.up(DEPOT[0], DEPOT[1] + 7.4, DEPOT[2] + 3.2);

  /* The trains: the second one is the same train on the second track. */
  const trains = [0, 1].map(() => ({ engine: world.put("engine", [0, RAIL, 0], { turn: Math.PI / 2 }), wagon: world.put("wagon", [0, RAIL, 0]), crane: world.put("crane"),
    coaches: [0, 1].map(() => world.put("coach", [0, RAIL, 0], { turn: Math.PI / 2 })) }));
  const pen = document.createElement("canvas").getContext("2d"); pen.font = `600 64px ${getComputedStyle(document.body).getPropertyValue("--md-text-font") || "sans-serif"}`;
  const names = Object.fromEntries(["on arrival", "one ahead", "two ahead", "Janus", "MFlashKV", "LMCache, HiCache", "HiSparse", "main memory"].map((words) => [words, board(words, { w: pen.measureText(words).width * 0.0109 + 0.36, d: 1, h: 0.09, size: 0.7 })]));
  const store = world.put("store", [2 * PITCH + 2.9, 0, -3.2]), lantern = world.put("lantern", [0, 0, 0], { tap: "lantern" }), arrows = world.put("arrows");
  const ropes = [0, NEAR].flatMap((z) => stations.filter((s) => s > 0 && (s > 1 || !z)).map((s) => ({ s, z, line: dark(world.put(`rope-${s}${z ? "-near" : ""}`)) })));
  const hoists = Array.from({ length: 10 }, () => dark(world.put("hoist"))), pools = Object.fromEntries([["puff", 80], ["parcel", 12], ["two", 2], ["one", 2], ["piece", 200], ["lit", 40], ["wrong", 2], ["spark", 80]].map(([name, most]) => [name, world.many(name, most)]));
  dark(pools.spark.mesh); dark(pools.puff.mesh); dark(pools.lit.mesh);

  let used = 0;
  const hoist = (s, z, long, swing = 0) => { const o = hoists[used++]; if (!o) return; o.visible = true; o.position.set(s * PITCH, HOOK[0], z + HOOK[1]); o.scale.set(1, long / 1.13, 1); o.rotation.x = swing; };
  const slot = (s, i) => { const c = Math.floor(seeds(s * 7 + i * 3) * 22) + 1, r = [4, 1, 3][i]; return [DEPOT[0] + (Math.floor(c / 3) - 3.5) * 2.02 + (c % 3 - 1) * 0.61, DEPOT[1] + 0.3 + r, DEPOT[2] + 2.9]; };
  const between = (a, b, k) => a.map((v, j) => mix(v, b[j], k));
  /* The way of one parcel: the order, the pieces, the ride, the hook, the wagon. */
  function parcel(r, { s, order, take, used: gone = 99, kind = "parcel" }, t) {
    const o = t - order, from = [r.ahead || r.at(order) < s * PITCH - 1 ? s * PITCH : r.at(order), 3.1, r.z], live = o >= 0 && t < take + 1.5;
    if (live) for (const p of ropes) if (p.s === s && p.z === r.z) p.line.visible = true;
    if (o >= 0 && o < ORDER) for (let i = 0; i < 6; i++) {
      const k = part(o - i * 0.025, 0, ORDER), up = Math.min(1, k * 7); pools.spark.add(between(from, rope(s, r.z, 1 - k), up), 0, mix(0.6, 2, k) * (1 - i * 0.14));
    }
    const count = kind === "one" ? 1 : 3;
    if (o >= ORDER - 0.05 && o < ORDER + GATHER) {
      const k = part(o, ORDER + GATHER * 0.45, ORDER + GATHER);
      for (let i = 0; i < count; i++) { const a = slot(s, i); pools.lit.add(between(a, rope(s, r.z, 0.02), k), 0, mix(2.6, 1.6, k)); }
    }
    if (o >= ORDER && o < TRIP) pools.spark.add(rope(s, r.z, 0.03), 0, 2 * (1 - part(o, ORDER + GATHER, ORDER + GATHER + 0.8)));
    const hang = HOOK[0] - LOW;
    if (o >= ORDER + GATHER && t < take) {
      const k = Math.min(1, (o - ORDER - GATHER) / (RIDE - 0.3)), down = part(o, TRIP - 0.35, TRIP), at = rope(s, r.z, k), long = mix(HIGH, LOW, down);
      at[1] -= long; pools[kind].add(at, 0, BIG, 0, Math.sin(o * 3.4) * 0.07 * (1 - part(o, TRIP, TRIP + 1.2)) * k);
      if (k === 1) hoist(s, r.z, long);
    }
    if (t >= take && t < take + 1.5) { const u = t - take; hoist(s, r.z, mix(LOW, 0.55, part(u, 0.1, 0.6)), -0.75 * Math.exp(-u * 1.6) * Math.sin(u * 7)); }
    if (t < take || t > gone + 0.3) return;
    const u = part(t, take, take + LIFT), out = part(t, gone, gone + 0.3), x = r.at(t);
    const at = [mix(s * PITCH - r.at(take), 0, u) + x + out * 1.5, mix(hang, FLOOR + (kind === "one" ? 1.6 : 1.16) * BIG, u) + 0.4 * Math.sin(Math.PI * u) - out * 0.4, r.z + mix(HOOK[1], 0, u)];
    pools[kind].add(at, 0, BIG * (1 - 0.95 * out)); return u < 1 || t < take + LIFT + 0.4 ? [...at.slice(0, 1), at[1] - 0.1, at[2]] : null;
  }
  function train(i, r, t, { name, wait, big = 1 } = {}) {
    const { engine, wagon, crane, coaches } = trains[i], x = r.at(t); let held = null;
    for (const o of [engine, wagon, crane, ...coaches]) { o.visible = true; o.position.z = r.z; }
    engine.position.x = x + CAR; wagon.position.x = x; coaches.forEach((o, n) => { o.position.x = x - (n + 1) * CAR; });
    for (const c of r.calls) held = parcel(r, c, t) ?? held;
    /* The arm reaches from the far wall of the wagon to what it holds, and leans out when nothing is there. */
    const foot = [x + 1.05, 1.25, r.z - 0.45], tip = held ?? [x + 0.7, 3, r.z + 0.25], d = tip.map((v, j) => v - foot[j]), long = Math.hypot(...d);
    crane.position.set(...foot); crane.rotation.order = "YXZ"; crane.rotation.y = Math.atan2(d[0], d[2]); crane.rotation.x = -Math.asin(d[1] / long); crane.scale.set(1, 1, long);
    /* The smoke stays where it left the chimney. */
    for (let n = Math.floor(t / 0.2), k = 0; k < 14; k++) { const born = (n - k) * 0.2, a = t - born; pools.puff.add([r.at(born) + CAR + 0.72 - a * 0.25, 2 + 1.5 * (1 - Math.exp(-a * 1.1)), r.z - 0.1 - seeds(n - k) * 0.35 * a], n - k, (r.at(born) < r.at(born + 0.1) ? 0.95 : 0.6) * Math.sin(Math.PI * Math.min(1, 0.12 + a / 2.8)) ** 0.7); }
    if (name) { const o = names[name]; o.visible = true; o.scale.setScalar(big); o.up(x - 1.45 - o.wide * big / 2, 2.3, r.z + 0.3); o.paint({ tone: wait ? RUST : r.ahead === 2 && name !== "Janus" ? GREEN : PAPER }); }
    return x;
  }
  const waits = (r, t) => r.calls.some((c) => c.take > c.here && t > c.here - 0.5 && t < c.take);
  function ahead(r, t, far = r.ahead * PITCH, hand = false) {
    const x = r.at(t), at = [x + far, 3.1, r.z]; lantern.visible = true; lantern.position.set(...at); lantern.scale.setScalar(hand ? 2 : 1.5);
    if (hand) { arrows.visible = true; arrows.position.set(at[0], at[1], at[2] + 0.1); arrows.scale.setScalar(1.7); }
    const from = [x + CAR + 1.1, 2, r.z]; if (far > CAR + 2) for (let i = 0; i < 9; i++) { const k = (i + t * 1.6 % 1) / 9; pools.spark.add(between(from, at, k), 0, 0.3); }
  }
  /* The name of a station turns gold when its parcel is ordered, rust while the train waits there, green when it went through. */
  const mark = (r, t) => { for (const c of r.calls) if (t >= c.order) signs.get(c.s).paint({ tone: c.take > c.here ? t > c.here - 0.3 && t < c.take ? RUST : GOLD : t < c.take ? GOLD : GREEN }); };

  /* The camera looks along the line with the depot left of the middle for as long as it can. */
  const along = (x, wide, { lead = 4, y = 3.7, up = 7, off = 11 } = {}) => {
    const w = root.clientWidth, h = root.querySelector(".toy").clientHeight, far = wide / 0.611 / (w && h ? root.querySelector(".toy").clientWidth / h : 1.45); let a = 0.3;
    for (let i = 0; i < 6; i++) a = Math.min(0.52, off * Math.PI / 180 + Math.atan((DEPOT[0] - x - lead + far * Math.sin(a)) / (42 + far * Math.cos(a))));
    return [-a * 180 / Math.PI, up, x + lead, y + 0.35, 0, wide];
  };
  const look = ([a, up, x, y, z, wide]) => world.look({ from: [a, up], at: [x, y, z], wide });
  const shift = (a, b, t, from, to) => between(a, b, part(t, from, to));

  /* Each step is a run of its own; the first three go on where the one before ended. */
  const START = 2 * PITCH - V / 2, first = run(-PITCH - SECONDS[0] * V, 2, []), second = run(-PITCH, 2, [1]), late = run(START, 0, [2, 3]), early = run(START, 2, [2, 3, 4, 5, 6], NEAR), same = run(START, 2, [2, 3, 4, 5]);
  Object.assign(second.calls[0], { order: 1, take: second.when(PITCH) });
  late.calls.unshift({ s: 1, order: -9, take: -2, here: -2, used: 0.2 });
  const here = 1, janus = { ...drive(START, [[2 * PITCH, 0.35 + TRIP + LIFT / 2]]), ahead: 2, z: 0, calls: [{ s: 2, order: here - 5, take: here + 0.55, here, kind: "two" }] }, again = { s: 2, order: here + 0.9, take: here + 0.9 + TRIP, here, kind: "one" };
  janus.calls.push(again); Object.assign(janus, drive(START, [[2 * PITCH, again.take - here + LIFT / 2]]));
  const fill = { ...drive(PITCH, [[PITCH + V / 2, 3]]), ahead: 0, z: 0, calls: [] };
  fill.at = (t) => PITCH + (t < 2.7 ? 0 : V * (t - 2.7) ** 2 / 2);
  const close = { ...drive(START, [[2 * PITCH, 1.1]]), ahead: 0, z: 0, calls: [] };
  const JANUS = 5.9, FULL = 3.2, CLOSE = 6.2;

  function guess(t) {
    train(0, janus, t, { name: "Janus", wait: t > 0.6 && t < again.take });
    /* The piece nobody asked for hangs among the others, falls off at the station and stays behind. */
    const place = [2 * PITCH, HOOK[0] - LOW - 0.74 * BIG, HOOK[1]], u = Math.max(0, t - here - 0.1), fall = Math.min(1, u / 0.6);
    pools.wrong.add([place[0] - 1.3 * fall, mix(place[1], 0.02, fall * fall), place[2] + 0.5 * fall], -0.5 * fall, BIG);
    signs.get(2).paint({ tone: t < 0.6 ? GOLD : t < again.take ? RUST : GOLD });
    look(along(START + 1.6, narrow() ? 14.5 : 15.5, { lead: 1.8, y: 3.4 }));
  }
  function answers(t) {
    if (t < FULL) {
      const x = train(0, fill, t, { name: "LMCache, HiCache", wait: t < 2.7 });
      ropes.find((p) => p.s === 1 && !p.z).line.visible = t < 2.9;
      /* Every piece of the chat comes down the rope, one after another, and lies in the wagon before the train leaves. */
      for (let i = 0; i < 60; i++) {
        const go = i * 0.043 - 1.9, k = (t - go) / 1.9, rest = [x + (i % 5 - 2) * 0.46, FLOOR + Math.floor(i / 10) * 0.35, (Math.floor(i / 5) % 2 - 0.5) * 0.5];
        if (k <= 0) continue;
        const at = rope(1, 0, Math.min(1, k)), down = part(k, 1, 1.16); at[1] -= 0.4; pools.piece.add(between(at, rest, down), 0, mix(1.3, 0.92, down));
      }
      return look(along(PITCH, 17.5, { lead: -0.7, y: 4.2 }));
    }
    if (t < CLOSE) {
      const u = t - FULL, x = train(0, close, u, { name: "HiSparse", wait: u > 0.5 && u < 1.95 }); store.visible = true; names["main memory"].visible = true; names["main memory"].up(2 * PITCH + 2.9, 5.95, -2.1);
      for (let i = 0; i < 3; i++) { const k = part(u, 1.05 + i * 0.12, 1.75 + i * 0.12), a = [2 * PITCH + 2 + i * 0.9, 3.2, -2.3], at = between(a, [x + (i - 1) * 0.72, FLOOR, 0], k); at[1] += 1.3 * Math.sin(Math.PI * k); if (u > 0.95) pools[k < 0.05 ? "lit" : "piece"].add(at, 0, BIG); }
      signs.get(2).paint({ tone: u > 0.6 && u < 1.95 ? RUST : PAPER });
      return look(along(START + 1.6, narrow() ? 14.5 : 15.5, { lead: 1.8, y: 3.9 }));
    }
    own(2, t - CLOSE, "MFlashKV");
  }
  /* The last picture, and the reader's own runs: he moves the lantern, and the train orders there. */
  const LONG = SECONDS[5] - CLOSE, runs = [run(START, 0, [2, 3, 4]), run(START, 1, [2, 3, 4, 5]), same], ENDS = [LONG, 1.3, LONG];
  function own(k, t, name, far) {
    const r = runs[k], x = train(0, r, t, { name, wait: waits(r, t) }); mark(r, t); ahead(r, t, far, true);
    look(along(x, narrow() ? 23 : 22.5, { lead: 5, y: 3.9 }));
  }
  let held = false, choice = null, since = 0, far = 0;
  const NAMES = ["on arrival", "one ahead", "two ahead"];

  function draw(time, step) {
    const start = root.story?.state().starts[step] ?? SECONDS.slice(0, step).reduce((a, b) => a + b, 0), t = time - start;
    used = 0; for (const o of [...hoists, ...Object.values(names), store, lantern, arrows, ...ropes.map((p) => p.line), ...arms, ...trains.flatMap((o) => [o.engine, o.wagon, o.crane, ...o.coaches])]) o.visible = false;
    chat.visible = step > 0; for (const s of signs.values()) s.paint({ tone: PAPER });
    for (const p of Object.values(pools)) p.begin();
    if (step < 5 || t < CLOSE) choice = null;
    const wide = narrow() ? 14.8 : 16, lead = narrow() ? 2.2 : 2.5;
    if (step === 0) look(along(train(0, first, t), wide, { lead }));
    if (step === 1) {
      const x = train(0, second, t); mark(second, t);
      const far = narrow() ? [-20, 8, DEPOT[0], 9.4, -38, 22] : [-20, 8, DEPOT[0], 9.2, -38, 25], train0 = along(x, wide, { lead });
      look(t < 2.4 ? shift(train0, far, t, 0, 1.2) : shift(far, train0, t, 2.3, 4.4));
    }
    if (step === 2) { const x = train(0, late, t, { name: "on arrival", wait: waits(late, t) }); mark(late, t); look(shift(along(x, wide, { lead }), along(x, wide + 1, { lead: 1.8, y: 4 }), t, 0, 1)); }
    if (step === 3) {
      for (const o of arms) o.visible = true;
      const big = narrow() ? 1.25 : 1, a = train(0, late, t, { name: "on arrival", wait: waits(late, t), big }), b = train(1, early, t, { name: "two ahead", wait: false, big }); ahead(early, t);
      const mid = (a + b) / 2, gap = b - a; look(along(mid, Math.max(narrow() ? 17 : 18, gap + (narrow() ? 11 : 12)), { lead: (narrow() ? -0.4 : 0.1) - gap / 15, y: 4.1, up: 9 }));
    }
    if (step === 4) {
      if (t < JANUS) guess(t); else { const u = t - JANUS, x = train(0, same, u, { name: "MFlashKV", wait: false }); mark(same, u); look(along(x, narrow() ? 15.4 : 16, { lead: narrow() ? 1.5 : 1.9, y: 3.8 })); }
    }
    if (step === 5) {
      if (choice === null) answers(t);
      else own(choice, world.still.matches || held ? held ? ENDS[choice] : LAST : Math.min(LAST, (performance.now() - since) / 1000), NAMES[choice], held ? far : undefined);
    }
    for (const p of Object.values(pools)) p.end();
    return choice !== null && !held && performance.now() - since < LAST * 1000;
  }
  const LAST = 8;
  root.toy = { world };
  story(root, world, SECONDS, draw);
  root.story.boards = world.boards;

  /* The lantern is the handle. It goes along the track and stays at 0, 1 or 2 stations ahead. */
  const on = (e) => lantern.visible && arrows.visible && world.under(e) === "lantern";
  const drag = (e) => {
    const at = world.world(e, { z: 0 }); if (!at) return;
    const x = lantern.position.x - far; far = Math.max(0, Math.min(2 * PITCH, at[0] - x)); choice = Math.round(far / PITCH); world.wake();
  };
  let swallow = false;
  canvas.addEventListener("pointerdown", (e) => { swallow = false; if (!on(e)) return; if (choice === null) far = 2 * PITCH; else far = choice * PITCH; held = swallow = true; choice ??= 2; canvas.setPointerCapture(e.pointerId); e.preventDefault(); });
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = held ? "grabbing" : on(e) ? "grab" : ""; if (held) drag(e); });
  for (const done of ["pointerup", "pointercancel"]) canvas.addEventListener(done, () => { if (!held) return; held = false; since = performance.now(); world.wake(); });
  canvas.addEventListener("click", (e) => { if (swallow) e.stopPropagation(); });
  canvas.addEventListener("touchstart", (e) => { if (on(e.touches[0])) { e.preventDefault(); e.stopPropagation(); } }, { passive: false });
}
