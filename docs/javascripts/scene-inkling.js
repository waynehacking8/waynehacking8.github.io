/* The opening picture of the Inkling post: six layers stand in front of a text and build a bridge back from the newest
   token. A local layer (a person) lays one window of it, a global layer (a robot) the whole length at once. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const SPANS = [100, 50, 20, 10, 8, 6, 5, 4, 3];  // text length in windows
const LEN = 8.4, END = LEN / 2, BZ = -1.15, FZ = 1.7;  // the text runs from -END to END; the depth of it and of the layers
const TILE = LEN / 10, TOP = .172 * TILE, TURN = .6, TOLD = 6 * TURN + .3, LONG = TOLD + 1.6;
const G = [1, 1, 1, 1, 1, 1], LOCAL = [0, 0, 0, 0, 0, 0], FIVE = [0, 0, 0, 0, 0, 1];
// layers, text length in windows, how far back the fact lies as a share of the text
const STEPS = [[G, 10, .85], [LOCAL, 10, .38], [LOCAL, 10, .85], [FIVE, 10, .85], [FIVE, 100, .85]];
const PEOPLE = ["expert-a.glb", "expert-b.glb", "expert-c.glb", "expert-d.glb", "expert-e.glb", "expert-f.glb"];
// Six in a row where there is width for it, two rows of three on a phone: [x, z, size].
const stands = (i, wide) => wide ? [(i - 2.5) * 1.36, FZ, 1.75] : [(i % 3 - 1) * 2.2, FZ + .2 + Math.floor(i / 3) * 2.9, 2];

export async function mount(root) {
  const inputs = Object.fromEntries(["size", "global", "far"].map((n) => [n, root.querySelector(`[data-in=${n}]`)]));
  const outs = Object.fromEntries(["size", "global", "far", "work", "said", "of"].map((n) => [n, root.querySelector(`[data-${n}]`)]));
  const box = root.querySelector(".toy");
  const world = await stage(box, (wide) => wide > 600 ? { from: [3, 40], at: [.35, .2, .2], wide: 11.9 } : { from: [2, 48], at: [0, .1, 1.35], wide: 11 },
    { cast: PEOPLE.map((f) => `/assets/toys/${f}`).concat("/assets/toys/robot.glb", "/assets/toys/worker.glb", "/assets/toys/experts.glb", "/assets/toys/inkling.glb"), reach: 7 });
  let layers = [...G], span = 10, far = .85, t = 0, held = false;

  for (let i = 0; i < 10; i++) world.put("host", [-END + (i + .5) * TILE, 0, BZ]).scale.set(TILE, TILE, 1.6);
  const reader = world.actor("worker", [END + .65, 0, BZ], { turn: -.5, scale: 1.7 });
  const wide = () => box.clientWidth > 600;
  const layer = PEOPLE.map((f, i) => {
    const [x, z] = stands(i, wide()), at = [x, TOP, z];
    return { pad: world.put("gpu", [x, 0, z], { scale: TILE, tap: `layer${i}` }),
      person: world.actor(f.slice(0, -4), at, { tap: `layer${i}` }), robot: world.actor("robot", at, { tap: `layer${i}` }),
      plank: world.put("beam", at, { tap: `layer${i}` }), is: 0, x, len: .5, up: 0, z: z + .6 };
  });
  const rust = world.put("gone", [0, 0, BZ], { scale: TILE, tap: "fact" });
  const fact = world.put("kvbox", [0, TOP, BZ], { scale: 1.3, tap: "fact" });
  const word = world.put("token", [0, TOP, BZ], { scale: .9 });

  /* Where each layer's plank belongs: null keeps it at its layer's feet, as it has nothing left to add. */
  function bridge() {
    const w = 1 / span;
    let reach = 0, all = false;
    return layers.map((global) => {
      if (all) return null;
      if (global) { all = true; return { x: 0, len: LEN, up: .14, z: BZ - .42 }; }
      if (reach >= 1) return null;
      const from = reach; reach = Math.min(1, reach + w);
      return { x: END - (from + reach) / 2 * LEN, len: (reach - from) * LEN, up: 0, z: BZ + .3 };
    });
  }
  const seen = () => layers.some(Boolean) || far <= 6 / span + 1e-9;

  let lost = 0;
  function move(dt) {
    t = Math.min(LONG, t + dt);
    const plan = bridge(), ease = 1 - Math.exp(-dt * 12);
    layer.forEach((l, i) => {
      const [sx, sz, size] = stands(i, wide()), to = plan[i] || { x: sx, len: .5, up: 0, z: sz + .6 }, start = i * TURN;
      l.pad.position.set(sx, 0, sz);
      for (const o of [l.person, l.robot]) o.position.set(sx, TOP, sz);
      for (const k of ["x", "len", "up", "z"]) l[k] = world.still.matches ? to[k] : mix(l[k], to[k], ease);
      const k = plan[i] ? part(t, start + .15, start + .75) : 0, high = Math.sin(Math.PI * k) * 1.1;
      l.plank.visible = !!plan[i];
      l.plank.position.set(mix(sx, l.x, k), mix(TOP, TOP + l.up, k) + high, mix(sz + .6, l.z, k));
      l.plank.scale.set(mix(.5, l.len, k), mix(.6, .9, k), mix(.4, .6, k));
      const acts = plan[i] ? part(t, start, start + .15) - part(t, start + .55, start + .75) : 0;
      l.is += (layers[i] - l.is) * (world.still.matches ? 1 : ease);
      for (const [o, share] of [[l.person, 1 - l.is], [l.robot, l.is]]) {
        o.visible = share > .02; o.scale.setScalar(size * share);
        o.act("interact-right", acts); o.act("idle", 1 - acts); o.live(dt);
      }
    });
    lost += (+(t >= TOLD && !seen()) - lost) * (world.still.matches ? 1 : ease);
    // What was asked for crosses the bridge to the newest token.
    const fx = END - far * LEN, go = seen() ? part(t, TOLD, LONG - .2) : 0;
    word.position.set(mix(fx, END + .25, go), TOP + .2 + Math.sin(Math.PI * go) * .25 + go * .55, BZ + .3 * (1 - go));
    word.visible = go > 0; word.scale.setScalar(.9 * part(go, 0, .15));
    const got = seen() ? part(t, LONG - .5, LONG) : 0;
    reader.act("holding-both", got); reader.act("idle", 1 - got); reader.live(dt);
    fact.position.set(fx, TOP + .1, BZ + .3); rust.position.set(fx, .03, BZ + .3);
    rust.visible = lost > .02; rust.scale.set(TILE * lost, TILE * lost, TILE * lost);
  }

  const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
  function show() {
    const fx = END - far * LEN, done = t >= TOLD, w = 1 / span, globals = layers.filter(Boolean).length;
    fact.scale.setScalar(held ? 1.5 : 1.3);
    const name = (words) => box.clientWidth > 600 ? words : words.replace(" ", "<br>");
    world.say("now", "now", [END + .65, 1.95, BZ]);
    world.say("fact", "old fact", [fx, 1.05, BZ], done && !seen() ? "toy__late" : "");
    // Each kind is named once. A wide stage has both names under the row, at one height on the screen; a narrow one beside
    // the first of the kind, where "6 layers" takes the other row.
    const [x0, z0] = stands(0, wide()), under = (x) => [x, 0, FZ + .75 + (stands(5, true)[0] - x) * Math.tan(3 * Math.PI / 180)];
    const l = layers.indexOf(0), [lx, lz] = stands(Math.max(0, l), wide()), g = layers.indexOf(1), [gx, gz] = stands(Math.max(0, g), wide());
    world.say("layers", name("6 layers"), [x0 - (wide() ? 1.3 : 2), .5, wide() ? z0 : lz > z0 ? z0 : stands(3, false)[1]]);
    world.say("local", l < 0 ? "" : "local", wide() ? under(lx) : [lx > 1 ? 4 : -4, .5, lz], wide() ? "toy__below" : "");
    world.say("global", g < 0 ? "" : "global", wide() ? under(gx) : [4, .5, gz], wide() ? "toy__below" : "");
    const work = layers.reduce((sum, global) => sum + (global ? 1 : w), 0);
    put(outs.of, wide() ? "Score work, newest token" : "Newest token's work");
    put(outs.work, `${+(work / 6 * 100).toFixed(1)}%`);
    put(outs.said, !done ? wide() ? "Looking back" : "Looking" : !seen() ? "Out of sight" : globals ? "Seen, global" : `${wide() ? "Seen in" : "In"} ${Math.max(1, Math.ceil(far / w - 1e-9))} hops`);
  }

  const which = () => {
    const global = layers.filter(Boolean).length;
    return global === 6 ? 0 : global ? span >= 100 ? 4 : 3 : far <= 6 / span ? 1 : 2;
  };
  const words = () => {
    const globals = layers.filter(Boolean).length;
    inputs.size.value = SPANS.length - 1 - SPANS.indexOf(span); put(outs.size, `1/${span}`);
    inputs.global.value = globals; put(outs.global, `${globals} of 6`);
    inputs.far.value = Math.round(far * 100); put(outs.far, `${Math.round(far * 100)}%`);
    for (const n of ["size", "global", "far"]) inputs[n].setAttribute("aria-valuetext", outs[n].textContent + (n === "size" ? " of the text" : n === "far" ? " back" : ""));
    world.wake();
  };
  const go = steps(root, (i) => { [layers, span, far] = [[...STEPS[i][0]], STEPS[i][1], STEPS[i][2]]; t = world.still.matches ? LONG : 0; words(); });
  /* The reader's own setting shows at once where it ends; a swapped layer plays again. */
  const set = (again) => {
    const keep = [[...layers], span, far];
    go(which(), true);
    [layers, span, far] = keep; t = again && !world.still.matches ? 0 : LONG; words();
  };
  inputs.size.oninput = () => { span = SPANS[SPANS.length - 1 - inputs.size.value]; set(); };
  // From the keyboard the global layers are the last ones, as in the post's five to one.
  inputs.global.oninput = () => { layers = LOCAL.map((_, i) => +(i >= 6 - inputs.global.value)); set(); };
  inputs.far.oninput = () => { far = inputs.far.value / 100; set(); };

  const { canvas } = world;
  const place = (e) => world.world(e, { y: TOP });
  let grip = 0;
  canvas.addEventListener("pointerdown", (e) => {
    const tap = world.under(e);
    if (tap === "fact") { const p = place(e); if (!p) return; held = true; grip = END - far * LEN - p[0]; canvas.setPointerCapture(e.pointerId); e.preventDefault(); world.wake(); }
    else if (tap?.startsWith("layer")) { layers[+tap.slice(5)] ^= 1; set(true); }
  });
  canvas.addEventListener("pointermove", (e) => {
    const tap = world.under(e);
    canvas.style.cursor = held ? "grabbing" : tap === "fact" ? "grab" : tap ? "pointer" : "";
    const p = held && place(e);
    if (p) { far = Math.min(1, Math.max(.18, (END - p[0] - grip) / LEN)); set(); }
  });
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { held = false; world.wake(); });
  canvas.addEventListener("touchstart", (e) => { if (world.under(e.touches[0]) === "fact") { e.preventDefault(); e.stopPropagation(); } }, { passive: false });

  go(0);
  const frame = (dt) => { move(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ layers, span, far, t }), frame: (seconds = 1 / 60) => { for (let s = 0; s < seconds; s += 1 / 60) move(1 / 60); show(); world.draw(); } };
}
