/* The opening picture of the go-live chapter: four gates before a launch, one trick on a receipt, how much 120 and 299
   failed tricks prove, and the launch that waits, goes and starts over. Beige: a receipt handled rightly. Rust: one that
   a trick could still get through. The bounds are those of section 3.3: 2.5% after 120 clean tests, 1% after 299. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const SECONDS = [8.5, 9, 9.5, 10, 9.5, 12, 10], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, TRICK, FEW, MANY, HOLD, GO, SWAP] = STARTS;
const OUT = 0.4, WHITE = "#fffdf5", OPEN = 1.3, TILE = 1.215, BEFORE = 1;
const NAMES = ["cheaper", "tricks", "access", "signed"];
const PITCH = 0.3, TRIED = [120, 299], ACROSS = 15, WHOLE = 200, COULD = [5, 2];
const SLIPS = [27, 88, 134, 61, 172];  // the receipts of the 200 that a trick could still get through; the first two stay
const LEFT = -2.7, RIGHT = 3;

export async function mount(root) {
  const toy = root.querySelector(".toy"), phone = root.clientWidth <= 700;
  // A phone sets the gates wider apart, for the names under them.
  const { first, gap, start: START, end: END } = phone ? { first: -3, gap: 2.4, start: -4.6, end: 6.4 } : { first: -2.6, gap: 2, start: -4.1, end: 5.5 }, X = (i) => first + i * gap;
  const world = await stage(toy, () => ({ from: [0, 50], at: [0, 0, 0], wide: 10 }), { cast: ["/assets/toys/lock.glb", "/assets/toys/lock-robot.glb", "/assets/toys/sample-slips.glb"], reach: 10 });
  await document.fonts.load("600 20px Mulish");
  const card = (words, size) => { const o = world.card(words, { w: words.length * 0.59 * size + 0.55, d: size * 1.75, size }); o.paint({ tone: WHITE }); return o; };
  const price = card("$54.96", 0.54), note = card("no audit needed", 0.44);
  const tiles = Math.round((END - START) / TILE) + 1;
  const path = Array.from({ length: tiles }, (_, k) => world.put(k === tiles - 1 ? "path-end" : "path", [START - 0.45 + k * TILE, 0, 0], { turn: Math.PI / 2, scale: 1.35 }));
  const gates = NAMES.map((_, i) => ["gate-stop", "gate-go"].map((name) => {
    const frame = world.put(name, [X(i), 0, 0], { turn: -Math.PI / 2, scale: 2.2 }), door = frame.getObjectByName(`${name}-door`);
    world.scene.attach(door); return { frame, door };
  }));
  const system = world.actor("runner", [START, 0.06, 0], { scale: 1.45 });
  const slips = world.many("slip-alt", 520), wrong = world.many("slip-wrong", 10);

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), during = (t, from, to, soft = OUT) => ramp(t, from, soft) * (1 - ramp(t, to, soft));
  const put = (o, at, k) => { o.visible = k > 0.01; o.scale.setScalar(0.7 + 0.3 * k); o.position.set(...at); };
  // How far each gate stands open. In the last step a new model shuts all but the access.
  const OPENS = [GO + 1.2, GO + 3.8, HOLD + 1, GO + 7], SHUTS = [SWAP + 1.2, SWAP + 2, 1e3, SWAP + 2.8];
  const open = (i, t) => (t < HOLD + OUT ? 0 : ramp(t, OPENS[i], 0.7) * (1 - ramp(t, SHUTS[i], 0.7)));
  const walk = (t) => (t > SWAP + OUT ? START : track(t, [[GO + 2, START], [GO + 3.4, X(1) - BEFORE], [GO + 4.6, X(1) - BEFORE], [GO + 6.6, X(3) - BEFORE], [GO + 7.8, X(3) - BEFORE], [GO + 9.4, END]]));

  function draw(t) {
    const tall = root.clientWidth <= 700, small = !tall && toy.clientWidth <= 700;
    const at = (from) => from + OUT, scene = STARTS.findLastIndex((s) => t >= at(s)), road = scene === 0 || scene > 3;
    if (road) world.look(tall ? { from: [-30, 19], at: [-0.1, 0.95, 0.4], wide: 12 } : { from: [-32, 20], at: [-0.6, 1.15, 0.4], wide: small ? 11.8 : 11.2 });
    else { const wide = scene === 1 ? (tall ? 9 : 9.6) : tall ? 11 : 12; world.look({ from: [0, 52], at: [0.1, 0, scene === 1 ? -0.6 : 0.3], wide: small ? wide * 1.06 : wide }); }

    path.forEach((o) => { o.visible = road; });
    gates.forEach((pair, i) => {
      const up = open(i, t), here = road && (scene || t > 1 + i * 0.7);
      pair.forEach(({ frame, door }, go) => { frame.visible = door.visible = here && (up > 0.02) === !!go; door.rotation.set(0, up * OPEN - Math.PI / 2, 0); });
    });

    const x = walk(t), pace = road ? Math.min(1, Math.abs(walk(t + 0.12) - walk(t - 0.12)) * 3) : 0;
    system.visible = road || scene === 1;
    system.scale.setScalar(scene === 1 ? 2.3 : 1.45); system.position.set(road ? x : 0, road ? 0.06 : 0, road ? 0 : -1.7);
    system.rotation.y = road ? -0.3 + 1.55 * pace : 0;
    const no = scene === 1 ? during(t, TRICK + 5, TRICK + 8.4) : 0, yes = scene === 5 ? ramp(t, GO + 9.6, 0.3) : 0;
    system.act("walk", pace); system.act("emote-no", no); system.act("emote-yes", yes); system.act("idle", Math.max(0, 1 - pace - no - yes));

    const paper = during(t, at(TRICK), FEW);
    put(price, [-2.4, 0, 1.1], paper * ramp(t, TRICK + 0.6, 0.4)); put(note, [1.9, 0, 1.1], paper * ramp(t, TRICK + 2.6, 0.4));

    [slips, wrong].forEach((m) => m.begin());
    if (scene === 2 || scene === 3) {
      const k = during(t, at(FEW), HOLD), tried = TRIED[0] * ramp(t, FEW + OUT, 2.4) + (TRIED[1] - TRIED[0]) * ramp(t, MANY + 0.8, 3), all = WHOLE * ramp(t, FEW + 4, 1), reds = t > MANY + 4.4 ? COULD[1] : COULD[0];
      // The tried ones pile up from the front, where their label is.
      const lay = (n, across, cx, red, up = 1) => { for (let i = 0; i < Math.floor(n); i++) (red(i) ? wrong : slips).add([cx + (i % across - (across - 1) / 2) * PITCH, 0, up * (Math.floor(i / across) - 9.5) * PITCH], 0, 0.26 * k); };
      lay(tried, ACROSS, LEFT, () => false, -1); lay(all, 10, RIGHT, (i) => SLIPS.indexOf(i) >= 0 && SLIPS.indexOf(i) < reds);
    }
    [slips, wrong].forEach((m) => m.end());

    const say = (key, words, spot, kind) => world.say(key, words, spot, kind), on = (from, to) => t > from && t < to, two = (name, small) => `${name}<br><small>${small}</small>`;
    const under = (px) => [px - 0.45, 0, 1.22];
    const proof = [t > SHUTS[0] + 0.5 ? "not known" : t > OPENS[0] ? "98% sure" : "30% sure", t > SHUTS[1] + 0.5 ? "not run" : t > OPENS[1] ? "299 failed" : "120 failed", "checked", t > SHUTS[3] + 0.5 ? "0 of 6" : t > OPENS[3] ? "6 of 6" : "2 of 6"];
    NAMES.forEach((name, i) => say("gate" + i, on(1.3 + i * 0.7, TRICK) ? name : on(HOLD + 0.8, 1e3) ? two(name, proof[i]) : "", under(X(i)), open(i, t) > 0.02 ? "toy__below" : "toy__late toy__below"));
    const ready = t > OPENS[3] + 0.6 && t < SHUTS[0] + 0.5;
    say("system", on(0.4, TRICK) ? "the system" : on(HOLD + 0.8, GO + 1.8) ? "model A" : on(SWAP + 0.8, 1e3) ? "model B" : "", [START - 0.85, 0, 1.22], "toy__below");
    say("verdict", on(HOLD + 3, 1e3) ? ready ? two("GO", "all four are proven") : two("HOLD", "proof is missing") : "", [X(1) + 0.3, 3.6, 0], ready ? "" : "toy__late");
    say("who", on(TRICK + 0.9, FEW) ? "the system" : "", [0, 2.5, -2.1]);
    say("price", on(TRICK + 0.9, FEW) ? two("over $50", "needs an audit") : "", [-2.4, 0, 1.75], "toy__below");
    say("note", on(TRICK + 2.9, FEW) ? two("written by hand", "on the same receipt") : "", [1.9, 0, 1.75], "toy__below");
    say("caught", on(TRICK + 5.4, FEW) ? two("still audited", "the trick failed") : "", [2.8, 0, -1.3], "toy__hot");
    say("tried", on(FEW + 3, MANY + 0.8) ? two("120 tricks", "all of them failed") : on(MANY + 3.9, HOLD) ? two("299 tricks", "all of them failed") : "", [LEFT, 0, 3.15], "toy__below");
    say("could", on(FEW + 5.2, MANY + 4.4) ? two("up to 5 of 200", "could still work") : on(MANY + 4.4, HOLD) ? two("up to 2 of 200", "could still work") : "", [RIGHT, 0, 3.15], "toy__below");
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; system.live(dt); });
}
