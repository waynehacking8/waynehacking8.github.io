/* The opening picture of the sustain chapter: who still reads the receipts after the launch. Beige: a receipt that no
   person has read. Green: read and right. Rust: the system decided it wrongly. A column is ten receipts in the order they
   came. The rule is CSP-1 of section 3.3, and the hundreds in steps 5 and 6 show its long-run shares, rounded. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const SECONDS = [8, 10.5, 10, 11, 11.5, 11, 10], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, BLIND, RULE, FOUND, PAIR, SHARP, TESTS] = STARTS;
const OUT = 0.4, PITCH = 0.42, SMALL = 0.44, ROWS = 10, COLUMNS = 20, APART = 2.9;
const NONE = 0, READ = 1, WRONG = 2, CAUGHT = 3;
const PICKS = [6, 2, 8, 4, 1, 7, 3, 9, 0, 5, 7, 2, 6, 1, 8, 3, 5, 9, 4, 0];  // the one of ten that is read, column by column
const HIDDEN = [38, 71], FOUNDAT = 6;  // the two nobody sees; the column whose sample is wrong
const FOURTEEN = [3, 9, 17, 22, 31, 38, 44, 52, 57, 66, 73, 79, 88, 95], OVERLOOKED = [17, 44, 66, 79, 88], TWO = [47, 82];
const TESTED = 21, LAST = 20;

const VIEWS = {
  wide: [[46, 0, 0, 0.1, 10.6], [52, 0, 0, -0.1, 11.8], [50, 0, 0, 0, 11.4], [50, 0, 0, 0, 11.4], [52, 0, 0, 0.6, 12.4], [50, 0, 0, 0.3, 13], [46, 0, 0, 0, 10.4]],
  tall: [[50, 0, 0, 0.1, 10.8], [54, 0, 0, -0.1, 11], [52, 0, 0, 0, 10.6], [52, 0, 0, 0, 10.6], [54, 0, 0, 0.6, 12], [52, 0, 0, 0.3, 12.6], [50, 0, 0, 0, 9.6]],
};

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 50], at: [0, 0, 0], wide: 10 }),
    { cast: ["/assets/toys/lock-robot.glb", "/assets/toys/routing-people.glb", "/assets/toys/routing-desk.glb", "/assets/toys/sample-slips.glb"], reach: 10 });
  const system = world.actor("runner", [0, 0, 0]), person = world.actor("accountant", [0, 0, 0]), other = world.actor("clerk-rules", [0, 0, 0]);
  const kinds = [world.many("slip-alt", 420), world.many("slip-ok", 420), world.many("slip-wrong", 60)];

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), during = (t, from, to, soft = OUT) => ramp(t, from, soft) * (1 - ramp(t, to, soft));
  const size = (o, full, k, at) => { o.visible = k > 0.01; o.scale.setScalar(full * (0.7 + 0.3 * k)); o.position.set(...at); };
  const slip = (kind, x, y, z, scale) => kinds[Math.min(kind, WRONG)].add([x, y, z], 0, scale);
  const colX = (c) => (c - (COLUMNS - 1) / 2) * PITCH, rowZ = (r, pitch) => (r - (ROWS - 1) / 2) * pitch;

  // Two hundred receipts in the order they came. `full(c)`: is column c read whole. `head`: how many columns have come.
  function order(head, k, full, wrong = -1) {
    for (let c = 0; c < COLUMNS; c++) for (let r = 0; r < ROWS; r++) {
      const came = Math.min(1, Math.max(0, (head - c) * 1.5)), read = head > c + 1.2 && (full(c) || r === PICKS[c]);
      if (came > 0) slip(read ? (c === wrong ? WRONG : READ) : NONE, colX(c), (1 - came) * 0.4 + (read && c === wrong ? 0.12 : 0), rowZ(r, PITCH) + 0.25, 0.4 * k * (0.6 + 0.4 * came));
    }
  }
  // A hundred receipts, and in front of them the wrong ones that were found.
  function hundred(cx, k, n, done, kind) {
    let row = 0;
    for (let i = 0; i < Math.floor(n); i++) {
      const what = kind(i), x = cx + (Math.floor(i / ROWS) - 4.5) * SMALL, z = rowZ(i % ROWS, SMALL) + 0.2;
      if (what !== CAUGHT) { slip(what, x, 0, z, 0.42 * k); continue; }
      const to = cx + (row % 14 - 6.5) * 0.35; row++;
      slip(WRONG, x + (to - x) * done, Math.sin(done * Math.PI) * 0.7, z + (3.05 - z) * done, 0.42 * k * (1 - 0.2 * done));
    }
  }

  function draw(t) {
    const tall = root.clientWidth <= 700, views = VIEWS[tall ? "tall" : "wide"], small = !tall && toy.clientWidth <= 700;
    const at = (from) => from + OUT, scene = STARTS.findLastIndex((s) => t >= at(s)), here = STARTS.map((s, i) => during(t, i ? at(s) : -1, STARTS[i + 1] ?? 1e3));
    const [up, x, y, z, wide] = views[Math.max(0, scene)], k = here[Math.max(0, scene)];
    world.look({ from: [0, up], at: [x, y, z], wide: small ? wide * 1.08 : wide });

    kinds.forEach((m) => m.begin());
    const came = 50 * ramp(t, 0.5, 4.2), again = 50 * ramp(t, 1.6, 4.8), sorted = 19 + 81 * ramp(t, at(BLIND), 2);
    if (scene <= 0) for (let i = 0; i < Math.floor(came); i++) slip(i < again ? READ : NONE, (Math.floor(i / 5) - 4.5) * 0.5, 0, (i % 5 - 2) * 0.6 + 0.4, 0.52 * k);
    if (scene === 1) for (let i = 0; i < Math.floor(sorted); i++) {
      if (i < 7) slip(t > BLIND + 2.6 + i * 0.2 ? READ : NONE, -3.7 + (i % 3 - 1) * 0.5, 0, (Math.floor(i / 3) - 1) * 0.5 + 0.55, 0.46 * k);
      else { const n = i - 7, bad = HIDDEN.includes(n) && t > BLIND + 5.6; slip(bad ? WRONG : NONE, 1.4 + (n % 12 - 5.5) * 0.46, bad ? 0.1 : 0, (Math.floor(n / 12) - 3.5) * 0.46 + 0.3, (bad ? 0.5 : 0.42) * k); }
    }
    // The person walks along behind the columns and reads as they come.
    const head1 = 1 + 20.5 * ramp(t, RULE + 0.6, 7), head2 = 4 + 17.5 * ramp(t, FOUND + 1, 7), head = scene === 2 ? head1 : head2;
    if (scene === 2) order(head1, k, (c) => c < 5);
    if (scene === 3) order(head2, k, (c) => c > FOUNDAT && c <= FOUNDAT + 5, FOUNDAT);
    const n1 = 20 + 80 * ramp(t, at(PAIR), 2), move = ramp(t, PAIR + 4.2, 1.2), n2 = 20 + 80 * ramp(t, at(SHARP), 1.8), move2 = ramp(t, SHARP + 4, 1.2);
    const all = (seen) => (i) => (!seen ? NONE : FOURTEEN.includes(i) ? CAUGHT : READ);
    if (scene === 4) {
      const seen = t > PAIR + 3.4;
      hundred(-APART, k, n1, 0, (i) => (seen && TWO.includes(i) ? WRONG : seen && (i < 14 || (i > 19 && i % 10 === PICKS[Math.floor(i / 10)]) || i === 18) ? READ : NONE));
      hundred(APART, k, n1, move, all(seen));
    }
    if (scene === 5) {
      const seen = t > SHARP + 3.2;
      hundred(-APART, k, n2, move2, all(seen));
      hundred(APART, k, n2, move2, (i) => (seen && OVERLOOKED.includes(i) ? WRONG : all(seen)(i)));
    }
    if (scene === 6) for (let i = 0; i < TESTED; i++) {
      const fly = i === LAST ? ramp(t, TESTS + 1.6, 1.4) : 1, right = t > TESTS + 4.4 + i * 0.13, hop = Math.sin(ramp(t, TESTS + 4.3 + i * 0.13, 0.35) * Math.PI) * 0.3;
      const to = [1.7 + (i % 7 - 3) * 0.72, (Math.floor(i / 7) - 1) * 0.86 + 0.5], from = [4.1, -1.9];
      slip(right ? READ : i === LAST ? WRONG : NONE, from[0] + (to[0] - from[0]) * fly, hop + Math.sin(fly * Math.PI) * 0.8, from[1] + (to[1] - from[1]) * fly, 0.72 * k);
    }
    kinds.forEach((m) => m.end());

    const walkX = Math.min(colX(COLUMNS - 1), Math.max(colX(0), colX(head - 1))), walking = (scene === 2 && head1 > 1.01 && head1 < 20.5) || (scene === 3 && head2 > 4 && head2 < 20.5) ? 1 : 0;
    size(system, 1.9, scene <= 0 ? k : scene === 6 ? k : 0, scene === 6 ? [-3.1, 0, 0.3] : [-3.7, 0, 0.3]);
    size(person, 1.9, scene === 4 || scene === 6 ? 0 : k, scene <= 0 ? [3.7, 0, 0.3] : scene === 1 ? [-3.7, 0, -1.4] : scene === 5 ? [-APART, 0, -2.9] : [walkX, 0, -2.5]);
    size(other, 1.9, scene === 5 ? k : 0, [APART, 0, -2.9]);
    person.rotation.y = walking * 1.1;
    const reads = scene <= 0 ? during(t, 1.4, 6) : scene === 1 ? during(t, BLIND + 2.2, BLIND + 4) : scene === 5 ? during(t, SHARP + 1, SHARP + 4) : 0, yes = scene === 6 ? ramp(t, TESTS + 7.4, 0.3) : 0;
    person.act("walk", walking); person.act("interact-right", (1 - walking) * reads); person.act("idle", (1 - walking) * (1 - reads));
    other.act("interact-right", reads); other.act("idle", 1 - reads);
    system.act("walk", 0); system.act("emote-no", 0); system.act("emote-yes", yes); system.act("idle", 1 - yes);

    const say = (key, words, spot, kind) => world.say(key, words, spot, kind), on = (from, to) => t > from && t < to, two = (name, small) => `${name}<br><small>${small}</small>`;
    const low = "toy__below", bad = "toy__late toy__below", under = 2.65;
    say("system", on(0.5, BLIND) ? two("the system", "decides") : on(TESTS + 0.9, 1e3) ? two("the new version", yes > 0.5 ? "may start" : "is tested") : "", [scene === 6 ? -3.1 : -3.7, 0, 1], low);
    say("person", on(1.4, BLIND) ? two("a person", "reads each one") : "", [3.7, 0, 1], low);
    say("fifty", on(5.4, BLIND) ? two("all read again", "safe, and slow") : "", [0, 0, 2.1], low);
    say("sent", on(BLIND + 1, RULE) ? two("7 sent to audit", t > BLIND + 4 ? "people read these" : "a person looks") : "", [-3.7, 0, 1.6], low);
    say("pass", on(BLIND + 2.8, RULE) ? two("93 let pass", "nobody reads these") : "", [1.4, 0, 2.3], low);
    say("hidden", on(BLIND + 6, RULE) ? two("2 mistakes", "nobody knows") : "", [1.4, 0, -2], "toy__late");
    say("all", on(RULE + 3, FOUND) ? two("50 in a row", "all read, all right") : "", [colX(2), 0, under], low);
    say("one", on(RULE + 5.4, FOUND) ? two("then 1 in 10", "picked at random") : "", [colX(12), 0, under], low);
    say("found", on(FOUND + 4.4, PAIR) ? two("1 mistake", "found in a sample") : "", [colX(FOUNDAT) - 0.3, 0, -2.05], "toy__late");
    say("back", on(FOUND + 5.6, PAIR) ? two("50 again", "all read") : "", [colX(FOUNDAT + 3), 0, under], low);
    say("less", on(FOUND + 7.8, PAIR) ? two("1 in 10", "as before") : "", [colX(16), 0, under], low);
    say("good", on(PAIR + 0.9, SHARP) ? two("a good system", "2 wrong in 100") : "", [-APART, 0, -2.2]); say("poor", on(PAIR + 0.9, SHARP) ? two("a bad system", "14 wrong in 100") : "", [APART, 0, -2.2]);
    say("goodN", on(PAIR + 3.6, SHARP) ? two("23 read", "2 mistakes get out") : "", [-APART, 0, 3.3], low); say("poorN", on(PAIR + 5.6, SHARP) ? two("all read", "14 mistakes found") : "", [APART, 0, 3.3], low);
    say("keen", on(SHARP + 0.9, TESTS) ? two("a careful reader", t > SHARP + 5.2 ? "14 found, 0 get out" : "finds every mistake") : "", [-APART, 0, 3.3], low); say("tired", on(SHARP + 0.9, TESTS) ? two("a tired reader", t > SHARP + 5.2 ? "9 found, 5 get out" : "overlooks 3 in 10") : "", [APART, 0, 3.3], t > SHARP + 5.2 ? bad : low);
    say("mistake", on(TESTS + 0.7, TESTS + 1.7) ? "the mistake" : "", [3.7, 0, -2.4], "toy__late");
    say("tests", on(TESTS + 1, 1e3) ? yes > 0.5 ? two("all 21 right", "the old mistake too") : t > TESTS + 3 ? two("21 tests", "one more than before") : "20 tests" : "", [1.7, 0, 1.95], low);
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; [system, person, other].forEach((o) => o.live(dt)); });
}
