/* The opening picture of the build and evaluate chapter: a test on 20 receipts, what it seems to promise, and a worse
   system that passes the same test by luck. White: a receipt handled rightly. Rust: one handled wrongly. In the bills
   one piece is a dollar. The costs are those of section 4.1 for 100 receipts, the chances those of section 6.2. The
   worse system misses 15% of the bad receipts and flags as many good ones as the other, so it would cost $47. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const SECONDS = [7, 9.5, 8.5, 9.5, 11.5, 10, 10], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, TEST, BILL, WORSE, LUCK, MORE, SURE] = STARTS;
const OUT = 0.4, BIG = 0.92, SMALL = 0.44, PITCH = 0.54, COIN = 2.2;
const BAD = 8, GOOD = 12, FLAGGED = 6;  // of the good receipts, the one the system flags
const TODAY = 38, NEW = 26, WORSE_BILL = 47, HUNDRED = 100, MISSED = 15;
const TRIES = [1, 0, 2, 1];  // misses in four tests of eight: none comes up in 27 of 100 such tests, one in 38, two in 24
const PILES = [[20, "30% or 54%"], [120, "84% or 91%"], [250, "98% or 99%"]], EACH = 5, SHEET = 0.075;

const VIEWS = {
  wide: [[50, 0, 0, 0.2, 10.4], [50, 0, 0, 0.2, 10.4], [52, 0, 0, 0.2, 12.2], [50, 0, 0, 0.2, 10.4], [50, 0, 0, 0.1, 11.8], [50, 0, 0, 0.2, 11.8], [38, 0, 1, 0, 10.6]],
  tall: [[54, 0, 0, 0.2, 9.8], [54, 0, 0, 0.2, 9.8], [54, 0, 0, 0.2, 12], [54, 0, 0, 0.2, 9.8], [54, 0, 0, 0.1, 11], [54, 0, 0, 0.2, 11.2], [42, 0, 1, 0, 9.8]],
};

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 50], at: [0, 0, 0], wide: 10 }),
    { cast: ["/assets/toys/savings.glb", "/assets/toys/routing-people.glb", "/assets/toys/rag-people.glb", "/assets/toys/sample-slips.glb"], reach: 10 });
  const expert = world.actor("accountant", [0, 0, 0]), system = world.actor("judge", [0, 0, 0]), worse = world.actor("judge-other", [0, 0, 0]);
  const slips = world.many("slip", 240), wrong = world.many("slip-wrong", 60);
  const coins = Object.fromEntries(["audit", "labor", "miss"].map((kind) => [kind, { all: [], used: 0 }]));

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), during = (t, from, to, soft = OUT) => ramp(t, from, soft) * (1 - ramp(t, to, soft));
  const size = (o, full, k, at) => { o.visible = k > 0.01; o.scale.setScalar(full * (0.7 + 0.3 * k)); if (at) o.position.set(...at); };
  const slip = (isWrong, x, y, z, scale) => (isWrong ? wrong : slips).add([x, y, z], 0, scale);
  const lay = (kind, x, base, count) => {
    for (let i = 0; i < count; i++) {
      const k = Math.min(1, count - i), n = base + i, c = coins[kind], o = c.all[c.used] ??= world.put(`coin-${kind}`, [0, 0, 0]); c.used++;
      o.position.set(x + (n % 5 - 2) * PITCH, (1 - k) * 0.6, 2.4 - Math.floor(n / 5) * PITCH); o.scale.setScalar(COIN * (0.6 + 0.4 * k));
    }
  };
  // One of the twenty: it lands in its pile, and hops when the system reads it.
  const receipt = (t, i, shown) => {
    const bad = i < BAD, n = bad ? i : i - BAD, across = bad ? 2 : 3, rows = 4, k = ramp(t, 0.4 + i * 0.16, 0.35) * shown;
    if (k <= 0.01) return;
    const read = TEST + 1 + i * 0.22, hop = Math.sin(ramp(t, read, 0.4) * Math.PI) * 0.35;
    slip(!bad && n === FLAGGED && t > read + 0.2, (bad ? -2.7 : 2.1) + (n % across - (across - 1) / 2) * BIG, hop + (1 - k) * 0.4, 0.45 + (Math.floor(n / across) - (rows - 1) / 2) * 0.84, 0.8 * (0.7 + 0.3 * k));
  };
  // The receipts missed are spread over the hundred.
  const order = Array.from({ length: HUNDRED }, (_, i) => (i * 37 + 11) % HUNDRED);
  const hundred = (cx, cz, k, count, missed) => { if (k > 0.01) for (let i = 0; i < Math.floor(count); i++) slip(order[i] < missed, cx + (i % 10 - 4.5) * SMALL, 0, cz + (Math.floor(i / 10) - 4.5) * SMALL, 0.42 * k); };

  function draw(t) {
    const tall = root.clientWidth <= 700, views = VIEWS[tall ? "tall" : "wide"];
    const [up, x, y, z, wide] = track(t, views.flatMap((v, i) => (i === 0 ? [[0, v]] : [[STARTS[i] + OUT, views[i - 1]], [STARTS[i] + OUT + 0.01, v]])));
    world.look({ from: [0, up], at: [x, y, z], wide: !tall && toy.clientWidth <= 700 ? wide * 1.08 : wide });
    const at = (from) => from + OUT, scene = STARTS.findLastIndex((s) => t >= at(s)), here = STARTS.map((s, i) => during(t, i ? at(s) : -1, STARTS[i + 1] ?? 1e3));

    const both = Math.max(here[0], here[1], during(t, -1, BILL));
    const HOME = -2;
    size(expert, 2.2, scene < 1 ? both : 0, [0, 0, HOME]);
    const lucky = scene === 4, apart = scene === 5;
    size(system, 2.2, scene === 1 ? here[1] : apart ? here[5] : 0, [apart ? -2.8 : 0, 0, apart ? -2.6 : HOME]);
    size(worse, 2.2, scene === 3 ? here[3] : lucky ? here[4] : apart ? here[5] : 0, [scene === 3 ? -2.6 : apart ? 2.8 : 0, 0, scene === 3 ? 0 : apart ? -2.6 : HOME - 0.3]);

    [slips, wrong].forEach((m) => m.begin());
    // Twenty receipts, sorted by the expert; then the system reads them one after the other.
    if (scene < 2 && both > 0.01) for (let i = 0; i < BAD + GOOD; i++) receipt(t, i, both);
    if (scene === 3) hundred(1.3, 0.3, here[3], HUNDRED * ramp(t, WORSE + OUT, 2.4), MISSED);
    if (lucky) TRIES.forEach((misses, n) => {
      for (let i = 0; i < BAD; i++) {
        const k = ramp(t, LUCK + 0.4 + n * 1.5 + i * 0.12, 0.3) * here[4];
        if (k > 0.01) slip([3, 6].slice(0, misses).includes(i), (n - 1.5) * 2.55 + (i % 2 - 0.5) * 0.76, (1 - k) * 0.4, 0.6 + (Math.floor(i / 2) - 1.5) * 0.7, 0.66 * (0.7 + 0.3 * k));
      }
    });
    if (apart) { const n = HUNDRED * ramp(t, MORE + OUT, 3); hundred(-2.8, 0.5, here[5], n, 0); hundred(2.8, 0.5, here[5], n, MISSED); }
    const grown = PILES.map(([n], i) => n / EACH * ramp(t, SURE + OUT + i * 2, 0.4 + i * 0.5));
    if (scene === 6) grown.forEach((n, i) => { for (let j = 0; j < Math.floor(n); j++) slip(false, (i - 1) * 3.1 + (j % 3 - 1) * 0.02, j * SHEET, 0.6 + (j % 2) * 0.03, 1.25); });
    [slips, wrong].forEach((m) => m.end());

    Object.values(coins).forEach((c) => { c.used = 0; });
    if (scene === 2 && here[2] > 0.01) {
      const count = (from, n, pace) => n * ramp(t, from, n / pace);
      lay("audit", -2.2, 0, count(at(BILL), 10, 14)); lay("labor", -2.2, 10, count(BILL + 1.1, 20, 14)); lay("miss", -2.2, 30, count(BILL + 2.5, 8, 14));
      lay("audit", 2.2, 0, count(at(BILL), 10, 14)); lay("miss", 2.2, 10, count(BILL + 1.1, 16, 14));
    }
    Object.values(coins).forEach((c) => c.all.forEach((o, i) => { o.visible = i < c.used; }));

    const busy = [[expert, during(t, 0.3, 3.6)], [system, scene === 1 ? during(t, TEST + 0.8, TEST + 5.4) : during(t, MORE + 0.4, MORE + 3)], [worse, scene === 3 ? during(t, WORSE + 0.4, WORSE + 2.8) : lucky ? during(t, LUCK + 0.6, LUCK + 6) : during(t, MORE + 0.4, MORE + 3)]];
    for (const [o, b] of busy) { const k = Math.min(1, b); o.act("interact-right", k); o.act("idle", 1 - k); }

    const say = (key, words, spot, kind) => world.say(key, words, spot, kind), on = (from, to) => t > from && t < to, two = (name, small) => `${name}<br><small>${small}</small>`;
    const done = TEST + 5.8, below = 2.35;
    say("who", on(0.5, TEST) ? "the expert" : on(TEST + 0.9, BILL) ? "the new system" : on(LUCK + 0.9, MORE) ? "the worse system" : "", [0, 2.05, (lucky ? HOME - 0.3 : HOME) - 0.4]);
    say("bad", on(2, TEST + 0.2) ? two("8 bad", "need an audit") : on(TEST + 0.2, done) ? "8 bad" : on(done, BILL) ? two("0 of 8", "missed") : "", [-2.7, 0, below], "toy__below");
    say("good", on(4, TEST + 0.2) ? two("12 good", "can be paid") : on(TEST + 0.2, done) ? "12 good" : on(done, BILL) ? two("1 of 12", "flagged by mistake") : "", [2.1, 0, below], "toy__below");
    say("bill1", on(BILL + 3.2, WORSE) ? two(`$${TODAY}`, "people today") : "", [-2.2, 0, 2.95], "toy__below");
    say("bill2", on(BILL + 3.2, WORSE) ? two(`$${NEW}`, "the new system") : "", [2.2, 0, 2.95], "toy__below");
    const part = (key, words, x, row, from) => say(key, on(BILL + from, WORSE) ? words : "", [x, 0, 2.4 - row * PITCH]);
    part("audits", two("audits", "$10"), -4.7, 0.5, 1); part("work", two("work", "$20"), -4.7, 3.5, 2.4); part("wrong1", two("mistakes", "$8"), -4.7, 6.5, 3.2); part("needed", two("audits", "$10"), 4.7, 0.5, 1); part("wrong2", two("mistakes", "$16"), 4.7, 3.5, 2.2);
    say("worse", on(WORSE + 0.9, LUCK) ? two("a worse system", `$${WORSE_BILL} instead of $${TODAY}`) : "", [-2.6, 2.05, -0.4]);
    say("rate", on(WORSE + 3, LUCK) ? two("15 of 100", "bad receipts missed") : "", [1.3, 0, 2.75], "toy__below");
    TRIES.forEach((misses, i) => say("try" + i, on(LUCK + 2 + i * 1.5, MORE) ? two(`${misses} of 8`, "missed") : "", [(i - 1.5) * 2.55, 0, 2.3], "toy__below" + (misses ? "" : " toy__hot")));
    say("sysA", on(MORE + 0.9, SURE) ? "the new system" : "", [-2.8, 2.05, -3]); say("sysB", on(MORE + 0.9, SURE) ? "the worse system" : "", [2.8, 2.05, -3]);
    say("missA", on(MORE + 3.6, SURE) ? two("0 of 100", "missed") : "", [-2.8, 0, 2.95], "toy__below"); say("missB", on(MORE + 3.6, SURE) ? two("15 of 100", "missed") : "", [2.8, 0, 2.95], "toy__below");
    PILES.forEach(([n, sure], i) => say("pile" + i, on(SURE + 1 + i * 2.1, 1e3) ? two(sure, `${n} receipts`) : "", [(i - 1) * 3.1, 0, 1.55], "toy__below"));
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; [expert, system, worse].forEach((o) => o.live(dt)); });
}
