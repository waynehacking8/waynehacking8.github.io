/* The opening picture of the discover and design chapter: people read 100 receipts, an expert explains one of them, the
   work is divided into three checks, three receipts go through them, and 100 receipts are counted by what still
   reaches a person and what that costs. White: a receipt. Rust: one that a person has to see. In the bill one piece is
   a dollar: gold is people's reading, white is all the rest. `bill` is the yearly cost of section 8.2 divided by 10,000. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", RUST = "#d98a62";
const SECONDS = [7, 10, 9, 12.5, 9, 11, 8], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, EXPERT, SPLIT, FOLLOW, COUNT, NET, LINE] = STARTS;
const BACK = -1.6, COLUMN = 4, LANE = 2.95, GRID = 0.44, OUT = 0.4, PITCH = 0.54, COIN = 2.2;
const AUDITED = 13, UNSURE = 10, TODAY = { work: 20, rest: 18 }, REST = 26.13, READING = 0.2;
const bill = (unsure) => REST + READING * unsure;
const CHECKS = [{ who: "a model", asks: ["read the photo"] }, { who: "code", asks: ["over $50?", "adds up?", "an X on it?"] }, { who: "a model", asks: ["is it travel?"] }].map((c, i) => ({ ...c, x: (i - 1) * COLUMN }));
// Which receipt is seen when, how far it gets, and what becomes of it.
const TRIPS = [
  { words: "snow brush", from: 0.6, moves: [1.8, 3.4], end: 4.8, fate: ["approved", "nobody reads it"], ok: true },
  { words: "total 54.96", from: 5.6, moves: [6.7], end: 8, fate: ["to an audit", "over $50"] },
  { words: "blurry photo", from: 8.8, moves: [], end: 10, fate: ["to a person", "cannot be read"] },
];

const VIEWS = {
  wide: [[50, 0, 0, 0.35, 9.6], [50, 0, 0, 0.35, 9.6], [50, 0, 0, 0.75, 12.6], [50, 0, 0, 0.95, 12.6], [50, 0, 0, 0.5, 11.6], [52, 0, 0, 0.3, 11.6], [50, 0, 0, -0.1, 10.4]],
  tall: [[54, 0, 0, 0.35, 8.8], [54, 0, 0, 0.35, 9], [54, 0, 0, 0.75, 12.4], [54, 0, 0, 0.95, 12.4], [54, 0, 0, 0.5, 10.8], [54, 0, 0, 0.3, 11], [54, 0, 0, -0.1, 9.8]],
};

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 50], at: [0, 0, 0], wide: 10 }),
    { cast: ["/assets/toys/savings.glb", "/assets/toys/routing.glb", "/assets/toys/routing-people.glb", "/assets/toys/rag-people.glb", "/assets/toys/sample-slips.glb"], reach: 10 });
  await document.fonts.load("600 20px Mulish");
  const card = (words) => { const o = world.card(words, { w: words.length * 0.235 + 0.55, d: 0.7, size: 0.4 }); o.paint({ tone: WHITE }); return o; };
  const policy = card("travel only"), brush = card("snow brush"), reason = card("drivers need it");
  const asks = CHECKS.flatMap(({ x, asks: all }) => all.map((words, n) => ({ x, n, card: card(words) }))), trips = TRIPS.map((trip) => ({ ...trip, card: card(trip.words) }));
  const lines = ["under $38", "over $50"].map(card);
  const reader = world.actor("accountant", [0, 0, 0]), first = world.actor("judge", [-COLUMN, 0, BACK]), last = world.actor("judge", [COLUMN, 0, BACK]), other = world.actor("clerk-travel", [0, 0, 0]);
  const screen = world.put("code", [0, 0, BACK], { turn: Math.PI }), slips = world.many("slip", 200), seen = world.many("slip-wrong", 200);
  const coins = Object.fromEntries(["audit", "labor"].map((kind) => [kind, { all: [], used: 0 }]));

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), during = (t, from, to, soft = OUT) => ramp(t, from, soft) * (1 - ramp(t, to, soft));
  const size = (o, full, k, at) => { o.visible = k > 0.01; o.scale.setScalar(Math.max(0.01, full * k)); if (at) o.position.set(...at); };
  const put = (o, at, k) => size(o, 1, k > 0.01 ? 0.85 + 0.15 * k : 0, at);
  /* Pieces from place `base` on, five in a row; the last one is still landing. */
  const lay = (kind, x, base, count) => {
    for (let i = 0; i < count; i++) {
      const k = Math.min(1, count - i), n = base + i, c = coins[kind], o = c.all[c.used] ??= world.put(`coin-${kind}`, [0, 0, 0]); c.used++;
      o.position.set(x + (n % 5 - 2) * PITCH, (1 - k) * 0.6, 2.6 - Math.floor(n / 5) * PITCH); o.scale.setScalar(COIN * (0.6 + 0.4 * k));
    }
  };
  // The receipts that need a person are spread over the hundred.
  const order = Array.from({ length: 100 }, (_, i) => (i * 37 + 11) % 100);

  function draw(t) {
    const tall = root.clientWidth <= 700, views = VIEWS[tall ? "tall" : "wide"];
    const [up, x, y, z, wide] = track(t, views.flatMap((v, i) => (i === 0 ? [[0, v]] : [[STARTS[i] + OUT, views[i - 1]], [STARTS[i] + OUT + 0.01, v]])));
    world.look({ from: [0, up], at: [x, y, z], wide: !tall && toy.clientWidth <= 700 ? wide * 1.08 : wide });

    const at = (from) => from + OUT, scene = STARTS.findLastIndex((s) => t >= at(s));
    const [read, expert, , , , , signed] = STARTS.map((s, i) => during(t, i ? at(s) : -1, (STARTS[i + 1] ?? 1e3)));
    const spot = [[-2.6, 0, 0.2], [2.2, 0, -0.5]][scene] ?? [-1.9, 0, BACK];
    size(reader, 2.2, scene === 0 ? read : scene === 1 ? expert * ramp(t, EXPERT + 4.4, 0.5) : scene === 6 ? signed : 0, spot);
    size(other, 2.2, scene === 6 ? signed : 0, [1.9, 0, BACK]);
    const stations = during(t, at(SPLIT), COUNT);
    [first, screen, last].forEach((o, i) => size(o, i === 1 ? 1.7 : 2.1, stations * ramp(t, SPLIT + 0.8 + i * 1.9, 0.5), [CHECKS[i].x, 0, BACK]));

    put(brush, [-2.2, 0, 1.6], expert * ramp(t, EXPERT + 0.6, 0.4)); put(policy, [-2.2, 0, -0.9], expert * ramp(t, EXPERT + 2.2, 0.4)); put(reason, [2.2, 0, 1.6], expert * ramp(t, EXPERT + 5.4, 0.4));
    asks.forEach(({ x: to, n, card: o }) => { const i = to / COLUMN + 1; put(o, [to, 0, -0.1 + n * 0.78], stations * ramp(t, SPLIT + 1.4 + i * 1.9 + n * 0.5, 0.4)); });
    trips.forEach(({ from, moves, end, ok, card: o }) => {
      const along = moves.reduce((sum, m) => sum + ramp(t, FOLLOW + m, 0.7), 0);
      put(o, [(along - 1) * COLUMN, Math.sin((along % 1) * Math.PI) * 0.25, LANE], during(t, FOLLOW + from, COUNT));
      o.paint({ tone: WHITE, fill: RUST, over: ok ? 0 : ramp(t, FOLLOW + end, 0.4) });
    });

    // The hundred of today, alone first and then beside the same hundred in the new design.
    [slips, seen].forEach((m) => m.begin());
    const hundred = (cx, cz, k, count, red) => { if (k > 0.01) for (let i = 0; i < 100; i++) (order[i] < red && i < count ? seen : slips).add([cx + (i % 10 - 4.5) * GRID, i < count && i >= count - 1 ? 0.15 : 0, cz + (Math.floor(i / 10) - 4.5) * GRID], 0, 0.42 * k); };
    hundred(1.3, 0.4, scene === 0 ? read : 0, 100 * ramp(t, 1.2, 4), 100);
    const both = during(t, at(COUNT), NET);
    hundred(-2.8, 0.6, both, 100 * ramp(t, COUNT + 1.2, 2.6), 100); hundred(2.8, 0.6, both, 100 * ramp(t, COUNT + 1.2, 2.6), AUDITED + UNSURE);
    [slips, seen].forEach((m) => m.end());

    Object.values(coins).forEach((c) => { c.used = 0; });
    const unsure = track(t, [[NET + 3.6, UNSURE], [NET + 5, 30], [NET + 6.8, 30], [NET + 8.2, 60]]), costs = t > at(NET) && t < LINE + OUT;
    if (costs) {
      lay("audit", -2.3, 0, TODAY.rest * ramp(t, NET + 0.7, 1)); lay("labor", -2.3, 18, TODAY.work * ramp(t, NET + 1.7, 1));
      lay("audit", 2.3, 0, 26 * ramp(t, NET + 0.7, 1.4)); lay("labor", 2.3, 26, Math.round(unsure) * READING * ramp(t, NET + 2.2, 0.5));
    }
    Object.values(coins).forEach((c) => c.all.forEach((o, i) => { o.visible = i < c.used; }));
    lines.forEach((o, i) => put(o, [i ? 1.9 : -1.9, 0, 0.6], signed * ramp(t, LINE + 1.2 + i * 1.6, 0.4)));

    const busy = { reader: scene === 0 ? during(t, 1.2, 5.2) : scene === 1 ? during(t, EXPERT + 5.2, EXPERT + 7) : 0, first: during(t, FOLLOW + 0.6, FOLLOW + 1.8) + during(t, FOLLOW + 5.6, FOLLOW + 6.7) + during(t, FOLLOW + 8.8, FOLLOW + 10), last: during(t, FOLLOW + 4, FOLLOW + 5) };
    for (const [o, b] of [[reader, busy.reader], [first, busy.first], [last, busy.last], [other, 0]]) { const k = Math.min(1, b); o.act("interact-right", k); o.act("idle", 1 - k); }

    const say = (key, words, spot, kind) => world.say(key, words, spot, kind), on = (from, to) => t > from && t < to, two = (name, small) => `${name}<br><small>${small}</small>`;
    say("reader", on(0.5, EXPERT) ? "a person" : on(EXPERT + 4.8, SPLIT) ? "the expert" : "", [spot[0], 2.05, spot[2] - 0.4]);
    say("today", on(5.4, EXPERT) ? two("100 of 100", "read by a person") : "", [1.3, 0, 2.75], "toy__below");
    say("brush", on(EXPERT + 0.9, SPLIT) ? "on a receipt" : "", [-2.2, 0, 2.15], "toy__below");
    say("policy", on(EXPERT + 2.5, SPLIT) ? "the policy says" : "", [-2.2, 0, -0.35], "toy__below");
    say("reason", on(EXPERT + 5.7, SPLIT) ? "nobody wrote it down" : "", [2.2, 0, 2.15], "toy__below");
    CHECKS.forEach(({ who, x: to }, i) => say("check" + i, on(SPLIT + 1.1 + i * 1.9, COUNT) ? who : "", [to, i === 1 ? 2.05 : 1.95, BACK - 0.4]));
    TRIPS.forEach(({ moves, end, fate }, i) => say("trip" + i, on(FOLLOW + end, COUNT) ? two(...fate) : "", [(moves.length - 1) * COLUMN, 0, LANE + 0.5], "toy__below"));
    say("before", on(COUNT + 0.8, NET) ? "today" : on(NET + 0.8, LINE) ? "today" : "", [scene === 5 ? -2.3 : -2.8, 0, scene === 5 ? -2 : -1.8]);
    say("after", on(COUNT + 0.8, NET) ? "the new design" : on(NET + 0.8, LINE) ? two("the new design", `${Math.round(unsure)} of 100 unsure`) : "", [scene === 5 ? 2.3 : 2.8, 0, scene === 5 ? -2 : -1.8]);
    say("saw1", on(COUNT + 3.9, NET) ? two("100", "reach a person") : on(NET + 2.8, LINE) ? two("$38", "100 receipts") : "", [scene === 5 ? -2.3 : -2.8, 0, 3], "toy__below");
    say("saw2", on(COUNT + 3.9, NET) ? two("23", "reach a person") : on(NET + 2.8, LINE) ? two(`$${Math.round(bill(unsure))}`, "100 receipts") : "", [scene === 5 ? 2.3 : 2.8, 0, 3], "toy__below");
    say("line0", on(LINE + 1.5, 1e3) ? "cost of 100 receipts" : "", [-1.9, 0, 1.15], "toy__below");
    say("line1", on(LINE + 3.1, 1e3) ? "never approved" : "", [1.9, 0, 1.15], "toy__below");
    say("sign0", on(LINE + 0.9, 1e3) ? "accounting" : "", [-1.9, 2.05, BACK - 0.4]); say("sign1", on(LINE + 0.9, 1e3) ? "internal audit" : "", [1.9, 2.05, BACK - 0.4]);
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; [reader, other, first, last].forEach((o) => o.live(dt)); });
}
