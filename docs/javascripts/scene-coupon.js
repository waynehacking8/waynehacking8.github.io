/* The opening picture of the seven-layers post: one mistake, a price below zero, meets a person, a note, a check and code
   that leaves no room for it. The last step puts these in the order of the post. White: an input or a rule. Green: a
   right price. Rust: the mistake. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", GREEN = "#b7cb9d", RUST = "#d98a62";
const SECONDS = [10, 11, 13, 14, 13, 13], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, READ, NOTE, CHECK, SHAPE, ORDER] = STARTS;
const OUT = 0.4, LEFT = -3.6, RIGHT = 3.6, LANE = 0.75, BACK = -1.5;
const LAYERS = ["1  shape of the code", "2  types and lint", "3  tests", "4  formal proofs", "5  checks as it runs", "6  run on every change", "7  notes"];
const VIEWS = {
  wide: [[48, 0, 0, -0.5, 11], [48, 0, 0, -0.5, 11], [48, 0, 0, -0.5, 11], [48, 0, 0, -0.5, 11], [48, 0, 0, -0.5, 11], [62, 0, 0, 0, 11]],
  tall: [[52, 0, 0, -0.3, 10.2], [52, 0, 0, -0.3, 10.2], [52, 0, 0, -0.3, 10.2], [52, 0, 0, -0.3, 10.2], [52, 0, 0, -0.3, 10.2], [62, 0, 0, 0, 10.2]],
};

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 50], at: [0, 0, 0], wide: 10 }),
    { cast: ["/assets/toys/rag-people.glb", "/assets/toys/routing-people.glb", "/assets/toys/roads-town.glb", "/assets/toys/lock.glb", "/assets/toys/engines-machines.glb"], reach: 10 });
  await document.fonts.load("600 20px Mulish");
  const pen = document.createElement("canvas").getContext("2d"); pen.font = "600 100px Mulish";
  const card = (words, tone = WHITE, size = 0.5, w = pen.measureText(words).width / 100 * size + 0.36) => { const o = world.card(words, { w, d: size * 1.75, size }); o.paint({ tone }); return o; };
  const agent = world.actor("judge", [0, 0, 0]), you = world.actor("accountant", [0, 0, 0]), shop = world.put("house-a", [0, 0, 0]), gate = world.put("gate-go", [0, 0, 0], { turn: -Math.PI / 2 + 0.95 }), door = gate.getObjectByName("gate-go-door"), machine = world.put("unit", [0, 0, 0]);
  const shirt = card("$20 shirt"), coupon = card("$25 coupon"), small = card("$5 coupon"), wrong = card("−$5", RUST), right = card("$0", GREEN), fifteen = card("$15", GREEN), rule = card("Never below $0.");
  const broad = Math.max(...LAYERS.map((words) => pen.measureText(words).width / 100 * 0.42 + 0.36));
  const rows = LAYERS.map((words) => card(words, WHITE, 0.42, broad)), moved = card("Never below $0.", GREEN, 0.4), built = card("Never below $0.", GREEN, 0.3);
  const parts = [agent, you, shop, gate, machine, shirt, coupon, small, wrong, right, fifteen, rule, moved, built, ...rows];

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), during = (t, from, to, soft = OUT) => ramp(t, from, soft) * (1 - ramp(t, to, soft));
  const size = (o, full, k, at) => { o.visible = k > 0.01; o.scale.setScalar(full * (0.7 + 0.3 * k)); if (at) o.position.set(...at); };
  const put = (o, at, k) => size(o, 1, k, at);

  function draw(t) {
    const tall = root.clientWidth <= 700, views = VIEWS[tall ? "tall" : "wide"];
    const [up, x, y, z, wide] = track(t, views.flatMap((v, i) => (i === 0 ? [[0, v]] : [[STARTS[i] + OUT, views[i - 1]], [STARTS[i] + OUT + 0.01, v]])));
    world.look({ from: [0, up], at: [x, y, z], wide: !tall && toy.clientWidth <= 700 ? wide * 1.08 : wide });
    const scene = STARTS.findLastIndex((s) => t >= s + OUT), from = STARTS[Math.max(0, scene)], s = (n) => from + n;
    parts.forEach((o) => { o.visible = false; });
    const k = scene < 5 ? 1 - ramp(t, STARTS[scene + 1], OUT) : 1, near = ramp(t, from + OUT, 0.3) * k;

    if (scene <= 0) {
      size(agent, 2.2, k * ramp(t, -1, 0.5), [0, 0, BACK]);
      put(shirt, [-2.7, 0, -0.6], k * ramp(t, 0.6, 0.4)); put(coupon, [2.7, 0, -0.6], k * ramp(t, 1.8, 0.4)); put(wrong, [0, 0, 1.2], k * ramp(t, 4.4, 0.4));
    }
    if (scene >= 1 && scene <= 4) {
      size(agent, 2.2, near, [LEFT, 0, BACK]); size(shop, 1.5, near, [RIGHT, 0, BACK]);
    }
    // One change on its way from the agent to the shop, stopping at x when it is held.
    const go = (o, a, b, start, long, shown = 1) => put(o, [track(t, [[start, a], [start + long, b]]), 0, LANE], near * ramp(t, start - 0.6, 0.3) * shown);
    if (scene === 1) {
      size(you, 2.2, near, [0, 0, BACK]);
      const fixed = t > s(6); go(wrong, LEFT, 0, s(1.8), 1.4, fixed ? 0 : 1); if (fixed) put(right, [track(t, [[s(7.6), 0], [s(9), RIGHT]]), 0, LANE], near);
    }
    if (scene === 2) {
      put(rule, [0, 0, BACK + 0.2], near * ramp(t, s(0.9), 0.4));
      go(right, LEFT, RIGHT, s(3.2), 1.8, 1 - ramp(t, s(6.2), 0.4)); if (t > s(6.4)) go(wrong, LEFT, RIGHT, s(7.4), 1.8);
    }
    if (scene === 3) {
      size(gate, 2.4, near, [0, 0, LANE]); door.rotation.y = 1.75 * ramp(t, s(9.6), 0.4);
      const back = t > s(7.6);
      if (!back) put(wrong, [track(t, [[s(1.8), LEFT], [s(3), -1.5], [s(6), -1.5], [s(7), LEFT]]), 0, LANE], near * ramp(t, s(1.2), 0.3));
      else put(right, [track(t, [[s(8.4), LEFT], [s(9.4), -1.5], [s(10), -1.5], [s(11.4), RIGHT]]), 0, LANE], near);
    }
    if (scene === 4) {
      size(machine, 1.45, near, [0, 0, LANE]); put(shirt, [0, 0, BACK + 0.2], near * ramp(t, s(0.6), 0.4)); put(built, [0, 0.74, LANE], near * ramp(t, s(0.9), 0.4));
      [[coupon, right, 1.6], [small, fifteen, 6.8]].forEach(([into, out, a], i) => {
        put(into, [track(t, [[s(a + 0.6), LEFT + 0.35], [s(a + 1.8), -0.3]]), 0, LANE], near * during(t, s(a), s(a + 1.5), 0.3));
        put(out, [track(t, [[s(a + 2.1), 0.3], [s(a + 3.2), RIGHT]]), 0, LANE], near * ramp(t, s(a + 2.1), 0.2) * (i ? 1 : 1 - ramp(t, s(6.4), 0.4)));
      });
    }
    if (scene === 5) {
      const pitch = 0.88, row = (n) => (n - 4) * pitch;
      rows.forEach((o, i) => put(o, [-1.7, 0, row(i + 1)], ramp(t, ORDER + OUT + i * 0.3, 0.3)));
      put(moved, [2.7, 0, track(t, [[ORDER + 5, row(7)], [ORDER + 6, row(3)], [ORDER + 7.6, row(3)], [ORDER + 8.4, row(1)]])], ramp(t, ORDER + 3.4, 0.4));
    }

    const writes = scene === 0 ? during(t, 3.2, 4.8) : 0, reads = scene === 1 ? during(t, s(4.4), s(6)) : 0;
    [[agent, writes], [you, reads]].forEach(([o, busy]) => { o.act("interact-right", busy); o.act("idle", 1 - busy); });

    const say = (key, words, spot, kind) => world.say(key, words, spot, kind), on = (a, b) => t > a && t < b, two = (name, small) => `${name}<br><small>${small}</small>`;
    say("agent", on(0.4, READ) ? "an AI agent" : on(READ + 0.9, ORDER) ? "the agent" : "", [scene > 0 ? LEFT : 0, 2.05, BACK - 0.4]);
    say("shop", on(READ + 0.9, ORDER) ? "the shop" : "", [RIGHT, 2.05, BACK - 0.4]);
    say("price", on(5, READ) ? two("the price it wrote", "the shop pays the customer") : "", [0, 0, 1.75], "toy__late toy__below");
    say("you", on(READ + 0.9, NOTE) ? "you" : "", [0, 2.05, BACK - 0.4]);
    say("caught", on(READ + 3.6, READ + 5.9) ? "you catch it" : on(READ + 6.3, READ + 7.6) ? "you fix it" : "", [0, 0, LANE + 0.55], "toy__below");
    say("note", on(NOTE + 1.5, CHECK) ? "a note for the agent" : "", [0, 0, BACK + 0.75], "toy__below");
    say("skip", on(NOTE + 9.4, CHECK) ? two("it got through", "nobody was told") : "", [RIGHT - 0.2, 0, LANE + 0.55], "toy__late toy__below");
    say("check", on(CHECK + 0.9, SHAPE) ? "a test" : "", [0, 2.9, LANE - 0.75]);
    say("stop", on(CHECK + 3.2, CHECK + 5.9) ? two("stopped", "“use $0 instead”") : "", [-1.5, 0, LANE + 0.55], "toy__late toy__below");
    say("one", on(SHAPE + 0.9, ORDER) ? two("the only way", "to make a price") : "", [0, 0, LANE + 1.2], "toy__below");
    say("moved", on(ORDER + 3.9, ORDER + 5) ? two("the rule", "as a note") : on(ORDER + 6, ORDER + 7.6) ? two("the rule", "as a test") : on(ORDER + 8.5, 1e3) ? two("the rule", "only one way") : "", [2.7, 0, (scene === 5 ? (t < ORDER + 5 ? 3 : t < ORDER + 7.6 ? -1 : -3) : 0) * 0.88 + 0.45], "toy__below");
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; [agent, you].forEach((o) => o.live(dt)); });
}
