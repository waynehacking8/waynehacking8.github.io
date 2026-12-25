/* The opening picture of the harness interview post: an agent books one flight, a lost reply makes it book two, and two
   ways to prevent that are tried ten times each, then again with a weaker model. The last step is the frame the post
   works with. White: a message or a booking. Green: right. Rust: wrong. The counts of runs are an example. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", GREEN = "#b7cb9d", RUST = "#d98a62";
const SECONDS = [10, 10, 12, 11, 12, 11, 12], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, LOOP, LOST, RULE, KEY, WEAK, FRAME] = STARTS;
const OUT = 0.4, LEFT = -3.5, RIGHT = 3, DESK = 0.45, GO = 0, BACK = 1.5, LIST = 0.7, RUNS = 10, PITCH = 0.62;
// Which of ten runs skip the sentence: with the good model, and with the weaker one.
const SKIPS = [3, 8], MORE = [1, 3, 4, 6, 8];
const FRAMES = ["the task", "the parts", "the failures", "the controls", "the tests"];
const VIEWS = {
  wide: [[50, 0, 0, 0.3, 10.8], [48, 0, 0, 0.1, 10.8], [48, 0, 0, 0.1, 10.8], [50, 0, 0, 0, 10], [48, 0, 0, 0.1, 10.8], [50, 0, 0, 0.1, 11.2], [50, 0, 0, 0.2, 11.6]],
  tall: [[54, 0, 0, 0.3, 9.9], [52, 0, 0, 0.1, 10], [52, 0, 0, 0.1, 10], [54, 0, 0, 0, 9], [52, 0, 0, 0.1, 10], [54, 0, 0, 0.1, 10.4], [54, 0, 0, 0.2, 10.8]],
};

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 50], at: [0, 0, 0], wide: 10 }),
    { cast: ["/assets/toys/rag-people.glb", "/assets/toys/routing-people.glb", "/assets/toys/routing-desk.glb", "/assets/toys/sample-slips.glb"], reach: 10 });
  await document.fonts.load("600 20px Mulish");
  const pen = document.createElement("canvas").getContext("2d"); pen.font = "600 100px Mulish";
  const card = (words, tone = WHITE, size = 0.46, w = pen.measureText(words).width / 100 * size + 0.36) => { const o = world.card(words, { w, d: size * 1.75, size }); o.paint({ tone }); return o; };
  const you = world.actor("accountant", [0, 0, 0]), agent = world.actor("judge", [0, 0, 0]), airline = world.actor("clerk-travel", [0, 0, 0]);
  const wish = card("fly to Tokyo"), checks = [card("one ticket"), card("under $500")];
  const request = card("book it"), reply = card("booked", GREEN), keyed = card("book it, key 7");
  const tickets = [card("Tokyo $450"), card("Tokyo $450", RUST)];
  const rule = card("Check before you try again."), rule2 = card("a sentence"), key2 = card("key 7");
  const frames = FRAMES.map((_, i) => card(String(i + 1), WHITE, 0.6, 1.1)), dear = card("Tokyo $780", RUST);
  const good = world.many("slip-ok", 40), bad = world.many("slip-wrong", 20);

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), during = (t, from, to, soft = OUT) => ramp(t, from, soft) * (1 - ramp(t, to, soft));
  const size = (o, full, k, at) => { o.visible = k > 0.01; o.scale.setScalar(full * (0.7 + 0.3 * k)); if (at) o.position.set(...at); };
  const put = (o, at, k) => size(o, 1, k, at);
  const parts = [wish, ...checks, request, reply, keyed, ...tickets, rule, rule2, key2, ...frames, dear, you, agent, airline];
  /* Ten runs in a row, a ticket for each. A run that booked twice has two, both rust. */
  const runs = (cx, cz, k, count, skips, pitch) => { for (let i = 0; i < RUNS; i++) { const p = Math.min(1, Math.max(0, count - i)) * k, x = cx + (i - (RUNS - 1) / 2) * pitch; if (p < 0.02) continue; (skips.includes(i) ? bad : good).add([x, 0, cz], 0, 0.74 * p * pitch / PITCH); if (skips.includes(i)) bad.add([x, 0, cz + 0.76 * pitch / PITCH], 0, 0.74 * p * pitch / PITCH); } };

  function draw(t) {
    const tall = root.clientWidth <= 700, views = VIEWS[tall ? "tall" : "wide"];
    const [up, x, y, z, wide] = track(t, views.flatMap((v, i) => (i === 0 ? [[0, v]] : [[STARTS[i] + OUT, views[i - 1]], [STARTS[i] + OUT + 0.01, v]])));
    world.look({ from: [0, up], at: [x, y, z], wide: !tall && toy.clientWidth <= 700 ? wide * 1.08 : wide });
    const at = (from) => from + OUT, scene = STARTS.findLastIndex((s) => t >= at(s));
    parts.forEach((o) => { o.visible = false; });

    if (scene === 0) {
      const k = 1 - ramp(t, LOOP, OUT); size(you, 2.2, k, [-2.9, 0, -1.6]); size(agent, 2.2, k, [2.9, 0, -1.6]);
      put(wish, [track(t, [[1.8, -2.6], [3.2, 2.5]]), 0, 0.1], k * ramp(t, 0.6, 0.4)); checks.forEach((o, i) => put(o, [i ? 1.7 : -1.7, 0, 2], k * ramp(t, 4.6 + i * 1.4, 0.4)));
    }
    const round = scene === 1 || scene === 2 || scene === 4;
    if (round) {
      const from = STARTS[scene], k = 1 - ramp(t, STARTS[scene + 1], OUT), first = scene === 4 ? keyed : request, s = (n) => from + n;
      size(agent, 2.2, k * (scene === 2 ? 1 : ramp(t, at(from), 0.3)), [LEFT, 0, -1.6]); size(airline, 2.2, k * (scene === 2 ? 1 : ramp(t, at(from), 0.3)), [RIGHT, 0, -1.6]);
      const trip = (o, a, go, z) => { const back = go < 0; put(o, [track(t, [[a, back ? DESK : LEFT + 0.6], [a + 1.4, back ? LEFT + 0.6 : o === keyed ? -0.15 : DESK]]), 0, z], k * during(t, a - 0.5, a + 1.5, 0.3)); };
      const again = s(7), landed = s(3.2);
      if (t < s(5)) trip(first, s(1.6), 1, GO); else if (scene !== 1) trip(first, again, 1, GO);
      put(tickets[0], [RIGHT, 0, LIST], t > landed ? k * ramp(t, landed, 0.3) : 0);
      if (scene === 1) { put(reply, [track(t, [[s(4.4), DESK], [s(5.8), LEFT + 0.6]]), 0, BACK], k * ramp(t, s(3.9), 0.3)); }
      else {
        // The first reply gets half the way.
        const lost = ramp(t, s(5.2), 0.5); if (t < s(6)) { put(reply, [track(t, [[s(4), DESK], [s(5.2), -1.4]]), 0, BACK], k * during(t, s(3.6), s(5.5), 0.3)); reply.paint({ tone: GREEN, fill: RUST, over: lost }); }
      }
      if (scene === 1) reply.paint({ tone: GREEN });
      if (scene === 2) put(tickets[1], [RIGHT, 0, LIST + 0.95], k * ramp(t, again + 1.6, 0.3));
      if (scene === 4) { if (t > s(8.6)) { reply.paint({ tone: GREEN }); put(reply, [track(t, [[s(9), DESK], [s(10.4), LEFT + 0.6]]), 0, BACK], k * ramp(t, s(8.7), 0.3)); } }
    }
    good.begin(); bad.begin();
    if (scene === 3) { const k = 1 - ramp(t, KEY, OUT); size(agent, 1.9, k * ramp(t, at(RULE), 0.4), [-3.5, 0, -1.6]); put(rule, [1, 0, -1.7], k * ramp(t, at(RULE) + 0.3, 0.4)); runs(0, 0.5, k, 10 * ramp(t, RULE + 2.6, 3.4), SKIPS, 0.78); }
    if (scene === 5) {
      const k = 1 - ramp(t, FRAME, OUT); size(agent, 1.5, k * ramp(t, at(WEAK), 0.4), [0, 0, -2]);
      [rule2, key2].forEach((o, i) => { put(o, [i ? 2.6 : -2.6, 0, -0.6], k * ramp(t, WEAK + 0.8 + i * 3.4, 0.4)); runs(i ? 2.6 : -2.6, 0.75, k, 10 * ramp(t, WEAK + 2 + i * 3.4, 2), i ? [] : MORE, 0.44); });
    }
    good.end(); bad.end();
    if (scene === 6) {
      frames.forEach((o, i) => put(o, [(i - 2) * 2.15, 0, -0.6], ramp(t, FRAME + 0.6 + i * 0.9, 0.4)));
      const back = track(t, [[FRAME + 7.4, 0], [FRAME + 9, 1]]); put(dear, [3.3 - 3.3 * back, 0.02, 1.9], ramp(t, FRAME + 5.8, 0.4));
    }

    [you, agent, airline].forEach((o) => { const k = o === airline ? (round ? during(t, STARTS[scene] + 3, STARTS[scene] + 3.8) : 0) : o === you ? (scene === 0 ? during(t, 0.6, 2) : 0) : round ? during(t, STARTS[scene] + 1, STARTS[scene] + 1.8) + (scene === 1 ? 0 : during(t, STARTS[scene] + 6.4, STARTS[scene] + 7.2)) : 0; o.act("interact-right", Math.min(1, k)); o.act("idle", 1 - Math.min(1, k)); });

    const say = (key, words, spot, kind) => world.say(key, words, spot, kind), on = (from, to) => t > from && t < to, two = (name, small) => `${name}<br><small>${small}</small>`;
    const paths = on(LOOP + 1, RULE) || on(KEY + 1, WEAK);
    say("you", on(0.4, LOOP) ? "you" : "", [-2.9, 2.05, -2]);
    say("agent", on(0.4, LOOP) ? "an AI agent" : paths || on(RULE + 0.8, KEY) ? "the agent" : on(WEAK + 0.9, FRAME) ? "a weaker model" : "", scene === 0 ? [2.9, 2.05, -2] : scene === 5 ? [0, 1.5, -2.35] : scene === 3 ? [-3.5, 1.8, -2] : [LEFT, 2.05, -2]);
    say("check", on(6.6, LOOP) ? "how we know that it worked" : "", [0, 0, 2.7], "toy__below");
    say("list", paths ? "the airline" : "", [RIGHT, 2.05, -2]);
    say("lost", on(LOST + 5.3, RULE) || on(KEY + 5.3, KEY + 8.4) ? two("no reply", "it got lost") : "", [-1.4, 0, BACK + 0.55], "toy__late toy__below");
    say("end", on(LOOP + 6.2, LOST) ? two("one ticket", "$450") : on(LOST + 9.2, RULE) ? two("two tickets", "$900") : on(KEY + 9.2, WEAK) ? two("one ticket", "still $450") : "", [RIGHT, 0, LIST + (scene === 2 ? 1.5 : 0.55)], scene === 2 ? "toy__late toy__below" : "toy__below");
    say("rule", on(RULE + 1, KEY) ? "a sentence in its instructions" : "", [1, 0, -1.2], "toy__below");
    say("runs", on(RULE + 6.4, KEY) ? two("10 tries", "8 with one ticket, 2 with two") : "", [0, 0, 2.05], "toy__below");
    say("weak0", on(WEAK + 4.4, FRAME) ? two("5 of 10", "book twice") : "", [-2.6, 0, 2], "toy__late toy__below"); say("weak1", on(WEAK + 7.8, FRAME) ? two("0 of 10", "book twice") : "", [2.6, 0, 2], "toy__below");
    FRAMES.forEach((words, i) => say("frame" + i, on(FRAME + 1.2 + i * 0.9, 1e3) ? words.replace("the ", "") : "", [(i - 2) * 2.15, 0, 0], "toy__below"));
    say("dear", on(FRAME + 6.2, FRAME + 7.4) ? two("a test finds this", "over $500") : on(FRAME + 9.1, 1e3) ? two("a new failure", "back to step 3") : "", [t < FRAME + 8 ? 3.3 : 0, 0, 2.4], "toy__late toy__below");
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; [you, agent, airline].forEach((o) => o.live(dt)); });
}
