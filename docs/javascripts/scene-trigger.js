/* The opening picture of the software factory post: one fix started by hand, the same loop with a trigger, the loop put
   right first, and the trigger again. The last step shows who judges a change elsewhere. White: a request. Beige: a fix
   nobody has checked. Green: a fix that works. Rust: one that does not. Every count here is an example. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", GREEN = "#b7cb9d", RUST = "#d98a62";
const SECONDS = [14, 12, 10, 13, 10, 12, 13], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, HEAP, OPEN, CHECK, READY, AGAIN, WHO] = STARTS;
const OUT = 0.4, LEFT = -3.5, RIGHT = 3.5, LANE = 0.75, BACK = -1.5, ALL = 30, PITCH = 0.62;
// Of thirty fixes the reader gets through three. Of the rest, fourteen are wrong.
const READ = [4, 13, 22], WRONG = [0, 2, 3, 6, 8, 9, 11, 14, 16, 17, 19, 21, 25, 28];
const HEAPED = [...Array(ALL).keys()].filter((i) => !READ.includes(i));
const VIEWS = { wide: [48, 0, 0, -0.35, 11], tall: [52, 0, 0, -0.2, 10.2] };

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 50], at: [0, 0, 0], wide: 10 }),
    { cast: ["/assets/toys/rag-people.glb", "/assets/toys/routing-people.glb", "/assets/toys/routing-desk.glb", "/assets/toys/sample-slips.glb", "/assets/toys/lock.glb", "/assets/toys/engines-machines.glb", "/assets/toys/frame.glb"], reach: 10 });
  await document.fonts.load("600 20px Mulish");
  const pen = document.createElement("canvas").getContext("2d"); pen.font = "600 100px Mulish";
  const card = (words, tone = WHITE, size = 0.5, w = pen.measureText(words).width / 100 * size + 0.36) => { const o = world.card(words, { w, d: size * 1.75, size }); o.paint({ tone }); return o; };
  const agent = world.actor("judge", [0, 0, 0]), you = world.actor("accountant", [0, 0, 0]), app = world.put("laptop", [0, 0, 0]), gate = world.put("gate-go", [0, 0, 0], { turn: -Math.PI / 2 + 0.95 }), door = gate.getObjectByName("gate-go-door"), pad = world.put("pad", [0, 0, 0]);
  const ask = card("fix the button"), bad = card("button", RUST), good = card("button", GREEN), names = ["Lauren Tan", "Stripe", "StrongDM"].map((words) => card(words, WHITE, 0.42));
  const plain = world.many("slip-alt", 40), right = world.many("slip-ok", 40), wrong = world.many("slip-wrong", 20);
  const parts = [agent, you, app, gate, pad, ask, bad, good, ...names];

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]);
  const size = (o, full, k, at) => { o.visible = k > 0.01; o.scale.setScalar(full * (0.7 + 0.3 * k)); if (at) o.position.set(...at); };
  const between = (a, b, k) => a.map((v, i) => v + (b[i] - v) * k);

  function draw(t) {
    const tall = root.clientWidth <= 700, [up, x, y, z, wide] = VIEWS[tall ? "tall" : "wide"];
    world.look({ from: [0, up], at: [x, y, z], wide: !tall && toy.clientWidth <= 700 ? wide * 1.08 : wide });
    const scene = Math.max(0, STARTS.findLastIndex((s) => t >= s + OUT)), from = STARTS[scene], s = (n) => from + n;
    parts.forEach((o) => { o.visible = false; });
    // The heap stays while its pieces are opened.
    const near = (scene === 0 ? 1 : scene === 2 ? 1 : ramp(t, from + OUT, 0.3)) * (scene === 6 || scene === 1 ? 1 : 1 - ramp(t, STARTS[scene + 1], OUT));
    const show = (o, at, k = 1) => size(o, 1, near * k, at), slide = (o, stops, k = 1) => show(o, [track(t, stops.map(([a, v]) => [s(a), v])), 0, LANE], k);
    plain.begin(); right.begin(); wrong.begin();
    const piece = (kind, at, k, pitch = 0.5) => { if (k > 0.02) kind.add(at, 0, 0.74 * k * pitch / PITCH); };

    if (scene <= 5) { size(agent, 2.2, near, [LEFT, 0, BACK]); size(app, 0.85, near, [RIGHT, 0, BACK]); }
    if (scene <= 2) size(you, 2.2, near, [0, 0, BACK]);
    if (scene === 0) {
      if (t < 3.2) slide(ask, [[1.2, 0], [2.6, LEFT + 0.4]], ramp(t, 0.5, 0.3) * (1 - ramp(t, 2.8, 0.3)));
      else if (t < 8.4) slide(bad, [[4, LEFT], [5.2, 0], [7, 0], [8, LEFT]], ramp(t, 3.4, 0.3) * (1 - ramp(t, 8, 0.3)));
      else slide(good, [[9.2, LEFT], [10.4, 0], [11.6, 0], [12.8, RIGHT]], ramp(t, 8.6, 0.3));
    }
    if (scene === 1 || scene === 2) {
      size(pad, 1.1, near * (scene === 1 ? ramp(t, s(0.6), 0.4) : 1), [LEFT, 0, LANE]);
      const step = scene === 1 ? t - HEAP : 99;
      for (let i = 0; i < ALL; i++) {
        const go = Math.min(1, Math.max(0, (step - 2.4 - i * 0.2) / 0.8)), r = READ.indexOf(i), n = HEAPED.indexOf(i); if (go <= 0) continue;
        const to = r >= 0 ? [RIGHT - 0.5 + r * 0.5, 0, 0.5] : [((n % 9) - 4) * 0.5, 0, 0.5 + Math.floor(n / 9) * 0.6];
        const known = r >= 0 ? go >= 1 : scene === 2 && t > s(1 + n * 0.14);
        piece(!known ? plain : r < 0 && WRONG.includes(i) ? wrong : right, between([LEFT + 0.7, 0, LANE], to, go), near);
      }
    }
    if (scene === 3 || scene === 5) size(gate, 2.2, near, [0, 0, LANE]);
    if (scene === 3) {
      door.rotation.y = 1.75 * ramp(t, s(8.9), 0.4);
      if (t < s(7.4)) slide(bad, [[1.8, LEFT], [3, -1.6], [6, -1.6], [7, LEFT]], ramp(t, s(1.2), 0.3) * (1 - ramp(t, s(7.1), 0.3)));
      else slide(good, [[7.9, LEFT], [8.9, -1.6], [9.4, -1.6], [10.8, RIGHT]], ramp(t, s(7.4), 0.3));
    }
    if (scene === 4) { door.rotation.y = 0; size(gate, 2, near, [0, 0, BACK]); }
    if (scene === 4) for (let i = 0; i < 10; i++) piece(right, [(i - 4.5) * 0.78, 0, LANE], near * ramp(t, s(1 + i * 0.35), 0.3), 0.78);
    if (scene === 5) {
      door.rotation.y = 1.75; size(pad, 1.1, near, [LEFT, 0, LANE]);
      for (let i = 0; i < ALL; i++) {
        const go = Math.min(1, Math.max(0, (t - s(2.2) - i * 0.17) / 1.5)), to = [RIGHT + ((i % 6) - 3.1) * 0.44, 0, 0.35 + Math.floor(i / 6) * 0.5]; if (go <= 0) continue;
        piece(right, go < 0.5 ? between([LEFT + 0.7, 0, LANE], [0, 0, LANE], go * 2) : between([0, 0, LANE], to, go * 2 - 1), near, 0.44);
      }
    }
    if (scene === 6) names.forEach((o, i) => {
      const k = ramp(t, s(0.5 + i * 0.4), 0.4), at = (i - 1) * 3.3; show(o, [at, 0, 0.3], k);
      if (i === 0) { door.rotation.y = 0; size(gate, 1.9, near * k, [at, 0, -1.1]); } else if (i === 1) size(you, 2.2, near * k, [at, 0, -1.2]);
      else for (let n = 0; n < 9; n++) piece(right, [at + ((n % 3) - 1) * 0.62, 0, -2.2 + Math.floor(n / 3) * 0.8], near * k * ramp(t, s(1.5 + n * 0.12), 0.3), 0.62);
    });
    plain.end(); right.end(); wrong.end();

    const reads = scene === 0 ? ramp(t, 5.2, 0.3) * (1 - ramp(t, 6.6, 0.3)) + ramp(t, 10.4, 0.3) * (1 - ramp(t, 11.3, 0.3)) : scene === 1 ? ramp(t, s(3), 0.4) * (1 - ramp(t, s(10), 0.4)) : 0;
    you.act("interact-right", reads); you.act("idle", 1 - reads); agent.act("interact-right", 0); agent.act("idle", 1);

    const say = (key, words, spot, kind) => world.say(key, words, spot, kind), on = (a, b) => t > a && t < b, two = (name, small) => `${name}<br><small>${small}</small>`;
    const later = STARTS.slice(1, 6).some((a, i) => i !== 1 && t > a && t < a + 0.8);
    say("agent", t < WHO && !later && t > 0.4 ? (t < HEAP ? "an AI agent" : "the agent") : "", [LEFT, 2.05, BACK - 0.4]);
    say("app", t < WHO && !later && t > 0.4 ? "your app" : "", [RIGHT, 2.05, BACK - 0.4]);
    say("you", t < CHECK && !later && t > 0.4 ? "you" : on(WHO + 4.3, 1e3) ? two("a person", "reads every change") : "", scene === 6 ? [0, 0, 0.85] : [0, 2.05, BACK - 0.4], scene === 6 ? "toy__below" : "");
    say("test", on(5.4, 6.9) ? "it does not work" : on(10.6, 11.5) ? "it works" : "", [0, 0, LANE + 0.55], t < 8 ? "toy__late toy__below" : "toy__below");
    say("pad", on(HEAP + 1, CHECK) || on(AGAIN + 0.9, WHO) ? two("a trigger", "starts every run") : "", [LEFT, 0, LANE + 0.75], "toy__below");
    say("heap", on(HEAP + 3.4, HEAP + 9) ? two("fixes from the agent", "nobody has tried them") : on(HEAP + 9.4, OPEN) ? two("27 wait for you", "you read 3 today") : on(OPEN + 5.4, CHECK) ? two("14 of 27 are wrong", "the agent checked none") : "", [0, 0, 2.3], "toy__late toy__below");
    say("read", on(HEAP + 9.4, CHECK) ? two("3 done", "you read them") : "", [RIGHT, 0, 0.95], "toy__below");
    say("again", on(CHECK + 7.5, CHECK + 8.6) ? "second try" : "", [LEFT + 0.4, 0, LANE + 0.55], "toy__below");
    say("gate", on(CHECK + 0.9, READY) || on(READY + 0.9, AGAIN) || on(AGAIN + 0.9, WHO) ? "checks" : on(WHO + 1.3, 1e3) ? two("checks", "in her own code") : "", scene === 6 ? [-3.3, 0, 0.85] : scene === 4 ? [0, 2.5, BACK - 0.4] : [0, 2.7, LANE - 0.75], scene === 6 ? "toy__below" : "");
    say("stop", on(CHECK + 3.2, CHECK + 5.9) ? two("stopped", "and told why") : "", [-1.6, 0, LANE + 0.55], "toy__late toy__below");
    say("ready", on(READY + 5, AGAIN) ? two("10 of 10 work", "and nobody helped") : "", [0, 0, LANE + 0.75], "toy__below");
    say("live", on(AGAIN + 9, WHO) ? two("30 done", "0 wait for you") : "", [RIGHT - 0.25, 0, 2.75], "toy__below");
    say("scenarios", on(WHO + 7.3, 1e3) ? two("test scenarios", "no person reads it") : "", [3.3, 0, 0.85], "toy__below");
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; [agent, you].forEach((o) => o.live(dt)); });
}
