/* The opening picture of the three-runtimes post: a model asks for one change, a program makes it and writes it down.
   Then the run stops between the two, and it can go on in two ways. A gate and a fence answer different questions, and
   three projects keep the parts in different places. White: a request or a file as it is. Green: right. Rust: wrong. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", GREEN = "#a9bd8c", RUST = "#c8694a";
const SECONDS = [9, 12, 9, 13, 13, 12, 9], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, RUN, HALT, AGAIN, WALL, HOMES, APART] = STARTS;
const OUT = 0.4, BACK = -1.5, LANE = 0.7, MODEL = -3.7, GATE = -1.15, ARM = 1.35, FILE = 3.6, SIDE = 2.6, LINE = 2.7;
const FOLDED = [-0.25, 1.2, 1.1], REACH = [0.85, 0.75, 0.55];
// What the tool can touch once it runs: the file it was sent to, and two things nobody mentioned.
const NEAR = [[0, 1.5], [-3.1, 0.5], [3.1, 0.5]];
const VIEWS = {
  wide: [[48, 0, 0, 0.5, 11.2], [48, 0, 0, 0.5, 11.2], [48, 0, 0, 0.5, 11.2], [50, 0, 0, 0.55, 11.2], [48, 0, 0, 0, 10.4], [48, 0, 0, 0, 11.2], [48, 0, 0, 0, 10.4]],
  tall: [[52, 0, 0, 0.5, 10.6], [52, 0, 0, 0.5, 10.6], [52, 0, 0, 0.5, 10.6], [54, 0, 0, 0.55, 10.2], [52, 0, 0, 0, 9.4], [52, -0.05, 0, 0, 11.2], [52, 0, 0, 0, 10]],
};

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 50], at: [0, 0, 0], wide: 10 }),
    { cast: ["/assets/toys/boundaries.glb", "/assets/toys/rag-people.glb", "/assets/toys/roads-town.glb", "/assets/toys/engines-machines.glb", "/assets/toys/lock.glb"], reach: 10 });
  await document.fonts.load("600 20px Mulish");
  const pen = document.createElement("canvas").getContext("2d"); pen.font = "600 100px Mulish";
  const card = (words, tone = WHITE, size = 0.5, w = pen.measureText(words).width / 100 * size + 0.36) => { const o = world.card(words, { w, d: size * 1.75, size }); o.paint({ tone }); return o; };
  const model = world.actor("judge", [MODEL, 0, BACK]), gate = world.put("gate-go", [GATE, 0, LANE], { turn: -Math.PI / 2 + 0.45 }), door = gate.getObjectByName("gate-go-door"), arms = [0, 1].map(() => world.put("arm", [ARM, 0, BACK]));
  const ask = card("+ $10"), ask2 = card("+ $10");
  const files = [0, 1].map(() => ({ 90: card("$90"), 100: card("$100"), 110: card("$110", RUST), ok: card("$100", GREEN) }));
  const read = [0, 1].map(() => card("read the file", WHITE, 0.4, LINE)), added = [0, 1].map(() => card("added $10", WHITE, 0.4, LINE));
  const boxes = [[-0.3, 0, -0.1], [0.32, 0, 0.06], [0, 0.62, 0]].map((at) => ({ at, o: world.put("box", at) })), secret = card("••••••");
  const rails = world.many("fence", 24);
  const homes = [world.put("laptop", [0, 0, 0]), world.put("house-a", [0, 0, 0]), world.put("hq", [0, 0, 0])];
  const loops = homes.map(() => world.actor("judge-other", [0, 0, 0]));

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), during = (t, from, to, soft = OUT) => ramp(t, from, soft) * (1 - ramp(t, to, soft));
  const size = (o, full, k, at, turn) => { o.visible = k > 0.01; o.scale.setScalar(full * (0.7 + 0.3 * k)); if (at) o.position.set(...at); if (turn !== undefined) o.rotation.y = turn; };
  const put = (o, at, k) => size(o, 1, k, at);
  const pose = (arm, yaw, k) => { arm.joint("element-a").rotation.y = yaw; ["element-b", "element-d", "element-f"].forEach((n, i) => { arm.joint(n).rotation.x = FOLDED[i] + (REACH[i] - FOLDED[i]) * k; }); };
  const aim = (from, to) => Math.atan2(to[0] - from[0], to[1] - from[1]);

  function draw(t) {
    const tall = root.clientWidth <= 700, views = VIEWS[tall ? "tall" : "wide"];
    const [up, x, y, z, wide] = track(t, views.flatMap((v, i) => (i === 0 ? [[0, v]] : [[STARTS[i] + OUT, views[i - 1]], [STARTS[i] + OUT + 0.01, v]])));
    world.look({ from: [0, up], at: [x, y, z], wide: !tall && toy.clientWidth <= 700 ? wide * 1.08 : wide });
    const at = (from) => from + OUT, scene = STARTS.findLastIndex((s) => t >= at(s));
    const hide = (...all) => all.forEach((o) => { o.visible = false; });
    hide(ask, ask2, ...files.flatMap((f) => Object.values(f)), ...read, ...added, ...boxes.map(({ o }) => o), secret, ...homes, ...loops, model, gate, ...arms);

    if (scene <= 2) {
      // The same run twice: once to its end, once only up to the record.
      const from = scene === 2 ? HALT : RUN, go = scene ? 1 : 0, k = scene === 2 ? 1 - ramp(t, AGAIN, OUT) : 1, slow = scene === 2 ? 0.75 : 1, when = (s) => from + OUT + s * slow;
      const asked = scene === 2 ? ramp(t, at(HALT), 0.3) : ramp(t, 2.8, 0.5);
      size(model, 2.2, k * ramp(t, -1, 0.5), [MODEL, 0, BACK]);
      const works = scene ? (scene === 1 ? ramp(t, RUN + 0.5, 0.5) : 1) * k : 0;
      size(gate, 2.4, works, [GATE, 0, LANE]); size(arms[0], 1.15, works, [ARM, 0, BACK]);
      const open = go * ramp(t, when(2.6), 0.4), change = go * ramp(t, when(5), 0.5), done = change > 0.5;
      door.rotation.y = 1.75 * open;
      pose(arms[0], aim([ARM, BACK], [FILE, LANE]), go * during(t, when(4.4), when(6)));
      const across = track(t, [[when(1.4), MODEL], [when(2.2), GATE - 1.45], [when(3.2), GATE - 1.45], [when(4.1), ARM], [when(4.7), ARM], [when(5.2), FILE]]);
      put(ask, [go ? across : MODEL, 0.02 + (go ? Math.sin(Math.PI * during(t, when(4.7), when(4.95), 0.25)) * 0.3 : 0), LANE], done ? 0 : asked * k);
      put(files[0][90], [FILE, 0, LANE], done ? 0 : k * ramp(t, 0.8, 0.4)); put(files[0][100], [FILE, 0, LANE], done ? k : 0);
      put(read[0], [-1.35, 0, 2.75], (scene === 1 ? ramp(t, RUN + 1, 0.4) : go) * k);
      if (scene === 1) put(added[0], [LINE - 1.27, 0, 2.75], ramp(t, when(7.4), 0.4));
    }
    if (scene === 3) {
      const k = 1 - ramp(t, WALL, OUT);
      [-SIDE, SIDE].forEach((cx, i) => {
        const late = AGAIN + (i ? 5.6 : 1.6), f = files[i], turn = ramp(t, late + 1.4, 0.4) > 0.5;
        size(arms[i], 1.15, k * ramp(t, at(AGAIN), 0.4), [cx, 0, -1.7]);
        pose(arms[i], 0, 0.7 * during(t, late + 0.6, late + 1.5));
        put(f[100], [cx, 0, 0.35], turn ? 0 : k * ramp(t, at(AGAIN), 0.4)); put(i ? f.ok : f[110], [cx, 0, 0.35], turn ? k : 0);
        put(read[i], [cx, 0, 2.65], k * ramp(t, at(AGAIN), 0.4)); put(added[i], [cx, 0, 3.42], k * ramp(t, late + 3.2, 0.4));
      });
      put(ask, [-SIDE + 1.6 * (1 - ramp(t, AGAIN + 2.4, 0.6)), 0.16, 0.35], ramp(t, AGAIN + 1.4, 0.4) * (1 - ramp(t, AGAIN + 2.9, 0.15)));
    }
    rails.begin();
    if (scene === 4) {
      const k = (1 - ramp(t, HOMES, OUT)) * ramp(t, at(WALL), 0.4), fence = ramp(t, WALL + 7.4, 1.2) * (1 - ramp(t, HOMES, OUT));
      size(arms[0], 1.2, k, [0, 0, -0.9]);
      const to = NEAR.map((p) => aim([0, -0.9], p)), yaw = track(t, [[WALL + 1.2, to[0]], [WALL + 2.6, to[0]], [WALL + 3.2, to[1]], [WALL + 4.4, to[1]], [WALL + 5.4, to[2]], [WALL + 6.6, to[2]], [WALL + 7.4, to[0]]]);
      pose(arms[0], yaw, 0.75 * ramp(t, WALL + 0.8, 0.5) * (1 - 0.35 * ramp(t, WALL + 6.6, 0.6)));
      put(files[0].ok, [NEAR[0][0], 0, NEAR[0][1]], k);
      boxes.forEach(({ at: [bx, by, bz], o }) => size(o, 1.1, k, [NEAR[1][0] - 0.45 + bx, by, NEAR[1][1] + bz])); size(secret, 1, k, [NEAR[2][0] + 0.45, 0, NEAR[2][1]]);
      if (fence > 0.01) for (let i = 0; i < 4; i++) for (const s of [-1, 1]) { rails.add([(i - 1.5) * 1, 0, s < 0 ? -2.2 : 2.95], Math.PI / 2, fence); if (i < 4) rails.add([s * 2, 0, -2.2 + (i + 0.5) * 1.287], 0, fence); }
    }
    rails.end();
    if (scene === 5) homes.forEach((o, i) => size(o, [0.95, 1.35, 1.8][i], ramp(t, HOMES + 0.7 + i * 2.4, 0.4) * (1 - ramp(t, APART, OUT)), [(i - 1) * 3.7, 0, -0.7], i ? 0 : undefined));
    if (scene === 5) loops.forEach((o, i) => size(o, 1.5, ramp(t, HOMES + 1 + i * 2.4, 0.4) * (1 - ramp(t, APART, OUT)), [(i - 1) * 3.7, 0, 1.1]));
    if (scene === 6) {
      [read[0], added[0]].forEach((o, i) => put(o, [-3.4, 0, -0.7 + i * 0.77], ramp(t, at(APART), 0.4)));
      const swap = ramp(t, APART + 4.6, 0.5); size(loops[0], 2.2, ramp(t, at(APART), 0.4) * Math.abs(1 - 2 * swap), [0, 0, -0.3]);
      size(arms[0], 0.95, ramp(t, at(APART), 0.4), [3.3, 0, -0.3]); pose(arms[0], 0.5, 0);
      rails.begin(); for (const s of [-1, 1]) for (const e of [-0.5, 0.5]) { const k = ramp(t, at(APART), 0.4); rails.add([3.3 + e * 1.25, 0, -0.3 + s * 1.25], Math.PI / 2, k); rails.add([3.3 + s * 1.25, 0, -0.3 + e * 1.25], 0, k); } rails.end();
    }

    const busy = scene === 0 ? during(t, 2.4, 4.4) : 0; model.act("interact-right", busy); model.act("idle", 1 - busy); loops.forEach((o) => o.act("idle", 1));

    const say = (key, words, spot, kind) => world.say(key, words, spot, kind), on = (from, to) => t > from && t < to, two = (name, small) => `${name}<br><small>${small}</small>`;
    say("model", on(0.4, AGAIN) ? "AI model" : "", [MODEL, 2.05, BACK - 0.4]);
    say("file", on(1.2, RUN) ? two("the file", "should be $100") : on(RUN, AGAIN) ? "the file" : "", [FILE, 0, LANE + 0.6], "toy__below");
    say("ask", on(3.4, RUN + 0.9) ? "its request" : "", [MODEL, 0, LANE + 0.6], "toy__below");
    say("gate", on(RUN + 1.3, AGAIN) ? two("a gate", on(RUN + 3.2, HALT) || t > HALT + 2.5 ? "allowed" : "may it?") : "", [GATE, 2.9, LANE - 0.75]);
    say("tool", on(RUN + 1.3, AGAIN) ? "a tool" : "", [ARM, 2.2, BACK - 0.5]);
    say("record", on(RUN + 1.6, AGAIN) ? "the record" : "", [-1.35 + (scene === 1 ? LINE / 2 * ramp(t, RUN + OUT + 7.4, 0.4) : 0), 0, 3.2], "toy__below");
    say("gap", on(HALT + 5.2, AGAIN) ? two("it stops here", "not written down") : "", [LINE - 1.27, 0, 2.4], "toy__late toy__below");
    say("way0", on(AGAIN + 1, WALL) ? "trust the record" : "", [-SIDE, 2.15, -1.8]); say("way1", on(AGAIN + 5, WALL) ? "look at the file" : "", [SIDE, 2.15, -1.8]);
    say("end0", on(AGAIN + 3.4, WALL) ? two("added twice", "the test fails") : "", [-SIDE, 0, 0.95], "toy__late toy__below");
    say("end1", on(AGAIN + 7.4, WALL) ? "already done" : "", [SIDE, 0, 0.95], "toy__below");
    say("sent", on(WALL + 1.4, HOMES) ? "the file" : "", [0, 0, 1.95], "toy__below");
    say("others", on(WALL + 1.4, HOMES) ? "other files" : "", [NEAR[1][0] - 0.45, 0, 1.2], "toy__below"); say("secret", on(WALL + 1.4, HOMES) ? "passwords" : "", [NEAR[2][0] + 0.45, 0, 1.2], "toy__below");
    say("fence", on(WALL + 8.8, HOMES) ? "a sandbox" : "", [0, 1.1, -2.7]);
    [["Prime", "in a Python session"], ["Hermes", "in a personal service"], ["OpenClaw", "in a central server"]].forEach((words, i) => say("home" + i, on(HOMES + 1.1 + i * 2.4, APART) ? two(...words) : "", [(i - 1) * 3.7, 0, 1.6], "toy__below"));
    ["the record", "the loop", "the sandbox"].forEach((words, i) => say("part" + i, on(APART + 1, 1e3) ? (i === 1 && t > APART + 4.9 ? two(words, "a new one") : words) : "", [(i - 1) * 3.4, 0, 1.3], "toy__below"));
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; [model, ...loops].forEach((o) => o.live(dt)); });
}
