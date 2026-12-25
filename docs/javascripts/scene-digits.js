/* The opening picture of the federated learning post: three people's photos of digits, one shared model, and one of the
   model's numbers followed through a round. Then what goes wrong and two repairs. White: a photo or a number. Rust: a
   digit read wrong, or a photo that got out. Green: what the server may see. The numbers on the cards are an example;
   the counts of wrong digits are the lab's. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", GREEN = "#b7cb9d", RUST = "#d98a62";
const SECONDS = [11, 16, 13, 14, 13, 17, 13], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, ROUND, APART, COUNT, LEAK, MASK, NOISE] = STARTS;
const OUT = 0.4, X = [-3.3, 0, 3.3], TOP = -2.9, HOME = 1.2, DATA = 2.2, MID = -0.95, NUMBER = [2.5, 0, TOP + 0.35], BARS = [-3.3, 0, 3.3];
const VIEWS = { wide: [50, 0, 0, -0.3, 12.4], tall: [54, 0, 0, -0.1, 10.6] };

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 50], at: [0, 0, 0], wide: 10 }),
    { cast: ["/assets/toys/fed-model.glb", "/assets/toys/fed-a.glb", "/assets/toys/fed-b.glb", "/assets/toys/fed-c.glb", "/assets/toys/sample-slips.glb"], reach: 10 });
  await document.fonts.load("600 20px Mulish");
  const pen = document.createElement("canvas").getContext("2d"); pen.font = "600 100px Mulish";
  const card = (words, tone = WHITE, size = 0.52) => { const o = world.card(words, { w: pen.measureText(words).width / 100 * size + 0.36, d: size * 1.7, size }); o.paint({ tone }); return o; };
  const model = world.actor("model", [0, 0, 0]), people = ["a", "b", "c"].map((n) => world.actor(n, [0, 0, 0]));
  const row = (list, tone) => list.map((w) => card(w, tone)), mixed = row(["0 to 9", "0 to 9", "0 to 9"]), photos = row(["1  7", "3  8", "4  9"]);
  const old = card("10"), fresh = card("13", GREEN), sent = row(["10", "10", "10"]), trained = row(["12", "14", "13"]), pulled = row(["31", "2", "6"]);
  const change = row(["+2", "+4", "+3"]), adding = row(["+2 +6", "+4 −9", "+3 +3"]), hidden = row(["+8", "−5", "+6"], GREEN), sum = card("+9", GREEN), seen = card("7", RUST, 0.7);
  const wrong = world.many("slip-wrong", 40), parts = [model, ...people, ...mixed, ...photos, old, fresh, ...sent, ...trained, ...pulled, ...change, ...adding, ...hidden, sum, seen];

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]);
  const size = (o, full, k, at) => { o.visible = k > 0.01; o.scale.setScalar(full * (0.7 + 0.3 * k)); if (at) o.position.set(...at); };

  function draw(t) {
    const tall = root.clientWidth <= 700, [up, x, y, z, wide] = VIEWS[tall ? "tall" : "wide"];
    world.look({ from: [0, up], at: [x, y, z], wide: !tall && toy.clientWidth <= 700 ? wide * 1.08 : wide });
    const scene = Math.max(0, STARTS.findLastIndex((s) => t >= s + OUT)), from = STARTS[scene], s = (n) => from + n;
    parts.forEach((o) => { o.visible = false; });
    const stays = [0, 1, 4].includes(scene) ? 1 : 1 - ramp(t, STARTS[scene + 1] ?? 1e3, OUT), gone = 1 - ramp(t, STARTS[scene + 1] ?? 1e3, OUT);
    const enters = scene === 3 || scene === 4 || scene === 6 ? ramp(t, from + OUT, 0.3) : 1, near = stays * enters;
    const put = (o, at, k = 1) => size(o, 1, k * gone, at), trip = (i, k) => NUMBER.map((v, n) => v + ([X[i], 0, MID][n] - v) * k);
    wrong.begin();
    const counts = scene === 3 || scene === 6;
    if (!counts) {
      size(model, 1.75, near, [0, 0, TOP]);
      people.forEach((o, i) => size(o, 1.75, near, [X[i], 0, HOME]));
      const own = scene === 2 ? ramp(t, s(0.9), 0.4) : 0;
      mixed.forEach((o, i) => size(o, 1, near * (scene === 0 ? ramp(t, 2 + i * 0.5, 0.4) : 1) * (1 - own), [X[i], 0, DATA]));
      if (own > 0.5) photos.forEach((o, i) => { mixed[i].visible = false; size(o, 1, near * own, [X[i], 0, DATA]); });
    }
    // A card passes in front of the model and stops before it reaches a face.
    if (scene === 1) {
      put(old, NUMBER, ramp(t, s(1), 0.4) * (1 - ramp(t, s(9.7), 0.3))); put(fresh, NUMBER, ramp(t, s(11.8), 0.4));
      sent.forEach((o, i) => put(o, trip(i, track(t, [[s(2.9), 0], [s(4.4), 1]])), ramp(t, s(2.8), 0.3) * (1 - ramp(t, s(6.4 + i * 0.4), 0.2))));
      trained.forEach((o, i) => put(o, trip(i, track(t, [[s(10), 1], [s(11.8), 0]])), ramp(t, s(6.6 + i * 0.4), 0.3) * (1 - ramp(t, s(11.5), 0.3))));
    }
    if (scene === 2) {
      put(old, NUMBER, ramp(t, s(0.8), 0.4) * (1 - ramp(t, s(7.6), 0.3))); put(fresh, NUMBER, ramp(t, s(7.9), 0.4));
      pulled.forEach((o, i) => put(o, [X[i], 0, MID], ramp(t, s(2 + i * 0.7), 0.3)));
    }
    if (counts) (scene === 3 ? [1, 10, 7] : [1, 0, 9]).forEach((n, c) => {
      const start = scene === 3 ? 0.6 + c * 3.4 : 0.6 + c * 2;
      for (let i = 0; i < n; i++) { const k = near * ramp(t, s(start + i * 0.1), 0.3); if (k > 0.02) wrong.add([(scene === 6 ? BARS[c] * 0.65 : BARS[c]) + ((i % 5) - (Math.min(n, 5) - 1) / 2) * 0.52, 0, -0.2 + Math.floor(i / 5) * 0.68], 0, 0.62 * k); }
    });
    if (scene === 4) {
      change.forEach((o, i) => put(o, [X[i], 0, MID], ramp(t, s(1 + i * 0.3), 0.3)));
      put(seen, [track(t, [[s(4.6), X[0]], [s(6), -2.6]]), 0, track(t, [[s(4.6), MID - 1.15], [s(6), TOP + 0.3]])], ramp(t, s(4.4), 0.3));
    }
    if (scene === 5) {
      const add = ramp(t, s(3.4), 0.3), flip = (i) => ramp(t, s(6.4 + i * 0.7), 0.3);
      change.forEach((o, i) => put(o, [X[i], 0, MID], ramp(t, s(0.6), 0.3) * (1 - add)));
      adding.forEach((o, i) => put(o, [X[i], 0, MID], add * (1 - flip(i))));
      hidden.forEach((o, i) => put(o, [X[i], 0, MID], flip(i)));
      put(sum, NUMBER, ramp(t, s(11), 0.4));
    }
    wrong.end();

    const say = (key, words, at, kind) => world.say(key, words, at, kind), on = (a, b) => t > a && t < b, two = (name, small) => `${name}<br><small>${small}</small>`;
    const cast = on(0.5, COUNT) || on(LEAK + 0.9, NOISE);
    say("model", cast ? "the server’s model" : "", [0, 1.85, TOP - 0.4]);
    ["A", "B", "C"].forEach((n, i) => say(`p${n}`, cast ? `person ${n}` : "", [X[i], 0, DATA + 0.5], "toy__below"));
    const below = [0, 0, DATA + 1.4], rebuilt = on(LEAK + 6.4, MASK);
    say("photos", on(5, ROUND) ? two("photos of digits", "they stay on each phone") : "", below, "toy__below");
    say("number", on(ROUND + 4.7, ROUND + 9.5) || on(APART + 1.2, APART + 7.4) ? "one number" : on(ROUND + 12.3, APART) ? "the average" : on(APART + 8.3, COUNT) ? "the average" : on(MASK + 11.4, NOISE) ? "the sum" : "", [NUMBER[0], 0, NUMBER[2] - 0.6]);
    say("train", on(ROUND + 7.9, ROUND + 11.6) ? two("each trained at home", "10 became 12, 14 and 13") : "", below, "toy__below");
    say("apart", on(APART + 4.2, APART + 7.8) ? two("everyone pulls their own way", "31, 2 and 6") : on(APART + 8.5, COUNT) ? two("13 suits nobody", "31, 2 and 6 are far from it") : "", below, "toy__late toy__below");
    const bar = (key, a, words, small, x, end) => say(key, on(a, end) ? two(words, small) : "", [x, 0, 1.15], key === "one" || key === "plain" ? "toy__below" : "toy__late toy__below");
    bar("one", COUNT + 1.5, "1 wrong", "mixed data", BARS[0], LEAK); bar("ten", COUNT + 5.6, "10 wrong", "two digits each", BARS[1], LEAK); bar("seven", COUNT + 8.9, "7 wrong", "twice the rounds", BARS[2], LEAK);
    say("of", on(COUNT + 0.9, LEAK) || on(NOISE + 0.9, 1e3) ? two("wrong answers", "for every 100 new digits") : "", [0, 0, -1.75]);
    say("changes", on(LEAK + 2.2, LEAK + 4.2) || on(MASK + 1.2, MASK + 3.2) ? two("what each one sends", "the change to the number 10") : rebuilt ? two("a photo of person A", "from the +2 alone") : on(MASK + 3.8, MASK + 10.6) ? two("masks: +6, −9 and +3", "together they make 0") : on(MASK + 11.4, NOISE) ? two("8 − 5 + 6 = 9", "the same as 2 + 4 + 3") : "", rebuilt ? [-2.75, 0, TOP - 1.85] : below, rebuilt ? "toy__late toy__below" : "toy__below");
    bar("plain", NOISE + 1.5, "1 wrong", "no protection", BARS[0] * 0.65, 1e3); bar("noisy", NOISE + 6.2, "9 wrong", "limit and noise", BARS[2] * 0.65, 1e3);
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; [model, ...people].forEach((o) => { o.act("walk", 0); o.act("idle", 1); o.live(dt); }); });
}
