/* The opening picture of the RAG post: one question of the run from the search to the check, then all 200 answers.
   White: the question and an answer nobody has judged. Gold: what the documents say, and a sound answer. Rust: made up.
   GROUPS are the counts of the post's table, for "Llama-3.1-8B or MiniCheck": the picture shows how many, and no single answer. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", GOLD = "#f2b452", RUST = "#d98a62", W = 6.3, LINE = 0.68;
const GROUPS = [{ wrong: 1, stop: 1, n: 53 }, { wrong: 1, stop: 0, n: 43 }, { wrong: 0, stop: 1, n: 31 }, { wrong: 0, stop: 0, n: 73 }];
const SECONDS = [5.2, 6.4, 6, 6.2, 7, 8.4, 9], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, FIND, ANSWER, SELF, OTHER, ALL, PLACES] = STARTS;
const SHELF = -7.4, WRITER = -1.6, SECOND = 5.6, SMALL = 8, BACK = -1.1, FRONT = 0.55, PITCH = 0.33;

const near = [50, WRITER, 0, 1.45, 11.6], over = [46, -3, 0, 1.2, 14.4], judge = [50, SECOND, 0, 1.45, 11.6], crowd = [50, 6, 0, 1.5, 13], whole = [46, -0.2, 0, 0.2, 20];
const VIEWS = { wide: [near, over, near, near, judge, crowd, whole], tall: [[54, WRITER, 0, 1.4, 8.4], [52, -3.2, 0, 1.2, 12.4], [54, WRITER, 0, 1.4, 8.4], [54, WRITER, 0, 1.4, 8.4], [54, SECOND, 0, 1.4, 8.4], [54, 6, 0, 1.7, 12], [52, -0.2, 0, 0.2, 23]] };

export async function mount(root) {
  const world = await stage(root.querySelector(".toy"), () => ({ from: [0, 47], at: [WRITER, 0, 0.7], wide: 9 }), { cast: ["/assets/toys/servers.glb", "/assets/toys/rag.glb", "/assets/toys/rag-people.glb"], reach: 12 });
  await document.fonts.load("600 20px Mulish");
  for (const [x, z] of [[-0.75, -1.9], [0.75, -1.9], [-0.75, -0.7], [0.75, -0.7]]) world.put("server", [SHELF + x, 0, z], { scale: 0.72 });
  const writer = world.actor("judge", [WRITER, 0, BACK], { scale: 2.1 }), second = world.actor("judge-other", [SECOND, 0, BACK], { scale: 2.1 }), small = world.actor("judge", [SMALL, 0, BACK + 0.2], { scale: 1.1 });
  const card = (words, who = "") => world.card(words, { w: W, who });
  const asked = [card("When did the Black Eagle", "reader"), card("Brewery change its name?", " ")], text = [card("The Old Truman Brewery, then", "passage"), card("known as the Black Eagle Brewery,", " "), card("was founded in 1724.", " ")], answer = card("It changed its name in 1724.", "answer");
  const refusal = card("I don't know.", "answer"); refusal.paint({ tone: WHITE });
  asked.forEach((o) => o.paint({ tone: WHITE })); text.forEach((o) => o.paint({ tone: GOLD }));
  const place = (o, at, size = 1) => { o.visible = size > 0.01; o.position.set(...at); o.scale.setScalar(Math.max(size, 0.01)); };
  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), arc = (at, k, high) => [at[0], at[1] + Math.sin(k * Math.PI) * high, at[2]];

  const kinds = [world.many("sound", 104), world.many("wrong", 96)], count = [[0, 0], [0, 0]];
  const all = GROUPS.flatMap(({ wrong, stop, n }) => Array.from({ length: n }, () => ({ wrong, stop })));
  all.forEach((d, i) => {
    d.home = [6 + (Math.floor(i / 10) - 9.5) * PITCH, 0, 0.6 + (i % 10) * PITCH]; d.wait = (i * 73 % 200) / 200;
    const n = count[d.stop][d.wrong]++, side = d.stop ? 2.6 : 9.4;
    d.end = [side + (d.wrong ? -1 : 1) * (0.24 + Math.floor(n / 9) * PITCH), 0, 0.6 + (n % 9) * PITCH];
  });

  function draw(t, step) {
    const tall = root.clientWidth <= 700, views = VIEWS[tall ? "tall" : "wide"];
    const [up, x, y, z, wide] = track(t, views.flatMap((v, i) => (i ? [[STARTS[i] - 0.1, views[i - 1]], [STARTS[i] + 1.3, v]] : [[0, v]])));
    world.look({ from: [0, up], at: [x, y, z], wide });

    // The papers lie before whoever reads them.
    const move = ramp(t, OTHER + 0.2, 1.3), desk = track(t, [[OTHER + 0.2, WRITER], [OTHER + 1.5, SECOND], [PLACES - 0.1, SECOND], [PLACES + 1, WRITER]]), away = 1 - ramp(t, ALL, 0.5), hop = Math.sin(move * Math.PI) * 0.5;
    asked.forEach((o, i) => { const k = ramp(t, 0.5 + i * 0.25, 0.7); place(o, [desk, (1 - k) * 0.9 + hop, FRONT + i * LINE], k * away); });
    text.forEach((o, i) => { const from = FIND + 1.4 + i * 0.25, k = ramp(t, from, 1.3), at = track(t, [[from, [SHELF, 0.6, -0.7]], [from + 1.3, [WRITER, 0, FRONT + (i + 2) * LINE + 0.12]]]); place(o, arc([t > OTHER ? desk : at[0], at[1] + hop, at[2]], k, 1.2), t < from ? 0 : track(t, [[from, 0.25], [from + 1.3, 1]]) * away); });
    const wrote = ramp(t, ANSWER + 1.2, 1.6), caught = ramp(t, OTHER + 3.1, 0.5), at = [desk, hop, FRONT + 5 * LINE + 0.24];
    answer.paint({ tone: WHITE, fill: RUST, over: caught, share: wrote }); place(answer, at, ramp(t, ANSWER + 1, 0.25) * away * (1 - ramp(t, OTHER + 4.6, 0.4)));
    place(refusal, at, ramp(t, OTHER + 4.9, 0.4) * (1 - ramp(t, ALL, 0.5)));

    // The 200 answers wait in one block, and each goes to its side.
    const here = ramp(t, ALL + 0.5, 0.6) * (1 - ramp(t, PLACES - 0.1, 0.5));
    kinds.forEach((m) => m.begin());
    if (here > 0.01) all.forEach((d) => { const from = ALL + 2 + d.wait * 2.4, k = ramp(t, from, 1.1); kinds[d.wrong].add(arc(track(t, [[from, d.home], [from + 1.1, d.end]]), k, 0.7), 0, 0.46 * here); });
    kinds.forEach((m) => m.end());
    const reads = (from, to) => ramp(t, from, 0.3) * (1 - ramp(t, to, 0.3)), busy = [Math.max(reads(ANSWER + 0.6, ANSWER + 2.8), reads(SELF + 0.6, SELF + 2.6)), Math.max(reads(OTHER + 1.6, OTHER + 3.4), reads(ALL + 1.8, ALL + 5)), reads(ALL + 1.8, ALL + 5)];
    [writer, second, small].forEach((o, i) => { o.act("interact-right", busy[i]); o.act("idle", 1 - busy[i]); });
    const joins = ramp(t, ALL + 0.4, 0.6); small.visible = joins > 0.01; small.scale.setScalar(Math.max(0.01, 1.1 * joins));

    const done = t > ALL + 5.6 && t < PLACES, last = t > PLACES + 1;
    const say = (key, words, spot, kind) => world.say(key, words, spot, kind);
    say("shelf", t > FIND + 0.6 && t < FIND + 5.9 ? "documents" : last ? `better search<br><small>86 made up, was 78</small>` : "", last ? [SHELF, 0, 0.3] : [SHELF, 0.8, -2.5], last ? "toy__below" : "");
    say("writer", t < FIND + 0.8 ? "the model" : t > SELF + 0.6 && t < OTHER ? `the same model<br><small>${t > SELF + 2.8 ? "lets it pass" : "checks"}</small>` : t > PLACES + 2.6 ? `an instruction<br><small>50 made up, was 86</small>` : "", [WRITER, 1.9, BACK - 0.4], t > SELF + 2.8 && t < OTHER ? "toy__late" : "");
    say("second", t > OTHER + 1 && t < ALL ? `another model<br><small>${t > OTHER + 3.1 ? "stops it" : "checks"}</small>` : t > PLACES + 4.2 ? `two checkers<br><small>stop 53 of 96</small>` : t > ALL + 0.8 && t < PLACES ? "another model" : "", t > PLACES + 1 ? [(SECOND + SMALL) / 2, 0, 0.3] : [SECOND, 1.9, BACK - 0.4], t > PLACES + 1 ? "toy__below" : "");
    say("small", t > ALL + 1 && t < PLACES ? "MiniCheck" : "", [SMALL, 1.05, BACK - 0.2]);
    say("stopped", done ? "stopped<br><small>53 made up, 31 good</small>" : "", [2.6, 0, 3.9], "toy__below"); say("through", done ? "reach the reader<br><small>43 made up, 73 good</small>" : "", [9.4, 0, 3.9], "toy__below toy__late");
  }
  let before = 0;
  story(root, world, SECONDS, (t, step) => { draw(t, step); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; [writer, second, small].forEach((o) => o.live(dt)); });
}
