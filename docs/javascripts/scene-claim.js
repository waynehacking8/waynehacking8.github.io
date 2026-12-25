/* The opening picture of the RAG post: one question of the run from the search to the check, all 200 answers, and the
   same question again with the instruction. White: a question and an honest answer. Gold: what the documents say, and a
   sound answer. Rust: wrong. Green: what guards against it. GROUPS are the counts of the post's table for
   "Llama-3.1-8B or MiniCheck", and PAIR those of the second test: they show how many, and no single answer. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", GOLD = "#f2b452", RUST = "#d98a62", GREEN = "#b7cb9d", W = 7.2, LINE = 0.68;
const GROUPS = [{ wrong: 1, stop: 1, n: 53 }, { wrong: 1, stop: 0, n: 43 }, { wrong: 0, stop: 1, n: 31 }, { wrong: 0, stop: 0, n: 73 }];
const PAIR = [{ x: -5.4, wrong: 86 }, { x: -1, wrong: 50 }];
const SECONDS = [5.2, 6.4, 6.4, 6.2, 7, 9.4, 7.4, 8], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, FIND, ANSWER, SELF, OTHER, ALL, RULE, BOTH] = STARTS;
const SHELF = -7.4, WRITER = -1.6, SECOND = 5.6, SMALL = 8, BACK = -1.1, FRONT = 0.55, PITCH = 0.33;

const near = [50, WRITER, 0, 1.15, 12.8], over = [46, -3, 0, 1.2, 14.4], judge = [50, SECOND, 0, 1.15, 12.8], crowd = [50, 6, 0, 1.5, 14], ruled = [50, WRITER, 0, 1.55, 13.4], both = [50, WRITER, 0, 1.6, 12];
const VIEWS = { wide: [[50, WRITER, 0, 0.35, 10.4], over, near, near, judge, crowd, ruled, both], tall: [[54, WRITER, 0, 0.4, 8.6], [52, -3.2, 0, 1.2, 13], [54, WRITER, 0, 0.95, 10.4], [54, WRITER, 0, 0.95, 10.4], [54, SECOND, 0, 0.95, 10.4], [54, 6, 0, 1.7, 13], [54, WRITER, 0, 1.4, 10.6], [54, WRITER, 0, 1.6, 9.6]] };

export async function mount(root) {
  const world = await stage(root.querySelector(".toy"), () => ({ from: [0, 47], at: [WRITER, 0, 0.7], wide: 9 }), { cast: ["/assets/toys/servers.glb", "/assets/toys/rag.glb", "/assets/toys/rag-people.glb"], reach: 12 });
  await document.fonts.load("600 20px Mulish");
  const shelf = [[-0.75, -1.9], [0.75, -1.9], [-0.75, -0.7], [0.75, -0.7]].map(([x, z]) => world.put("server", [SHELF + x, 0, z], { scale: 0.72 }));
  const writer = world.actor("judge", [WRITER, 0, BACK], { scale: 2.1 }), second = world.actor("judge-other", [SECOND, 0, BACK], { scale: 2.1 }), small = world.actor("judge-other", [SMALL, 0, BACK + 0.2], { scale: 1.1 });
  const card = (words, who = "") => world.card(words, { w: W, who, size: 0.33 });
  const asked = [card("When did the Black Eagle", "asked"), card("Brewery change its name?", " ")], text = [card("The Old Truman Brewery, then", "found"), card("known as the Black Eagle Brewery,", " "), card("was founded in 1724.", " ")], answer = card("It changed its name in 1724.", "answer");
  const refusal = card("I don't know.", "answer"); refusal.paint({ tone: WHITE });
  const rule = card("Not there? Say you don't know.", "added"); rule.paint({ tone: GREEN });
  asked.forEach((o) => o.paint({ tone: WHITE })); text.forEach((o) => o.paint({ tone: GOLD }));
  const place = (o, at, size = 1) => { o.visible = size > 0.01; o.position.set(...at); o.scale.setScalar(Math.max(size, 0.01)); };
  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), arc = (at, k, high) => [at[0], at[1] + Math.sin(k * Math.PI) * high, at[2]];

  const kinds = [world.many("sound", 104), world.many("wrong", 136)], count = [[0, 0], [0, 0]];
  const all = GROUPS.flatMap(({ wrong, stop, n }) => Array.from({ length: n }, () => ({ wrong, stop })));
  all.forEach((d, i) => {
    d.home = [6 + (Math.floor(i / 10) - 9.5) * PITCH, 0, 0.6 + (i % 10) * PITCH]; d.wait = (i * 73 % 200) / 200;
    const n = count[d.stop][d.wrong]++, side = d.stop ? 2.5 : 8.7;
    d.end = [side + (d.wrong ? -1 : 1) * (0.24 + Math.floor(n / 9) * PITCH), 0, 0.6 + (n % 9) * PITCH];
  });

  function draw(t, step) {
    const tall = root.clientWidth <= 700, views = VIEWS[tall ? "tall" : "wide"];
    const [up, x, y, z, wide] = track(t, views.flatMap((v, i) => (i ? [[STARTS[i], views[i - 1]], [STARTS[i] + (STARTS[i] === RULE ? 0.01 : 1.3), v]] : [[0, v]])));
    world.look({ from: [0, up], at: [x, y, z], wide });

    // The papers lie before whoever reads them.
    const move = ramp(t, OTHER + 0.2, 1.3), desk = track(t, [[OTHER + 0.2, WRITER], [OTHER + 1.5, SECOND], [RULE - 0.1, SECOND], [RULE, WRITER]]), again = ramp(t, RULE + 0.4, 0.6), away = 1 - ramp(t, ALL, 0.5) + again - ramp(t, BOTH, 0.4), row = t > RULE - 0.1 ? LINE + 0.12 : 0, hop = Math.sin(move * Math.PI) * 0.5;
    asked.forEach((o, i) => { const k = ramp(t, 0.5 + i * 0.25, 0.7); place(o, [desk, (1 - k) * 0.9 + hop, FRONT + i * LINE + row], k * away); });
    text.forEach((o, i) => { const from = FIND + 1.4 + i * 0.25, k = ramp(t, from, 1.3), at = track(t, [[from, [SHELF, 0.6, -0.7]], [from + 1.3, [WRITER, 0, FRONT + (i + 2) * LINE + 0.12]]]); place(o, arc([t > OTHER ? desk : at[0], at[1] + hop, at[2] + row], k, 1.2), t < from ? 0 : track(t, [[from, 0.25], [from + 1.3, 1]]) * away); });
    const wrote = ramp(t, ANSWER + 1.2, 1.6), wrong = ramp(t, ANSWER + 4, 0.6), at = [desk, hop, FRONT + 5 * LINE + 0.24 + row];
    answer.paint({ tone: WHITE, fill: RUST, over: wrong, share: wrote }); place(answer, at, ramp(t, ANSWER + 1, 0.25) * (1 - ramp(t, OTHER + 4, 0.4)));
    const late = t > RULE; refusal.paint({ tone: WHITE, share: late ? ramp(t, RULE + 4, 0.9) : 1 }); place(refusal, at, late ? ramp(t, RULE + 3.8, 0.25) * (1 - ramp(t, BOTH, 0.4)) : ramp(t, OTHER + 4.4, 0.4) * (1 - ramp(t, ALL, 0.5)));
    const adds = ramp(t, RULE + 1.6, 0.7); place(rule, [WRITER, (1 - adds) * 0.9, FRONT], adds * (1 - ramp(t, BOTH, 0.4)));
    const shown = ramp(t, FIND, 0.5) * (1 - ramp(t, ANSWER, 0.5)); shelf.forEach((o) => { o.visible = shown > 0.15; o.scale.setScalar(Math.max(0.01, 0.72 * shown)); });

    // The 200 answers wait in one block, and each goes to its side.
    const here = ramp(t, ALL + 0.5, 0.6) * (1 - ramp(t, RULE - 0.1, 0.5));
    kinds.forEach((m) => m.begin());
    if (here > 0.01) all.forEach((d) => { const from = ALL + 3.4 + d.wait * 2, k = ramp(t, from, 1.1); kinds[d.wrong].add(arc(track(t, [[from, d.home], [from + 1.1, d.end]]), k, 0.7), 0, 0.46 * here); });
    const pairs = t > BOTH; if (pairs) PAIR.forEach(({ x, wrong }, n) => { for (let i = 0; i < 100; i++) { const k = ramp(t, BOTH + 0.6 + n * 1.8 + i * 0.012, 0.3); if (k > 0.01) kinds[i < wrong ? 1 : 0].add([x + Math.floor(i / 10) * PITCH, (1 - k) * 0.6, 0.3 + (i % 10) * PITCH], 0, 0.46 * k); } });
    kinds.forEach((m) => m.end());
    const reads = (from, to) => ramp(t, from, 0.3) * (1 - ramp(t, to, 0.3)), busy = [Math.max(reads(ANSWER + 0.6, ANSWER + 2.8), reads(SELF + 0.6, SELF + 2.6), reads(RULE + 2.6, RULE + 4.8)), Math.max(reads(OTHER + 1.6, OTHER + 3.4), reads(ALL + 3, ALL + 5.8)), reads(ALL + 3, ALL + 5.8)];
    [writer, second, small].forEach((o, i) => { o.act("interact-right", busy[i]); o.act("idle", 1 - busy[i]); });
    const size = (o, full, k) => { o.visible = k > 0.01; o.scale.setScalar(Math.max(0.01, full * k)); }, guards = ramp(t, OTHER, 0.5) * (1 - ramp(t, RULE - 0.3, 0.3));
    size(writer, 2.1, 1 - ramp(t, OTHER, 0.5) + ramp(t, RULE, 0.5) - ramp(t, BOTH, 0.4)); size(second, 2.1, guards); size(small, 1.1, ramp(t, ALL + 0.4, 0.6) * guards);

    const say = (key, words, spot, kind) => world.say(key, words, spot, kind), on = (from, to) => t > from && t < to, sorted = on(ALL + 6.6, RULE), waits = on(ALL + 1.2, ALL + 3.3);
    say("shelf", on(FIND + 1.2, ANSWER) ? "documents" : "", [SHELF, 0.8, -2.5]);
    say("writer", t < FIND + 0.8 ? "the model" : on(SELF + 0.6, OTHER) ? `the same model<br><small>${t > SELF + 2.8 ? "lets it pass" : "checks"}</small>` : on(RULE + 0.8, BOTH) ? "the first model" : "", [WRITER, 1.9, BACK - 0.4]);
    say("second", on(OTHER + 1, ALL) ? `another model<br><small>${t > OTHER + 3.4 ? "stops it" : "checks"}</small>` : on(ALL + 0.8, RULE) ? "another model" : "", [SECOND, 1.9, BACK - 0.4]);
    say("small", on(ALL + 1, RULE) ? "small checker" : "", [SMALL + 0.4, 1.05, BACK - 0.2]);
    say("stopped", waits ? "96 wrong" : sorted ? "stopped<br><small>53 wrong, 31 good</small>" : "", [waits ? 4.2 : 2.5, 0, 3.9], "toy__below");
    say("through", waits ? "104 good" : sorted ? "reach the reader<br><small>43 wrong, 73 good</small>" : "", [waits ? 7.7 : 9, 0, 3.9], "toy__below");
    PAIR.forEach(({ x, wrong }, n) => say("pair" + n, t > BOTH + 2 + n * 1.8 ? `${n ? "with" : "without"} the line<br><small>${wrong} of 100 made up</small>` : "", [x + 1.5, 0, 3.6], "toy__below"));
  }
  let before = 0;
  story(root, world, SECONDS, (t, step) => { draw(t, step); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; [writer, second, small].forEach((o) => o.live(dt)); });
}
