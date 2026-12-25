/* The opening story of the Kimi K3 post, told with six words. A box is what the model keeps of a word, rust for the one word
   the story asks about. A worker reads: through all the boxes, or in one trip to a memory of four columns that never grows. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", TAN = "#f7ddab", RUST = "#e8a080", WORDS = ["Cat", "Miso", "naps", "in", "the", "sun"], NEW = ["my", "bed"];
const NAME = 1, SHARED = 4, COUNT = WORDS.length;  // the word asked about; the words the second request has in common
const KEEPS = [0.42, 0.58, 0.72, 0.85], HELD = 0.25;  // what each column keeps of its content at a new word; less of the name than this is gone
const SECONDS = [8, 8, 8.5, 7.5, 8, 7.5, 9, 10];
const STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0));
const X = (i) => (i - (COUNT - 1) / 2) * 1.45;
const arc = (from, to, k, high) => from.map((v, j) => v + (to[j] - v) * k + (j === 1 ? Math.sin(k * Math.PI) * high : 0));

/* Where the camera looks in each step: from above by this angle, at this point, and how wide. */
const WIDE = [[48, 0, 0.3, 0.4, 10], [48, 0, 0.5, -0.1, 9.8], [56, 0, 0, -0.55, 11.4], [48, 0, 0.5, -0.1, 9.8], [52, 0, 0.2, 0.4, 11], [56, 0, 0, -0.1, 10.6], [56, -0.3, 0, -0.1, 11.4], [56, 0, 0, 0.1, 10.8]];
const TALL = [[62, 0, 0.3, 0.4, 9.4], [60, 0, 0.3, -0.2, 9.6], [66, 0, 0, -0.55, 9.6], [60, 0, 0.3, -0.2, 9.4], [66, 0, 0, 0.1, 9.4], [64, 0, 0, -0.1, 9.6], [64, -0.3, 0, -0.1, 10.8], [66, 0, 0, 0.2, 10.4]];

export async function mount(root) {
  const world = await stage(root.querySelector(".toy"), () => ({ from: [0, 46], at: [0, 0, 0], wide: 11 }), { cast: ["/assets/toys/worker.glb", "/assets/toys/experts.glb", "/assets/toys/kimi.glb"], reach: 8 });
  await document.fonts.load("600 20px Mulish");
  const all = [];
  const put = (name) => { const o = world.put(name); all.push(o); return o; };
  const card = (words, w = 1) => { const o = world.card(words, { w }); all.push(o); return o; };
  const notes = () => WORDS.map((_, i) => put(i === NAME ? "mark" : "kvbox"));
  const row = WORDS.map((w) => card(w)), race = WORDS.map((w) => card(w)), second = NEW.map((w) => card(w)), asked = card("name?", 1.4), answer = card("Miso", 1.4);
  const kept = notes(), behind = notes(), others = [notes(), notes(), notes(), notes()], loose = put("kvbox"), knife = put("slab");
  /* A memory: four columns that each stand on a plate. Its size on the floor is always the same. */
  const memory = () => KEEPS.map(() => ({ plate: put("plate"), rust: put("mark"), tan: put("kvbox") }));
  const main = memory(), saved = memory(), small = [memory(), memory(), memory()], fourth = memory();
  const narrow = () => root.clientWidth <= 700;
  const reader = world.actor("worker", [0, 0, 0], { scale: 1.25 }), runner = world.actor("worker", [0, 0, 0], { scale: 1.25 });
  all.push(reader, runner);
  [reader, runner].forEach((o) => { o.act("holding-both", 1); o.live(0); });
  let time = 0;

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]);
  const place = (o, at, size = 1, tall = size, deep = size) => { o.visible = size > 0.01 && tall > 0.01; o.position.set(...at); o.scale.set(Math.max(size, 0.01), Math.max(tall, 0.01), Math.max(deep, 0.01)); };
  const paint = (c, at, tone, size = 1.4) => { c.paint({ tone }); place(c, at, size); };
  const tone = (i, read) => (i === NAME ? RUST : read ? TAN : WHITE);

  /* What a column holds after n words: what is left of the name, and everything else. n may lie between two words. */
  const holds = (keep, n) => {
    const at = (m) => { let rust = 0, rest = 0; for (let i = 0; i < m; i++) { const left = keep ** (m - 1 - i); if (i === NAME) rust = left; else rest += left; } return [rust < HELD ? 0 : rust, rest]; };
    const low = Math.floor(n), a = at(low), b = at(low + 1), k = n - low;
    return a.map((v, j) => v + (b[j] - v) * k);
  };
  function fill(cols, [x, y, z], n, size = 1) {
    cols.forEach(({ plate, rust, tan }, c) => {
      const at = x + (c - 1.5) * 1.35 * size, [name, rest] = holds(KEEPS[c], n), high = name * 1.15 * size, more = rest * 0.2 * size;
      place(plate, [at, y, z], 2 * size, 0.45 * size, 2.3 * size);
      place(rust, [at, y + 0.24 * size, z], 1.25 * size, high / 0.55, 1.25 * size);
      place(tan, [at, y + 0.24 * size + high, z], 1.2 * size, more / 0.55, 1.2 * size);
    });
  }
  const walk = (o, at, moving) => place(o, [at[0], at[1] + (moving ? Math.abs(Math.sin(time * 9)) * 0.08 : 0), at[2]], 1.25);

  // Each step draws its own stage from nothing; u is the time since it began.
  const names = ["notes", "reading", "memory", "slow", "fast", "a", "b", "gone", "s0", "s1", "s2", "s3", "cut", "whole", "saved", "old", "new", "w0", "w1", "w2", "w3"];
  const STEPS = [
    // Full attention: a box for every word, and all of them are read for the next one.
    (u, said) => {
      const walkBack = ramp(u, 4.4, 2.4), here = track(walkBack, [[0, X(COUNT - 1)], [1, X(0)]]);
      WORDS.forEach((_, i) => {
        const from = 0.4 + i * 0.6, k = ramp(u, from + 0.2, 0.6), hop = u > 4.4 && u < 6.9 ? Math.max(0, 1 - Math.abs(X(i) - here) / 0.9) : 0;
        paint(row[i], [X(i), 0, 2.1], tone(i, u > from + 0.2), 1.4 * ramp(u, from - 0.3, 0.3));
        place(kept[i], arc([X(i), 0.15, 2.1], [X(i), hop * 0.55, -0.7], k, 1), 1.4 * ramp(u, from + 0.2, 0.15));
      });
      walk(reader, [u < 4.4 ? track(u, [[0.4, X(0)], [3.4, X(COUNT - 1)]]) : here, 0, 1], (u > 0.4 && u < 3.4) || (u > 4.4 && u < 6.8));
      said.notes = u > 1.4 && ["one box per word", [0, 1, -1.2]];
      said.reading = u > 4.8 && ["reads every box", [0, 0, 2.8], "toy__below toy__late"];
    },
    // The fixed memory: every word fades what is there and adds itself.
    (u, said) => {
      const each = 0.95, from = 0.8, n = Math.min(COUNT, Math.max(0, (u - from) / each)), i = Math.min(COUNT - 1, Math.floor(n)), k = Math.min(1, (n - i) / 0.7);
      WORDS.forEach((_, j) => paint(row[j], [X(j), 0, 2.1], tone(j, j < n)));
      fill(main, [0, 0, -0.8], n);
      if (u > from && n < COUNT) place(loose, arc([X(i), 0.15, 2.1], [0, 1.4, -0.8], k, 0.8), 1.3 * (1 - ramp(k, 0.8, 0.2)));
      walk(reader, [3.7, 0, -0.5], false);
      said.memory = u > 0.6 && ["memory<br><small>never grows</small>", [-3.8, 0, -0.6]];
      said.fast = u > 4 && ["forgets<br>fast", [-2.03, 0, 0.3], "toy__below"];
      said.slow = u > 4 && ["forgets<br>slowly", [2.03, 0, 0.3], "toy__below"];
    },
    // The same words both ways, at the same pace: a trip through all the boxes, or one trip to the memory.
    (u, said) => {
      const PACE = 0.3, t = Math.max(0, u - 0.9) / PACE, done = (i) => (i + 1) * (i + 2) / 2;  // boxes read when word i is finished
      let w = 0; while (w < COUNT && t >= done(w)) w++;
      const inWord = w < COUNT ? t - done(w - 1) : 0, here = w < COUNT ? X(Math.max(0, w - Math.floor(inWord))) : X(COUNT - 1), fast = Math.min(COUNT, t);
      WORDS.forEach((_, i) => {
        paint(race[i], [X(i), 0, -2.5], tone(i, i < w)); paint(row[i], [X(i), 0, 1.75], tone(i, i < fast));
        const hop = w < COUNT && u > 0.9 && i <= w && Math.floor(inWord) === w - i ? 0.5 : 0;
        place(behind[i], [X(i), hop, -3.8], i < w || (i === w && u > 0.9) ? 1.4 : 0);
      });
      walk(runner, [here, 0, -3.15], w < COUNT && u > 0.9);
      fill(main, [0, 0, 0.2], fast, 0.8);
      const trip = fast < COUNT ? Math.sin((fast % 1) * Math.PI) : 0;
      walk(reader, [X(Math.min(COUNT - 1, Math.floor(fast))), 0, 1 - trip * 0.5], fast < COUNT && u > 0.9);
      said.a = u > 0.3 && [`a box per word<br><small>${w < COUNT ? "still reading" : "done"}</small>`, [0, 0, -1.9], "toy__below"];
      said.b = u > 0.3 && [`fixed memory<br><small>${fast < COUNT ? "reading" : "done"}</small>`, [0, 0, 2.4], "toy__below toy__late"];
    },
    // Many words later no column holds the name.
    (u, said) => {
      const n = track(u, [[0.8, COUNT], [4.6, 20]]), k = (u * 2.2) % 1;
      WORDS.forEach((_, i) => paint(row[i], [X(i), 0, 2.1], tone(i, true), 1.4 * (1 - ramp(u, 4.6, 0.5))));
      fill(main, [0, 0, -0.8], n);
      if (u > 0.8 && u < 4.6) place(loose, arc([X(5) + 0.4, 0.2, 1.6], [0, 1.6, -0.8], k, 0.6), 1.3 * (1 - ramp(k, 0.8, 0.2)));
      paint(asked, [0, 0, 2.1], WHITE, 1.3 * ramp(u, 5, 0.4));
      walk(reader, [track(u, [[5, X(5)], [6, 1.6]]), 0, 1.4], u > 5 && u < 6);
      said.memory = u > 1 && u < 4.6 && ["many more words", [0, 0, 0.3], "toy__below"];
      said.gone = u > 5.6 && ["the name is gone", [0, 0, 0.3], "toy__below toy__late"];
    },
    // Three layers with a memory, then one that has every box, in reading order.
    (u, said) => {
      const at = [[-2.3, -2.4], [2.3, -2.4], [-2.3, 1.1], [2.3, 1.1]], size = 0.7;
      at.slice(0, 3).forEach(([x, z], s) => fill(small[s], [x, 0, z], 20, size));
      const front = at.map(([x, z]) => [x, 0, z + 1.7]), last = at[3], go = [0, 1].map((j) => track(u, [[0.8, front[0][j * 2]], [1.6, front[0][j * 2]], [2.2, front[1][j * 2]], [2.7, front[1][j * 2]], [3.3, front[2][j * 2]], [3.8, front[2][j * 2]], [4.4, front[3][j * 2]]])), found = ramp(u, 4.7, 0.9);
      WORDS.forEach((_, i) => {
        const home = [last[0] + (i % 3 - 1) * 0.72, 0, last[1] - 0.45 + Math.floor(i / 3) * 0.85];
        place(kept[i], i === NAME ? arc(home, [front[3][0], 0.2, front[3][2]], found, 1.6) : home, 1.2 * (i === NAME ? 1 - ramp(u, 5.5, 0.2) : 1));
      });
      paint(asked, [go[0], 0, go[1]], WHITE, u < 5.6 ? 1.3 : 0); paint(answer, front[3], RUST, u < 5.6 ? 0 : 1.3);
      at.forEach(([x, z], s) => { said[`s${s}`] = [s < 3 ? "memory" : "every box", [x, 0, z + 0.75], s < 3 ? "toy__below" : "toy__below toy__late"]; });
    },
    // A second request: the boxes can be cut where it differs, the memory cannot.
    (u, said) => {
      const change = ramp(u, 1.2, 0.5), away = ramp(u, 3, 0.9), cut = (X(SHARED - 1) + X(SHARED)) / 2;
      WORDS.forEach((_, i) => {
        const gone = i >= SHARED;
        paint(row[i], [X(i), 0, 2.1], tone(i, true), 1.4 * (gone ? 1 - change : 1));
        place(kept[i], [X(i), gone ? away * 1.5 : 0, 0.3 - (gone ? away * 0.6 : 0)], 1.4 * (gone ? 1 - ramp(u, 3.4, 0.6) : 1));
      });
      second.forEach((c, i) => paint(c, [X(SHARED + i), 0, 2.1], WHITE, 1.4 * change));
      place(knife, [cut, 0, 1], 0.14 * ramp(u, 2.4, 0.3), 1.6 * ramp(u, 2.4, 0.3), 5 * ramp(u, 2.4, 0.3));
      const shake = u > 4.6 && u < 5.8 ? Math.sin(u * 28) * 0.1 : 0;
      fill(main, [shake, 0, -2.3], COUNT, 0.85);
      said.old = u > 1.8 && ["same start", [X(1.5), 0, 2.6], "toy__below"];
      said.new = u > 1.8 && ["differs", [X(4.5), 0, 2.6], "toy__below toy__late"];
      said.cut = u > 3.9 && ["boxes<br><small>can be cut</small>", [X(4.6), 0, 0.6]];
      said.whole = u > 4.6 && ["memory<br><small>can't be cut</small>", [-3.9, 0, -2.1], "toy__late"];
    },
    // So a copy of the memory is saved on the way, and the second request starts from it.
    (u, said) => {
      const n = track(u, [[0.4, 0], [2, SHARED], [3, SHARED], [3.8, COUNT]]);
      const load = ramp(u, 5.4, 1), more = track(u, [[6.8, SHARED], [7.8, COUNT]]), back = u >= 4.6, copied = ramp(u, 2.1, 0.8);
      WORDS.forEach((_, i) => paint(row[i], [X(i), 0, 2.1], tone(i, i < (back ? SHARED : n)), 1.4 * (i >= SHARED && back ? 1 - ramp(u, 4.6, 0.4) : 1)));
      second.forEach((c, i) => paint(c, [X(SHARED + i), 0, 2.1], tone(2, more > SHARED + i + 0.5), 1.4 * ramp(u, 4.8, 0.4)));
      if (u < 5.2) fill(main, [0, 0, -1.6], back ? COUNT : n, 0.85 * (1 - ramp(u, 4.7, 0.4)));
      if (u >= 6.4) fill(main, [0, 0, -1.6], more, 0.85);
      const aside = [-3.9, 0, 0.1];
      if (u > 2.1) fill(saved, arc([0, 0, -1.6], aside, copied, 1.5), SHARED, 0.85 - 0.25 * copied);
      // What flies back is the saved copy itself, and it stays saved.
      if (u >= 5.4 && u < 6.4) fill(main, arc(aside, [0, 0, -1.6], load, 1.8), SHARED, 0.6 + 0.25 * load);
      walk(reader, [track(u, [[0.4, X(0)], [2, X(SHARED - 1)], [3, X(SHARED - 1)], [3.8, X(5)], [4.6, X(5)], [5.2, X(SHARED)], [6.8, X(SHARED)], [7.8, X(5)]]), 0, 0.7], (u < 2) || (u > 6.8 && u < 7.8));
      said.saved = u > 2.9 && ["saved copy", [aside[0], 0, 0.7], "toy__below"];
      said.new = u > 7.8 && ["only these are read", [X(4), 0, 2.6], "toy__below toy__late"];
    },
    // Four ways to carry a long text, each with the same six boxes.
    (u, said) => {
      const AT = [[-2.6, -2.2], [2.6, -2.2], [-2.6, 1.3], [2.6, 1.3]], beside = (s, i) => [AT[s][0] + (i - 2.5) * 0.72, 0, AT[s][1]];
      const shrink = ramp(u, 1, 1.2), slid = track(u, [[2.4, 1], [4.4, COUNT - 1]]), pick = u > 4.6 ? Math.abs(Math.sin((u - 4.6) * 2.4)) : 0, n = track(u, [[6.2, 0], [9, COUNT]]);
      WORDS.forEach((_, i) => {
        place(others[0][i], beside(0, i), 1.15 - 0.55 * shrink);
        place(others[1][i], beside(1, i), 1.15 * Math.max(0, Math.min(1, i - slid + 2)));
        const chosen = i === NAME || i === 4;
        place(others[2][i], [beside(2, i)[0], chosen ? (u > 9 ? 0.55 : pick * 0.55) : 0, AT[2][1]], 1.15);
        const k = Math.max(0, Math.min(1, (n - i) * 1.4));
        place(others[3][i], arc(beside(3, i), [AT[3][0], 0.4, AT[3][1]], k, 0.8), 1.15 * (1 - ramp(k, 0.75, 0.25)));
      });
      if (u > 6.2) fill(fourth, [AT[3][0], 0, AT[3][1]], n, 0.55);
      const who = ["smaller boxes<br><small>DeepSeek-V2</small>", "recent words only<br><small>Gemma 3</small>", "picked words<br><small>DeepSeek-V3.2</small>", "fixed memory<br><small>Qwen3-Next, Kimi K3</small>"];
      who.forEach((words, s) => { said[`w${s}`] = [words, [AT[s][0], 0, AT[s][1] + 0.65], s === 3 ? "toy__below toy__late" : "toy__below"]; });
    },
  ];

  function draw(t, step) {
    time = t;
    const views = narrow() ? TALL : WIDE;
    const [up, x, y, z, wide] = track(t, views.flatMap((v, i) => (i ? [[STARTS[i] - 0.1, views[i - 1]], [STARTS[i] + 0.9, v]] : [[0, v]])));
    world.look({ from: [0, up], at: [x, y, z], wide });
    all.forEach((o) => { o.visible = false; });
    const said = {};
    STEPS[step](t - STARTS[step], said);
    names.forEach((key) => world.say(key, ...(said[key] || [""])));
  }
  story(root, world, SECONDS, draw);
}
