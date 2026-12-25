/* The opening story of the Kimi K3 post, told with one short sentence. A box is what the model keeps of a word, rust for the
   one word the story asks about. A worker reads: through all the boxes, or carrying each word into a memory that never grows. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", TAN = "#f7ddab", RUST = "#e8a080";
const WORDS = ["Cat", "Miso", "naps", "in", "the", "sun"], LATER = ["then", "she", "gets", "up", "to", "eat"], NEW = ["my", "bed"];
const NAME = 1, GIVEN = 3, SHARED = 4, COUNT = WORDS.length;  // the word asked about; the words given at first; those two chats share
const KEEPS = [0.42, 0.58, 0.72, 0.85], HELD = 0.25;  // what each column keeps of its content at a new word; less of the name than this is gone
const SECONDS = [8.5, 8.5, 6.5, 8.5, 8, 8, 9, 16];
const STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0));
const X = (i) => (i - (COUNT - 1) / 2) * 1.46;
const arc = (from, to, k, high) => from.map((v, j) => v + (to[j] - v) * k + (j === 1 ? Math.sin(k * Math.PI) * high : 0));

/* Where the camera looks: [seconds into the step, [from above by this angle, at x, y, z, how wide]]. */
const WIDE = [
  [[0, [46, 0, 0, 0.2, 9.6]]],
  [[0, [44, 0, 0, -0.1, 10]]],
  [[0, [42, 0, 0, 0.2, 10]]],
  [[0, [46, 0, 0, 0.7, 9.8]], [2, [46, 0, 0, 0.7, 9.8]], [3, [34, 0, 1, -0.8, 6.6]]],
  [[0, [52, 0, 0, -0.1, 9.4]]],
  [[0, [50, 0, 0, 0.1, 9.8]]],
  [[0, [46, 0, 0, 0.1, 9.8]]],
  [[0, [44, 0, 0, -0.55, 8.4]], [12.8, [44, 0, 0, -0.55, 8.4]], [13.6, [58, 0, 0, -0.15, 10]]],
];
const TALL = [
  [[0, [56, 0, 0, 0.45, 9.6]]],
  [[0, [52, 0, 0, -0.1, 10]]],
  [[0, [50, 0, 0, 0.3, 10]]],
  [[0, [56, 0, 0, 0.7, 10.4]], [2, [56, 0, 0, 0.7, 10.4]], [3, [42, 0, 0, -0.8, 6.8]]],
  [[0, [60, 0, 0, -0.1, 9.2]]],
  [[0, [60, 0, 0, 0.2, 9.8]]],
  [[0, [56, 0, 0, 0.1, 9.8]]],
  [[0, [52, 0, 0, -0.5, 7.8]], [12.8, [52, 0, 0, -0.5, 7.8]], [13.6, [66, 0, 0, -0.15, 9.8]]],
];
const CAMERA = (views) => views.flatMap((keys, i) => [
  ...(i ? [[STARTS[i] - 0.1, views[i - 1].at(-1)[1]], [STARTS[i] + 0.9, keys[0][1]]] : [[0, keys[0][1]]]),
  ...keys.slice(1).map(([u, view]) => [STARTS[i] + u, view]),
]);

export async function mount(root) {
  const world = await stage(root.querySelector(".toy"), () => ({ from: [0, 46], at: [0, 0, 0], wide: 10 }), { cast: ["/assets/toys/worker.glb", "/assets/toys/experts.glb", "/assets/toys/kimi.glb"], reach: 8 });
  await document.fonts.load("600 20px Mulish");
  const all = [];
  /* The corners of a part as it was made, standing at the origin: what it covers on the screen is read from them. */
  const keep = (o, name) => {
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    o.updateMatrixWorld(true);
    o.traverse((m) => {
      if (!m.isMesh) return;
      m.geometry.computeBoundingBox();
      const { min, max } = m.geometry.boundingBox, e = m.matrixWorld.elements;
      for (let c = 0; c < 8; c++) {
        const [x, y, z] = [c & 1 ? max.x : min.x, c & 2 ? max.y : min.y, c & 4 ? max.z : min.z];
        for (let j = 0; j < 3; j++) { const v = e[j] * x + e[j + 4] * y + e[j + 8] * z + e[j + 12]; low[j] = Math.min(low[j], v); high[j] = Math.max(high[j], v); }
      }
    });
    Object.assign(o.userData, { name, low, high });
    all.push(o); return o;
  };
  const put = (name) => keep(world.put(name), name);
  const card = (words, w = 1.25) => { const o = keep(world.card(words, { w, size: 0.36 }), words); o.userData.card = true; return o; };
  const box = (i) => put(i === NAME ? "mark" : "kvbox");
  const notes = () => WORDS.map((_, i) => box(i));
  /* A memory: four columns that each stand on a plate. Its size on the floor is always the same. */
  const memory = () => KEEPS.map(() => ({ plate: put("plate"), rust: put("mark"), tan: put("kvbox") }));

  const row = WORDS.map((w) => card(w)), later = LATER.map((w) => card(w)), second = [...WORDS.slice(0, SHARED), ...NEW].map((w) => card(w));
  const asked = card("name?", 1.5), answer = card("Miso", 1.5);
  const kept = notes(), loose = put("kvbox"), copy = put("mark");
  const stacks = WORDS.map((_, i) => Array.from({ length: i + 1 }, (_, k) => box(k))), reads = WORDS.map(() => ({ plate: put("plate"), tan: put("kvbox") }));
  const main = memory(), saved = memory(), incoming = memory(), small = [memory(), memory(), memory()];
  /* The four ways to carry a long text, each with what it keeps and its own question and answer. */
  const ways = [0, 1, 2, 3].map((s) => ({ front: notes(), back: s === 1 ? notes() : [], cols: s === 3 ? memory() : [], copy: put("mark"), other: put("kvbox"), asked: card("name?", 1.5), answer: card("Miso", 1.5) }));
  // The worker's skin is drawn from its bones, so its corners are given here.
  const worker = () => { const o = world.actor("worker", [0, 0, 0], { scale: 1.25 }); Object.assign(o.userData, { name: "worker", low: [-0.3, 0, -0.2], high: [0.3, 0.95, 0.2] }); o.act("holding-both", 1); o.live(0); all.push(o); return o; };
  const reader = worker();
  const narrow = () => root.clientWidth <= 700;
  let time = 0, up = 46;

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]);
  const place = (o, at, size = 1, tall = size, deep = size) => { o.visible = size > 0.01 && tall > 0.01; o.position.set(...at); o.scale.set(Math.max(size, 0.01), Math.max(tall, 0.01), Math.max(deep, 0.01)); };
  const paint = (c, at, tone, size = 1.08) => { c.paint({ tone }); place(c, at, size); };
  const tone = (i, read) => (i === NAME ? RUST : read ? TAN : WHITE);
  const walk = (x, z, moving) => place(reader, [x, moving ? Math.abs(Math.sin(time * 9)) * 0.08 : 0, z], 1.25);

  /* What a column holds after n words: what is left of the name, and everything else. n may lie between two words. */
  const holds = (keeps, n) => {
    const after = (m) => { let rust = 0, rest = 0; for (let i = 0; i < m; i++) { const left = keeps ** (m - 1 - i); if (i === NAME) rust = left; else rest += left; } return [rust < HELD ? 0 : rust, rest]; };
    const low = Math.floor(n), a = after(low), b = after(low + 1), k = n - low;
    return a.map((v, j) => v + (b[j] - v) * k);
  };
  function fill(cols, [x, y, z], n, size = 1, left = 1) {
    cols.forEach(({ plate, rust, tan }, c) => {
      const at = x + (c - 1.5) * 1.35 * size, [name, rest] = holds(KEEPS[c], n), high = name * left * 1.9 * size, more = rest * 0.18 * size;
      place(plate, [at, y, z], 2 * size, 0.45 * size, 2.3 * size);
      place(tan, [at, y + 0.24 * size, z], 1.2 * size, more / 0.55, 1.2 * size);
      place(rust, [at, y + 0.24 * size + more, z], 1.25 * size, high / 0.55, 1.25 * size);
    });
  }
  /* The worker takes the box of a word from its card and carries it into the memory; k is how far it is, from 0 to 1. */
  function carry(k, x, next, [mx, mz]) {
    const go = ramp(k, 0, 0.55), back = ramp(k, 0.68, 0.32), at = k < 0.68 ? [x + (mx - x) * go, 0.9 + (mz - 0.9) * go] : [mx + (next - mx) * back, mz + (0.9 - mz) * back];
    walk(...at, k > 0 && k < 1);
    if (k > 0 && k < 0.7) place(loose, arc([at[0], 1.25, at[1]], [mx, 0.7, mz - 0.6], ramp(k, 0.55, 0.15), 0.5), 1.2);
  }

  /* One way at [x, z], drawn f times as large; v is the time since it began, and it ends by naming the word. */
  function way(s, [x, z], f, v, card = 1.5) {
    const { front, back, cols, copy, other, asked, answer } = ways[s], at = (dx, y, dz) => [x + dx * f, y * f, z + dz * f], beside = (i) => (i - 2.5) * 1.05;
    const change = ramp(v, 0.5, 0.9), found = ramp(v, 1.7, 0.6), split = s === 1 || s === 3;
    const small = s === 0 ? 1 - 0.4 * change : 1, near = split ? 0.2 : -0.4;
    front.forEach((o, i) => place(o, at(beside(i), 0, near), 1.3 * f * small));
    /* The box that is read stays; a copy of it rises. */
    const lift = (o, i, size) => { if (v > 1.7) place(o, arc(at(beside(i), 0, near), at(beside(i), 1.9, near + 0.2), found, 0.3 * f), size * f); };
    lift(copy, NAME, 1.5 * small);
    if (s === 2) lift(other, 4, 1.3);
    // Most layers, at the back: only the last words, or the memory with the name gone from it.
    back.forEach((o, i) => { if (i >= COUNT - 2 || change < 1) place(o, at(beside(i) - (i < COUNT - 2 ? 8 * change : 0), 0, -2), 1.3 * f); });
    if (cols.length) fill(cols, at(0, 0, -2), 20, 0.7 * f);
    paint(v < 2.3 ? asked : answer, at(0, 0, 1.7), v < 2.3 ? WHITE : RUST, card);
  }

  // Each step draws its own stage from nothing; u is the time since it began.
  const names = ["reads", "next", "grows", "fast", "slow", "a", "b", "name", "s0", "s1", "s2", "s3", "old", "new", "cut", "whole", "saved", "only", "title", "most", "few", "w0", "w1", "w2", "w3"];
  const STEPS = [
    // The model writes: it goes through all the boxes, then the next word appears, and the next walk is one box longer.
    (u, said) => {
      const PACE = 0.36, walks = [0.7, 2.5, 4.65].map((from, j) => ({ from, to: from + (GIVEN + j) * PACE, count: GIVEN + j }));
      const now = walks.findLast((w) => u >= w.from) ?? walks[0], done = walks.filter((w) => u >= w.to).length, written = GIVEN + done;
      const read = (u - now.from) / PACE, going = u >= now.from && u < now.to;
      const here = going ? track(read, [[0, X(0)], [now.count - 1, X(now.count - 1)]]) : u < walks[0].from ? X(0) : track(ramp(u, now.to + 0.15, 0.45), [[0, X(now.count - 1)], [1, now === walks.at(-1) ? X(now.count - 1) : X(0)]]);
      WORDS.forEach((_, i) => {
        if (i >= written) return;
        const born = i < GIVEN ? -1 : walks[i - GIVEN].to, k = ramp(u, born + 0.1, 0.5), hop = going && i < now.count ? Math.max(0, 1 - Math.abs(X(i) - here) / 0.8) : 0;
        paint(row[i], [X(i), 0, 2], tone(i, i < GIVEN || u > born + 0.6));
        if (i < GIVEN) place(kept[i], [X(i), hop * 0.55, -0.1], 1.4);
        else if (u > born + 0.1) place(kept[i], arc([X(i), 0.2, 0.9], [X(i), hop * 0.55, -0.1], k, 1), 1.4);
      });
      walk(here, -1.3, going || (u > now.to + 0.15 && u < now.to + 0.6 && now !== walks.at(-1)));
      said.reads = u > 0.7 && [`reads ${now.count} boxes`, [0, 2.1, -1.3], "toy__late"];
      const born = done && walks[done - 1].to;
      said.next = done && u < born + 1.2 && ["next word", [X(written - 1), 0, 2.45], "toy__below toy__late"];
    },
    // The fixed memory: the worker carries each word in, and it fades what is there.
    (u, said) => {
      const EACH = 1.1, FROM = 0.6, t = Math.max(0, (u - FROM) / EACH), i = Math.min(COUNT - 1, Math.floor(t)), k = Math.min(1, t - i);
      const n = i + ramp(k, 0.55, 0.3);
      WORDS.forEach((_, j) => paint(row[j], [X(j), 0, 2], tone(j, j < i || (j === i && k > 0))));
      fill(main, [0, 0, -1.2], n);
      carry(k, X(i), X(Math.min(COUNT - 1, i + 1)), [0, 0.3]);
      said.grows = u > 1.2 && ["never grows", [0, 2.8, -1.2], "toy__late"];
      said.fast = u > 4.5 && ["forgets fast", [-3, 2.5, -1.2]];
      said.slow = u > 4.5 && ["forgets slowly", [3, 2.5, -1.2]];
    },
    // The work for each new word: all the boxes before it, or the one memory.
    (u, said) => {
      WORDS.forEach((_, i) => {
        const from = 0.5 + i * 0.7;
        if (u < from) return;
        paint(row[i], [X(i), 0, 1.9], tone(i, true));
        stacks[i].forEach((o, k) => { if (u >= from + (k * 0.5) / (i + 1)) place(o, [X(i), k * 0.33, -1.4], 1.3); });
        if (u >= from + 0.2) { place(reads[i].plate, [X(i), 0, 0.3], 1.9, 0.7, 2); place(reads[i].tan, [X(i), 0.18, 0.3], 1.1); }
      });
      said.a = u > 0.8 && ["every box: more each time", [-2.3, 2.1, -1.4]];
      said.b = u > 1.2 && ["memory: one read each time", [0, 0, 0.9], "toy__below toy__late"];
    },
    // Many words later no column holds the name. The words wait, the camera goes close, and only the rust moves.
    (u, said) => {
      const left = 1 - ramp(u, 3.3, 2.2);
      if (u < 2.2) {
        WORDS.forEach((_, i) => paint(row[i], [X(i), 0, 2], tone(i, true)));
        LATER.forEach((_, i) => { if (u > 0.3 + i * 0.22) paint(later[i], [X(i), 0, 3.1], WHITE); });
      }
      fill(main, [0, 0, -1.2], COUNT, 1, left);
      if (u > 6.2) paint(asked, [0, 0, 0.5], WHITE, 1.2);
      said.name = u > 3 && [left > 0 ? "what is left of Miso" : "the name is gone", [0, 2.5, -1.2], "toy__late"];
    },
    // Four layers, one under the other: three with a memory, then one that has every box. The question goes down through them.
    (u, said) => {
      const Z = [-2.7, -1.2, 0.3, 1.8], home = (i) => [(i - 2.5) * 0.56, 0, Z[3]];
      Z.slice(0, 3).forEach((z, s) => fill(small[s], [0, 0, z], 20, 0.62));
      WORDS.forEach((_, i) => place(kept[i], home(i), 1.05));
      const z = track(u, [[1, Z[0]], [1.6, Z[1]], [2.3, Z[1]], [2.9, Z[2]], [3.6, Z[2]], [4.2, Z[3]]]), found = ramp(u, 4.7, 0.8);
      if (u > 4.7) place(copy, arc(home(NAME), [home(NAME)[0], 0.3, Z[3] + 1], found, 0.3), 1.4);
      if (u > 0.9) paint(u < 5.6 ? asked : answer, [2.85, 0, z], u < 5.6 ? WHITE : RUST, 1.15);
      if (u > 0.9) Z.forEach((z, s) => { said[`s${s}`] = [s < 3 ? "memory" : "every box", [-2.85, 0, z], s < 3 ? "toy__below" : "toy__below toy__late"]; });
    },
    // A second chat: the last boxes can be cut away, the memory cannot.
    (u, said) => {
      const away = ramp(u, 2.6, 1);
      WORDS.forEach((_, i) => {
        paint(row[i], [X(i), 0, 0.9], tone(i, true));
        if (u > 0.8 + i * 0.15) paint(second[i], [X(i), 0, 2.4], i < SHARED ? tone(i, u > 2) : WHITE);
        if (i < SHARED || away < 1) place(kept[i], [X(i) + (i < SHARED ? 0 : away * 7), 0, -0.7], 1.35);
      });
      const shake = u > 4.6 && u < 5.8 ? Math.sin(u * 28) * 0.12 : 0;
      fill(main, [shake - 0.9, 0, -2.6], COUNT, 0.7);
      said.old = u > 1.9 && ["second chat: same start", [X(1.5), 0, 2.85], "toy__below"];
      said.new = u > 1.9 && ["new ending", [X(4.5), 0, 2.85], "toy__below toy__late"];
      said.cut = u > 3.8 && ["boxes can be cut", [X(4.4), 0.6, -0.7]];
      said.whole = u > 4.6 && ["memory can't be cut", [X(4.6), 0.6, -2.7], "toy__late"];
    },
    // So a copy of the memory is saved on the way. It moves into the old one's place, and only the new words are read.
    (u, said) => {
      const SIZE = 0.66, SLOT = [1.9, 0, -1.3], ASIDE = [-2.6, 0, -1.3], chat = u >= 4.2;
      const first = track(u, [[0.4, 0], [2, SHARED], [3.1, SHARED], [3.8, COUNT]]), out = ramp(u, 4.5, 0.9), back = ramp(u, 5.4, 1);
      const EACH = 1.1, t = Math.max(0, (u - 6.5) / EACH), i = Math.min(1, Math.floor(t)), k = Math.min(1, t - i);
      WORDS.forEach((_, j) => {
        if (j >= SHARED && chat) paint(second[j], [X(j), 0, 2], u > 6.5 && (j - SHARED < i || (j - SHARED === i && k > 0)) ? TAN : WHITE);
        else paint(row[j], [X(j), 0, 2], tone(j, j < first));
      });
      if (out < 1) fill(main, [SLOT[0] + out * 8, 0, SLOT[2]], first, SIZE);
      if (u > 2.1) fill(saved, arc(SLOT, ASIDE, ramp(u, 2.1, 0.8), 1.2), SHARED, SIZE);
      // What moves in starts as the saved copy, which stays for the next chat.
      if (u > 5.4) fill(incoming, arc(ASIDE, SLOT, back, 0.4), SHARED + (u < 6.5 ? 0 : i + ramp(k, 0.55, 0.3)), SIZE);
      if (u > 6.5) carry(k, X(SHARED + i), X(Math.min(COUNT - 1, SHARED + i + 1)), [SLOT[0], 0]);
      else walk(X(SHARED), 0.9, false);
      said.saved = u > 3 && ["saved copy", [ASIDE[0], 2.6, ASIDE[2]]];
      said.only = u > 6.8 && ["only these are read", [X(4.5), 0, 2.45], "toy__below toy__late"];
    },
    // Four ways, each asked for the name, one after another and then side by side.
    (u, said) => {
      const EACH = 3.2, s = Math.floor(u / EACH);
      if (u < 4 * EACH) {
        way(s, [0, 0], 1, u - s * EACH);
        const title = ["smaller boxes: DeepSeek-V2", "recent words only: Gemma 3", "picked words: DeepSeek-V3.2", "fixed memory: Qwen3-Next, Kimi K3"][s];
        if (u > 0.9) said.title = [title, [0, 1.9, -2], "toy__late"];
        if (s === 1) said.most = ["most layers", [0, 1.1, -2]];
        if (s === 1 || s === 3) said.few = [s === 1 ? "a few layers see everything" : "a few layers keep every word", [0, 0, 0.65], "toy__below"];
        return;
      }
      [[-2.4, -2.7], [2.4, -2.7], [-2.4, 1.3], [2.4, 1.3]].forEach(([x, z], w) => {
        way(w, [x, z], 0.6, 9, 1.15);
        if (u > 13.6) said[`w${w}`] = [["smaller boxes", "recent words", "picked words", "fixed memory"][w], [x, 0, z + 1.55], "toy__below toy__late"];
      });
    },
  ];

  function draw(t, step) {
    time = t;
    const [angle, x, y, z, wide] = track(t, CAMERA(narrow() ? TALL : WIDE));
    up = angle * Math.PI / 180;
    world.look({ from: [0, angle], at: [x, y, z], wide });
    all.forEach((o) => { o.visible = false; });
    const said = {};
    STEPS[step](t - STARTS[step], said);
    names.forEach((key) => world.say(key, ...(said[key] || [""])));
  }

  /* What lies over what at the moment shown: a drawn part under a label or in front of a card, or a card the frame cuts.
     For the check. */
  function covered() {
    const toy = root.querySelector(".toy").getBoundingClientRect();
    const shape = (o) => {
      const { low, high } = o.userData, p = o.position.toArray(), s = o.scale.toArray();
      const corners = Array.from({ length: 8 }, (_, c) => world.spot([0, 1, 2].map((j) => p[j] + s[j] * (c & (1 << j) ? high[j] : low[j]))));
      const xs = corners.map((c) => c[0] * toy.width), ys = corners.map((c) => c[1] * toy.height);
      const near = (p[2] + s[2] * (low[2] + high[2]) / 2) * Math.cos(up) + (p[1] + s[1] * (low[1] + high[1]) / 2) * Math.sin(up);
      return { name: o.userData.name, card: o.userData.card, near, left: Math.min(...xs), right: Math.max(...xs), top: Math.min(...ys), bottom: Math.max(...ys) };
    };
    const meet = (a, b) => Math.min(a.right, b.right) - Math.max(a.left, b.left) > 4 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 4;
    const shapes = all.filter((o) => o.visible).map(shape), faults = [];
    for (const label of root.querySelectorAll(".toy__notes > *")) {
      const range = document.createRange(); range.selectNodeContents(label); const r = range.getBoundingClientRect();
      const b = { left: r.left - toy.left, right: r.right - toy.left, top: r.top - toy.top, bottom: r.bottom - toy.top };
      for (const s of shapes) if (meet(b, s)) faults.push(`${s.name} under the label ${label.textContent}`);
    }
    for (const c of shapes.filter((s) => s.card)) if (c.left < -1 || c.right > toy.width + 1 || c.top < -1 || c.bottom > toy.height + 1) faults.push(`the card ${c.name} is cut off`);
    for (const c of shapes.filter((s) => s.card)) for (const s of shapes) if (!s.card && s.near > c.near && meet(c, s)) faults.push(`${s.name} over the card ${c.name}`);
    return faults;
  }
  story(root, world, SECONDS, draw);
  root.story.covered = covered;
}
