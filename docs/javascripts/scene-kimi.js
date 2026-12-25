/* The opening story of the Kimi K3 post, told with one short sentence. A box is what the model keeps of a word, rust for the
   one word the story asks about. A worker reads: through all the boxes, or carrying each word into a memory that never grows. A word turns read when it is in. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", TAN = "#f7ddab", RUST = "#e8a080";
const WORDS = ["Cat", "Miso", "naps", "in", "the", "sun"], LATER = ["then", "she", "gets", "up", "to", "eat"], NEW = ["my", "bed"];
const NAME = 1, GIVEN = 3, SHARED = 4, COUNT = WORDS.length;  // the word asked about; the words given at first; those two chats share
// What each column keeps of its content at a new word, the name's share when it has just gone in, and the share below which it is gone.
const KEEPS = [0.45, 0.6, 0.72, 0.85], ARRIVES = 0.75, HELD = 0.16;
const HIGH = 1.8;  // of a column, which its content fills from the first word on
const SECONDS = [8.5, 8.5, 5.5, 8.2, 8, 9, 10.8, 14.4];
const STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0));
const X = (i) => (i - (COUNT - 1) / 2) * 1.46;
const arc = (from, to, k, high) => from.map((v, j) => v + (to[j] - v) * k + (j === 1 ? Math.sin(k * Math.PI) * high : 0));

/* Where the camera looks in each step: [from above by this angle, at x, y, z, how wide]. */
const WIDE = [[46, 0, 0, 0.45, 10.2], [32, 0, 0.6, 0.1, 10], [58, 0, 0, -0.4, 9.6], [28, 0, 0.9, 0.2, 6.8], [58, 0, 0, -0.8, 10.8], [50, 0, 0, -0.8, 10.6], [46, 0, 0.3, 0.1, 9.8], [50, 0, 0, -0.45, 9.2]];
const TALL = [[56, 0, 0, 0.45, 10.6], [40, 0, 0.6, 0.1, 10], [64, 0, 0, -0.4, 9.6], [34, 0, 0.9, 0.2, 6.6], [62, 0, 0, -0.8, 10.4], [60, 0, 0, -0.7, 10.2], [52, 0, 0.3, 0.1, 9.8], [56, 0, 0, -0.45, 8.4]];
const CAMERA = (views) => views.flatMap((view, i) => (i ? [[STARTS[i] - 0.1, views[i - 1]], [STARTS[i] + 0.9, view]] : [[0, view]]));
/* The share of a column that is still the name after n words; n may lie between two words. */
const share = (keeps, n) => {
  const after = (m) => { const left = m > NAME ? ARRIVES * keeps ** (m - 1 - NAME) : 0; return left < HELD ? 0 : left; };
  const low = Math.floor(n);
  return after(low) + (after(low + 1) - after(low)) * (n - low);
};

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
  const card = (words, w = 1.25, word) => { const o = keep(world.card(words, { w, size: 0.36 }), words); Object.assign(o.userData, { card: true, word }); return o; };
  const box = (i) => put(i === NAME ? "mark" : "kvbox");
  const notes = () => WORDS.map((_, i) => box(i));
  /* A memory: four columns that each stand on a plate. Its size on the floor is always the same. */
  const memory = () => KEEPS.map(() => ({ plate: put("plate"), rust: put("mark"), tan: put("kvbox") }));

  // The words of a chat are numbered in the order they are read.
  const row = WORDS.map((w, i) => card(w, 1.25, i)), later = LATER.map((w, i) => card(w, 1.25, COUNT + i)), second = [...WORDS.slice(0, SHARED), ...NEW].map((w, i) => card(w, 1.25, i));
  const asked = card("name?", 1.5), answer = card("Miso", 1.5);
  const kept = notes(), loose = put("kvbox"), copy = put("mark");
  const stacks = WORDS.map((_, i) => Array.from({ length: i + 1 }, () => put("kvbox"))), reads = WORDS.map(() => ({ plate: put("plate"), tan: put("kvbox") }));
  const main = memory(), saved = memory(), incoming = memory(), small = [memory(), memory(), memory()];
  /* The four ways to carry a long text, each with what it keeps and its own question and answer. */
  const ways = [0, 1, 2, 3].map((s) => ({ front: notes(), back: s === 1 ? notes() : [], cols: s === 3 ? memory() : [], copy: put("mark"), asked: card("name?", 1.5), answer: card("Miso", 1.5) }));
  // The worker's skin is drawn from its bones, so its corners are given here.
  const worker = () => { const o = world.actor("worker", [0, 0, 0], { scale: 1.25 }); Object.assign(o.userData, { name: "worker", low: [-0.3, 0, -0.2], high: [0.3, 0.95, 0.2] }); o.act("holding-both", 1); o.live(0); all.push(o); return o; };
  const reader = worker();
  const narrow = () => root.clientWidth <= 700;
  let time = 0, up = 46, taken = null;  // how many words are in the memory, in a step that carries them in

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]);
  const place = (o, at, size = 1, tall = size, deep = size) => { o.visible = size > 0.01 && tall > 0.01; o.position.set(...at); o.scale.set(Math.max(size, 0.01), Math.max(tall, 0.01), Math.max(deep, 0.01)); };
  const paint = (c, at, tone, size = 1.08) => { c.userData.tone = tone; c.paint({ tone }); place(c, at, size); };
  const tone = (i, read) => (!read ? WHITE : i === NAME ? RUST : TAN);
  const walk = (x, z, moving) => place(reader, [x, moving ? Math.abs(Math.sin(time * 9)) * 0.08 : 0, z], 1.25);

  /* The memory after n words. It is full from the first word on, so a new word can only take room from what is there.
     lift raises what the columns hold off their plates;
     tall below 1 draws them lower, where rows of them stand one behind another. */
  function fill(cols, [x, y, z], n, size = 1, lift = 0, tall = 1) {
    cols.forEach(({ plate, rust, tan }, c) => {
      const at = x + (c - 1.5) * 1.35 * size, high = Math.min(1, n) * HIGH * size * tall, name = share(KEEPS[c], n) * high, floor = y + 0.24 * size + lift;
      place(plate, [at, y, z], 2 * size, 0.45 * size, 2.3 * size);
      place(rust, [at, floor, z], 1.25 * size, name / 0.55, 1.25 * size);
      place(tan, [at, floor + name, z], 1.2 * size, (high - name) / 0.55, 1.2 * size);
    });
  }
  /* The worker takes the box of word j from its card at x and carries it into the memory; k is how far it is, from 0 to 1.
     The box is in at 0.7: from then on the card may show the word as read. */
  const IN = 0.7;
  function carry(j, k, x, next, [mx, mz], into = mz - 0.6) {
    const go = ramp(k, 0.1, 0.45), back = ramp(k, IN, 1 - IN), at = k < IN ? [x + (mx - x) * go, 0.9 + (mz - 0.9) * go] : [mx + (next - mx) * back, mz + (0.9 - mz) * back];
    walk(...at, k > 0 && k < 1);
    taken = k < IN ? j : j + 1;
    if (k <= 0 || k >= IN) return;
    const held = arc([x, 0.5, 1.3], [at[0], 1.25, at[1]], ramp(k, 0, 0.15), 0);
    place(loose, k < 0.15 ? held : arc([at[0], 1.25, at[1]], [mx, 0.7, into], ramp(k, 0.5, 0.2), 0.5), 1.2);
  }

  /* One way to carry a long text; v is the time since it began, and it ends by naming the word. */
  function way(s, v) {
    const { front, back, cols, copy, asked, answer } = ways[s], beside = (i) => (i - 2.5), near = s === 1 || s === 3 ? 0.2 : -0.4;
    const change = ramp(v, 0.6, 0.9), found = ramp(v, 1.6, 0.6);
    // What is read stays at full size: all of them smaller, or all but the ones a quick check picks.
    const size = (i) => 1.6 * (s === 0 ? 1 - 0.3 * change : s === 2 && i > NAME ? 1 - 0.6 * change : 1);
    front.forEach((o, i) => place(o, [beside(i), 0, near], size(i)));
    // A copy of the box that answers comes forward; the box stays where it is.
    if (v > 1.6) place(copy, arc([beside(NAME), 0, near], [beside(NAME), 0.2, near + 1.1], found, 0.3), size(NAME));
    // Most layers, at the back: only the last words, or the memory with the name gone from it.
    back.forEach((o, i) => { if (i >= COUNT - 2 || change < 1) place(o, [beside(i) - (i < COUNT - 2 ? 8 * change : 0), 0, -2], 1.6); });
    if (cols.length) fill(cols, [0, 0, -2], 20, 0.85, 0, 0.55);
    paint(v < 2.2 ? asked : answer, [0, 0, 1.9], v < 2.2 ? WHITE : RUST, 1.3);
  }

  // Each step draws its own stage from nothing; u is the time since it began.
  const names = ["reads", "next", "grows", "fast", "slow", "a", "b", "name", "s0", "s1", "s2", "s3", "old", "new", "cut", "whole", "saved", "stale", "only", "title", "most", "few"];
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
      WORDS.forEach((_, j) => paint(row[j], [X(j), 0, 2], tone(j, j < i || (j === i && k >= IN))));
      fill(main, [0, 0, -1.2], i + ramp(k, 0.66, 0.3));
      carry(i, k, X(i), X(Math.min(COUNT - 1, i + 1)), [0, 0.3]);
      said.grows = u > 1.2 && ["never grows", [0, 2.6, -1.2], "toy__late"];
      said.fast = u > 4.5 && ["forgets fast", [-3, 2.8, -1.2]];
      said.slow = u > 4.5 && ["forgets slowly", [3, 2.8, -1.2]];
    },
    // The work for each new word: a row of boxes that gets longer, or the one memory.
    (u, said) => {
      WORDS.forEach((_, i) => {
        const from = 0.3 + i * 0.6;
        if (u < from) return;
        paint(row[i], [X(i), 0, 1.9], tone(i, u >= from + 0.2));
        stacks[i].forEach((o, k) => { if (u >= from + 0.2 + (k * 0.3) / (i + 1)) place(o, [X(i), 0, -0.7 - k * 0.62], 1); });
        if (u >= from + 0.2) { place(reads[i].plate, [X(i), 0, 0.5], 1.9, 0.7, 1.8); place(reads[i].tan, [X(i), 0.18, 0.5], 1.1); }
      });
      said.a = u > 0.8 && ["every box: more each time", [X(1), 0.3, -2.9]];
      said.b = u > 1.2 && ["memory: one read each time", [0, 0, 2.45], "toy__below toy__late"];
    },
    // More words, one at a time and close: each goes into the memory, and the rust gets smaller by that word.
    (u, said) => {
      const EACH = 0.95, FROM = 0.5, t = Math.max(0, (u - FROM) / EACH), i = Math.min(LATER.length - 1, Math.floor(t)), k = Math.min(1, t - i);
      const n = COUNT + i + ramp(k, 0.66, 0.3), gone = KEEPS.every((keeps) => !share(keeps, n));
      fill(main, [0, 0, -1.2], n);
      carry(COUNT + i, k, 0, 0, [0, 1.1], -0.4);  // the worker stops short, clear of the columns
      if (t < LATER.length) paint(later[i], [0, 0, 2], k < IN ? WHITE : TAN, 1.35);
      if (u > 6.5) paint(asked, [0, 0, 2], WHITE, 1.2);
      said.name = u > 1 && [gone ? "the name is gone" : "what is left of Miso", [0, 2.3, -1.2], "toy__late"];
    },
    // Four layers, one under the other: three with a memory, then one that has every box. The question goes down through them.
    (u, said) => {
      const Z = [-3.3, -1.7, -0.1, 1.6], home = (i) => [(i - 2.5) * 0.85, 0, Z[3]];
      Z.slice(0, 3).forEach((z, s) => fill(small[s], [0, 0, z], 20, 0.9, 0, 0.6));
      WORDS.forEach((_, i) => place(kept[i], home(i), 1.3));
      const z = track(u, [[1, Z[0]], [1.6, Z[1]], [2.3, Z[1]], [2.9, Z[2]], [3.6, Z[2]], [4.2, Z[3]]]), found = ramp(u, 4.7, 0.8);
      if (u > 4.7) place(copy, arc(home(NAME), [home(NAME)[0], 0.2, Z[3] + 1], found, 0.3), 1.3);
      if (u > 0.9) paint(u < 5.6 ? asked : answer, [3.65, 0, z], u < 5.6 ? WHITE : RUST, 1.2);
      if (u > 0.9) Z.forEach((z, s) => { said[`s${s}`] = [s < 3 ? "memory" : "every box", [-3.55, 0.4, z], s < 3 ? "toy__below" : "toy__below toy__late"]; });
    },
    // A second chat: the boxes that differ come off one by one; the memory only comes off whole.
    (u, said) => {
      const away = ramp(u, 2.6, 1), lift = track(u, [[5.2, 0], [6, 0.6], [7.2, 0.6], [7.9, 0]]), go = ramp(u, 4.1, 1);
      WORDS.forEach((_, i) => {
        paint(row[i], [X(i), 0, 0.9], tone(i, true));
        if (u > 0.8 + i * 0.15) paint(second[i], [X(i), 0, 2], i < SHARED ? tone(i, u > 2) : WHITE);
        if (i < SHARED || away < 1) place(kept[i], [X(i) + (i < SHARED ? 0 : away * 7), 0, -0.7], 1.35);
      });
      fill(main, [0, 0, -2.6], COUNT, 0.9, lift, 0.8);
      if (u > 4.1) walk(6 + (3.1 - 6) * go, -2.6, go < 1);
      said.old = u > 1.9 && ["second chat: same start", [X(1.5), 0, 2.45], "toy__below"];
      said.new = u > 1.9 && ["new ending", [X(4.5), 0, 2.45], "toy__below toy__late"];
      said.cut = u > 3.6 && ["drop two: easy", [X(4.4), 0.4, -0.7]];
      said.whole = u > 4.3 && [u < 5.8 ? "\u201cthe sun\u201d is in every column" : "pull it out, and all comes too", [0, 2.4, -2.6], "toy__late"];
    },
    // So a copy of the memory is saved on the way. The old one is no use, the copy takes its place, and only the new words are read.
    (u, said) => {
      const SIZE = 0.75, SLOT = [2.4, 0, -1.3], ASIDE = [-2.4, 0, -1.3], TOP = 1.8, chat = u >= 5.1;
      // Words 0 to 3 go in, the copy is made, then the last two; in the second chat only its new two.
      const [from, first, each] = u < 3.6 ? [0.3, 0, 0.6] : u < 8.1 ? [3.6, SHARED, 0.6] : [8.1, SHARED, 1];
      const last = u < 3.6 ? SHARED - 1 : COUNT - 1, t = Math.max(0, (u - from) / each), j = Math.min(last, first + Math.floor(t)), k = Math.min(1, t - (j - first));
      const in_ = j + ramp(k, 0.66, 0.3), out = ramp(u, 6.2, 0.8), back = ramp(u, 6.9, 1);
      carry(j, k, X(j), X(Math.min(last, j + 1)), [SLOT[0], 0]);
      WORDS.forEach((_, w) => {
        const read = w < j || (w === j && k >= IN);
        if (chat && w >= SHARED) paint(second[w], [X(w), 0, 2], u >= 8.1 && read ? TAN : WHITE);
        else paint(row[w], [X(w), 0, 2], tone(w, read || (u >= 8.1 && w < SHARED)));
      });
      if (u >= 5.1 && u < 8.1) taken = SHARED;
      if (out < 1) fill(main, [SLOT[0] + out * 8, 0, SLOT[2]], u >= 5.1 ? COUNT : in_, SIZE);
      if (u > 2.7) fill(saved, arc(SLOT, ASIDE, ramp(u, 2.7, 0.8), 1.6), SHARED, SIZE);
      // What moves in starts as the saved copy, which stays for the next chat.
      if (u > 6.9) fill(incoming, arc(ASIDE, SLOT, back, 0), u < 8.1 ? SHARED : in_, SIZE);
      said.saved = u > 3.5 && ["saved copy", [ASIDE[0], TOP, ASIDE[2]]];
      said.stale = u > 5.2 && u < 6.5 && ["has \u201cthe sun\u201d: no use", [SLOT[0], TOP, SLOT[2]], "toy__late"];
      said.only = u > 8.3 && ["only these are read", [X(4), 0, 2.45], "toy__below toy__late"];
    },
    // Four ways, each asked for the name, one after another.
    (u, said) => {
      const EACH = 3.6, s = Math.min(3, Math.floor(u / EACH)), v = u - s * EACH;
      way(s, v);
      const title = ["smaller boxes: DeepSeek-V2", "recent words only: Gemma 3", "picked words: DeepSeek-V3.2", "fixed memory: Qwen3-Next, Kimi K3"][s];
      if (u > 0.9) said.title = [title, [0, 1.5, -2], "toy__late"];
      if (s === 1 && v > 1.6) said.most = ["most layers", [-1.6, 0.3, -2]];
      const note = ["", "a few layers see everything", "a quick check picks a few", "a few layers keep every word"][s];
      if (note && v > 0.9) said.few = [note, [0, 0, 2.35], "toy__below"];
    },
  ];

  function draw(t, step) {
    time = t;
    const [angle, x, y, z, wide] = track(t, CAMERA(narrow() ? TALL : WIDE));
    up = angle * Math.PI / 180;
    // The labels are read from further off than the text beside the picture.
    root.querySelector(".toy").style.setProperty("--pb-label", narrow() ? "0.75rem" : "1rem");
    taken = null;
    world.look({ from: [0, angle], at: [x, y, z], wide });
    all.forEach((o) => { o.visible = false; });
    const said = {};
    STEPS[step](t - STARTS[step], said);
    names.forEach((key) => world.say(key, ...(said[key] || [""])));
  }

  /* What is wrong at the moment shown: a drawn part under a label or in front of a card, a card the frame cuts, or a
     word shown as read before it is in the memory. For the check. */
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
    for (const o of all) if (taken !== null && o.visible && o.userData.word >= taken && o.userData.tone !== WHITE) faults.push(`the word ${o.userData.name} is marked read before it is in`);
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
