/* The opening story of the Kimi K3 post, told with one short sentence. A box is what the model keeps of a word, rust for the
   one word the story asks about. A worker reads: through all the boxes, or carrying each word into a memory that never grows. A word turns read when it is in. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", TAN = "#f7ddab", RUST = "#e8a080";
const WORDS = ["Cat", "Miso", "naps", "in", "the", "sun"], LATER = ["then", "she", "eats"], NEW = ["my", "bed"];
const NAME = 1, GIVEN = 4, SHARED = 4, COUNT = WORDS.length;  // the word asked about; the words given at first; those two chats share
// What each column keeps of its content at a new word, the name's share when it has just gone in, and the share below which it is gone.
const KEEPS = [0.45, 0.6, 0.72, 0.85], ARRIVES = 0.75, HELD = 0.16;
const HIGH = 1.8;  // of a column, which its content fills from the first word on
const SECONDS = [5.8, 8.5, 5.5, 5.8, 8, 9, 10.8, 11.4];
const STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0));
const X = (i) => (i - (COUNT - 1) / 2) * 1.46;
const arc = (from, to, k, high) => from.map((v, j) => v + (to[j] - v) * k + (j === 1 ? Math.sin(k * Math.PI) * high : 0));

/* Where the camera looks in each step: [from above by this angle, at x, y, z, how wide]. */
const WIDE = [[46, 0, 0, 0.45, 10.2], [32, 0, 0.6, 0.1, 10], [58, 0, 0, -0.4, 9.6], [42, 0, 1.15, 0.35, 8.1], [58, -0.35, 0, -0.8, 11.6], [50, 0, 0, -0.8, 10.6], [46, 0, 0.3, 0.1, 9.8], [50, 0, 0, -0.45, 9.2]];
const TALL = [[56, 0, 0, 0.45, 10.6], [40, 0, 0.6, 0.1, 10], [64, 0, 0, -0.4, 9.6], [46, 0, 1.15, 0.35, 7.7], [62, -0.35, 0, -0.8, 11.6], [60, 0, 0, -0.7, 10.2], [52, 0, 0.3, 0.1, 9.8], [56, 0, 0, -0.45, 9.4]];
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
  /* The four ways to carry a long text, each with a row in front and what stands behind it. */
  const ways = [0, 1, 2, 3].map((s) => ({ front: notes(), back: s === 2 ? [] : notes(), cols: s === 3 ? memory() : [] }));
  // The worker's skin is drawn from its bones, so its corners are given here.
  const worker = () => { const o = world.actor("worker", [0, 0, 0], { scale: 1.25 }); Object.assign(o.userData, { name: "worker", low: [-0.3, 0, -0.2], high: [0.3, 0.95, 0.2] }); o.act("holding-both", 1); o.live(0); all.push(o); return o; };
  const reader = worker();
  const narrow = () => root.clientWidth <= 700;
  let time = 0, up = 46, taken = null;  // how many words are in the memory, in a step that carries them in

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]);
  const place = (o, at, size = 1, tall = size, deep = size) => { o.visible = size > 0.01 && tall > 0.01; o.position.set(...at); o.scale.set(Math.max(size, 0.01), Math.max(tall, 0.01), Math.max(deep, 0.01)); };
  const paint = (c, at, tone, size = 1.08) => { c.userData.tone = tone; c.paint({ tone }); place(c, at, size); };
  const tone = (i, read) => (!read ? WHITE : i === NAME ? RUST : TAN);
  const walk = (x, z, moving, turn = 0) => { place(reader, [x, moving ? Math.abs(Math.sin(time * 9)) * 0.08 : 0, z], 1.25); reader.rotation.y = turn; };

  /* The memory after n words. It is full from the first word on, so a new word can only take room from what is there.
     lift and drag move what the columns hold up and sideways off their plates; left is how much of the name's share
     is still there; aisle parts the columns in the middle;
     tall below 1 draws them lower, where rows of them stand one behind another. */
  function fill(cols, [x, y, z], n, size = 1, lift = 0, tall = 1, { drag = 0, left = 1, aisle = 0 } = {}) {
    cols.forEach(({ plate, rust, tan }, c) => {
      const at = x + (c - 1.5) * 1.35 * size + (c < 2 ? -aisle : aisle), high = Math.min(1, n) * HIGH * size * tall, name = left * share(KEEPS[c], n) * high, floor = y + 0.24 * size + lift;
      place(plate, [at, y, z], 2 * size, 0.45 * size, 2.3 * size);
      place(rust, [at + drag, floor, z], 1.25 * size, name / 0.55, 1.25 * size);
      place(tan, [at + drag, floor + name, z], 1.2 * size, (high - name) / 0.55, 1.2 * size);
    });
  }
  /* The worker takes the box of word j from its card at x and carries it into the memory; k is how far it is, from 0 to 1.
     The box is in at 0.7: from then on the card may show the word as read. */
  const IN = 0.7;
  function carry(j, k, x, next, [mx, mz], into = [0.7, mz - 0.6], size = 1.2) {
    const go = ramp(k, 0.1, 0.45), back = ramp(k, IN, 1 - IN), at = k < IN ? [x + (mx - x) * go, 0.9 + (mz - 0.9) * go] : [mx + (next - mx) * back, mz + (0.9 - mz) * back];
    walk(...at, k > 0 && k < 1);
    taken = k < IN ? j : j + 1;
    if (k <= 0 || k >= IN) return;
    const put = ramp(k, 0.5, 0.2), [height, depth, high = 0.5, hand = 1.25] = into, front = high ? 0 : 0.5;  // a low box is held in front of the worker
    const held = arc([x, 0.5, 1.3], [at[0], hand, at[1] + front], ramp(k, 0, 0.15), 0);
    // A box that goes in low shrinks to nothing there, so that it never stands in front of a column.
    place(loose, k < 0.15 ? held : arc([at[0], hand, at[1] + front], [mx, height, depth], put, high), high ? size : size * (1 - put ** 3));
  }

  /* One way to carry a long text; v is the time since it began. Each does its own thing to the words. */
  function way(s, v) {
    const { front, back, cols } = ways[s], at = (i) => i - 2.5, change = ramp(v, 0.5, 0.9);
    // Smaller boxes: the row as it was stays behind, and a smaller one of the same words comes out of it.
    if (s === 0) front.forEach((o, i) => { place(back[i], [at(i), 0, -1.4], 1.6); if (v > 0.5) place(o, [at(i), 0, -1.4 + 2.3 * change], 1.6 - 0.75 * change); });
    // Recent words only: most layers, behind, let the older ones go; a few layers keep all.
    if (s === 1) front.forEach((o, i) => { place(o, [at(i), 0, 0.9], 1.6); if (i >= COUNT - 2 || change < 1) place(back[i], [at(i) - (i < COUNT - 2 ? 8 * change : 0), 0, -1.4], 1.6); });
    // Picked words: a quick look at every box, then only the picked ones step forward to be read.
    if (s === 2) front.forEach((o, i) => place(o, [at(i), Math.max(0, 1 - Math.abs(v - 0.25 - i * 0.12) / 0.2) * 0.45, -1.1 + (i <= NAME ? 2 * ramp(v, 1.2, 0.6) : 0)], 1.6));
    // A fixed memory: in most layers the boxes go into the columns; a few layers keep all.
    if (s === 3) {
      front.forEach((o, i) => place(o, [at(i), 0, 0.9], 1.6));
      back.forEach((o, i) => { const go = ramp(v, 0.5 + i * 0.12, 0.6); if (go < 1) place(o, arc([at(i), 0, -0.3], [((i % 4) - 1.5) * 1.15, 0.6, -2], go, 0.1), 1.6 - go); });
      fill(cols, [0, 0, -2], 20, 0.85, 0, 0.55 * ramp(v, 1.1, 1));
    }
  }

  // Each step draws its own stage from nothing; u is the time since it began.
  const names = ["reads", "next", "grows", "fast", "slow", "a", "b", "name", "s0", "s1", "s2", "s3", "old", "new", "cut", "whole", "saved", "stale", "only", "title", "most", "few", "before", "after"];
  const STEPS = [
    // The model writes: it goes through all the boxes, then the next word appears, and the next walk is one box longer.
    (u, said) => {
      const PACE = 0.3, LAND = 0.45, walks = [0.5, 2.7].map((from, j) => ({ from, to: from + (GIVEN + j) * PACE, count: GIVEN + j }));
      const now = walks.findLast((w) => u >= w.from) ?? walks[0], done = walks.filter((w) => u >= w.to).length, written = GIVEN + done;
      const read = (u - now.from) / PACE, going = u >= now.from && u < now.to;
      const here = going ? track(read, [[0, X(0)], [now.count - 1, X(now.count - 1)]]) : u < walks[0].from ? X(0) : track(ramp(u, now.to + 0.15, 0.45), [[0, X(now.count - 1)], [1, now === walks.at(-1) ? X(now.count - 1) : X(0)]]);
      let standing = 0;
      WORDS.forEach((_, i) => {
        if (i >= written) return;
        // A new word turns read, its box leaves it and the count goes up, all at once.
        const born = i < GIVEN ? -1 : walks[i - GIVEN].to + LAND, k = ramp(u, born, 0.4), hop = going && i < now.count ? Math.max(0, 1 - Math.abs(X(i) - here) / 0.8) : 0;
        paint(row[i], [X(i), 0, 2], tone(i, i < GIVEN || u >= born));
        if (i >= GIVEN && u < born) return;
        standing++;
        place(kept[i], i < GIVEN ? [X(i), hop * 0.55, -0.1] : arc([X(i), 0.2, 0.9], [X(i), hop * 0.55, -0.1], k, 1), 1.4);
      });
      walk(here, -1.3, going || (u > now.to + 0.15 && u < now.to + 0.6 && now !== walks.at(-1)));
      said.reads = u > 0.3 && [`${standing} boxes to read`, [0, 2.1, -1.3], "toy__late"];
      const born = done && walks[done - 1].to;
      said.next = done && u < born + LAND && ["next word", [X(written - 1), 0, 2.45], "toy__below toy__late"];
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
        const from = 0.1 + i * 0.6;
        if (u < from) return;
        paint(row[i], [X(i), 0, 1.9], tone(i, u >= from + 0.2));
        if (u >= from + 0.2) { stacks[i].forEach((o, k) => place(o, [X(i), 0, -0.7 - k * 0.62], 1)); place(reads[i].plate, [X(i), 0, 0.5], 1.9, 0.7, 1.8); place(reads[i].tan, [X(i), 0.18, 0.5], 1.1); }
      });
      said.a = u > 0.8 && ["every box: more each time", [X(1), 0.3, -2.9]];
      said.b = u > 1.2 && ["memory: one read each time", [0, 0, 2.45], "toy__below toy__late"];
    },
    // More words, one at a time and close: each goes into the memory, and takes its part of the rust.
    (u, said) => {
      const EACH = 1.1, FROM = 0.4, t = Math.max(0, (u - FROM) / EACH), i = Math.min(LATER.length - 1, Math.floor(t)), k = Math.min(1, t - i);
      const in_ = i + ramp(k, 0.66, 0.3), left = 1 - in_ / LATER.length;
      fill(main, [0, 0, -1.2], COUNT, 1, 0, 1.2, { left });
      // The worker stops short, and the box goes in low, in front of the plates.
      carry(COUNT + i, k, 0, 0, [0, 1.5], [0, 0.2, 0, 0.15], 0.75);
      if (t < LATER.length) paint(later[i], [0, 0, 2.4], k < IN ? WHITE : TAN, 1.35);
      if (u > 4.1) paint(asked, [0, 0, 2.4], WHITE, 1.2);
      said.name = u > 0.6 && [left > 0 ? "what is left of Miso" : "the name is gone", [0, 2.8, -1.2], "toy__late"];
    },
    // Four layers, one under the other: three with a memory, then one that has every box. The question goes down through them.
    (u, said) => {
      const Z = [-3.2, -1.6, 0, 1.6], home = (i) => [(i - 2.5) * 0.8 + (i < 3 ? -1 : 1), 0, Z[3]];
      Z.slice(0, 3).forEach((z, s) => fill(small[s], [0, 0, z], 20, 0.95, 0, 0.65, { aisle: 0.85 }));
      WORDS.forEach((_, i) => place(kept[i], home(i), 1.35));
      const z = track(u, [[1, Z[0]], [1.6, Z[1]], [2.3, Z[1]], [2.9, Z[2]], [3.6, Z[2]], [4.2, Z[3]]]), found = ramp(u, 4.7, 0.8);
      if (u > 4.7) place(copy, arc(home(NAME), [home(NAME)[0], 0.2, Z[3] + 0.8], found, 0.3), 1.35);
      if (u > 0.9) paint(u < 5.6 ? asked : answer, [0, 0.3, z], u < 5.6 ? WHITE : RUST, 1.15);
      if (u > 0.9) Z.forEach((z, s) => { said[`s${s}`] = [s < 3 ? "memory" : "every box", [-4.4, 0.4, z], s < 3 ? "toy__below" : "toy__below toy__late"]; });
    },
    // A second chat: the boxes that differ come off one by one; the memory only comes off whole.
    (u, said) => {
      const away = ramp(u, 2.6, 1), pull = track(u, [[5.3, 0], [6.2, 1], [7.4, 1], [8.1, 0]]), go = ramp(u, 4.1, 1);
      WORDS.forEach((_, i) => {
        paint(row[i], [X(i), 0, 0.9], tone(i, true));
        if (u > 0.8 + i * 0.15) paint(second[i], [X(i), 0, 2], i < SHARED ? tone(i, u > 2) : WHITE);
        if (i < SHARED || away < 1) place(kept[i], [X(i) + (i < SHARED ? 0 : away * 7), 0, -0.7], 1.35);
      });
      fill(main, [-0.5, 0, -2.6], COUNT, 0.9, 0.35 * Math.min(1, 3 * pull), 0.9, { drag: 1.5 * pull });
      // The worker has hold of the last column, and walks off with what comes.
      if (u > 4.1) walk(6 + (2.4 - 6) * go + 1.5 * pull, -2.6, go < 1 || (pull > 0 && pull < 1), -Math.PI / 2);
      said.old = u > 1.9 && ["second chat: same start", [X(1.5), 0, 2.45], "toy__below"];
      said.new = u > 1.9 && ["new ending", [X(4.5), 0, 2.45], "toy__below toy__late"];
      said.cut = u > 3.6 && ["drop two: easy", [X(4.4), 0.4, -0.7]];
      said.whole = u > 4.3 && [u < 5.9 ? "\u201cthe sun\u201d is in every column" : "pull it out, and all comes too", [0, 2.4, -2.6], "toy__late"];
    },
    // So a copy of the memory is saved on the way. The old one is no use, the copy takes its place, and only the new words are read.
    (u, said) => {
      const SIZE = 0.75, SLOT = [2.4, 0, -1.3], ASIDE = [-2.4, 0, -1.3], TOP = 1.8, COPY = 2.4, SECOND = 4.6, MORE = 7.3;
      // Words 0 to 3 go in, the copy is made, then the last two; in the second chat only its new two.
      const [from, first, each] = u < 3.2 ? [0.2, 0, 0.55] : u < MORE ? [3.2, SHARED, 0.5] : [MORE, SHARED, 0.8];
      const last = u < 3.2 ? SHARED - 1 : COUNT - 1, t = Math.max(0, (u - from) / each), j = Math.min(last, first + Math.floor(t)), k = Math.min(1, t - (j - first));
      const in_ = j + ramp(k, 0.66, 0.3), made = ramp(u, COPY, 0.8), out = ramp(u, 5.5, 0.7), back = ramp(u, 6.2, 1), chat = u >= SECOND;
      carry(j, k, X(j), X(Math.min(last, j + 1)), [SLOT[0], 0]);
      WORDS.forEach((_, w) => {
        const read = w < j || (w === j && k >= IN);
        if (chat && w >= SHARED) paint(second[w], [X(w), 0, 2], u >= MORE && read ? TAN : WHITE);
        else paint(row[w], [X(w), 0, 2], tone(w, read || (u >= MORE && w < SHARED)));
      });
      if (chat && u < MORE) taken = SHARED;
      if (out < 1) fill(main, [SLOT[0] + out * 8, 0, SLOT[2]], chat ? COUNT : in_, SIZE);
      // A copy starts from nothing and grows on its way, so that it is never a second one on top of the first.
      if (made > 0) fill(saved, arc(SLOT, ASIDE, made, 1.8), SHARED, SIZE * made);
      // What moves in is a copy of the saved one, which stays for the next chat.
      if (back > 0) fill(incoming, arc(ASIDE, SLOT, back, 0), u < MORE ? SHARED : in_, SIZE * back);
      said.saved = u > COPY + 1 && ["kept near a chat\u2019s end", [ASIDE[0], TOP, ASIDE[2]]];
      said.stale = u > 4.7 && u < 5.8 && ["has \u201cthe sun\u201d: no use", [SLOT[0], TOP, SLOT[2]], "toy__late"];
      said.only = u > MORE + 0.2 && ["only these are read", [X(4), 0, 2.45], "toy__below toy__late"];
    },
    // Four ways, one after another.
    (u, said) => {
      const EACH = 2.7, s = Math.min(3, Math.floor(u / EACH)), v = u - s * EACH;
      way(s, v);
      const title = ["smaller boxes: DeepSeek-V2", "recent words only: Gemma 3", "picked words: DeepSeek-V3.2", "fixed memory: Qwen3-Next, Kimi K3"][s];
      if (u > 0.3) said.title = [title, [0, 1.5, -2], "toy__late"];
      if (s === 0 && v > 1.3) { said.before = ["before", [-3.6, 0.3, -1.4], "toy__below"]; said.after = ["after", [-3.6, 0.3, 0.9], "toy__below toy__late"]; }
      if (s === 1 && v > 1.4) said.most = ["most layers", [-1.6, 0.3, -1.4]];
      const note = ["", "a few layers see everything", "a quick check picks a few", "a few layers keep every word"][s];
      if (note && v > 0.7) said.few = [note, [0, 0, 2.2], "toy__below"];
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
