/* The opening story of the CUDA guide: a stadium card show. The CPU calls once, every seat (a thread) turns the card of its
   own number, and one picture appears. A section is a block of 256 threads, a row of 32 in it a warp. The cards come from a
   faraway store, the global memory, in boxes of eight. */
import { mix, part } from "/javascripts/scene.js";
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const SEAT = 0.2, RISE = 0.2, DEEP = 0.28, ROWS = 8, TIERS = 6, ACROSS = 32, SECTION = 7, SIDES = 2;  // as in tools/figs/toys/stand.py
const UP = 1.85, BACK = 2.96, FOOT = 0.95, FANS = 4, BLOCKS = (2 * SIDES + 1) * TIERS;
const COLORS = { "36,70,95": "navy", "91,140,163": "blue", "188,214,214": "pale", "251,240,214": "cream", "242,177,60": "gold" };
const TONES = { navy: ["#24465f", "#fffaf0"], blue: ["#5b8ca3", "#fffaf0"], pale: ["#bcd6d6"], cream: ["#fbf0d6"], gold: ["#f2b13c"] };
const SECONDS = [7, 9, 11, 9.5, 6.5, 7], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0));
const BELT = 1.6, YARD = 2.4, GAP = 0.42, LOOSE = 0.6, WIDE = 8 * SEAT, MOST = 8;  // the belt, the lines of four boxes in front of it, further apart where the bar runs over them, and how many lines there are
const STORE = 24, SHELVES = [1.8, 0.68];  // the store, and from one column and shelf to the next
const HOLD = [0, 0.13, 0.1];  // from a seat to its card
/* The seats that show their numbers: [row, seat], in the middle section at the front. */
const SHOWN = [[2, 9], [3, 14], [1, 18]], FRONT = SIDES, NUMBER = ([row, seat]) => FRONT * ROWS * ACROSS + row * ACROSS + seat;
/* The seats that share the cards of one box: these rows, from this seat on. */
const SHARE = [5, 6, 7], FROM = 12;
const noise = (n) => { const x = Math.sin(n * 12.9898) * 43758.5453; return x - Math.floor(x); };
const ramp = (t, from, long) => part(t, from, from + long);
const arc = (a, b, k, high = 0) => a.map((v, j) => mix(v, b[j], k) + (j === 1 ? Math.sin(k * Math.PI) * high : 0));
const seatAt = (section, tier, row, seat) => [section * SECTION + (seat - 15.5) * SEAT, FOOT + tier * UP + row * RISE, -tier * BACK - row * DEEP];
const plus = (a, b) => a.map((v, j) => v + b[j]);

/* The order in which the sections start: from the megaphone outwards, but not in step. */
const ORDER = (() => {
  const all = Array.from({ length: BLOCKS }, (_, i) => ({ i, far: Math.abs(i % 5 - 1) + Math.floor(i / 5) * 0.8 + noise(i + 5) * 1.6 })).sort((a, b) => a.far - b.far), at = [];
  all.forEach(({ i }, n) => { at[i] = n / BLOCKS; });
  return at;
})();

/* The colour of every seat, from a picture with one pixel for each. */
async function picture(url) {
  const image = new Image(); image.src = url; await image.decode();
  const c = document.createElement("canvas"); c.width = image.width; c.height = image.height;
  const pen = c.getContext("2d"); pen.drawImage(image, 0, 0); const { data } = pen.getImageData(0, 0, c.width, c.height);
  return (column, row) => COLORS[[...data.slice(4 * ((c.height - 1 - row) * c.width + column), 4 * ((c.height - 1 - row) * c.width + column) + 3)].join()];
}

/* Where the camera looks: [height in degrees, x, y, z, how wide], at a second of the story. */
const CAMERA = (narrow) => {
  const all = narrow ? [7, -1.4, 4.9, -6, 19] : [7, -0.6, 5.1, -6, 25.5], seats = narrow ? [16, -0.35, 1.12, 0, 3] : [16, -0.35, 1.2, 0, 4.4];
  const row = narrow ? [27, 0, 1.3, 0.6, 7.4] : [27, 0, 1.5, 0.4, 9], store = narrow ? [15, 21.8, 2.25, 1, 7.6] : [15, 21.6, 2.1, 1, 9.4], pair = narrow ? [40, 3.5, 0.7, 2.2, 14.6] : [38, 3.5, 1, 1.6, 17];
  const last = narrow ? [20, -0.4, 3.9, -4, 25.5] : [16, -0.4, 4.1, -4, 31], [, two, three, four, five, six] = STARTS;
  return [[0, all], [two - 0.3, all], [two + 1.4, seats], [two + 6.1, seats], [two + 7.4, row], [three + 0.2, row], [three + 1.9, store], [three + 4.3, store], [three + 7.3, row], [four, row], [four + 1.2, pair], [five - 0.1, pair], [five + 1, row], [six + 0.1, row], [six + 1.6, last]];
};

export async function mount(root) {
  const toy = root.querySelector(".toy"), narrow = () => root.clientWidth <= 700;
  const [world, color] = await Promise.all([stage(toy, () => ({ from: [0, 7], at: [0, 5, -6], wide: 24 }), { cast: ["/assets/toys/stand.glb"], reach: 17, sun: [-16, 20, 26], on: [0, 6, -7] }), picture("/assets/toys/whale.png"), document.fonts.load("600 20px Mulish")]);

  const seats = [];
  for (let section = -SIDES; section <= SIDES; section++) for (let tier = 0; tier < TIERS; tier++) for (let row = 0; row < ROWS; row++) for (let seat = 0; seat < ACROSS; seat++)
    seats.push({ block: tier * 5 + section + SIDES, row, seat, at: seatAt(section, tier, row, seat), color: color((section + SIDES) * ACROSS + seat, tier * ROWS + row) });
  const mine = (section, row, seat) => color((section + SIDES) * ACROSS + seat, row);
  for (let section = -SIDES; section <= SIDES; section++) {
    for (let tier = 0; tier < TIERS; tier++) world.put("terrace", [section * SECTION, FOOT + tier * UP, -tier * BACK]);
    world.put("rim", [section * SECTION, FOOT + TIERS * UP - 0.2, -TIERS * BACK + 0.8]);
  }
  for (const x of [-10.5, -3.5, 3.5, 10.5]) for (let tier = 0; tier < TIERS; tier++) world.put("aisle", [x, FOOT + tier * UP, -tier * BACK]);
  for (let i = -5; i <= 5; i++) world.put(i % 2 ? "pennant-blue" : "pennant-gold", [i * 3.5, FOOT + TIERS * UP + 0.25, -TIERS * BACK + 0.65]);
  const caller = world.put("megaphone", [-6.4, 0, 4], { turn: -0.55 }), rack = world.put("shelf"), bar = world.put("bar", undefined, { tap: "bar" }), ready = [0, 1].map(() => world.put("ready"));
  const place = (o, at, size = 1) => { o.visible = size > 0.01; o.position.set(...at); o.scale.setScalar(Math.max(size, 0.01)); };

  const many = (name, most) => world.many(name, most), names = [...Object.values(COLORS), "rust"];
  const fans = Array.from({ length: FANS }, (_, i) => many(`fan-${"abcd"[i]}`, seats.length)), cards = Object.fromEntries(names.map((c) => [c, many(`card-${c}`, seats.length)]));
  const boxes = many("box", 80), lids = many("lid", 80), ways = many("way", 40);
  world.put("store", [STORE, 0, 0.2]);
  fans.forEach((f) => f.begin());
  seats.forEach(({ at: [x, y, z] }, i) => fans[Math.floor(noise(i) * FANS)].add([x + (noise(i + 0.3) - 0.5) * 0.03, y + noise(i + 0.6) * 0.02, z], (noise(i + 0.9) - 0.5) * 0.7));
  fans.forEach((f) => f.end());
  const plates = SHOWN.map((s) => world.card(String(NUMBER(s)), { w: 1.4, d: 1.4, h: 0.06, size: 0.6 }));
  const sums = SHOWN.map((s) => world.card(`${FRONT} × 256 + ${s[0] * ACROSS + s[1]} = ${NUMBER(s)}`, { w: 5.8, d: 0.95, h: 0.08, size: 0.55 }));

  /* A card in a hand: turned from its blank back (0) to its color (1), and lifted. */
  const hold = (c, at, turned, lift = 0) => cards[c].add([at[0], at[1] + HOLD[1] + lift, at[2] + HOLD[2]], 0, 1, (1 - turned) * Math.PI);
  /* A row that is about to wait anew: its cards go down, and then they are gone. */
  const away = (u) => (u < 0.5 ? [1, -0.2 * ramp(u, 0, 0.5)] : null);
  /* How far a row has turned when a share p of the stand is done; a row takes `slow` of the whole. */
  const swept = (p, { block, row }, slow) => part(p, ORDER[block] * 0.72 + row * 0.022, ORDER[block] * 0.72 + row * 0.022 + slow);

  /* A box at a place, its lid open by a share; `inside` says for each of its eight cards the color, or nothing. */
  function box([x, y, z], open, inside, size = 1) {
    if (size < 0.02) return;
    boxes.add([x, y, z], 0, size);
    if (open < 1) lids.add([x, y + 0.25 + open * 0.2, z - 0.16], 0, 1 - open * 0.98, -open * 2);
    if (open > 0) for (let j = 0; j < 8; j++) {
      const c = inside(j); if (!c) continue;
      const waste = c === "rust", lean = waste ? (noise(x * 7 + z * 31 + j) - 0.5) * 0.5 : 0;
      cards[c].add([x + (j - 3.5) * SEAT * size, y + (0.05 + 0.16 * Math.min(1, open * 1.4) - (waste ? 0.03 : 0)) * size, z + (waste ? 0.02 : 0)], 0, size, waste ? -0.35 : 0, lean);
    }
  }
  /* The place of box b when they lie in lines of four: a line is as wide as a row of seats. */
  const spot = (section, b, gap = GAP) => [section * SECTION + (b % 4 - 1.5) * WIDE, 0, YARD + Math.floor(b / 4) * gap];
  /* One row of a section gets its cards: seat i finds its own at want(i) = [box, place in it]. Box b comes to its place at
     due(b), one after the other along the belt. The row can turn only when the last card is there: the result is how far it has. */
  function fetch(u, section, count, want, due, speed, start = Infinity, peek = 0) {
    const last = due(count - 1) + 1.15, used = new Map(Array.from({ length: ACROSS }, (_, i) => [want(i).join(), i])), turned = ramp(u, last, 0.5);
    for (let b = 0; b < count; b++) {
      const to = spot(section, b), left = due(b) - u, x = Math.min(to[0] + Math.max(0, left) * speed, start + b * 1.75), off = ramp(u, due(b), 0.3), open = Math.max(ramp(u, due(b) + 0.3, 0.25), b ? 0 : peek);
      if (x > STORE + 6) continue;
      const gone = u > due(b) + 0.55;
      box([x, mix(0.22, 0, off), mix(BELT, to[2], off)], open, (j) => (used.has(`${b},${j}`) ? !gone && mine(section, 0, used.get(`${b},${j}`)) : gone ? "rust" : mine(section, 0, (b * 5 + j * 3) % 32)));
    }
    for (let i = 0; i < ACROSS; i++) {
      const [b, j] = want(i), k = ramp(u, due(b) + 0.55, 0.55); if (k <= 0) continue;
      const from = plus(spot(section, b), [(j - 3.5) * SEAT, 0.21, 0]), to = seatAt(section, 0, 0, i), c = mine(section, 0, i);
      if (k < 1) cards[c].add(arc(from, plus(to, [0, 0.06, HOLD[2]]), k, 0.7), 0, 1, k * Math.PI);
      else hold(c, to, turned, mix(-0.07, 0.03 + Math.sin(turned * Math.PI) * 0.07, turned));
    }
    place(ready[section], [section * SECTION, FOOT + 0.1, 0.82], turned);
    return turned;
  }
  const near = (i) => [Math.floor(i / 8), i % 8], scattered = (i) => [(i * 13 + 5) % 32, Math.floor(noise(i + 2) * 8)];
  /* The boxes of a row whose seats want every nth card, laid out and used. */
  function laid(lines, size) {
    for (let b = 0; b < 4 * lines; b++) box(spot(0, b, LOOSE), 1, (j) => (b * 8 + j) % lines ? "rust" : null, size);
  }
  /* What the step before left on the ground is cleared away: the boxes of a row that found its cards at want(i), and its light. */
  function clear(u, section, count, want) {
    const size = 1 - ramp(u, 0, 0.4), used = new Set(Array.from({ length: ACROSS }, (_, i) => want(i).join())); if (size <= 0) return;
    for (let b = 0; b < count; b++) box(spot(section, b), 1, (j) => (used.has(`${b},${j}`) ? null : "rust"), size);
    place(ready[section], [section * SECTION, FOOT + 0.1, 0.82], size);
  }

  /* The reader's own hand on the bar: how many lines of boxes, and how far the stand has come since. */
  let hand = null, clock = 0, since = 0;  // the lines the reader pulled out, and the seconds and the moment since then
  const full = (lines) => 1.3 * lines;  // seconds for the whole picture
  const pulled = (u) => track(u, [[0.5, 1], [1.7, 8], [4.1, 8], [4.9, 1]]);

  // Each step draws its own stage from nothing and says how each seat holds its card; u is the time since it began.
  const STEPS = [
    // One call, a wave through all sections, and then the sections turn their rows.
    (u, said) => {
      const p = (u - 2) / 3.5, shout = Math.sin(ramp(u, 0.7, 0.5) * Math.PI);
      caller.scale.setScalar(1 + shout * 0.14);
      said.cpu = ["the CPU calls once", [narrow() ? -2.7 : -3.2, 0, 4.6]];
      return (s) => {
        const wave = u - 0.95 - Math.hypot(s.at[0] + 5, s.at[1] - 1) * 0.045;
        return [swept(p, s, 0.06), wave > 0 && wave < 0.4 ? Math.sin(wave / 0.4 * Math.PI) * 0.2 : 0];
      };
    },
    // The middle section once more: three seats work out their number and turn the card that has it, then all rows.
    (u) => {
      const back = ramp(u, 0.2, 0.7);
      let now = -1;
      SHOWN.forEach((s, i) => {
        const from = 1.5 + i * 1.5, up = ramp(u, from, 0.3), turn = ramp(u, from + 0.65, 0.45), down = ramp(u, 6.1, 0.4); if (up <= 0 || down >= 1) return;
        const c = mine(0, ...s), at = seatAt(0, 0, ...s); now = i;
        plates[i].paint(turn < 0.5 ? { tone: "#fffaf0" } : { tone: TONES[c][0], ink: TONES[c][1] });
        place(plates[i], plus(at, [0, 0.16 + up * 0.12 * (1 - down), 0.13 + up * 0.06]), mix(0.14, 0.3, up * (1 - down)));
        plates[i].rotation.x = Math.PI / 2 + (turn < 0.5 ? turn : turn - 1) * Math.PI;
      });
      if (now >= 0) { sums[now].paint({ tone: "#fffaf0" }); place(sums[now], [-0.35, 0.6, 0.87], 0.37 * (1 - ramp(u, 6.1, 0.3))); sums[now].rotation.x = Math.PI / 2; }
      return (s) => {
        if (s.block !== FRONT) return [1, 0];
        const i = SHOWN.findIndex(([row, seat]) => row === s.row && seat === s.seat);
        if (i >= 0 && u > 1.5 + i * 1.5) return u < 6.5 ? null : [1, 0];
        return [u < 1.2 ? 1 - back : ramp(u, 6.4 + s.row * 0.17, 0.4), 0];
      };
    },
    // The way of the cards: from the store, one box of eight opened, four boxes to the row.
    (u, said) => {
      const due = (b) => 7.3 + b * 0.22, peek = ramp(u, 2.1, 0.5) - ramp(u, 3.8, 0.4), first = STORE - 2.5;
      const turned = fetch(u, 0, 4, near, due, (first + 2.4) / 3.1, first, peek);
      said.store = u > 1.7 && u < 4.4 && ["global memory", [first, 4.75, 0.2]];
      said.box = u > 2.4 && u < 4.2 && ["one box, eight cards", [first, 0, 2.5], "toy__below"];
      said.row = turned > 0.5 && ["32 cards, four boxes", [0, 0, YARD + 0.4], "toy__below"];
      return (s) => (s.block === FRONT && s.row === 0 ? away(u) : [1, 0]);
    },
    // Neighbours against scattered: one box a tick for each row.
    (u, said) => {
      const due = (b) => 1.5 + b * 0.17;
      fetch(u, 0, 4, near, due, 10); fetch(u, 1, 32, scattered, due, 10);
      clear(u, 0, 4, near);
      const count = (most) => Math.max(0, Math.min(most, Math.floor((u - 1.5) / 0.17) + 1));
      said.a = u > 1.3 && [`neighbors: ${count(4)} boxes`, [0, 0, YARD + 0.35], "toy__below"];
      said.b = u > 1.3 && [`scattered: ${count(32)} boxes`, [SECTION, 0, YARD + ramp(u, 1.5, 32 * 0.17) * 7 * GAP + 0.35], "toy__below"];
      return (s) => ((s.block === FRONT || s.block === FRONT + 1) && s.row === 0 ? away(u) : [1, 0]);
    },
    // The shelf of the section: one box comes once, and three rows use its cards.
    (u, said) => {
      const due = 1.5, at = [0, 0, YARD], off = ramp(u, due, 0.3), open = ramp(u, due + 0.3, 0.25), stand = ramp(u, 0.3, 0.6);
      clear(u, 0, 4, near); clear(u, 1, 32, scattered);
      const slot = (j) => [(j - 3.5) * 0.225, FOOT + 0.36, 0.8];
      place(rack, [0, FOOT + 0.1, 0.78], stand);
      box([Math.max(0, (due - u) * 9), mix(0.22, 0, off), mix(BELT, at[2], off)], open, () => u < due + 0.55 && "navy");
      for (let j = 0; j < 8; j++) {
        const k = ramp(u, due + 0.55 + j * 0.04, 0.55);
        if (k > 0) cards.navy.add(arc([(j - 3.5) * SEAT, 0.21, YARD], slot(j), k, 0.5));
        SHARE.forEach((row, r) => {
          const go = ramp(u, 2.95 + r * 0.65 + j * 0.05, 0.5), to = plus(seatAt(0, 0, row, FROM + j), HOLD);
          if (go > 0) cards.navy.add(arc(slot(j), to, go, 0.6));
        });
      }
      said.shelf = u > 5 && ["one box for 24 seats", [0, 0, YARD + 0.35], "toy__below"];
      return (s) => (s.block === FRONT && SHARE.includes(s.row) && s.seat >= FROM && s.seat < FROM + 8 ? away(u) : [1, 0]);
    },
    // The whole stand again: the bar says how many boxes a row waits for, and the picture comes at that pace.
    (u, said) => {
      const lines = hand ?? pulled(u), whole = Math.round(lines), blank = ramp(u, 0.2, 0.7);
      let p = 0;
      if (hand === null) { const from = 1.5; for (let i = 0, n = 60, d = Math.max(0, u - from) / n; i < n; i++) p += d / full(pulled(from + (i + 0.5) * d)); }
      else p = world.still.matches ? 1.2 : clock / full(hand);
      const gone = 1 - ramp(u, 0, 0.4);
      box([0, 0, YARD], 1, () => null, gone); place(rack, [0, FOOT + 0.1, 0.78], gone);
      laid(whole, ramp(u, 0.4, 0.4));
      place(bar, [0, 0, YARD + (lines - 1) * LOOSE + 0.6], ramp(u, 0.3, 0.5));
      said.bar = u > 1.2 && [`${4 * whole} boxes for a row`, [0, 0, YARD + (lines - 1) * LOOSE + 1.1], "toy__below"];
      return (s) => [hand === null && u < 1 ? 1 - blank : swept(p * 1.02, s, 0.06), 0];
    },
  ];

  const shown = ["cpu", "store", "box", "row", "a", "b", "shelf", "bar"], own = [rack, bar, ...ready, ...plates, ...sums];
  function draw(t, step) {
    const [height, x, y, z, wide] = track(t, CAMERA(narrow())), low = Math.max(1, toy.clientWidth / toy.clientHeight / (narrow() ? 1.09 : 1.45)), now = performance.now(), said = {};
    if (step !== 5) since = now;
    clock = (now - since) / 1000;  // real time, so a slow computer shows fewer pictures and not a slower run
    world.look({ from: [0, height], at: [x, y, z], wide: wide * low });  // a low frame shows more to the sides, not less in height
    own.forEach((o) => { o.visible = false; }); caller.scale.setScalar(1);
    const all = [...Object.values(cards), boxes, lids, ways]; all.forEach((c) => c.begin());
    if (t > STARTS[1] + 1.4) for (let i = 0; i < 34; i++) ways.add([-3 + i, 0, BELT]);
    if (step === 2) for (let c = 0; c < 6; c++) for (let r = 0; r < 5; r++) box([STORE + (c - 2.5) * SHELVES[0], 0.2 + r * SHELVES[1], 0], r === 0 && c === 1 ? 0 : noise(c * 5 + r) > 0.6 ? 0 : 1, (j) => Object.values(COLORS)[Math.floor(noise(c * 7 + r * 3 + Math.floor(j / 3)) * 5)]);
    const seat = STEPS[step](t - STARTS[step], said);
    for (const s of seats) { const h = seat(s); if (h) hold(s.color, s.at, h[0], h[1]); }
    all.forEach((c) => c.end());
    shown.forEach((key) => world.say(key, ...(said[key] || [""])));
    follow();
    return step === 5 && hand !== null && clock < full(hand) * 1.2;
  }

  // The bar is thin on a phone, so the finger takes a wider strip that lies over it, where the page does not scroll.
  const grip = document.createElement("div"); grip.dataset.drag = "bar"; grip.style.cssText = "position:absolute;height:44px;margin-top:-22px;touch-action:none;cursor:grab"; toy.append(grip);
  function follow() {
    grip.hidden = !bar.visible; if (grip.hidden) return;
    const { x, z } = bar.position, [left, top] = world.spot([x - 3.5, 0.2, z]), [right] = world.spot([x + 3.5, 0.2, z]);
    Object.assign(grip.style, { left: left * 100 + "%", top: top * 100 + "%", width: (right - left) * 100 + "%" });
  }
  const pull = (e) => {
    const p = world.world(e, { y: 0.2 }); if (!p) return;
    const lines = Math.max(1, Math.min(MOST, Math.round((p[2] - off - YARD - 0.6) / LOOSE) + 1));
    if (lines !== hand) { hand = lines; since = performance.now(); world.wake(); }
  };
  let off = null;  // from the bar to the finger that holds it
  grip.addEventListener("pointerdown", (e) => { const p = world.world(e, { y: 0.2 }); if (!p) return; off = p[2] - bar.position.z; grip.setPointerCapture(e.pointerId); grip.style.cursor = "grabbing"; e.preventDefault(); });
  grip.addEventListener("pointermove", (e) => { if (off !== null) pull(e); });
  for (const end of ["pointerup", "pointercancel"]) grip.addEventListener(end, () => { off = null; grip.style.cursor = "grab"; });
  grip.addEventListener("click", (e) => e.stopPropagation());  // a click on the picture pauses the story; letting go of the bar is none

  root.toy = { world };
  story(root, world, SECONDS, draw);
  /* What is wrong at the moment shown: a card with words that the frame cuts. For the check. */
  root.story.covered = () => [...plates, ...sums].filter((o) => o.visible).flatMap((o) => {
    const wide = plates.includes(o) ? 0.21 : 1.05, high = plates.includes(o) ? 0.21 : 0.17, { x, y, z } = o.position;
    return [[-1, -1], [1, 1]].some(([i, j]) => world.spot([x + i * wide, y + j * high, z]).some((v) => v < 0 || v > 1)) ? ["a card with words is cut off"] : [];
  });
}
