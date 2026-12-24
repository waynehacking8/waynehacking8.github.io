/* The opening picture of the Kimi K3 post. A worker reads a row of words. Full attention carries a key and a value of
   every one to a wall that keeps growing. The other way has a state of four channels, each fading at its own speed:
   S = G * S + U of the post. A channel's column shows what is left of one early word, and the newer words on top of it. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const COUNT = 8, MARK = 3, FADE = .15, ALL = 9;  // words; the one to remember; what is left at a channel's reach; "forgets nothing"
const HELD = .25;  // less of the early word than this counts as gone, in the picture and in the total
const PITCH = 1.2, ROW = 2.1, BACK = -2, PAD = .172, PACE = .45;  // from word to word; the depths; a pad's top; seconds a word takes
const TALL = .55;  // the height of one box at scale one
const LEAD = 1.02, CARRY = .2;  // the reader stands just past the word, and its pair leaves a moment later
const HIGH = 1, MORE = .19;  // the height of the whole early word in a column, and of each newer word on top of it
const STEPS = [null, [2, 2, 2, 2], [ALL, ALL, ALL, ALL], [1, 2, 4, ALL]];  // reach of each channel, in words
const atX = (i) => (i - (COUNT - 1) / 2) * PITCH, colX = (c) => (c - 1.5) * 2.1 - .7;  // the columns leave the right end to the reader

export async function mount(root) {
  const sizeIn = root.querySelector("[data-in=size]"), sizeOut = root.querySelector("[data-size]");
  const reachIn = [...root.querySelectorAll("[data-in=reach]")], reachOut = [...root.querySelectorAll("[data-reach]")];
  const box = root.querySelector(".toy");
  const world = await stage(box, (wide) => wide > 600 ? { from: [3, 38], at: [0, .7, 0], wide: 12.5 } : { from: [2, 42], at: [.45, .7, .2], wide: 11.2 },
    { cast: ["/assets/toys/worker.glb", "/assets/toys/experts.glb", "/assets/toys/kimi.glb"], reach: 7 });
  let full = true, reach = [...STEPS[1]], shown = [...reach], size = COUNT, t = 0, held = null;

  // many() scales evenly, so a stack is added at the origin and then stretched and moved.
  const stretch = ({ mesh }, list) => list.forEach(([at, by], n) => {
    const m = mesh.instanceMatrix.array, first = (mesh.count - list.length + n) * 16;
    for (let row = 0; row < 3; row++) { for (let col = 0; col < 4; col++) m[first + col * 4 + row] *= by[row]; m[first + 12 + row] += at[row]; }
  });

  /* Each kind of part is drawn in one go, so the whole picture costs a handful of draw calls.
     The text: a pad for each word, the early one rust. */
  /* A pad is a box pressed flat, since a part drawn many times at once has to be one mesh. */
  const pads = world.many("slab", COUNT);
  pads.begin();
  for (let i = 0; i < COUNT; i++) if (i !== MARK) pads.add([0, 0, 0]);
  pads.end();
  stretch(pads, [...Array(COUNT).keys()].filter((i) => i !== MARK).map((i) => [[atX(i), 0, ROW], [1.85, PAD * 1.1 / TALL, 2.2]]));
  world.put("gone", [atX(MARK), 0, ROW], { scale: 1.1 });
  const reader = world.actor("worker", [atX(0) + LEAD, 0, .75], { scale: 1.7 });
  /* The boxes: the words, a key and a value of each kept in a wall, and the four columns of the state. */
  const boxes = world.many("kvbox", COUNT * 3 + 4, "tall"), rust = world.many("mark", 7, "tall");
  const floors = world.many("plate", 4, "tall");
  const TOP = PAD * 2;  // a column's floor

  let head = 0, state = 0;  // the word being read, with its share; how far the state has taken the wall's place
  const whole = () => (size - 1) * PACE + .8;
  function move(dt) {
    t = Math.min(whole(), t + dt);
    const still = world.still.matches, ease = still ? 1 : 1 - Math.exp(-dt * 7);
    head = Math.min(size - 1, t / PACE);
    state = mix(state, +!full, ease);
    shown = shown.map((n, c) => mix(n, reach[c], ease));
    const walking = !still && head < size - 1 ? 1 : 0;
    reader.position.x = mix(reader.position.x, atX(head) + LEAD, still ? 1 : 1 - Math.exp(-dt * 10));
    reader.act("holding-both", 1 - walking); reader.act("idle", walking); reader.live(dt);
  }

  /* What is left of the early word in a channel, and how much of everything else it holds. */
  const left = (r, i) => r >= ALL - .01 ? .92 ** ((head - i) / 4) : FADE ** ((head - i) / r);
  const newer = (r) => { let sum = 0; for (let i = 0; i <= head; i++) if (i !== MARK) sum += left(r, i); return sum; };
  const read = (i) => part(t, i * PACE - .2, i * PACE + .05);  // how far word i has been read

  const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
  const out = Object.fromEntries(["first", "then", "more", "said"].map((n) => [n, root.querySelector(`[data-${n}]`)]));
  const seen = () => head >= MARK - .01;
  function show() {
    const last = Math.floor(head + 1e-6), wall = 1 - state;
    boxes.begin(); rust.begin(); floors.begin();
    for (let i = 0; i < COUNT; i++) if (read(i) > .01) (i === MARK ? rust : boxes).add([atX(i), PAD * 1.1, ROW], 0, 1.1 * read(i));
    // Each kept pair leaves the word behind the reader and lands on the wall as one stack, one pair after another.
    for (let i = 0; i < COUNT; i++) [0, 1].forEach((j) => {
      const k = part(t, i * PACE + CARRY, i * PACE + CARRY + .5), s = 1.1 * wall * part(k, 0, .15);
      if (s > .02) (i === MARK ? rust : boxes).add([atX(i), mix(PAD * 1.1, 0, k) + j * .606 * part(k, 0, .15) + Math.sin(Math.PI * k) * .7, mix(ROW, BACK, k)], 0, s);
    });
    // The stacks go in last, so that stretch() finds them at the end of each batch.
    const high = [[], [], []];
    shown.forEach((r, c) => {
      const kept = left(r, MARK), h = seen() ? HIGH * kept * part(kept, HELD - .09, HELD) * state : 0, more = MORE * newer(r) * state;
      if (state > .02) { floors.add([0, 0, 0]); high[2].push([[colX(c), 0, BACK], [3.2 * state, 2 * PAD / TALL * state, 3.8 * state]]); }
      if (h > .03) { rust.add([0, 0, 0]); high[0].push([[colX(c), TOP, BACK], [1.5, h / TALL, 1.5]]); }
      if (more > .1) { boxes.add([0, 0, 0]); high[1].push([[colX(c), TOP + (h > .03 ? h : 0), BACK], [1.5 * .96, more / TALL, 1.5 * .96]]); }
    });
    boxes.end(); rust.end(); floors.end();
    stretch(rust, high[0]); stretch(boxes, high[1]); stretch(floors, high[2]);

    const still = reach.filter((r) => left(r, MARK) > HELD).length, lost = !full && seen() && !still;
    // Names on one line of the screen: the camera looks a little from the side, so the ground they stand on slopes.
    const narrow = box.clientWidth <= 600, slope = Math.tan((narrow ? 2 : 3) * Math.PI / 180), line = (x, z) => [x, 0, z - x * slope];
    const name = (key, words, under, at, kind = "toy__below") => world.say(key, words && `${words}<br><small>${under}</small>`, at, kind);
    name("early", "early word", lost ? "gone" : "", line(atX(MARK), ROW + .55), lost ? "toy__below toy__late" : "toy__below");
    name("text", "the text", `${size} words`, line(atX(.5), ROW + .55));
    // The names behind wait until the reader has walked through their place.
    const done = head >= size - 1;
    name("kept", full && done && state < .5 ? "kept" : "", `${size} keys, ${size} values`, line(0, BACK + .75));
    for (let c = 0; c < 4; c++) {
      const r = reach[c], words = r >= ALL ? "keeps all" : `${Math.round(r)} word${Math.round(r) > 1 ? "s" : ""}`;
      name(`reach${c}`, !full && state >= .5 && done ? `${narrow ? "ch." : "channel"} ${c + 1}` : "", words, line(colX(c), BACK + 1.15));
    }
    put(out.first, full ? "Token 1,000,000" : "Early word");
    put(out.then, full ? "reads 999,999" : seen() ? `still in ${still} of 4` : "not read yet");
    put(out.more, full ? box.clientWidth > 600 ? "Keys and values kept" : "Keys and values" : "State");
    put(out.said, full ? `${last + 1} and ${last + 1}` : "4 channels");
  }

  const which = () => full ? 0 : reach.every((n) => n === reach[0]) ? reach[0] >= 6 ? 2 : 1 : 3;
  const words = () => {
    // One row of sliders: how much is read under full attention, the four channels otherwise.
    sizeIn.parentElement.style.display = full ? "" : "none";
    reachIn.forEach((el) => { el.parentElement.style.display = full ? "none" : ""; });
    sizeIn.value = size; sizeOut.textContent = String(size);
    reach.forEach((r, c) => { reachIn[c].value = Math.round(r); reachOut[c].textContent = r >= ALL ? "all" : String(Math.round(r)); reachIn[c].setAttribute("aria-valuetext", r >= ALL ? "keeps all" : `${Math.round(r)} words`); });
    world.wake();
  };
  /* A new step reads the row again only when the reader meets a new kind of memory; after that only the channels move. */
  const go = steps(root, (i) => {
    const again = !STEPS[i] || full;
    full = !STEPS[i]; if (STEPS[i]) reach = [...STEPS[i]];
    size = COUNT; if (again) t = 0; if (world.still.matches || !again) t = whole();
    words();
  });
  // go() sets the step's own reach, so the reader's values are put back after it.
  const set = (to) => { full = false; reach = to; go(which(), true); reach = to; t = whole(); words(); };
  const channel = (c, value) => { const r = Math.max(1, Math.min(ALL, value)); if (r === reach[c] && !full) return; const to = [...reach]; to[c] = r; set(to); };
  reachIn.forEach((el, c) => { el.oninput = () => channel(c, +el.value); });
  sizeIn.oninput = () => { size = +sizeIn.value; t = whole(); words(); };

  // A column is taken by its floor or anywhere up its stack.
  const { canvas } = world, column = (e) => {
    if (world.under(e) !== "tall") return null;
    const low = world.world(e, { y: 2 * PAD });
    if (!low || low[2] > BACK + 1) return null;
    const x = low[2] < BACK ? world.world(e, { z: BACK })[0] : low[0];
    return Math.max(0, Math.min(3, Math.round((x - colX(0)) / (colX(1) - colX(0)))));
  };
  canvas.addEventListener("pointerdown", (e) => { const c = column(e); if (c === null || full) return; held = { c, y: e.clientY, r: reach[c] }; canvas.setPointerCapture(e.pointerId); e.preventDefault(); });
  canvas.addEventListener("pointermove", (e) => {
    canvas.style.cursor = held ? "grabbing" : !full && column(e) !== null ? "grab" : "";
    if (held) channel(held.c, Math.round(held.r + (held.y - e.clientY) / 12));
  });
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { held = null; });
  canvas.addEventListener("touchstart", (e) => { if (!full && column(e.touches[0]) !== null) { e.preventDefault(); e.stopPropagation(); } }, { passive: false });

  go(0);
  const frame = (dt) => { move(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ full, reach, size, t }), frame: (seconds = 1 / 60) => { for (let s = 0; s < seconds; s += 1 / 60) move(1 / 60); show(); world.draw(); } };
}
