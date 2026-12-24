/* The opening picture of FDE chapter 5: receipts ride a belt past a reviewer who follows the
   CSP-1 rule, and a stack keeps the long-run number of wrong ones that get through (section 3.3). */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const RATES = [.005, .01, .02, .04, .06, .08, .1, .14];  // how often the system is wrong
const RUN = 50, EVERY = 10;  // good in a row before sampling, and one in how many is then read
const STEPS = [[2, 100], [3, 100], [7, 100], [7, 70]];  // index of RATES, catch rate in percent
// Long run: the share read, and the share of receipts that leaves wrong. A missed error looks good to the rule.
function long(p, c) {
  const seen = p * c, clean = (1 - seen) ** RUN, full = (1 - clean) / (seen * clean), sample = EVERY / seen;
  const read = (full + sample / EVERY) / (full + sample);
  return { read, out: p * (1 - c * read) };
}
const LIMIT = Math.max(...Array.from({ length: 1400 }, (_, i) => long((i + 1) / 10000, 1).out));  // 2.16%

const GAP = 0.78, SPEED = 0.95, DECK = 0.42, SHEET = 0.04, COLUMN = 22;  // a full column of the stack is the limit, 21.6 of 1,000
// Where each step begins: how far the rule is (reading all, the good ones in a row, the reads since the last), and
// after how many seconds its event has happened, which is what a reader without motion sees.
const BEGIN = [{ full: true, good: 45, since: 0, settle: 6, bad: [] }, { full: false, good: 0, since: 7, settle: 6, bad: [2, 7, 10] }, { full: true, good: 0, since: 0, settle: 6, bad: [1, 4, 7, 10] }, { full: true, good: 0, since: 0, settle: 6, bad: [1, 2, 4, 7, 10] }];
const FLAG = 0.86;  // the flag stands as tall as a full column
const pct = (v, digits) => `${(100 * v).toFixed(digits)}%`;

export async function mount(root) {
  const rate = root.querySelector("[data-wrong]"), sharp = root.querySelector("[data-catch]");
  const [outP, outC, readOut, outOut] = ["[data-p]", "[data-c]", "[data-read]", "[data-out]"].map((q) => root.querySelector(q));
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [10, 30], at: [-0.1, 0.75, 0.1], wide: 10.6 } : { from: [10, 36], at: [0, 0.8, 0.1], wide: 8.8 },
    { cast: ["/assets/toys/kv.glb", "/assets/toys/sampling.glb", "/assets/toys/sampling-flag.glb", "/assets/toys/sample-slips.glb", "/assets/toys/worker.glb"], reach: 8 });
  const layout = () => world.canvas.clientWidth > 600 ? { left: -3.8, right: 3.4, station: -0.5, pile: [2.2, 1.6] } : { left: -2.7, right: 2.5, station: -0.5, pile: [1.1, 1.55] };
  const source = world.put("source", [0, 0, 0], { tap: "system" }), exit = world.put("source"), hopper = world.put("bin"), limitFlag = world.put("flag");
  const belt = world.many("belt", 20), slips = world.many("slip", 40), read = world.many("slip-alt", 40), wrong = world.many("slip-wrong", 130), ink = world.many("ink", 130);
  const person = world.actor("worker", [0, 0, 0], { scale: 1.95, tap: "reviewer" });
  let scene = 0, clock = 0, items = new Map(), pile = 22, busy = 0;
  const p = () => RATES[rate.value], c = () => sharp.value / 100, begin = () => BEGIN[scene];

  /* Receipt n reaches the reviewer when the belt has run n gaps. Each follows from the one before it. */
  const item = (n) => {
    if (n < 0) return { ...begin(), read: false, wrong: false, caught: false, errors: 0 };
    if (items.has(n)) return items.get(n);
    const last = item(n - 1);
    let { full, good, since, errors } = last;
    const isRead = full || ++since === EVERY;
    if (isRead && !full) since = 0;
    const isWrong = begin().bad.includes(n) || (n * 0.618 + 0.43) % 1 < p(), caught = isWrong && isRead && (errors++ * 37) % 100 < Math.round(100 * c());
    if (full) { good = caught ? 0 : good + 1; if (good >= RUN) { full = false; since = 0; good = 0; } }
    else if (caught) { full = true; good = 0; }
    const made = { full, good, since, errors, read: isRead, wrong: isWrong, caught };
    items.set(n, made);
    return made;
  };
  const passed = () => Math.floor(clock * SPEED / GAP);  // the last receipt that has reached the reviewer

  function move(dt) {
    clock += dt; busy = Math.max(0, busy - dt);
    const want = 1000 * long(p(), c()).out;
    pile = Math.abs(want - pile) < 0.05 ? want : mix(pile, want, 1 - Math.exp(-dt * 4));
  }

  function show() {
    const wide = world.canvas.clientWidth > 600, l = layout(), run = clock * SPEED, now = passed(), state = item(now);
    source.position.set(l.left - 0.45, 0, 0); exit.position.set(l.right + 0.45, 0, 0); hopper.position.set(l.station + 1.55, 0, -1.25);
    belt.begin(); for (let x = l.left + 0.25; x < l.right; x += 0.5) belt.add([x, 0, 0]); belt.end();
    slips.begin(); read.begin(); wrong.begin(); ink.begin();
    const put = (mesh, at, size) => { mesh.add(at, 0, size); ink.add([at[0], at[1] + 0.046 * size, at[2]], 0, size); };
    let reading = 0;
    for (let n = Math.floor((run - (l.right - l.station)) / GAP); ; n++) {
      const x = l.station + run - n * GAP;
      if (x < l.left) break;
      const it = item(n), after = (x - l.station) / GAP;  // below 0 on the way, then how far past the reviewer
      const done = it.read && after >= 0.5, lift = it.read ? Math.sin(part(after, 0, 1) * Math.PI) : 0;
      if (after > -0.1 && after < 1) reading = Math.max(reading, it.read ? 1 : 0);
      if (it.caught && after > 0) {  // off the belt and into the hopper
        const k = part(after, 0, 1.3);
        if (k < 1) put(wrong, [mix(l.station, l.station + 1.55, k), DECK + Math.sin(k * Math.PI) * 1.0 + k * 0.35, mix(0, -1.25, k)], 0.75 * (1 - part(k, 0.8, 1)));
        continue;
      }
      put(it.wrong && n >= 0 ? wrong : done && n >= 0 ? read : slips, [x, DECK + lift * 0.28, -lift * 0.25], 0.75);
    }
    for (let i = 0; i < Math.ceil(pile - 0.01); i++) {
      const at = [l.pile[0] + Math.floor(i / COLUMN) * 0.6, (i % COLUMN) * SHEET, l.pile[1]];
      wrong.add(at, ((i % 4) - 1.5) * 0.03, 0.7 * Math.min(1, pile - i));
    }
    slips.end(); read.end(); wrong.end(); ink.end();
    const limit = 1000 * LIMIT, over = 1000 * long(p(), c()).out > limit + 1e-3;
    person.position.set(l.station, 0, -0.95); person.act("interact-right", reading); person.act("idle", 1 - reading);
    // The four names stand on one line of the screen, over whatever lies under each.
    const top = world.spot([l.station, 1.85, -0.95])[1] - 42 / world.canvas.clientHeight;
    const name = (key, words, x, z) => {
      let low = 0, high = 6;
      for (let i = 0; i < 20; i++) { const mid = (low + high) / 2; if (world.spot([x, mid, z])[1] > top) low = mid; else high = mid; }
      world.say(key, words, [x, low, z], "toy__below");
    };
    name("system", "system", l.left - 0.45, 0);
    name("reviewer", `reviewer<br><small>reads ${state.full ? "every one" : "1 in 10"}</small>`, l.station - (wide ? 0 : 0.45), -0.95);
    name("caught", "caught", l.station + 1.6, -1.25);
    name("exit", "gets out", l.right + 0.45, 0);
    limitFlag.position.set(l.pile[0] - 0.48, 0, l.pile[1]); limitFlag.scale.setScalar(FLAG);
    world.say("pile", `wrong, gets out<br><small>${Math.round(pile)} of 1,000, limit ${Math.round(limit)}</small>`, [l.pile[0] + Math.floor((Math.ceil(pile - 0.01) - 1) / COLUMN) * 0.3, 0, l.pile[1] + 0.4], over ? "toy__late toy__below" : "toy__below");
  }

  const words = () => {
    const now = long(p(), c());
    outP.textContent = `${+(100 * p()).toFixed(1)}%`; outC.textContent = `${sharp.value}%`;
    rate.setAttribute("aria-valuetext", outP.textContent); sharp.setAttribute("aria-valuetext", outC.textContent);
    readOut.textContent = pct(now.read, 1); outOut.textContent = pct(now.out, 2);
    root.querySelector("[data-limit]").textContent = pct(LIMIT, 2);
    if (world.still.matches) { clock = begin().settle; pile = 1000 * now.out; }
    world.wake();
  };
  const restart = (step) => { scene = step; items = new Map(); clock = 0; };
  const go = steps(root, (step) => { restart(step); [rate.value, sharp.value] = STEPS[step]; words(); });
  // The text follows what the reader sets. Receipts past the reviewer stay as they are; those to come are made anew.
  const said = () => {
    const now = passed();
    for (const n of items.keys()) if (n > now) items.delete(n);
    go(sharp.value < 100 ? 3 : RATES[rate.value] >= .1 ? 2 : RATES[rate.value] >= .03 ? 1 : 0, true);
    words();
  };
  rate.oninput = sharp.oninput = said;

  // A tap on the machine changes how often it is wrong, one on the reviewer how much gets caught.
  world.canvas.addEventListener("click", (e) => {
    const what = world.under(e);
    if (what === "system") rate.value = (+rate.value + 1) % RATES.length;
    else if (what === "reviewer") sharp.value = +sharp.value <= 50 ? 100 : +sharp.value - 10;
    else return;
    said();
  });
  world.canvas.addEventListener("pointermove", (e) => { world.canvas.style.cursor = world.under(e) ? "pointer" : ""; });

  go(0);
  const run = (seconds) => { for (let s = 0; s < seconds; s += 1 / 60) move(1 / 60); };
  const frame = (dt) => { if (dt) move(dt); person.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ clock, pile, full: item(passed()).full, scene }), frame: (seconds = 1 / 60) => { run(seconds); frame(1 / 60); world.draw(); } };
}
