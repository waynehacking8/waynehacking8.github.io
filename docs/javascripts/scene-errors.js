/* The picture in section 3.3 of the foundations chapter: the receipts as a stack of paper, and one stack after each step of
   the task, as high as what is left. A step the model does drops sheets; one handed to code does not. Arrivals are
   100 p^k for the k steps left to the model, the table of section 3.3. Up to ten steps stand in one row. More bend
   into two, read from the far one to the near one, between the stack set out and the stack that arrives. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const N = 100, SHEETS = 20, MOST = 20, HIGH = 0.06, BASE = 0.08, EACH = 0.16;  // EACH: seconds from a step to the next
const LEFT = -3.9, RIGHT = 3.45, BACK = -1.2, FRONT = 1;  // the two ends, and the two rows of a long task
const STEPS = [[1, 95, 0], [20, 95, 0], [20, 99, 0], [20, 95, 15]];  // steps, sure per step in %, steps handed to code
// Code steps are spread evenly along the row.
const byCode = (i, n, c) => Math.floor((i + 1) * c / n) > Math.floor(i * c / n);

export async function mount(root) {
  const [count, sure] = root.querySelectorAll("input"), nOut = root.querySelector("[data-n]"), pOut = root.querySelector("[data-p]"),
    hand = root.querySelector("button[data-hand]"), back = root.querySelector("button[data-back-step]");
  // On a phone the models fill only the middle of the usual canvas, and the controls under it need the room.
  const phone = matchMedia("(max-width: 759px)"), low = () => { root.querySelector(".toy").style.height = phone.matches ? "min(62vw, 31svh)" : ""; };
  phone.addEventListener("change", low); low();
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 40], at: [0, 0.6, 0.45], wide: 9.4 } : { from: [0, 44], at: [0, 0.55, 0.45], wide: 10.1 },
    { cast: ["/assets/toys/errors.glb", "/assets/toys/routing.glb", "/assets/toys/routing-people.glb"], reach: 6 });
  const bases = Array.from({ length: MOST }, (_, i) => ({
    model: world.put("base-model", [0, 0, 0], { tap: `s${i}` }), code: world.put("base-code", [0, 0, 0], { tap: `s${i}` }),
  }));
  const sheets = world.many("sheet", SHEETS * (MOST + 1)), lost = world.many("sheet-lost", SHEETS), screens = world.many("code", MOST);
  const person = world.actor("accountant", [RIGHT, 0, 0], { turn: -0.5, scale: 1.5 });

  let n = 1, p = 95, code = new Set(), clock = 100;
  const kept = () => (p / 100) ** (n - code.size);
  // What is left after each step, in sheets; the first is what was set out.
  const left = () => { let k = 0; return [SHEETS, ...Array.from({ length: n }, (_, i) => Math.round(SHEETS * (p / 100) ** (code.has(i) ? k : ++k)))]; };
  /* How large everything is drawn, so that a short task fills the picture, and where the stacks stand. */
  const size = () => n > 10 ? 1.1 : Math.min(1.35, 1.6 - 0.05 * n);
  function place(k) {
    if (n <= 10) { const gap = Math.min(3.2, (RIGHT - LEFT) / n); return [(LEFT + RIGHT - gap * n) / 2 + Math.min(k, n) * gap, 0]; }
    if (k <= 0 || k >= n) return [k <= 0 ? LEFT : RIGHT, 0];
    const columns = Math.ceil((n - 1) / 2), back = k <= columns;
    return [LEFT + ((back ? k : k - columns) * (RIGHT - LEFT)) / (columns + 1), back ? BACK : FRONT];
  }
  let zoom = size();
  const spots = Array.from({ length: MOST + 1 }, (_, k) => place(k));

  function show() {
    const h = left(), sheet = 1.1 * zoom, models = n - code.size;
    const at = (k, y = 0, z = 0) => [spots[k][0], y, spots[k][1] + z];
    const high = (j) => BASE * zoom + j * HIGH * sheet;
    sheets.begin(); lost.begin(); screens.begin();
    for (let j = 0; j < h[0]; j++) sheets.add(at(0, high(j)), 0, sheet);
    let down = 0;
    for (let i = 0; i < n; i++) {
      const t = part(clock - i * EACH, 0, 0.6), is = code.has(i), [ax, az] = spots[i], [bx, bz] = spots[i + 1];
      // The sheets that go on hop from the stack before, and the ones this step drops fall in front of it.
      if (t > 0) for (let j = 0; j < h[i + 1]; j++) sheets.add([mix(ax, bx, t), high(j) + 0.5 * zoom * Math.sin(t * Math.PI), mix(az, bz, t)], 0, sheet);
      for (let j = h[i + 1], m = 0; j < h[i]; j++, m++, down++) if (t > 0)
        lost.add([mix(ax, bx + aside(), t), mix(high(j), m * HIGH * sheet, t * t) + 0.3 * zoom * Math.sin(t * Math.PI), mix(az, bz + 0.62 * sheet, t)], 0.5 * t * (down % 3 - 1), sheet);
      if (is) screens.add(at(i + 1, BASE * zoom, 0.48 * sheet), Math.PI, 0.55 * zoom);
    }
    sheets.end(); lost.end(); screens.end();
    bases.forEach((b, i) => {
      b.model.visible = i < n && !code.has(i); b.code.visible = i < n && code.has(i);
      for (const o of [b.model, b.code]) { o.position.set(...at(i + 1, 0, 0.2 * sheet)); o.scale.setScalar(1.5 * zoom); }
    });
    const [ex, ez] = spots[n];
    person.position.set(ex + 0.25 + 0.4 * zoom, 0, ez); person.scale.setScalar(1.5 * Math.min(zoom, 1.35));
    name(models);
  }
  // A single model step drops to one side, so that its name and the dropped sheet's stand apart.
  const aside = () => n - code.size === 1 && n === 1 ? 0.6 * zoom : 0;

  /* The two ends are named at one height. The model, what it dropped and the code are named at their own bases, in the
     near row when there are two. */
  function name() {
    const sheet = 1.1 * zoom, top = BASE * zoom + SHEETS * HIGH * sheet + 0.35;
    const [sx, sz] = spots[0], [ex, ez] = spots[n], h = left(), to = spots.map((_, k) => place(k));
    world.say("start", `set out<br><small>${N}</small>`, [sx, top, sz]);
    world.say("end", `arrive<br><small>${(100 * kept()).toFixed(1)}%</small>`, [ex, top, ez]);
    // The model at the left of the near row, what it dropped at the right, the code as far from both as it gets.
    const near = [...Array(n).keys()].filter((i) => n <= 10 || (to[i + 1][1] > 0));
    const models = near.filter((i) => !code.has(i)), model = models[0];
    const fell = models.filter((i) => h[i] > h[i + 1]), dropped = fell.at(-1);
    const room = (i) => Math.min(...[model, dropped].map((j) => j === undefined ? 99 : Math.abs(to[i + 1][0] - to[j + 1][0])));
    const coded = near.filter((i) => code.has(i)).sort((a, b) => room(b) - room(a))[0];
    const under = (i, x = 0) => [spots[i + 1][0] + x, 0, spots[i + 1][1] + 0.3 * sheet + 0.68 * zoom];
    world.say("model", model === undefined ? "" : "model", model === undefined ? [0, 0, 0] : under(model, n === 1 ? -0.6 * zoom : 0), "toy__below");
    world.say("lost", dropped === undefined ? "" : `dropped<br><small>${N - Math.round(N * kept())} of ${N}</small>`, dropped === undefined ? [0, 0, 0] : under(dropped, aside()), "toy__hot toy__below");
    world.say("code", coded === undefined ? "" : `code<br><small>${code.size} of ${n}</small>`, coded === undefined ? [0, 0, 0] : under(coded), "toy__below");
  }

  function words() {
    const names = `${n === 1 ? "1 step" : `${n} steps`}, ${code.size} by code`;
    count.value = nOut.textContent = n; pOut.textContent = `${p}%`; sure.value = p;
    count.setAttribute("aria-valuetext", names); sure.setAttribute("aria-valuetext", `${p}% per model step`);
    hand.disabled = code.size >= n; back.disabled = !code.size;
    if (world.still.matches) { clock = 100; run(100); }
    world.wake();
  }
  const go = steps(root, (step) => {
    const c = STEPS[step][2]; [n, p] = STEPS[step];
    code = new Set([...Array(n).keys()].filter((i) => byCode(i, n, c))); clock = 0; words();
  });
  // The text follows what the reader has set.
  const follow = () => go(code.size ? 3 : n <= 2 ? 0 : p >= 98 ? 2 : 1, true);
  // A change the reader makes replays from the first step it touches.
  const set = (from) => { clock = Math.min(clock, from * EACH); follow(); words(); };
  count.oninput = () => { const was = n; n = +count.value; code = new Set([...code].filter((i) => i < n)); set(Math.min(was, n)); };
  sure.oninput = () => { p = +sure.value; set(MOST); };
  /* Hands five more steps to code, or takes five back, spread along the row. */
  const five = (to) => {
    const free = [...Array(n).keys()].filter((i) => code.has(i) !== to), c = Math.min(5, free.length);
    free.forEach((i, k) => { if (byCode(k, free.length, c)) to ? code.add(i) : code.delete(i); });
    clock = 0; follow(); words();
  };
  hand.onclick = () => five(true); back.onclick = () => five(false);

  const { canvas } = world, stepAt = (e) => { const t = world.under(e); return t ? +t.slice(1) : -1; };
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = stepAt(e) >= 0 ? "pointer" : ""; });
  canvas.addEventListener("click", (e) => { const i = stepAt(e); if (i < 0 || i >= n) return; code.has(i) ? code.delete(i) : code.add(i); set(i); });

  go(0); clock = 100;
  function run(dt) {
    clock += dt; const k = 1 - Math.exp(-dt * 6);
    zoom = mix(zoom, size(), k);
    spots.forEach((spot, i) => { const to = place(i); spot[0] = mix(spot[0], to[0], k); spot[1] = mix(spot[1], to[1], k); });
  }
  const frame = (dt) => { if (dt) run(dt); person.act("idle", 1); person.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ n, p, code: [...code], clock }), frame: (seconds = 1 / 60) => { for (let t = 0; t < seconds; t += 1 / 60) run(1 / 60); frame(1 / 60); world.draw(); } };
}
