/* The opening picture of the foundations chapter: the receipts as a stack of paper, and one stack after each step of
   the task, as high as what is left. A step the model does drops sheets; one handed to code does not. Arrivals are
   100 p^k for the k steps left to the model, the table of section 3.3. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const N = 100, SHEETS = 20, MOST = 20, HIGH = 0.06, BASE = 0.08, EACH = 0.16;  // EACH: seconds from a step to the next
const LEFT = -3.5, SPAN = 6.2;  // where the first stack stands and how far the last one is
const STEPS = [[1, 95, 0], [20, 95, 0], [20, 99, 0], [20, 95, 15]];  // steps, sure per step in %, steps handed to code
// Code steps are spread evenly along the row.
const byCode = (i, n, c) => Math.floor((i + 1) * c / n) > Math.floor(i * c / n);

export async function mount(root) {
  const [count, sure] = root.querySelectorAll("input"), nOut = root.querySelector("[data-n]"), pOut = root.querySelector("[data-p]"),
    hand = root.querySelector("button[data-hand]"), back = root.querySelector("button[data-back-step]");
  // On a phone the models fill only the middle of the usual canvas, and the controls under it need the room.
  const phone = matchMedia("(max-width: 759px)"), low = () => { root.querySelector(".toy").style.height = phone.matches ? "min(62vw, 31svh)" : ""; };
  phone.addEventListener("change", low); low();
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [9, 25], at: [0, 0.6, 0.2], wide: 9.2 } : { from: [6, 34], at: [0, 0.6, 0.2], wide: 8.9 },
    { cast: ["/assets/toys/errors.glb", "/assets/toys/routing.glb", "/assets/toys/routing-people.glb"], reach: 6 });
  const bases = Array.from({ length: MOST }, (_, i) => ({
    model: world.put("base-model", [0, 0, 0], { tap: `s${i}` }), code: world.put("base-code", [0, 0, 0], { tap: `s${i}` }),
  }));
  const sheets = world.many("sheet", SHEETS * (MOST + 1)), lost = world.many("sheet-lost", SHEETS), screens = world.many("code", MOST);
  const person = world.actor("accountant", [LEFT + SPAN + 0.95, 0, 0], { turn: -0.5, scale: 1.5 });

  let n = 1, p = 95, code = new Set(), clock = 100;
  const kept = () => (p / 100) ** (n - code.size);
  // What is left after each step, in sheets; the first is what was set out.
  const left = () => { let k = 0; return [SHEETS, ...Array.from({ length: n }, (_, i) => Math.round(SHEETS * (p / 100) ** (code.has(i) ? k : ++k)))]; };
  // The row keeps its two ends; more steps stand closer together.
  let long = n;
  const x = (k) => LEFT + Math.min(k, long) * SPAN / long;  // steps not yet spread wait at the end

  function show() {
    const h = left();
    sheets.begin(); lost.begin(); screens.begin();
    for (let j = 0; j < h[0]; j++) sheets.add([x(0), BASE + j * HIGH, 0]);
    let down = 0;
    for (let i = 0; i < n; i++) {
      const at = x(i + 1), t = part(clock - i * EACH, 0, 0.6), is = code.has(i);
      // The sheets that go on hop from the stack before, and the ones this step drops fall in front of it.
      if (t > 0) for (let j = 0; j < h[i + 1]; j++) sheets.add([mix(x(i), at, t), BASE + j * HIGH + 0.5 * Math.sin(t * Math.PI), 0]);
      for (let j = h[i + 1], m = 0; j < h[i]; j++, m++, down++) if (t > 0)
        lost.add([mix(x(i), at, t), mix(BASE + j * HIGH, m * HIGH, t * t) + 0.3 * Math.sin(t * Math.PI), mix(0, 0.72, t)], 0.5 * t * (down % 3 - 1));
      if (is) screens.add([at, 0, -0.62], Math.PI, 0.4);
    }
    sheets.end(); lost.end(); screens.end();
    bases.forEach((b, i) => {
      b.model.visible = i < n && !code.has(i); b.code.visible = i < n && code.has(i);
      for (const o of [b.model, b.code]) o.position.x = x(i + 1);
    });
    name();
  }

  /* Names over the two ends, and over one base of each kind: the model's in the first half of the row, code's in the second. */
  function name() {
    world.say("start", `Set out<br><small>${N}</small>`, [LEFT, 1.75, 0]);
    world.say("end", `Arrive<br><small>${(100 * kept()).toFixed(1)}%</small>`, [LEFT + SPAN, 1.75, 0]);
    world.say("lost", kept() < 1 ? `Dropped<br><small>${N - Math.round(N * kept())} of ${N}</small>` : "", [LEFT + SPAN / 2, 0, 1.3], "toy__hot toy__below");
    const h = left();
    for (const [key, words, is, share] of [["model", "Model", false, 0.25], ["code", `Code<br><small>${code.size} of ${n}</small>`, true, 0.7]]) {
      const all = [...Array(n - 1).keys()].filter((i) => code.has(i) === is), i = all.sort((a, b) => Math.abs(a - share * n) - Math.abs(b - share * n))[0];
      world.say(key, i === undefined ? "" : words, i === undefined ? [0, 0, 0] : [LEFT + (i + 1) * SPAN / n, BASE + h[i + 1] * HIGH + 0.45, 0]);
    }
  }

  function words() {
    const names = `${n === 1 ? "1 step" : `${n} steps`}, ${code.size} by code`;
    count.value = nOut.textContent = n; pOut.textContent = `${p}%`; sure.value = p;
    count.setAttribute("aria-valuetext", names); sure.setAttribute("aria-valuetext", `${p}% per model step`);
    hand.disabled = code.size >= n; back.disabled = !code.size;
    if (world.still.matches) { clock = 100; long = n; }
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
  const run = (dt) => { clock += dt; const k = 1 - Math.exp(-dt * 6); long = mix(long, n, k); };
  const frame = (dt) => { if (dt) run(dt); person.act("idle", 1); person.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ n, p, code: [...code], clock }), frame: (seconds = 1 / 60) => { for (let t = 0; t < seconds; t += 1 / 60) run(1 / 60); frame(1 / 60); world.draw(); } };
}
