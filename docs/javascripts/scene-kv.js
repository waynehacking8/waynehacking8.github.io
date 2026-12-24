/* The opening picture of the agentic KV post: the pool is a belt, and its size decides how long a block rides.
   Four sessions come back after their pause and find their block still on the belt, or gone over its end. */
import { mix, part, steps } from "/javascripts/scene.js";
import { block, group, stage, turnedPiece } from "/javascripts/toys.js";

const RATE = 3.5, DAY = 1440;  // TB written an hour; minutes
const DRAM = 42150, NVME = 59000;  // dollars a TB; dollars for the writes of five years, for any pool up to a day
const SHORT = 0.42, LONG = 1440;  // the ends of the time axis, in minutes
const PAUSES = [[1, "tool call"], [10, "a build"], [60, "a meeting"], [900, "next morning"]];
const STEPS = [5, 1.8 / RATE * 60, DAY];
const LEFT = -3.6, RIGHT = 3.35, TOP = 0.8, SPEED = 1.1, SIDE = 0.42, GAP = 0.62, X = [Math.PI / 2, 0, 0];

const span = (m) => m < 59.5 ? `${m < 2 ? m.toFixed(1) : Math.round(m)} min` : m < 1439 ? `${(m / 60).toFixed(m < 600 ? 1 : 0)} h` : "a day";
const money = (d) => d >= 1e6 ? `$${(d / 1e6).toFixed(1)} million` : `$${(Math.round(d / 1000) * 1000).toLocaleString("en")}`;
const where = (m) => LEFT + (RIGHT - LEFT) * Math.log(m / SHORT) / Math.log(LONG / SHORT), when = (x) => SHORT * (LONG / SHORT) ** ((x - LEFT) / (RIGHT - LEFT));

const press = [
  block(LEFT - 0.62, 0, 0, 1.3, 1.2, 0.12, { r: 0.05, paint: "tan" }),
  block(LEFT - 0.62, 0, 0.1, 1.16, 1.06, 1.5, { r: 0.13 }),
  block(LEFT - 0.035, 0, 0.72, 0.06, 0.62, 0.62, { r: 0.028, paint: "dark" }),
  block(LEFT - 0.62, -0.525, 0.42, 0.86, 0.03, 0.86, { r: 0.014, paint: "light", mark: "KV", on: "f" }),
  block(LEFT - 0.62, 0, 1.58, 0.8, 0.72, 0.12, { r: 0.05, paint: "tan" }),
];

export function mount(root) {
  const size = root.querySelector("input"), out = root.querySelector("[data-size]"), dram = root.querySelector("[data-dram]"), nvme = root.querySelector("[data-nvme]");
  const world = stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [-68, 25], at: [-0.28, -0.1, 1.12], wide: 9.5 } : { from: [-52, 30], at: [-0.16, -0.1, 0.98], wide: 8.2 }, { reach: 6.6 });
  let keep = STEPS[0], end = where(keep), belt = 0, spill = [], held = false;  // spill: what fell off, seconds since

  function move(dt) {
    const want = where(keep) + 0.1, before = end;
    end = Math.abs(want - end) < 0.002 ? want : end + (want - end) * (1 - Math.exp(-dt * 7));
    const old = belt; belt += dt * SPEED;
    // Every block whose place passed the end of the belt in this step falls: the belt moved it there, or the end came in.
    const from = Math.ceil((LEFT - 0.5 + old - before) / GAP - 1e-6), to = Math.ceil((LEFT - 0.5 + belt - end) / GAP - 1e-6);
    for (let i = to - 1; i >= Math.max(from, to - 12); i--) spill.push({ i, x: Math.max(end, LEFT - 0.5 + old - i * GAP), age: 0 });
    for (const s of spill) s.age += dt;
    spill = spill.filter((s) => s.age < 1.5);
  }
  const letter = (i, at, turn) => block(at[0], at[1], at[2], SIDE, SIDE, SIDE, { r: 0.055, paint: "light", mark: ((i % 2) + 2) % 2 ? "V" : "K", on: "fr", turn });

  function pieces() {
    const mid = (LEFT + end) / 2, long = end - LEFT, list = [...press, block(mid, 0, TOP - 0.24, long, 0.66, 0.24, { r: 0.01, paint: "belt", one: 200 }), turnedPiece(end, 0, TOP - 0.12 - 0.33, 0.12, 0.66, { r: 0.01, paint: "belt", one: 200, turn: X })];
    for (let x = LEFT + 0.02 + belt % 0.28; x < end; x += 0.28) list.push(block(x, 0, TOP - 0.006, 0.03, 0.64, 0.014, { r: 0.006, paint: "rib", one: 201 }));
    for (const s of [-1, 1]) {
      list.push(block(mid + 0.03, s * 0.39, TOP - 0.27, long + 0.1, 0.09, 0.25, { r: 0.045 }));
      for (let x = LEFT + 0.35; x < end - 0.12; x += 0.95) list.push(turnedPiece(x, s * 0.438, TOP - 0.156, 0.045, 0.022, { r: 0.01, paint: "light", turn: X }), turnedPiece(x, s * 0.45, TOP - 0.156, 0.016, 0.022, { r: 0.005, paint: "dark", turn: X }));
      for (const x of long > 2.4 ? [LEFT + 0.6, end - 0.55] : [end - 0.5]) list.push(block(x, s * 0.39, 0.03, 0.13, 0.09, TOP - 0.28, { r: 0.02 }), block(x, s * 0.39, 0, 0.28, 0.2, 0.06, { r: 0.028, paint: "light" }));
    }
    // The handle at the end of the belt.
    list.push(turnedPiece(end + 0.02, -0.62, TOP - 0.145 - 0.16, 0.05, 0.32, { r: 0.01, paint: "dark", turn: X }), turnedPiece(end + 0.02, -0.76, TOP - 0.145 - 0.09, held ? 0.23 : 0.21, 0.18, { r: 0.05, paint: "rust", turn: X, mark: pull, on: "t" }));
    const first = Math.floor((belt - 0.05) / GAP);
    for (let i = first; ; i--) { const x = LEFT - 0.5 + belt - i * GAP; if (x > end) break; list.push(letter(i, [x, 0, TOP + 0.008])); }
    for (const s of spill) {
      // It tips over the end, lands on the floor and is gone.
      const t = s.age, fall = Math.max(0, t - 0.12), z = Math.max(0.1, TOP - 4.4 * fall * fall), x = s.x + Math.min(t, 0.5) * 0.95, gone = part(t, 0.9, 1.4);
      if (gone < 0.98) list.push(...group([letter(s.i, [0, 0, -SIDE / 2])], [x, 0, z + SIDE / 2], [0, Math.min(1.9, t * 4.2), 0], 1 - gone));
    }
    PAUSES.forEach(([m]) => {
      const x = where(m), on = m <= keep;
      list.push(turnedPiece(x, 0.92, 0, 0.2, 0.07, { r: 0.03, paint: "light" }), turnedPiece(x, 0.92, 0.05, 0.035, 1.52, { r: 0.015, paint: "tan" }),
        turnedPiece(x, 0.92, 1.72 - 0.05, 0.27, 0.1, { r: 0.04, paint: on ? "light" : "rust", turn: X, mark: on ? yes : no, on: "t" }));
    });
    return list;
  }
  const pen = (hex, lines) => (p) => { p.strokeStyle = hex; p.lineWidth = 34; p.lineCap = p.lineJoin = "round"; for (const l of lines) { p.beginPath(); l.forEach(([x, y], i) => p[i ? "lineTo" : "moveTo"](x, y)); p.stroke(); } };
  const yes = pen("#4a3826", [[[52, 134], [104, 186], [204, 70]]]), pull = pen("#fbf1da", [[[44, 128], [212, 128]], [[92, 80], [44, 128], [92, 176]], [[164, 80], [212, 128], [164, 176]]]), no = pen("#fbf1da", [[[70, 70], [186, 186]], [[186, 70], [70, 186]]]);

  function notes() {
    PAUSES.forEach(([m, name]) => world.say(name, `${name}<br><small>${m <= keep ? "0.84 s" : "7.7 s"}</small>`, [where(m), 0.92, 2.08], m <= keep ? "" : "toy__late"));
    world.say("end", `kept ${span(keep)}`, [end + 0.02, -1.1, 0.42], "toy__hot toy__below");
  }
  const show = () => {
    const tb = RATE * keep / 60;
    size.value = Math.round(Math.log(keep) / Math.log(DAY) * 1000);
    out.textContent = tb < 1 ? `${Math.round(tb * 1000)} GB` : `${tb < 10 ? tb.toFixed(1) : Math.round(tb)} TB`;
    size.setAttribute("aria-valuetext", `${out.textContent}, keeps a block ${span(keep)}`);
    dram.textContent = money(DRAM * tb); nvme.textContent = `about ${money(NVME)}`;
    if (world.still.matches) { end = where(keep) + 0.1; spill = []; }
    world.wake();
  };
  const go = steps(root, (step) => { keep = STEPS[step]; show(); });
  const set = (minutes) => { keep = Math.min(DAY, Math.max(1, minutes)); go(keep < 10 ? 0 : keep < 900 ? 1 : 2, true); show(); };
  size.oninput = () => set(DAY ** (size.value / 1000));

  const { canvas } = world, near = (e) => { const b = canvas.getBoundingClientRect(), [u, v] = world.spot([end, -0.5, TOP - 0.1]); return Math.hypot(e.clientX - b.left - u * b.width, e.clientY - b.top - v * b.height) < 46; };
  canvas.addEventListener("pointerdown", (e) => { if (near(e)) { held = true; canvas.setPointerCapture(e.pointerId); e.preventDefault(); } });
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = held ? "grabbing" : near(e) ? "grab" : ""; if (held) set(when(along(e))); });
  // Where on the line of the handle the pointer is, measured along the belt.
  const along = (e) => { const b = canvas.getBoundingClientRect(), a = world.spot([0, -0.76, TOP - 0.1]), c = world.spot([1, -0.76, TOP - 0.1]), d = [(c[0] - a[0]) * b.width, (c[1] - a[1]) * b.height], q = [e.clientX - b.left - a[0] * b.width, e.clientY - b.top - a[1] * b.height]; return (q[0] * d[0] + q[1] * d[1]) / (d[0] ** 2 + d[1] ** 2) - 0.1; };
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { held = false; world.wake(); });
  canvas.addEventListener("touchstart", (e) => { if (near(e.touches[0])) { e.preventDefault(); e.stopPropagation(); } }, { passive: false });

  go(0); end = where(keep) + 0.1; belt = 20;
  world.play((dt) => { if (dt) move(dt); notes(); return pieces(); });
  root.toy = { world, state: () => ({ keep, end, spill }), frame: (seconds = 1 / 60) => { for (let t = 0; t < seconds; t += 1 / 60) move(1 / 60); notes(); world.draw(pieces()); } };
}
