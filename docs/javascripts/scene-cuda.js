/* The opening picture of the CUDA guide: the 32 threads of a warp each ask for one float, and memory answers in loads of 32 bytes.
   The reader sets how far apart they read, and sees what comes along unused. The rule is NVIDIA's (Best Practices Guide, 10.2.1). */
import { mix, part, path, player, steps, text } from "/javascripts/scene.js";

const THREADS = 32, WORDS = 8;  // floats in one load
const STEPS = [[1, 0], [1, 1], [2, 0], [8, 0]];  // stride, floats by which the start is late
const CELL = 6, ROW = 64, GAP = .13, FLY = .55;

export function mount(root) {
  const svg = root.querySelector("svg"), size = root.querySelector("input"), out = root.querySelector("[data-size]"), late = root.querySelector("[aria-pressed]"), play = player(root);
  const spot = (word) => [8 + word % ROW * CELL, 138 + Math.floor(word / ROW) * 25];
  const seat = (thread) => 14 + thread * 12;

  const draw = () => {
    const stride = +size.value, shift = late.getAttribute("aria-pressed") === "true" ? 1 : 0;
    const loads = new Map();
    for (let i = 0; i < THREADS; i++) { const word = shift + i * stride, k = Math.floor(word / WORDS); loads.set(k, [...loads.get(k) || [], [i, word % WORDS]]); }
    const order = [...loads], used = THREADS / (order.length * WORDS);
    out.textContent = `${stride} float${stride > 1 ? "s" : ""}`;
    size.setAttribute("aria-valuetext", out.textContent);
    play(order.length * GAP + FLY + .5, (t) => {
      let memory = "", flight = "", come = 0;
      const full = new Set();
      const block = (x, y, wants, c) => { let s = `<rect class="${c}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${WORDS * CELL}" height="15"/>`; for (const [, w] of wants) s += `<rect class="launch" x="${(x + w * CELL + 1).toFixed(1)}" y="${(y + 1).toFixed(1)}" width="${CELL - 2}" height="13"/>`; return s; };
      for (let k = 0; k < 4 * ROW / WORDS; k++) {
        const n = order.findIndex(([id]) => id === k), [x, y] = spot(k * WORDS), begin = n * GAP;
        memory += block(x, y, n < 0 ? [] : order[n][1], n >= 0 && t > begin ? "b" : "a");
        if (n < 0 || t <= begin) continue;
        const wants = order[n][1], up = part(t, begin, begin + FLY), gone = part(t, begin + FLY, begin + FLY + .45);
        const over = wants.reduce((sum, [i]) => sum + seat(i), 0) / wants.length - WORDS * CELL / 2;
        if (up === 1) { come++; wants.forEach(([i]) => full.add(i)); }
        if (gone < 1) flight += `<g opacity="${(1 - gone).toFixed(2)}">${block(mix(x, Math.max(2, Math.min(350, over)), up), mix(y, 54, up), wants, "b")}</g>`;
      }
      let warp = "", asks = "";
      for (let i = 0; i < THREADS; i++) warp += `<circle class="${full.has(i) ? "ball" : "top"}" cx="${seat(i)}" cy="36" r="4.6"/>`;
      for (const [k, wants] of loads) for (const [i, w] of wants) { const [x, y] = spot(k * WORDS + w); asks += path([[seat(i), 41], [x + CELL / 2, y]], full.has(i) ? "ring" : "slat", 1); }
      svg.innerHTML = text(8, 18, "One warp, 32 threads", "strong") + `<text class="end ${full.size < THREADS ? "no" : "mute"}" x="392" y="18">${full.size < THREADS ? "waiting" : "all have their float"}</text>`
        + asks + warp + text(8, 250, "Global memory", "strong") + `<text class="end mute" x="392" y="250">one box is 32 bytes</text>` + memory + flight
        + text(8, 284, `${come} ${come === 1 ? "load" : "loads"}`, "big") + `<text class="end${used < 1 ? " no" : ""}" x="392" y="284">${(come * 32).toLocaleString("en")} bytes moved, ${full.size * 4} used</text>`;
    });
  };
  const go = steps(root, (step) => { size.value = STEPS[step][0]; late.setAttribute("aria-pressed", !!STEPS[step][1]); draw(); });
  // The text follows what the reader sets.
  const said = () => { go(size.value >= 8 ? 3 : size.value > 1 ? 2 : late.getAttribute("aria-pressed") === "true" ? 1 : 0, true); draw(); };
  size.oninput = said;
  late.onclick = () => { late.setAttribute("aria-pressed", late.getAttribute("aria-pressed") !== "true"); said(); };
  go(0);
}
