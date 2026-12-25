/* The picture inside the post on TEPD: a prompt with five scanned pages and the end of the stored KV cache under them.
   A page that lies wholly on the stored part is never encoded; one that is covered in part is encoded like a new one. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const PAGES = 5, STEPS = [0, 20, 24, 50], WIDE = 1.9, LEFT = -PAGES * WIDE / 2, ROW = 1.5, BACK = -2, EACH = 1.5, TRIP = 2.6;  // tenths of a page, seconds
const mid = (i) => LEFT + (i + 0.5) * WIDE;

export async function mount(root) {
  const hand = root.querySelector("input"), handOut = root.querySelector("label b"), [covered, encoded, skipped] = root.querySelectorAll("dd");
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 46], at: [0, 0.2, -0.5], wide: 13.8 } : { from: [0, 50], at: [0, 0.2, -0.5], wide: 12 },
    { cast: ["/assets/toys/frame.glb", "/assets/toys/sample-slips.glb", "/assets/toys/experts.glb", "/assets/toys/kimi.glb", "/assets/toys/cuda.glb", "/assets/toys/mflashkv.glb"], reach: 8 });
  const sheets = world.many("slip", 12), lines = world.many("ink", 60), cached = world.many("slab", 5), fresh = world.many("plate", 5), belts = world.many("belt", 24);
  const base = world.put("pad", [0, 0, ROW]); base.scale.set(PAGES * WIDE + 0.25, 0.12, 2);
  const strip = world.put("host", [0, 0.02, ROW]), end = world.put("knob", [0, 0, ROW + 1.2], { scale: 1.1, tap: "end" }), machine = world.put("layer", [0, 0, BACK]);
  let tenths = 0, t = 0;
  const full = () => Math.floor(tenths / 10), news = () => Array.from({ length: PAGES }, (_, i) => i).slice(full());

  function show() {
    for (const m of [sheets, lines, cached, fresh, belts]) m.begin();
    for (let x = -2.75; x < 3; x += 0.5) belts.add([x, 0, BACK]);
    const long = tenths / 10 * WIDE; strip.visible = long > 0; strip.position.x = LEFT + long / 2; strip.scale.set(Math.max(0.01, long), 0.3, 1.8); end.position.x = LEFT + long;
    const todo = news(), loop = todo.length * EACH + TRIP + 1.6, now = todo.length ? t % loop : 0, fade = todo.length ? 1 - part(now, loop - 0.5, loop) : 1;
    const page = (at, turn, size) => { sheets.add(at, turn, size); for (let k = 0; k < 4; k++) lines.add([at[0] - (k === 3 ? 0.14 : 0) * size, at[1] + 0.05 * size, at[2] + (k * 0.17 - 0.27) * size], turn, size * (k === 3 ? 0.7 : 1.1)); };
    let works = false;
    for (let i = 0; i < PAGES; i++) {
      page([mid(i), 0.07, ROW], 0, 1.65);
      if (i < full()) { cached.add([mid(i), 0.15, ROW + 0.25], 0, 0.9); continue; }
      const s = now - todo.indexOf(i) * EACH; if (s <= 0) continue;
      // A copy goes to the encoder, and what it read comes back to the page.
      const a = part(s, 0, 0.8), b = Math.min(1, Math.max(0, (s - 0.8) / 1)), c = part(s, 1.8, TRIP);
      if (s < 0.8) page([mix(mid(i), -2.4, a), mix(0.2, 0.42, a) + Math.sin(a * Math.PI) * 0.9, mix(ROW, BACK, a)], 0, mix(1.5, 0.95, a));
      else if (s < 1.8) { const x = mix(-2.4, 2.4, b); works ||= Math.abs(x) < 0.7; if (x < -0.65) page([x, 0.42, BACK], 0, 0.95); else if (x > 0.65) fresh.add([x, 0.4, BACK], 0, 0.9); }
      else fresh.add([mix(2.4, mid(i), c), mix(0.4, 0.15, c) + Math.sin(c * Math.PI) * 0.9, mix(BACK, ROW + 0.25, c)], 0, 0.9 * Math.max(0.01, fade));
    }
    for (const m of [sheets, lines, cached, fresh, belts]) m.end();
    machine.scale.setScalar(1 + (works && !world.still.matches ? 0.025 * Math.sin(t * 18) : 0));
    world.say("encoder", `encoder<br><small>${todo.length ? `${todo.length} ${todo.length > 1 ? "pages" : "page"}` : "no work"}</small>`, [0, 1.45, BACK - 0.7]);
    for (let i = 0; i < PAGES; i++) world.say(`p${i}`, `page ${i + 1}<br><small>${i < full() ? "skipped" : "encoded"}</small>`, [mid(i), 0.15, ROW - 1.1]);
    world.say("end", tenths ? `stored up to here<br><small>${handOut.textContent}</small>` : "nothing stored", [Math.max(LEFT + 1, Math.min(-LEFT - 1, LEFT + long)), 0, ROW + 1.55], "toy__below");
  }

  const words = () => {
    const n = full(); hand.value = tenths; handOut.textContent = `${(tenths / 10).toFixed(1).replace(/\.0$/, "")} pages`; hand.setAttribute("aria-valuetext", handOut.textContent);
    covered.textContent = `${n} of 5`; encoded.textContent = PAGES - n; skipped.textContent = `${n * 20}%`; world.wake();
  };
  const start = () => { t = news().length ? (news().length - 1) * EACH + 1.5 : 0; };
  const go = steps(root, (step) => { tenths = STEPS[step]; start(); words(); });
  const set = (v) => { const before = full(); tenths = Math.max(0, Math.min(PAGES * 10, Math.round(v))); if (full() !== before) start(); go(tenths === 50 ? 3 : !full() && !tenths ? 0 : tenths % 10 ? 2 : 1, true); words(); };
  hand.oninput = () => set(+hand.value);
  const at = (e) => (world.world(e, { y: 0.1 })[0] - LEFT) / WIDE * 10;
  let off = null;
  world.canvas.addEventListener("pointerdown", (e) => { if (world.under(e) !== "end") return; off = tenths - at(e); world.canvas.setPointerCapture(e.pointerId); });
  world.canvas.addEventListener("pointermove", (e) => { if (off !== null) set(at(e) + off); else world.canvas.style.cursor = world.under(e) === "end" ? "grab" : ""; });
  for (const up of ["pointerup", "pointercancel"]) world.canvas.addEventListener(up, () => { off = null; });
  world.canvas.addEventListener("touchstart", (e) => { if (off !== null) { e.preventDefault(); e.stopPropagation(); } }, { passive: false });
  go(0);
  const frame = (dt) => { t += dt; show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ tenths, encoded: news().length }), frame: (seconds = 1 / 60) => { frame(seconds); world.draw(); } };
}
