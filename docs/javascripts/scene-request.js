/* The picture of the whole path in the post on 3FS: one prompt goes from the entry server to the answer. A flat tile is
   a piece of the prompt as text, a box on it is the cache of that piece. Six old pieces stand for the 781 stored blocks. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const ENTRY = -4.05, BUSY = -1.35, PREFILL = 1.35, DECODE = 4.05, OLD = 6, ALL = 7, STORE = 8, GAP = 0.35, TRAY = 1.8, LOW = 0.05, TOP = 0.3;
const tile = (x, i, z = TRAY) => [x + (i - (ALL - 1) / 2) * GAP, 0, z];
const shelf = (i) => [(i - (STORE - 1) / 2) * 1.2, TOP, -2.35];
const home = (i) => (i * 3 + 1) % STORE;  // the server that keeps piece i
const arc = (a, b, k, high = 1) => [mix(a[0], b[0], k), mix(a[1], b[1], k) + Math.sin(k * Math.PI) * high, mix(a[2], b[2], k)];

export async function mount(root) {
  const [found, loaded] = root.querySelectorAll("dd"), bar = [...root.querySelectorAll("[data-bar] span")];
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 40], at: [0, 0.1, -0.15], wide: 12.9 } : { from: [0, 48], at: [0, 0, -0.25], wide: 11.7 },
    { cast: ["/assets/toys/frame.glb", "/assets/toys/servers.glb", "/assets/toys/kimi.glb", "/assets/toys/engines-machines.glb"], reach: 8 });
  for (let i = 0; i < STORE; i++) { const [x, , z] = shelf(i); world.put("server", [x, 0, z], { scale: 0.56 }); }
  for (const x of [BUSY, PREFILL, DECODE]) world.put("unit", [x, 0, 0.45], { scale: 0.95 });
  world.put("laptop", [ENTRY, 0, 0.45], { scale: 0.62 });
  const text = world.many("slab", 40), cache = world.many("box", 60), fresh = world.many("mark", 40);
  let step = 0, t = 0;

  const flat = (at, size = 1) => text.add([at[0], at[1] - 0.24 * size, at[2]], 0, 0.56 * size);
  function show() {
    text.begin(); cache.begin(); fresh.begin();
    const box = (at, size = 0.56) => cache.add([at[0], at[1] + LOW, at[2]], 0, size), hot = (at, size = 0.56) => fresh.add([at[0], at[1] + LOW, at[2]], 0, size);
    // The busy server works on somebody else's prompt all the time.
    for (let i = 0; i < ALL; i++) { flat(tile(BUSY, i)); if (i < 5) box(tile(BUSY, i)); }
    // The store keeps every old piece. When the entry server looks them up, they rise one after the other.
    for (let i = 0; i < OLD; i++) { const at = shelf(home(i)), up = step === 1 ? part(t, 0.4 + i * 0.22, 0.9 + i * 0.22) : +(step > 1); cache.add([at[0], at[1], at[2]], 0, 0.34 + 0.26 * up); }

    const cut = step ? 1 : part(t, 0.5, 1.6), ride = step < 2 ? 0 : step === 2 ? part(t, 0.4, 2.2) : 1;
    for (let i = 0; i < ALL; i++) {
      const from = tile(ENTRY, i), whole = [ENTRY + (from[0] - ENTRY) * 0.8, 0, TRAY], start = [mix(whole[0], from[0], cut), 0, TRAY];
      flat(arc(start, tile(PREFILL, i), ride, 1.3));
    }
    if (step === 3) for (let i = 0; i < OLD; i++) { const k = part(t, 0.3 + i * 0.16, 1.5 + i * 0.16); hot(arc(tile(PREFILL, i), shelf(home(i)), k, 0.9), 0.2 * Math.sin(Math.min(1, k + 0.25) * Math.PI / 2)); }
    const over = step === 6 ? part(t, 0.3, 1.9) : 0;
    if (step >= 4) for (let i = 0; i < OLD; i++) { const k = step === 4 ? part(t, 0.3 + i * 0.28, 1.6 + i * 0.28) : 1; if (k > 0) box(k < 1 ? arc(shelf(home(i)), tile(PREFILL, i), k, 1) : arc(tile(PREFILL, i), tile(DECODE, i), over, 1.1)); }
    if (step >= 5) {
      const grown = step === 5 ? part(t, 0.3, 1.3) : 1, sent = step === 5 ? part(t, 1.6, 2.8) : 1;
      if (grown > 0.02) hot(arc(tile(PREFILL, OLD), tile(DECODE, OLD), over, 1.1), 0.56 * grown);
      if (sent > 0) hot(arc(tile(PREFILL, OLD), shelf(home(OLD)), sent, 1), 0.5);
    }
    if (step === 6) {
      for (let i = 0; i < ALL; i++) { const on = part(t, 0.2, 0.9); if (on > 0.02) flat(tile(DECODE, i), on); }
      for (let i = 0; i < 3; i++) {
        const at = tile(DECODE, i + 2, TRAY + 0.42), on = part(t, 2 + i * 0.35, 2.5 + i * 0.35), sent = part(t, 3.3 + i * 0.15, 4.4 + i * 0.15);
        if (on > 0.02) { flat(at, on); hot(at, 0.56 * on); }
        if (sent > 0) hot(arc(at, shelf([0, 5, 6][i]), sent, 1), 0.5);
      }
    }
    text.end(); cache.end(); fresh.end();
    const now = (on) => `toy__below${on ? " toy__late" : ""}`, front = TRAY + 0.72;
    world.say("store", "3FS<br><small>300 servers</small>", [0, 0.75, -3.1], step === 1 || step === 3 ? "toy__late" : "");
    world.say("entry", "entry", [ENTRY, 0, front], now(step < 2)); world.say("busy", "busy", [BUSY, 0, front], now(false));
    world.say("prefill", "prefill", [PREFILL, 0, front], now(step > 1 && step < 6)); world.say("decode", "decode", [DECODE, 0, front], now(step === 6));
  }

  const go = steps(root, (to) => {
    step = to; t = world.still.matches ? 9 : 0;
    bar.forEach((s, i) => { s.style.borderColor = i <= to ? "var(--pb-link)" : "var(--pb-line)"; s.style.color = i === to ? "var(--pb-link)" : ""; s.style.fontWeight = i === to ? "600" : ""; });
    found.textContent = to ? "781 blocks" : "not yet"; loaded.textContent = to < 4 ? "0 MiB" : "336 MiB"; world.wake();
  });
  go(0);
  const frame = (dt) => { t += dt; show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ step }), frame: (seconds = 1 / 60) => { frame(seconds); world.draw(); } };
}
