/* The opening picture of the post on TEPD: requests pass tokenize, encode, prefill and decode. With all of the GPU work
   on one machine a page in the encoder holds up the text behind it; an encoder on a lane of its own does not.
   The seconds are chosen to be seen, and the counts are the post's. */
import { part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const PLACES = 496, TEXT = 2000, STEPS = [[1, false, false], [1, false, true], [1, true, true], [4, true, true]];  // pages, own encoder, text behind
const MAIN = 1, SIDE = -1.9, T = -4.1, E = -1.35, P = 1.75, D = 4.1, IN = -6.3, SPEED = 2.6, LAST = 1.6;

/* A way through the plant as moments and places: to(x, z) walks, stay(s) and until(t) hold. */
function way(t, x, z) {
  const k = [[t, x, z]], w = { k, get t() { return t; },
    to: (a, b = z) => { t += Math.hypot(a - x, b - z) / SPEED; x = a; z = b; k.push([t, x, z]); return w; },
    stay: (s) => w.until(t + s), until: (s) => { if (s > t) { t = s; k.push([t, x, z]); } return w; } };
  return w;
}
const along = (k, t) => { const i = k.findIndex((p) => p[0] > t); if (i < 0) return k.at(-1).slice(1); if (!i) return k[0].slice(1); const [a, b] = [k[i - 1], k[i]], s = (t - a[0]) / (b[0] - a[0]); return [a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s]; };

export async function mount(root) {
  const pages = root.querySelector("input"), pagesOut = root.querySelector("label b"), kind = [...root.querySelectorAll("[data-own]")], [places, prompt, behind] = root.querySelectorAll("dd");
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 40], at: [0, 0.35, -0.3], wide: 13.4 } : { from: [0, 46], at: [0, 0.35, -0.3], wide: 12.4 },
    { cast: ["/assets/toys/frame.glb", "/assets/toys/mflashkv.glb", "/assets/toys/cuda.glb", "/assets/toys/layers.glb", "/assets/toys/sample-slips.glb"], reach: 8 });
  const belts = world.many("belt", 60), text = world.many("box-checked", 16), mixed = world.many("box", 4), sheets = world.many("slip", 8), tokens = world.many("box-checked", 24);
  world.put("scan", [T, 0, MAIN]);
  const encoder = world.put("layer", [E, 0, MAIN]), prefill = world.put("memory", [P, 0, MAIN]), decode = world.put("memory", [D, 0, MAIN]);
  const ground = world.put("pad", [0, 0, 0]);
  let count = 1, own = false, more = false, t = 0, plan;

  function make() {
    const read = 2.2 + 0.8 * count, image = way(0, IN, MAIN).to(T).stay(0.4);
    let busy = 0;
    if (own) { image.to(T + 1.1).to(T + 1.1, SIDE).to(E); busy = image.t; image.stay(read); }
    else if (count) { image.to(E); busy = image.t; image.stay(read); }
    const free = image.t;
    if (own) image.to(P - 1.5).to(P - 1.5, MAIN);
    const queue = [image], all = more ? [0.9, 1.7, 2.5].map((s, i) => { const w = way(s, IN, MAIN).to(T).stay(0.3); if (!own) { w.to(E - 1.05 - i * 0.62); w.wait = w.t; w.until(free + 0.25 * i); w.free = w.t; } return w; }) : [];
    queue.push(...all);
    queue.sort((a, b) => (a === image ? free : a.t) - (b === image ? free : b.t));  // prefill takes them as they arrive
    let next = 0;
    for (const w of queue) { w.to(P); const turn = Math.max(w.t, next); w.until(turn); w.stay(0.35); next = w.t + 0.1; w.to(D).stay(0.2); w.done = w.t; }
    plan = { image, all, busy, free, end: Math.max(...queue.map((w) => w.done)) + LAST + 0.9 };
  }

  function show() {
    for (const m of [belts, text, mixed, sheets, tokens]) m.begin();
    for (let x = -6; x < 6; x += 0.5) belts.add([x + 0.25, 0.02, MAIN]);
    if (own) { for (let x = T + 1.25; x < P - 1.6; x += 0.5) belts.add([x + 0.1, 0.02, SIDE]); for (const x of [T + 1.1, P - 1.5]) for (let z = SIDE + 0.75; z < MAIN - 0.6; z += 0.5) belts.add([x, 0.01, z], Math.PI / 2); }
    encoder.position.z = own ? SIDE : MAIN;
    ground.position.set(own ? (P + D) / 2 : (E + D) / 2, 0, MAIN); ground.scale.set(own ? D - P + 1.5 : D - E + 1.5, 0.12, 2.15);
    const now = t % plan.end, works = now > plan.busy && now < plan.free;
    encoder.scale.setScalar(1 + (works && !world.still.matches ? 0.02 * Math.sin(t * 16) : 0));
    const inside = (x, z) => Math.abs(x - P) < 0.55 || Math.abs(x - D) < 0.55 || Math.abs(x - E) < 0.55 && Math.abs(z - encoder.position.z) < 0.3;
    const place = (w, image) => {
      if (now < w.k[0][0]) return;
      if (now < w.done) { const [x, z] = along(w.k, now); if (inside(x, z)) return; (image ? mixed : text).add([x, 0.42, z], 0, 0.95 * part(x, IN, IN + 0.4) + 0.01); if (image) for (let i = 0; i < count; i++) sheets.add([x, 0.97 + i * 0.09, z], 0.12 * (i % 2 ? 1 : -1), 0.85 * part(x, IN, IN + 0.4) + 0.01); }
      else for (let i = 0; i < 4; i++) { const s = now - w.done - i * LAST / 4; if (s > 0 && s < 0.75) tokens.add([D + 0.6 + s * 1.7, 0.42, MAIN], 0, 0.5 * (1 - part(s, 0.55, 0.75)) + 0.01); }
    };
    place(plan.image, count > 0); for (const w of plan.all) place(w, false);
    for (const m of [belts, text, mixed, sheets, tokens]) m.end();
    const label = (key, words, low, x, z, y = 1.42) => world.say(key, `${words}<br><small>${low}</small>`, [x, y, z]);
    label("t", "tokenize", "CPU", T, MAIN - 0.9, 1.2); label("e", "encode", "GPU", E, encoder.position.z - 0.75); label("p", "prefill", "GPU", P, MAIN - 0.75); label("d", "decode", "GPU", D, MAIN - 0.75);
    const held = plan.all.filter((w) => w.wait && now > w.wait && now < w.free).length;
    world.say("waits", held ? "text waits" : "", [E - 1.6, 0, MAIN + 0.75], "toy__below toy__late");
    world.say("place", own ? "language model" : "one machine", [own ? (P + D) / 2 : (E + D) / 2, 0, MAIN + 1.2], "toy__below");
  }

  const words = () => {
    pages.value = count; pagesOut.textContent = count; kind.forEach((b) => b.setAttribute("aria-pressed", !!+b.dataset.own === own));
    places.textContent = (PLACES * count).toLocaleString("en-US"); prompt.textContent = (PLACES * count + TEXT).toLocaleString("en-US");
    const waits = more && !own && count > 0; behind.textContent = !more ? "none" : waits ? "waits" : "passes"; behind.classList.toggle("is-hot", waits); world.wake();
  };
  const start = () => { make(); t = !more ? plan.busy - 1.7 : own ? plan.busy - 0.35 : plan.free - 1.7; };
  const go = steps(root, (step) => { [count, own, more] = STEPS[step]; start(); words(); });
  const set = (n, o) => { count = n; own = o; more = true; start(); go(o ? n > 1 ? 3 : 2 : 1, true); words(); };
  pages.oninput = () => set(+pages.value, own);
  for (const b of kind) b.onclick = () => set(count, !!+b.dataset.own);
  go(0);
  const frame = (dt) => { t += dt; show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ count, own, more }), frame: (seconds = 1 / 60) => { frame(seconds); world.draw(); } };
}
