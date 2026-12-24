/* The opening picture of the MFlashKV post: a race. The GPU walks through three layers, and a courier brings the KV
   blocks from the SSD pool at the same speed, so the pool's distance from layer ℓ is the time the read takes. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const LAYER = 812;  // µs, one decode layer
const PICK = 0.36;  // schematic: a pick, and the fix reads after a guess
const STEPS = [[0, false, 600], [1, false, 600], [2, false, 600], [2, true, 600], [2, false, 1100]];
const SPAN = 2.6, LAYERS = [-SPAN, 0, SPAN], MEET = 1.7;  // one layer of time, and where the courier stops
const ASIDE = 0.8, LEAVE = 0.72;  // the GPU stands this far right of the courier; the courier starts this far right of the pool
const BEHIND = -1.2, WALK = 0.05, ROAD = 1.3, FIRST = -0.3, PACE = 0.62;  // the three lanes, the first moment shown, and layers a second

/* When each thing happens, in layers: 0 is attention of layer ℓ−2, 2 is where attention of layer ℓ should start. */
function plan(lead, poll, r) {
  const start = lead === 2 ? 1 : lead === 1 ? 1 + PICK : 2 + PICK, land = start + r;
  if (lead === 2 && poll) return { start, land, stop: 1, go: land, wait: r, rest: 1 + r * 0.9 };
  if (lead === 2) { const go = Math.max(2, land); return { start, land, stop: 2, go, wait: go - 2, rest: go > 2 ? (2 + go) / 2 : 2.12 }; }
  if (lead === 1) { const fix = Math.max(2 + PICK, land), go = fix + PICK; return { start, land, stop: 2, go, fix, wait: go - 2 - PICK, rest: fix + PICK * 0.7 }; }
  return { start, land, stop: 2, go: land, wait: r, rest: start + r * 0.5 };
}

export async function mount(root) {
  const read = root.querySelector("input"), out = root.querySelector("[data-size]"), waits = root.querySelector("[data-waits]"), span = root.querySelector("[data-span]");
  const leads = [...root.querySelectorAll("[data-lead]")], polls = root.querySelector("[data-poll]");
  // Two rows of controls and one of text stand under the picture, so it is lower on a phone than other toys.
  const phone = matchMedia("(max-width: 759px)"), fit = () => { root.querySelector(".toy").style.height = phone.matches ? "min(86vw, 32svh)" : ""; };
  phone.addEventListener("change", fit); fit();
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [-10, 34], at: [-0.1, 0.45, 0.1], wide: 9.6 } : { from: [-8, 32], at: [-0.1, 0.45, 0.1], wide: 8.8 },
    { cast: ["/assets/toys/factory.glb", "/assets/toys/robot.glb", "/assets/toys/worker.glb"], reach: 7 });
  LAYERS.forEach((x, i) => world.put("machine-window", [x, 0, BEHIND], { turn: -Math.PI / 2, scale: 0.85, tap: `lead${2 - i}` }));
  const pool = world.put("hopper-high-round", [0, 0, ROAD], { scale: 0.8, tap: "read" });
  const gpu = world.actor("robot", [0, 0, WALK], { scale: 1.5, tap: "poll" });
  const courier = world.actor("worker", [0, 0, ROAD], { scale: 1.45 }), second = world.actor("worker", [0, 0, ROAD], { scale: 1.45 });
  const load = world.put("box", [0, 0, 0], { scale: 0.85 }), extra = world.put("box", [0, 0, 0], { scale: 0.62 });
  let lead = 0, poll = false, us = 600, p = plan(0, false, 600 / LAYER), t = FIRST, held = null, shown = 600;

  const where = (at) => MEET - LEAVE - SPAN * at / LAYER, reach = () => p.go + 0.02;
  /* The GPU walks one layer in one layer of time, and stands while it has to wait. */
  const walked = (t) => MEET + ASIDE - SPAN * (2 - (t < p.stop ? t : t < p.go ? p.stop : p.stop + t - p.go));

  function show() {
    const x = walked(t), waiting = t >= p.stop + (lead === 1 && !poll ? PICK : 0) && t < p.go, poolX = where(shown);
    pool.position.x = poolX;
    // The courier leaves the pool when the pick is known, and the GPU takes the box when it may go on.
    const w = part(t, p.start - 0.02, p.start + 0.02), run = Math.min(1, Math.max(0, (t - p.start) / (p.land - p.start)));
    const hand = part(t, reach() - 0.14, reach() + 0.06), cx = mix(poolX + LEAVE, MEET, run);
    courier.position.x = cx; courier.visible = true;
    const moving = run > 0 && run < 1;
    courier.act("holding-both", w * (1 - hand)); courier.act("idle", 1 - w * (1 - hand));
    courier.position.y = moving ? Math.abs(Math.sin(t * 16)) * 0.05 : 0;
    const from = [cx, 0.36 + courier.position.y, ROAD + 0.45], to = [x, 0.36, WALK + 0.5];
    load.visible = t > p.start - 0.02;
    load.position.set(mix(from[0], to[0], hand), mix(from[1], to[1], hand) + Math.sin(hand * Math.PI) * 0.5, mix(from[2], to[2], hand));
    // A guess leaves blocks out: a second courier brings them after the second pick.
    const fix = lead === 1 ? Math.min(1, Math.max(0, (t - p.fix) / PICK)) : 0, took = part(t, p.go - 0.08, p.go + 0.04);
    second.visible = extra.visible = lead === 1 && t >= p.fix;
    const sx = mix(poolX + LEAVE, MEET - 0.75, fix);
    second.position.x = sx; second.act("holding-both", 1 - took); second.act("idle", took);
    extra.position.set(mix(sx, x + 0.05, took), mix(0.4, 0.78, took) + Math.sin(took * Math.PI) * 0.4, mix(ROAD + 0.45, WALK + 0.5, took));
    gpu.position.x = x;
    gpu.act("holding-both", hand); gpu.act("emote-no", waiting && !poll ? 1 - hand : 0); gpu.act("idle", (1 - hand) * (waiting && !poll ? 0 : 1));
    gpu.rotation.y = poll && waiting ? -0.75 * part(t, p.stop, p.stop + 0.15) * (1 - part(t, p.go - 0.15, p.go)) : 0;

    // The second pick of a guess is named at layer ℓ while it is made and after.
    const picked = (i) => i === 2 && lead === 1 && t >= 2 ? "second pick" : 2 - i !== lead ? "" : lead === 1 ? "guess ℓ" : "pick ℓ";
    ["layer ℓ−2", "layer ℓ−1", "layer ℓ"].forEach((name, i) => world.say(`layer${i}`, picked(i) ? `${name}<br><small>${picked(i)}</small>` : name, [LAYERS[i], 1.5, BEHIND]));
    world.say("pool", `SSD pool<br><small>${Math.round(shown)} µs away</small>`, [poolX, 0, ROAD + 0.45], "toy__hot toy__below");
    world.say("fix", second.visible ? "fix reads" : "", [sx + 0.15, 0, ROAD + 0.45], "toy__below");
    // A wait is named beside the GPU, clear of the courier in front of it.
    if (waiting) world.say("gpu", poll ? "polls" : "waiting", [x + (poll ? 0.72 : 0.85), 0.25, WALK + 0.2], "toy__late toy__below");
    else world.say("gpu", Math.abs(x - poolX) > 1.1 && Math.abs(x - cx) > 1 ? "GPU" : "", [x, 0, WALK + 0.45], "toy__below");  // not over what walks in front
  }

  const words = () => {
    out.textContent = `${Math.round(us)} µs`; read.value = us;
    leads.forEach((b) => b.setAttribute("aria-pressed", +b.dataset.lead === lead));
    polls.setAttribute("aria-pressed", poll); polls.disabled = lead !== 2;
    const wait = Math.round(Math.min(us, p.wait * LAYER));
    waits.textContent = lead === 1 ? "for the fix" : wait > 0 ? `${wait} µs` : "never";
    span.textContent = lead === 2 ? "window" : "one layer";
  };
  /* Sets the race up. `play` runs it from the start; otherwise it stands at the moment that decides it. */
  const set = (play) => {
    p = plan(lead, poll, us / LAYER); t = play && !world.still.matches ? FIRST : p.rest;
    words(); world.wake();
  };
  const which = () => lead < 2 ? lead : poll ? 3 : us > LAYER ? 4 : 2;
  const go = steps(root, (step) => { [lead, poll, us] = STEPS[step]; shown = us; set(true); });
  const own = (play) => { const [a, b, c] = [lead, poll, us]; go(which(), true); [lead, poll, us] = [a, b, c]; shown = us; set(play); };
  read.oninput = () => { us = +read.value; own(false); };
  const choose = (n) => { lead = n; poll = false; own(true); };
  leads.forEach((b) => { b.onclick = () => choose(+b.dataset.lead); });
  const toggle = () => { poll = !poll; own(true); };
  polls.onclick = toggle;

  const { canvas } = world;
  canvas.addEventListener("pointerdown", (e) => {
    const on = world.under(e);
    if (on === "read") { held = where(us) - world.world(e, { y: 0.6 })[0]; canvas.setPointerCapture(e.pointerId); e.preventDefault(); world.wake(); }
    else if (on === "poll") { if (lead === 2) toggle(); }
    else if (on) choose(+on.slice(4));
  });
  canvas.addEventListener("pointermove", (e) => {
    const on = world.under(e);
    canvas.style.cursor = held !== null ? "grabbing" : on === "read" ? "grab" : on && (on !== "poll" || lead === 2) ? "pointer" : "";
    if (held === null) return;
    const at = world.world(e, { y: 0.6 });
    if (at) { us = Math.round(Math.min(1100, Math.max(50, (MEET - LEAVE - at[0] - held) / SPAN * LAYER)) / 10) * 10; own(false); }
  });
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { held = null; });
  canvas.addEventListener("touchstart", (e) => { if (world.under(e.touches[0]) === "read") { e.preventDefault(); e.stopPropagation(); } }, { passive: false });

  go(0);
  const move = (dt) => { if (t < p.rest) t = Math.min(p.rest, t + dt * PACE); shown = Math.abs(shown - us) < 2 ? us : mix(shown, us, 1 - Math.exp(-dt * 10)); };
  const frame = (dt) => { if (dt) move(dt); else shown = us; gpu.live(dt); courier.live(dt); second.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ lead, poll, us, t }), frame: (seconds = 1 / 60) => { for (let s = 0; s < seconds; s += 1 / 60) move(1 / 60); frame(1 / 60); world.draw(); } };
}
