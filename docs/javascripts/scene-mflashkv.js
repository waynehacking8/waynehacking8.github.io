/* The opening picture of the MFlashKV post: a race in two lanes. The GPU walks past three layers, and a courier brings
   the KV blocks along a second footpath from the SSD pool at the same speed, so the path's length is the time the read takes. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const LAYER = 812;  // µs, one decode layer
const ASIDE = 1.0;  // radians a walking figure turns from the reader, so that the face stays in sight
const PICK = 0.36;  // schematic: a pick, and the fix reads after a guess
const STEPS = [[0, false, 600], [1, false, 600], [2, false, 600], [2, true, 600], [2, false, 1100]];
const SPAN = 2.1, FINISH = 2;  // one layer of time, and where both lanes end: attention of layer 20
const LAYERS = [-1.5, -0.5, 0.5].map((k) => FINISH + k * SPAN * 1.16);  // the GPU stops short of the last layer
const SHELF = 1.0, ENDS = [-3.5, 3.0];  // the SSD shelf stands this far left of where the courier starts; ENDS: the GPU's path
const BEHIND = -1.5, WALK = 0, ROAD = 1.25, FIRST = 0, PACE = 0.62;  // the three rows, the first moment shown, and layers a second

/* When each thing happens, in layers: 0 is attention of layer 18, 2 is where attention of layer 20 should start. */
function plan(lead, poll, r) {
  const start = lead === 2 ? 1 : lead === 1 ? 1 + PICK : 2 + PICK, land = start + r;
  if (lead === 2 && poll) return { start, land, stop: 1, go: land, wait: r, rest: 1 + r * 0.75 };
  if (lead === 2) { const go = Math.max(2, land); return { start, land, stop: 2, go, wait: go - 2, rest: go > 2 ? (2 + go) / 2 : 2.12 }; }
  if (lead === 1) { const fix = Math.max(2 + PICK, land), go = fix + PICK; return { start, land, stop: 2, go, fix, wait: go - 2 - PICK, rest: fix + PICK * 0.7 }; }
  return { start, land, stop: 2, go: land, wait: r, rest: start + r * 0.5 };
}

export async function mount(root) {
  const read = root.querySelector("input"), out = root.querySelector("[data-size]"), waits = root.querySelector("[data-waits]"), span = root.querySelector("[data-span]");
  const leads = [...root.querySelectorAll("[data-lead]")], polls = root.querySelector("[data-poll]");
  // Two rows of controls and one of text stand under the picture, so it is lower on a phone than other toys.
  // On a wide screen it is taller, so the front track's shadow ends inside it.
  const phone = matchMedia("(max-width: 759px)"), fit = () => { Object.assign(root.querySelector(".toy").style, phone.matches ? { height: "min(86vw, 32svh)", aspectRatio: "" } : { height: "", aspectRatio: "16 / 8.3" }); };
  phone.addEventListener("change", fit); fit();
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 46], at: [0.2, 0.3, -0.32], wide: 8 } : { from: [0, 48], at: [0.2, 0.3, -0.3], wide: 7.9 },
    { cast: ["/assets/toys/mflashkv.glb", "/assets/toys/mflashkv-path.glb", "/assets/toys/mflashkv-gpu.glb", "/assets/toys/mflashkv-runner.glb"], reach: 7 });
  LAYERS.forEach((x, i) => world.put("layer", [x, 0, BEHIND], { turn: -Math.PI / 2, scale: 0.68, tap: `lead${2 - i}` }));
  const path = world.many("path", 16);  // two footpaths alike: the GPU's in the middle, the courier's in front
  // The SSD pool: a shelf of KV blocks between two posts. It stands at the end of the path.
  const put = (name, dy, scale) => world.put(name, [0, dy, ROAD], { scale, tap: "read" });
  const pool = put("post", 0, 0.68), shelf = [pool, put("post", 0, 0.68)], at = [-0.76, 0.76];
  for (const dy of [0, 0.35]) for (const dx of [-0.42, 0, 0.42]) { shelf.push(put("box", dy, 0.64)); at.push(dx); }
  const gpu = world.actor("gpu", [0, 0, WALK], { scale: 1.5, tap: "poll" });
  const courier = world.actor("runner", [0, 0, ROAD], { scale: 1.45 }), second = world.actor("runner", [0, 0, ROAD], { scale: 1.45 });
  // The camera looks down, so each courier lifts its head to show its face. The mixer writes a bone only when its value
  // changes, so the lift is taken off again before the movement is advanced.
  const lifted = [courier, second].map((o) => {
    const head = o.getObjectByName("head"), own = head.quaternion.clone();
    return (dt) => { head.quaternion.copy(own); o.live(dt); own.copy(head.quaternion); head.rotateX(-0.45); };
  });
  const load = world.put("box", [0, 0, 0], { scale: 0.85 }), extra = world.put("box", [0, 0, 0], { scale: 0.62 });
  let lead = 0, poll = false, us = 600, p = plan(0, false, 600 / LAYER), t = FIRST, held = null, shown = 600;

  const start = (us) => FINISH - SPAN * us / LAYER, reach = () => p.go + 0.02;
  /* The GPU walks one layer in one layer of time, and stands while it has to wait. */
  const walked = (t) => FINISH - SPAN * (2 - (t < p.stop ? t : t < p.go ? p.stop : p.stop + t - p.go));

  function show() {
    const x = walked(t), waiting = t >= p.stop + (lead === 1 && !poll ? PICK : 0) && t < p.go, from = start(shown), poolX = from - SHELF;
    shelf.forEach((o, i) => { o.position.x = poolX + at[i]; });
    path.begin();
    for (let e = ENDS[0]; e < ENDS[1]; e += 1) path.add([e + 0.5, 0, WALK], Math.PI / 2, 2.6);
    // The courier's path begins at the shelf, so it is as long as the read.
    for (let e = poolX + 0.55; e < FINISH + 0.3; e += 1) path.add([e + 0.5, 0, ROAD], Math.PI / 2, 2.6);
    path.end();
    // The courier leaves the pool when the pick is known, and the GPU takes the box when it may go on.
    const w = part(t, p.start - 0.02, p.start + 0.02), run = Math.min(1, Math.max(0, (t - p.start) / (p.land - p.start)));
    const hand = part(t, reach() - 0.14, reach() + 0.06), cx = mix(from, FINISH, run), moving = t < p.rest && run > 0 && run < 1;
    const carry = w * (1 - hand), yaw = ASIDE * part(t, p.start - 0.1, p.start) * (1 - part(t, p.land - 0.02, p.land + 0.1));
    courier.position.x = cx; courier.rotation.y = yaw;
    courier.act("walk", moving ? 0.5 : 0); courier.act("holding-both", carry * (moving ? 0.5 : 1)); courier.act("idle", (1 - carry) * (moving ? 0.5 : 1));
    courier.position.y = moving ? Math.abs(Math.sin(t * 16)) * 0.05 : 0;
    const here = [cx + Math.sin(yaw) * 0.45, 0.36 + courier.position.y, ROAD + Math.cos(yaw) * 0.45], there = [x + 0.1, 0.36, WALK + 0.45];
    load.visible = t > p.start - 0.02;
    load.position.set(mix(here[0], there[0], hand), mix(here[1], there[1], hand) + Math.sin(hand * Math.PI) * 0.5, mix(here[2], there[2], hand));
    // A guess leaves blocks out: a second courier brings them along the same path after the second pick.
    const fix = lead === 1 ? Math.min(1, Math.max(0, (t - p.fix) / PICK)) : 0, took = part(t, p.go - 0.08, p.go + 0.04);
    second.visible = extra.visible = lead === 1 && t >= p.fix;
    const sx = mix(from, FINISH - 1, fix), walks = t < p.rest && fix < 1, side = ASIDE * (1 - part(fix, 0.85, 1));
    second.position.x = sx; second.rotation.y = side;
    second.act("walk", walks ? 0.5 : 0); second.act("holding-both", (1 - took) * (walks ? 0.5 : 1)); second.act("idle", took * (walks ? 0.5 : 1));
    extra.position.set(mix(sx + Math.sin(side) * 0.45, x + 0.05, took), mix(0.4, 0.78, took) + Math.sin(took * Math.PI) * 0.4, mix(ROAD + Math.cos(side) * 0.45, WALK + 0.45, took));
    gpu.position.x = x;
    const paced = t < p.rest && !(t >= p.stop && t < p.go);
    gpu.rotation.y = waiting ? 0 : ASIDE * (t < p.rest ? 1 : 0.7);
    gpu.act("walk", paced ? 0.5 : 0); gpu.act("holding-both", hand * (paced ? 0.5 : 1)); gpu.act("emote-no", waiting && !poll ? 1 - hand : 0); gpu.act("idle", (1 - hand) * (waiting && !poll ? 0 : paced ? 0.5 : 1));

    // The second pick of a guess is named at layer 20 while it is made and after. An empty line keeps the names level.
    const picked = (i) => i === 2 && lead === 1 && t >= 2 ? "second pick" : 2 - i !== lead ? "&nbsp;" : lead === 1 ? "guess 20" : "pick 20";
    ["layer 18", "layer 19", "layer 20"].forEach((name, i) => world.say(`layer${i}`, `${name}<br><small>${picked(i)}</small>`, [LAYERS[i], 1.24, BEHIND]));
    world.say("pool", `SSD pool<br><small>${Math.round(shown)} µs away</small>`, [poolX, 0, ROAD + 0.42], "toy__below");
    // Both names stand on one line below the path; the second keeps clear of the first.
    world.say("fix", second.visible ? "fix reads<br><small>missed blocks</small>" : "", [Math.max(sx, poolX + 1.85), 0, ROAD + 0.42], "toy__below");
    // The GPU is named at the left end of its path, as the pool is at the end of the other: there nothing passes.
    world.say("gpu", `GPU<br><small>${waiting ? poll ? "polls" : "waiting" : "&nbsp;"}</small>`, [-3.15, 0, WALK - 0.35], waiting ? "toy__late" : "");
  }

  const words = () => {
    out.textContent = `${Math.round(us)} µs`; read.value = us;
    leads.forEach((b) => b.setAttribute("aria-pressed", +b.dataset.lead === lead));
    polls.setAttribute("aria-pressed", poll); polls.disabled = lead !== 2;
    const wait = Math.round(Math.min(us, p.wait * LAYER));
    waits.textContent = lead === 1 ? "for the fix" : wait > 0 ? `${wait} µs` : "never";
    span.textContent = lead === 2 ? "Window" : "One layer";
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
    if (on === "read") { held = start(us) - world.world(e, { y: 0.6 })[0]; canvas.setPointerCapture(e.pointerId); e.preventDefault(); world.wake(); }
    else if (on === "poll") { if (lead === 2) toggle(); }
    else if (on) choose(+on.slice(4));
  });
  canvas.addEventListener("pointermove", (e) => {
    const on = world.under(e);
    canvas.style.cursor = held !== null ? "grabbing" : on === "read" ? "grab" : on && (on !== "poll" || lead === 2) ? "pointer" : "";
    if (held === null) return;
    const to = world.world(e, { y: 0.6 });
    if (to) { us = Math.round(Math.min(1100, Math.max(50, (FINISH - to[0] - held) / SPAN * LAYER)) / 10) * 10; own(false); }
  });
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { held = null; });
  canvas.addEventListener("touchstart", (e) => { if (world.under(e.touches[0]) === "read") { e.preventDefault(); e.stopPropagation(); } }, { passive: false });

  go(0);
  const move = (dt) => { if (t < p.rest) t = Math.min(p.rest, t + dt * PACE); shown = Math.abs(shown - us) < 2 ? us : mix(shown, us, 1 - Math.exp(-dt * 10)); };
  const frame = (dt) => { if (dt) move(dt); else shown = us; gpu.live(dt); lifted.forEach((live) => live(dt)); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ lead, poll, us, t }), frame: (seconds = 1 / 60) => { for (let s = 0; s < seconds; s += 1 / 60) move(1 / 60); frame(1 / 60); world.draw(); } };
}
