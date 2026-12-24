/* The opening picture of the inference engine lessons post: experts are people. Eight slots of GPU memory are shared by
   experts and KV, eight experts live in host memory, and 24 tokens want four of them. A miss either walks the expert up
   over PCIe or sends a small box of activations down to the CPU. All costs and sizes are schematic. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const SLOTS = 8, TOKENS = 24, COPY = 3, CPU = 1, HIT = .25;  // a copy costs three runs on the CPU
const NAMES = "ABCDEFGH";
const STEPS = [[2, 4, "copy"], [2, 4, "cpu"], [5, 2, "copy"], [5, 4, "copy"]];  // KV slots, tokens in a row, what a miss does
const PACE = { hit: .22, cpu: .6, copy: 1.4 }, LEAD = 1.1;  // seconds a token takes on screen; before the first one
const ZG = -1.55, LANE = -.2, HZ = 1.35, PITCH = 1.05, PAD = .172;  // the GPU row, the middle of the bus, the host row, the top of a pad
const ABOVE = -.75;  // the part of the bus no head hides from the token
const CAST = ["expert-a.glb", "expert-b.glb", "expert-c.glb", "expert-d.glb", "expert-e.glb", "expert-f.glb", "expert-g.glb", "expert-h.glb"];
const MODEL = (e) => CAST[e].slice(0, -4), slotX = (i) => (i - 3.5) * PITCH;

/* The 24 tokens one by one: what each asks for, what moves, and what the slots hold before. */
function run(kv, row, way) {
  const room = SLOTS - kv, held = Array.from({ length: Math.min(4, room) }, (_, i) => ({ e: i, used: i - 9 }));
  const slots = Array.from({ length: room }, (_, i) => held[i] || { idle: true });
  const events = [];
  let cost = 0;
  for (let n = 0; n < TOKENS; n++) {
    const e = 4 + Math.floor(n / row) % 4, hit = slots.findIndex((s) => s.e === e);
    const before = slots.map((s) => ({ ...s }));
    let to = hit, out = null;
    if (hit >= 0) slots[hit].used = n;
    else if (way === "copy") {
      // Experts that are wanted now rank above kept conversations, so those go first, then the expert unused the longest.
      to = slots.findIndex((s) => s.idle);
      if (to < 0) to = slots.reduce((best, s, i) => s.used < slots[best].used ? i : best, 0);
      out = slots[to]; slots[to] = { e, used: n };
    }
    const price = hit >= 0 ? 0 : way === "copy" ? COPY : CPU;
    cost += price;
    events.push({ e, hit: hit >= 0, to, out, before, after: slots.map((s) => ({ ...s })), price, long: PACE[hit >= 0 ? "hit" : way], cost });
  }
  return { events, slots, cost, long: events.reduce((sum, v) => sum + v.long, 0) };
}

export async function mount(root) {
  const rowIn = root.querySelector("[data-in=row]"), roomIn = root.querySelector("[data-in=room]"), rowOut = root.querySelector("[data-row]"), roomOut = root.querySelector("[data-room]");
  const ways = [...root.querySelectorAll("[data-way]")], box = root.querySelector(".toy");
  const world = await stage(box, (wide) => wide > 600 ? { from: [6, 37], at: [0, .7, .3], wide: 11 } : { from: [3, 42], at: [0, .6, .35], wide: 9.9 },
    { cast: CAST.map((f) => `/assets/toys/${f}`).concat("/assets/toys/experts.glb", "/assets/toys/idle-talk.glb"), reach: 7 });
  let kv = 2, row = 4, way = "copy", now = run(kv, row, way), t = 0, held = null, border = null;
  // A token waits on the bus. An idle chat keeps its slot's place in host memory, on a pad in front of the experts'.
  const desk = [slotX(0) - .05, 0, ABOVE];
  const slot = (i) => [slotX(i), PAD, ZG], home = (e) => [slotX(e), PAD, HZ], parked = (i) => [slotX(i), PAD, HZ + PITCH];

  /* The two memories: a row of pads each. */
  for (let i = 0; i < SLOTS; i++) world.put("gpu", [slotX(i), 0, ZG], { scale: 1.04 });
  for (const at of [...Array.from({ length: SLOTS }, (_, i) => home(i)), parked(4), parked(5)]) world.put("host", [at[0], 0, at[2]], { scale: 1.04 });
  // The border between experts and KV is a signal post in front of the row and one behind it.
  const posts = [.72, -.72].map((z) => world.put("wall", [0, 0, ZG + z], { scale: .7, tap: "kv" }));
  const grips = [-1, 1].map((s) => world.put("grip", [0, 0, ZG + .9], { turn: s < 0 ? 0 : Math.PI, scale: .5, tap: "kv" }));
  const token = world.put("token", desk, { scale: .75 });
  const cog = world.put("cog", [0, 1.5, 0], { scale: .5 });
  const kvs = world.many("kvbox", SLOTS * 2), taken = Array(SLOTS).fill(0);

  /* Whatever stands somewhere and may be sent elsewhere: it keeps where it left from, so a new order never jumps it. */
  const mover = (at) => ({ from: at, to: at, at, k: 1, long: 1, turn: 0 });
  const send = (m, to, long) => { if (to.join() !== m.to.join()) Object.assign(m, { from: m.at, to, k: 0, long }); };
  const step = (m, dt) => {
    m.k = Math.min(1, m.k + dt / m.long);
    const k = part(m.k, 0, 1), [a, b] = [m.from, m.to], cross = Math.abs(b[2] - a[2]) > .6;
    // Between the rows the way bends over the bus: straight out of one row, along it, straight into the other.
    const c = cross ? [[a[0], LANE], [b[0], LANE]] : [[mix(a[0], b[0], 1 / 3), a[2] + .55], [mix(a[0], b[0], 2 / 3), b[2] + .55]];
    const bez = (p0, p1, p2, p3) => (1 - k) ** 3 * p0 + 3 * (1 - k) ** 2 * k * p1 + 3 * (1 - k) * k * k * p2 + k ** 3 * p3;
    const x = bez(a[0], c[0][0], c[1][0], b[0]), z = bez(a[2], c[0][1], c[1][1], b[2]), was = m.at;
    const up = Math.max(part(ZG + .85 - z, 0, .4), part(z - HZ + .85, 0, .4));  // onto a pad and off it
    m.at = m.k === 1 ? b : [x, PAD * up, z];
    const dx = m.at[0] - was[0], dz = m.at[2] - was[2], far = Math.hypot(dx, dz);
    // A walker turns towards where it goes, but never shows the reader its back.
    const face = m.k < 1 && far > 1e-4 ? Math.max(-1.15, Math.min(1.15, dx / far * 1.7)) : 0;
    m.turn = mix(m.turn, face, 1 - Math.exp(-dt * 12));
  };
  const experts = [...NAMES].map((_, e) => ({ e, ...mover(home(e)), body: world.actor(MODEL(e), home(e), { scale: 1.45 }), walk: 0, work: 0 }));
  const chats = [4, 5].map((i) => ({ i, ...mover(slot(i)), body: world.put("luggage", slot(i), { scale: 2 }) }));

  const event = () => { let left = t - LEAD, n = 0; if (left < 0) return { n: -1, k: 0 }; while (n < TOKENS && left >= now.events[n].long) left -= now.events[n++].long; return { n, k: n < TOKENS ? left / now.events[n].long : 1 }; };
  const full = () => LEAD + now.long + .6;

  function move(dt) {
    t = Math.min(full(), t + dt);
    const { n, k } = event(), ev = n >= 0 ? now.events[n] : null;
    const slots = n < 0 ? now.events[0].before : ev ? (way === "copy" && !ev.hit ? ev.after : ev.before) : now.slots;
    const walk = way === "copy" && ev && !ev.hit ? PACE.copy * .92 : 1;
    for (const x of experts) {
      const i = slots.findIndex((s) => s.e === x.e);
      send(x, i >= 0 ? slot(i) : home(x.e), walk);
      step(x, dt);
      const going = x.k < 1 ? 1 : 0; x.walk += Math.sign(going - x.walk) * Math.min(Math.abs(going - x.walk), dt * 7);
      const busy = ev && ev.e === x.e && x.k === 1 && (way === "cpu" && !ev.hit ? k > .3 && k < .75 : i >= 0) ? 1 : 0;
      x.work += Math.sign(busy - x.work) * Math.min(Math.abs(busy - x.work), dt * 8);
    }
    for (const c of chats) { send(c, slots[c.i]?.idle ? slot(c.i) : parked(c.i), .9); step(c, dt); }
    for (let i = 0; i < SLOTS; i++) { const to = +(i >= SLOTS - kv); taken[i] += Math.sign(to - taken[i]) * Math.min(Math.abs(to - taken[i]), dt * 3); }
    // The token waits at the router, goes to the expert it asks for, and on a CPU miss comes back each time.
    let goal = desk, high = 0;
    if (ev) {
      const x = experts[ev.e], above = [x.at[0], x.at[1] + 1.18, x.at[2]];
      if (way === "cpu" && !ev.hit) { if (k < .6) goal = above; high = .5; }
      else if (x.k === 1 && slots.some((s) => s.e === ev.e)) goal = above;
    }
    const q = token.position, ease = 1 - Math.exp(-dt * (way === "cpu" ? 13 : 9)), far = Math.hypot(goal[0] - q.x, goal[2] - q.z);
    q.set(mix(q.x, goal[0], ease), mix(q.y, goal[1] + Math.min(1, far) * (high + .5), ease), mix(q.z, goal[2], ease));
    token.rotation.y += dt * 1.4;
    const busy = way === "cpu" && ev && !ev.hit ? experts[ev.e] : null;
    if (busy) cog.position.set(busy.at[0], busy.at[1] + 1.62, busy.at[2]);
    cog.userData.on = mix(cog.userData.on || 0, +!!busy, 1 - Math.exp(-dt * 10)); cog.rotation.y += dt * 4;
  }

  /* The end of everything at once, for less motion and for the reader's own changes without motion. */
  function settle() {
    t = full();
    const slots = now.slots;
    for (const x of experts) { const i = slots.findIndex((s) => s.e === x.e), at = i >= 0 ? slot(i) : home(x.e); Object.assign(x, { from: at, to: at, at, k: 1, turn: 0, walk: 0, work: 0 }); }
    for (const c of chats) { const at = slots[c.i]?.idle ? slot(c.i) : parked(c.i); Object.assign(c, { from: at, to: at, at, k: 1 }); }
    taken.forEach((_, i) => { taken[i] = +(i >= SLOTS - kv); });
    token.position.set(...desk); cog.userData.on = 0;
  }

  const tallyOut = root.querySelector("[data-tally]"), whatOut = root.querySelector("[data-what]"), costs = Object.fromEntries(["copy", "cpu"].map((w) => [w, root.querySelector(`[data-cost=${w}]`)]));
  const put = (el, html) => { if (el.dataset.html !== html) el.innerHTML = el.dataset.html = html; };

  function show() {
    const { n } = event(), done = n === TOKENS;
    const wx = slotX(SLOTS - kv) - PITCH / 2;
    border = border === null || world.still.matches ? wx : mix(border, wx, .3);
    for (const p of posts) p.position.x = border;
    grips.forEach((g, i) => { g.position.x = border + (i ? .28 : -.28); g.scale.setScalar(held !== null ? .6 : .5); });
    kvs.begin();
    taken.forEach((a, i) => { if (a < .01) return; const s = .78 * part(a, 0, 1); kvs.add([slotX(i), PAD, ZG], .08, s); kvs.add([slotX(i), PAD + .55 * s, ZG], -.1, s); });
    kvs.end();
    for (const x of experts) {
      x.body.position.set(...x.at); x.body.rotation.y = x.turn;
      x.body.act("walk", x.walk); x.body.act("interact-right", x.work * (1 - x.walk)); x.body.act("idle", (1 - x.walk) * (1 - x.work));
    }
    for (const c of chats) { c.body.position.set(c.at[0], c.at[1] + Math.sin(part(c.k, 0, 1) * Math.PI) * .7, c.at[2]); c.body.rotation.y = c.k < 1 ? c.turn : 0; }
    cog.visible = cog.userData.on > .02; cog.scale.setScalar(.5 * (cog.userData.on || 0));

    // The names stand still; the KV boxes always fill the two right-hand slots, so their name does too.
    world.say("gpu", "GPU memory", [slotX(0), 1.6, ZG - .2]);
    world.say("kv", "KV in use", [slotX(7), 1.6, ZG - .2]);
    // The post is the handle, so the number it sets moves with it, above the far post where nobody walks.
    world.say("slots", `${SLOTS - kv} slots`, [Math.max(border, slotX(2)), 1.68, ZG - .72], "toy__hot");
    world.say("host", "host memory", [slotX(1), 0, HZ + .65], "toy__below");
    world.say("idle", "idle chats", [slotX(4.5), 0, HZ + PITCH + .65], "toy__below");
    const idle = done ? now.events.filter((v) => v.out?.idle).length : 0, evicted = done ? now.events.filter((v) => v.out && !v.out.idle).length : 0;
    const ran = experts.map((e) => [NAMES[e.e], now.events.filter((v) => v.e === e.e && !v.hit).length]).filter(([, times]) => times);
    const at = Math.max(0, n);
    put(whatOut, !done ? "Token" : way === "cpu" ? "Run on CPU" : "Evicted");
    put(tallyOut, !done ? `${at + 1} of ${TOKENS} asks ${NAMES[now.events[at].e]}` : way === "cpu" ? ran.map(([name, times]) => `${name}×${times}`).join(" ") : [idle && `${idle} chats`, `${evicted} experts`].filter(Boolean).join(", "));
    const other = run(kv, row, way === "copy" ? "cpu" : "copy").cost, mine = done ? now.cost : n > 0 ? now.events[n - 1].cost : 0;
    const cost = way === "copy" ? { copy: mine, cpu: other } : { copy: other, cpu: mine };
    for (const [name, out] of Object.entries(costs)) {
      const less = done && cost[name] < cost[name === "copy" ? "cpu" : "copy"], tie = done && cost.copy === cost.cpu;
      put(out, `${cost[name]}${less || tie ? `, ${tie ? "a tie" : "less time"}` : ""}`);
    }
  }

  const which = () => way === "cpu" ? 1 : kv + 4 <= SLOTS ? 0 : row < 4 ? 2 : 3;
  const words = () => {
    rowIn.value = row; rowOut.textContent = `${row} token${row > 1 ? "s" : ""}`;
    roomIn.value = SLOTS - kv; roomOut.textContent = `${SLOTS - kv} of ${SLOTS}`; roomIn.setAttribute("aria-valuetext", `${roomOut.textContent}, KV in use holds ${kv}`);
    ways.forEach((b) => b.setAttribute("aria-pressed", b.dataset.way === way));
    world.wake();
  };
  const start = () => { now = run(kv, row, way); t = 0; words(); if (world.still.matches) settle(); };
  const go = steps(root, (i) => { [kv, row, way] = STEPS[i]; start(); });
  /* The reader's own setting: the experts walk straight to where it ends. */
  const set = () => { now = run(kv, row, way); t = full(); go(which(), true); words(); if (world.still.matches) settle(); };
  rowIn.oninput = () => { row = +rowIn.value; set(); };
  const wall = (room) => { const n = SLOTS - Math.max(2, Math.min(6, room)); if (n !== kv) { kv = n; set(); } };
  roomIn.oninput = () => wall(+roomIn.value);
  ways.forEach((b) => { b.onclick = () => { way = b.dataset.way; go(which(), true); start(); }; });

  const { canvas } = world, over = (e) => world.under(e) === "kv";
  const place = (e) => world.world(e, { y: PAD });
  canvas.addEventListener("pointerdown", (e) => { if (!over(e)) return; const p = place(e); if (!p) return; held = border - p[0]; canvas.setPointerCapture(e.pointerId); e.preventDefault(); world.wake(); });
  canvas.addEventListener("pointermove", (e) => {
    canvas.style.cursor = held !== null ? "grabbing" : over(e) ? "grab" : "";
    const p = held !== null && place(e);
    if (p) wall(Math.round((p[0] + held) / PITCH + SLOTS / 2));
  });
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { held = null; world.wake(); });
  canvas.addEventListener("touchstart", (e) => { if (over(e.touches[0])) { e.preventDefault(); e.stopPropagation(); } }, { passive: false });

  go(0);
  const frame = (dt) => { if (dt) move(dt); for (const x of experts) x.body.live(dt * (x.walk > .5 ? 1.6 : 1)); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ kv, row, way, t }), frame: (seconds = 1 / 60) => { for (let s = 0; s < seconds; s += 1 / 60) move(1 / 60); frame(1 / 60); world.draw(); } };
}
