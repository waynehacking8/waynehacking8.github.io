/* The opening picture of the inference engine lessons post: experts are people. Eight slots of GPU memory are shared by
   experts and KV, eight experts live in host memory, and 24 tokens want four of them. A miss either walks the expert up
   over PCIe or sends a small box of activations down to the CPU. All costs and sizes are schematic. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const SLOTS = 8, TOKENS = 24, COPY = 3, CPU = 1, HIT = .25;  // a copy costs three runs on the CPU
const NAMES = "ABCDEFGH";
const STEPS = [[2, 4, "copy"], [2, 4, "cpu"], [5, 2, "copy"], [5, 4, "copy"]];  // KV slots, tokens in a row, what a miss does
const PACE = { hit: .22, cpu: .6, copy: 1.4 }, LEAD = 2.6, TURN = .25;  // seconds a token takes on screen; before the first one; between two movers then
const PITCH = 1.15, PAD = .172, LIFT = 1.05;  // from pad to pad, the top of a pad, how high someone is carried over the others
const GZ = [-2.15, -1.05], HZ = [2.15, 3.2], POSTS = [GZ[0] - .72, GZ[1] + .62];  // the rows of GPU and host memory, the border posts
const CAST = ["expert-a.glb", "expert-b.glb", "expert-c.glb", "expert-d.glb", "expert-e.glb", "expert-f.glb", "expert-g.glb", "expert-h.glb"];
const MODEL = (e) => CAST[e].slice(0, -4);
/* Both memories are four columns of two pads; slots and experts fill them column by column. Idle chats park beside them. */
const colX = (c) => (c - 1.5) * PITCH, PARK = colX(3) + PITCH + .2;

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
  const world = await stage(box, (wide) => wide > 600 ? { from: [3, 52], at: [.2, 0, .3], wide: 15 } : { from: [2, 52], at: [.3, 0, .35], wide: 11.8 },
    { cast: CAST.map((f) => `/assets/toys/${f}`).concat("/assets/toys/experts.glb", "/assets/toys/idle-talk.glb"), reach: 7 });
  let kv = 2, row = 4, way = "copy", now = run(kv, row, way), t = 0, held = null, border = null, shown = 0;
  // A token waits beside the bus. An idle chat that loses its slot is parked in host memory.
  const desk = [colX(0) - 1.05, 0, 0];
  const slot = (i) => [colX(i >> 1), PAD, GZ[i & 1]], home = (e) => [colX(e >> 1), PAD, HZ[e & 1]], parked = (i) => [PARK, PAD, HZ[i & 1]];

  /* The two memories. */
  for (let i = 0; i < SLOTS; i++) world.put("gpu", [colX(i >> 1), 0, GZ[i & 1]], { scale: 1.1 });
  const pads = [...Array.from({ length: SLOTS }, (_, i) => home(i)), parked(4), parked(5)].map((at) => world.put("host", [at[0], 0, at[2]], { scale: 1.1 }));
  const mark = world.put("gone", [0, 0, 0], { scale: 1.1 });
  // The border between experts and KV is a post behind the block and one in front, with the handle below it.
  const posts = POSTS.map((z) => world.put("wall", [0, 0, z], { scale: .6, tap: "kv" }));
  const grips = [-1, 1].map((s) => world.put("grip", [0, 0, POSTS[1] + .22], { turn: s < 0 ? 0 : Math.PI, scale: .38, tap: "kv" }));
  const token = world.put("token", desk, { scale: .75 });
  const cog = world.put("cog", [0, 1.5, 0], { scale: .5 });
  const kvs = world.many("kvbox", SLOTS * 2), taken = Array(SLOTS).fill(0);

  /* Whatever stands somewhere and may be sent elsewhere is lifted over the others. It keeps where it left from, so a new
     order never jumps it, and it waits for whoever makes room for it. */
  const mover = (at) => ({ from: at, to: at, at, k: 1, long: 1, wait: 0 });
  const send = (m, to, long, wait) => to.join() !== m.to.join() && !!Object.assign(m, { from: m.at, to, k: 0, long, wait });
  const step = (m, dt) => {
    if (m.wait > 0) { m.wait -= dt; return; }
    m.k = Math.min(1, m.k + dt / m.long);
    const [a, b] = [m.from, m.to], h = part(m.k, .2, .8);
    m.at = m.k === 1 ? b : [mix(a[0], b[0], h), mix(mix(a[1], PAD + LIFT, part(m.k, 0, .3)), b[1], part(m.k, .7, 1)), mix(a[2], b[2], h)];
  };
  const experts = CAST.map((_, e) => ({ e, ...mover(home(e)), body: world.actor(MODEL(e), home(e), { scale: 1.6 }), work: 0 }));
  const chats = [4, 5].map((i) => ({ i, ...mover(slot(i)), body: world.put("luggage", slot(i), { scale: 2.2 }) }));

  const event = () => { let left = t - LEAD, n = 0; if (left < 0) return { n: -1, k: 0 }; while (n < TOKENS && left >= now.events[n].long) left -= now.events[n++].long; return { n, k: n < TOKENS ? left / now.events[n].long : 1 }; };
  const full = () => LEAD + now.long + .6;
  const holding = () => { const { n } = event(), ev = now.events[n]; return n < 0 ? now.events[0].before : ev ? (way === "copy" && !ev.hit ? ev.after : ev.before) : now.slots; };

  function move(dt) {
    t = Math.min(full(), t + dt);
    const { n, k } = event(), ev = n >= 0 ? now.events[n] : null;
    const slots = holding();
    // Who leaves goes first; who comes waits until the pad is free.
    const miss = way === "copy" && ev && !ev.hit, long = miss ? PACE.copy * .45 : .8, wait = long;
    // A new run rearranges everyone, so then they go one after another, and each newcomer follows a leaver.
    let left = 0, came = 0;
    const order = (m, to, arrives) => { if (send(m, to, long, arrives ? wait : 0) && t < LEAD) m.wait = arrives ? .8 + TURN * came++ : TURN * left++; };
    for (const x of experts) {
      const i = slots.findIndex((s) => s.e === x.e);
      order(x, i >= 0 ? slot(i) : home(x.e), i >= 0);
      step(x, dt);
      const busy = ev && ev.e === x.e && x.k === 1 && (way === "cpu" && !ev.hit ? k > .3 && k < .75 : i >= 0) ? 1 : 0;
      x.work += Math.sign(busy - x.work) * Math.min(Math.abs(busy - x.work), dt * 8);
    }
    for (const c of chats) { const idle = !!slots[c.i]?.idle; order(c, idle ? slot(c.i) : parked(c.i), idle); step(c, dt); }
    for (let i = 0; i < SLOTS; i++) { const to = +(i >= SLOTS - kv); taken[i] += Math.sign(to - taken[i]) * Math.min(Math.abs(to - taken[i]), dt * 3); }
    // The token waits at the router, goes to the expert it asks for, and on a CPU miss comes back each time.
    let goal = desk, high = 0;
    if (ev) {
      const x = experts[ev.e], above = [x.at[0], x.at[1] + 1.35, x.at[2]];
      if (way === "cpu" && !ev.hit) { if (k < .6) goal = above; high = .5; }
      else if (x.k === 1 && slots.some((s) => s.e === ev.e)) goal = above;
    }
    const q = token.position, ease = 1 - Math.exp(-dt * (way === "cpu" ? 13 : 9)), far = Math.hypot(goal[0] - q.x, goal[2] - q.z);
    q.set(mix(q.x, goal[0], ease), mix(q.y, goal[1] + Math.min(1, far) * (high + .5), ease), mix(q.z, goal[2], ease));
    token.rotation.y += dt * 1.4;
    shown = world.still.matches ? +(way === "cpu") : mix(shown, +(way === "cpu"), 1 - Math.exp(-dt * 10));
    token.visible = shown > .02; token.scale.setScalar(.75 * shown);
    const busy = way === "cpu" && ev && !ev.hit ? experts[ev.e] : null;
    if (busy) cog.position.set(busy.at[0], busy.at[1] + 1.85, busy.at[2]);
    cog.userData.on = mix(cog.userData.on || 0, +!!busy, 1 - Math.exp(-dt * 10)); cog.rotation.y += dt * 4;
  }

  /* The end of everything at once, for less motion and for the reader's own changes without motion. */
  function settle() {
    t = full();
    const slots = now.slots;
    for (const x of experts) { const i = slots.findIndex((s) => s.e === x.e), at = i >= 0 ? slot(i) : home(x.e); Object.assign(x, { from: at, to: at, at, k: 1, wait: 0, work: 0 }); }
    for (const c of chats) { const at = slots[c.i]?.idle ? slot(c.i) : parked(c.i); Object.assign(c, { from: at, to: at, at, k: 1, wait: 0 }); }
    taken.forEach((_, i) => { taken[i] = +(i >= SLOTS - kv); });
    token.position.set(...desk); cog.userData.on = 0; shown = +(way === "cpu"); token.visible = !!shown; token.scale.setScalar(.75);
  }

  const tallyOut = root.querySelector("[data-tally]"), whatOut = root.querySelector("[data-what]");
  const costs = Object.fromEntries(["copy", "cpu"].map((w) => [w, root.querySelector(`[data-cost=${w}]`)]));
  const put = (el, html) => { if (el.dataset.html !== html) el.innerHTML = el.dataset.html = html; };

  function show() {
    const { n } = event(), done = n === TOKENS;
    // The handle follows the finger slot by slot; each post stands between whole columns of its own row.
    const room = SLOTS - kv, to = (room / 2 - 2) * PITCH;
    border = border === null || world.still.matches ? to : mix(border, to, .3);
    posts.forEach((p, i) => { p.position.x = border + (room % 2 ? (i ? -.5 : .5) * PITCH : 0); });
    grips.forEach((g, i) => { g.position.x = border + (i ? .22 : -.22); g.scale.setScalar(held !== null ? .46 : .38); });
    kvs.begin();
    taken.forEach((a, i) => { if (a < .01) return; const s = .9 * part(a, 0, 1), [x, y, z] = slot(i); kvs.add([x, y, z], .08, s); kvs.add([x, y + .55 * s, z], -.1, s); });
    kvs.end();
    for (const x of experts) {
      x.body.position.set(...x.at);
      x.body.act("interact-right", x.work); x.body.act("idle", 1 - x.work);
    }
    for (const c of chats) c.body.position.set(...c.at);
    cog.visible = cog.userData.on > .02; cog.scale.setScalar(.5 * (cog.userData.on || 0));

    // The pad of whoever lost its place last turns rust.
    const past = now.events.slice(0, done ? TOKENS : Math.max(0, n + 1)), last = way === "copy" && past.findLast((v) => v.out);
    const spot = last && (last.out.idle ? parked(last.before.indexOf(last.before.find((s) => s.idle))) : home(last.out.e));
    mark.visible = !!spot;
    pads.forEach((p) => { p.visible = !spot || p.position.x !== spot[0] || p.position.z !== spot[2]; });
    if (spot) mark.position.set(spot[0], 0, spot[2]);

    // The names stand still beside their rows; the KV blocks always fill the right-hand column, so their name does too.
    // A narrow stage has its row names on two lines.
    const name = (words) => box.clientWidth > 600 ? words : words.replace(/ (?=\S+$)/, "<br>");
    const mid = (z) => (z[0] + z[1]) / 2;
    const left = colX(0) - (box.clientWidth > 600 ? 1.85 : 1.8);
    world.say("gpu", name("GPU memory"), [left, .2, mid(GZ)]);
    world.say("kv", name("KV in use"), [colX(3) + 1.55, .2, mid(GZ)]);
    world.say("slots", `${room} slots`, [border, 0, POSTS[1] + .36], "toy__hot toy__below");
    world.say("host", name("host memory"), [left, .2, mid(HZ)]);
    // Each name stands only where its thing is: no chats are parked, and no activations cross, on the other path.
    world.say("idle", chats.some((c) => !holding()[c.i]?.idle) ? name("idle chats") : "", [PARK + 1.35, .2, mid(HZ)]);
    world.say("token", way === "cpu" ? "activations" : "", box.clientWidth > 600 ? [desk[0], 0, desk[2] + .45] : [desk[0] + 1.5, 0, desk[2] + .7], box.clientWidth > 600 ? "toy__below" : "");
    const idle = now.events.filter((v) => v.out?.idle).length, evicted = now.events.filter((v) => v.out && !v.out.idle).length;
    const ran = experts.map((e) => now.events.filter((v) => v.e === e.e && !v.hit).length).filter(Boolean);
    put(whatOut, !done ? "Token" : way === "cpu" ? "CPU runs" : idle ? "Chat + expert" : "Experts out");
    put(tallyOut, !done ? `${Math.max(0, n) + 1} of ${TOKENS}` : way === "cpu" ? ran.join(", ") : idle ? `${idle} + ${evicted}` : String(evicted));
    const other = run(kv, row, way === "copy" ? "cpu" : "copy").cost, mine = done ? now.cost : n > 0 ? now.events[n - 1].cost : 0;
    const cost = way === "copy" ? { copy: mine, cpu: other } : { copy: other, cpu: mine };
    for (const [name, out] of Object.entries(costs)) {
      const tie = done && cost.copy === cost.cpu, less = done && cost[name] < cost[name === "copy" ? "cpu" : "copy"];
      put(out, `${cost[name]} <small>units</small>`);
      put(out.previousElementSibling, `${name === "cpu" ? "CPU" : "Copy"}${tie ? ", a tie" : less ? ", faster" : ""}`);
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
    if (p) wall(Math.round((p[0] + held) / PITCH * 2 + 4));
  });
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { held = null; world.wake(); });
  canvas.addEventListener("touchstart", (e) => { if (over(e.touches[0])) { e.preventDefault(); e.stopPropagation(); } }, { passive: false });

  go(0);
  const frame = (dt) => { if (dt) move(dt); for (const x of experts) x.body.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ kv, row, way, t }), frame: (seconds = 1 / 60) => { for (let s = 0; s < seconds; s += 1 / 60) move(1 / 60); frame(1 / 60); world.draw(); } };
}
