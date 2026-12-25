/* The picture in the section on attention of the post on one engineer with many agents: each agent works alone at its desk, then holds until
   you come by. You walk from desk to desk in the order in which they finished. An agent that waits for you is rust.
   An agent runs WORK minutes alone for a change, and the change takes some of your minutes; the counts below the picture
   follow from these two (Olsen and Wood, Fan-out, CHI 2004). */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const WORK = 30, MOST = 12, PACE = 0.3;  // minutes, desks, seconds for a minute
const STEPS = [[1, 10, 0], [4, 10, 0], [8, 10, 0], [8, 4, 0], [8, 4, 1]];  // agents, your minutes, some come back
const BACK = [3, 6, 11, 13, 18], ROUND = 20;  // which of 20 looks send a change back: 1 in 4
const WALK = 0.5, FLY = 0.6;  // seconds
const angle = (seat) => (seat - (MOST - 1) / 2) * 0.262, around = (seat, x, z) => [x * Math.sin(angle(seat)), 0, 1.35 - z * Math.cos(angle(seat))];
const robotAt = (seat) => around(seat, 5.35, 3.95), deskAt = (seat) => around(seat, 4.55, 3.15), stand = (seat) => around(seat + 0.5, 3.3, 2.05);  // beside the desk, so its box stays in sight
const FILL = Array.from({ length: MOST }, (_, i) => MOST / 2 + (i % 2 ? -(i + 1) / 2 : i / 2)).map((v) => v % MOST);  // from the middle out
const slotAt = (i) => [(i % 8 - 3.5) * 0.41, 0.06, 2.82 + Math.floor(i / 8) * 0.4];

export async function mount(root) {
  const [many, look] = root.querySelectorAll("input"), [manyOut, lookOut] = root.querySelectorAll("label b"), [rate, idle, wait] = root.querySelectorAll("dd");
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 40], at: [0, 0.35, 0.3], wide: 13.9 } : { from: [0, 46], at: [0, 0.35, 0.15], wide: 12.1 },
    { cast: ["/assets/toys/frame.glb", "/assets/toys/routing-desk.glb", "/assets/toys/rag-people.glb", "/assets/toys/agent-waits.glb", "/assets/toys/kimi.glb", "/assets/toys/expert-b.glb"], reach: 8 });
  const seats = Array.from({ length: MOST }, (_, i) => {
    const turn = -angle(i) * 0.75;
    world.put("cabinet", deskAt(i), { turn, scale: 0.52, tap: `desk${i}` });
    return { i, turn, size: 0, busy: world.actor("judge", robotAt(i), { turn, scale: 1.5 }), waits: world.actor("agent-waits", robotAt(i), { turn, scale: 1.5 }) };
  });
  const you = world.actor("expert-b", stand(6), { scale: 1.75 });
  world.put("pad", [0, 0, 3.04], { scale: 1 }).scale.set(3.7, 0.12, 1.45);
  const boxes = world.many("box", 40), sound = world.many("box-checked", 60), wrong = world.many("mark", 40);
  let agents = 1, mine = 10, back = 0, s;

  const counts = () => {
    const round = Math.max(WORK + mine, agents * mine);
    return { rate: 60 * agents / round * (back ? 0.75 : 1), idle: 1 - agents * mine / round, wait: round - WORK - mine };
  };
  /* The order of the desks: out on every second one and back on the others, so the next is never far. */
  const order = () => { const on = FILL.slice(0, agents).sort((a, b) => a - b); return [...on.filter((_, i) => i % 2 === 0), ...on.filter((_, i) => i % 2).reverse()]; };
  const clear = () => { s = { t: 0, looks: 0, queue: [], at: null, from: stand(6), to: stand(6), all: order().map((seat, k) => ({ seat, left: WORK * k / agents, back: false })), done: [] }; };

  function move(dt) {
    const min = dt / PACE; s.t += dt;
    for (const a of s.all) if (a.left > 0) { a.left -= min; if (a.left <= 0) { a.left = 0; s.queue.push(a); } }
    s.done = s.done.filter((d) => s.t - d.t < 60 * PACE);
    s.done.forEach((d, i) => { d.slot = Math.max(i, d.slot - dt * 3); });  // the others close up when the oldest leaves
    if (s.at) {
      s.at.t += dt;
      if (s.at.t < mine * PACE) return;
      const a = s.at.a; a.back = !!back && BACK.includes(s.looks % ROUND); s.looks++; a.left = WORK;
      if (!a.back) s.done.push({ t: s.t, slot: s.done.length, from: deskAt(a.seat) });
      s.from = s.to; s.at = null;
    }
    const a = s.queue.shift();
    if (a) { s.at = { a, t: 0 }; s.to = stand(a.seat); }
  }

  function show(dt) {
    boxes.begin(); sound.begin(); wrong.begin();
    const good = mine <= 6 ? sound : boxes;  // with evidence a change is light, without it brown
    for (const seat of seats) {
      const a = s.all.find((q) => q.seat === seat.i), on = +!!a; seat.size = world.still.matches || !dt ? on : seat.size + Math.sign(on - seat.size) * Math.min(Math.abs(on - seat.size), dt * 4);
      const waits = !!a && s.queue.includes(a), size = 1.5 * part(seat.size, 0, 1);
      seat.busy.visible = size > 0.01 && !waits; seat.waits.visible = size > 0.01 && waits;
      for (const o of [seat.busy, seat.waits]) o.scale.setScalar(Math.max(0.01, size));
      const works = a && a.left > 0 ? 1 : 0;
      seat.busy.act("interact-right", works); seat.busy.act("idle", 1 - works); seat.waits.act("idle", 1);
      if (!a) continue;
      const [x, , z] = deskAt(seat.i), grown = works ? 0.3 + 0.7 * (1 - a.left / WORK) : 1, looked = s.at?.a === a ? part(s.at.t, WALK, WALK + 0.3) * (1 - part(s.at.t, mine * PACE - 0.15, mine * PACE)) : 0;
      (a.back && works ? wrong : works ? boxes : good).add([x, 0.29 + looked * 0.16, z], seat.turn, 0.82 * grown);
    }
    for (const d of s.done) {
      const age = s.t - d.t, k = part(age, 0, FLY), low = Math.floor(d.slot), to = slotAt(low).map((v, i) => mix(v, slotAt(Math.ceil(d.slot))[i], d.slot - low)), leave = 1 - part(age, 60 * PACE - 0.4, 60 * PACE);
      good.add([mix(d.from[0], to[0], k), mix(0.3, to[1], k) + Math.sin(k * Math.PI) * 0.9, mix(d.from[2], to[2], k)], 0, mix(0.82, 0.6, k) * Math.max(0.01, leave));
    }
    boxes.end(); sound.end(); wrong.end();
    const way = s.at ? Math.min(WALK, mine * PACE * 0.45) : 1, k = s.at ? Math.min(1, s.at.t / way) : 1, dx = s.to[0] - s.from[0], dz = s.to[2] - s.from[2], far = Math.hypot(dx, dz);
    const walks = s.at && k < 1 && far > 0.05, e = part(k, 0, 1);
    you.position.set(mix(s.from[0], s.to[0], e), 0, mix(s.from[2], s.to[2], e));
    const face = walks ? Math.atan2(dx, dz) : s.at ? (() => { const [x, , z] = deskAt(s.at.a.seat); return Math.atan2(x - s.to[0], z - s.to[2]); })() : 0;
    const left = Math.atan2(Math.sin(face - you.rotation.y), Math.cos(face - you.rotation.y)); you.rotation.y += left * (dt ? Math.min(1, dt * 12) : 1);
    you.act("walk", walks ? 1 : 0); you.act("interact-right", s.at && !walks ? 1 : 0); you.act("idle", s.at ? 0 : 1);
    const c = counts();
    world.say("agents", `agents<br><small>${agents}</small>`, [0, 1.4, -2.75]);
    world.say("you", `you<br><small>${c.idle > 0.001 ? `idle ${Math.round(c.idle * (WORK + mine))} of ${WORK + mine} min` : "always busy"}</small>`, [0, 0, 1.35]);
    world.say("done", `done in an hour`, [0, 0, 3.75], "toy__below");
  }

  const text = () => back ? 4 : mine <= 6 ? 3 : agents === 1 ? 0 : counts().wait > 0 ? 2 : 1;
  const words = () => {
    const c = counts(); many.value = agents; look.value = mine; manyOut.textContent = agents; lookOut.textContent = `${mine} min`;
    look.setAttribute("aria-valuetext", `${mine} minutes`);
    rate.textContent = c.rate.toFixed(1).replace(/\.0$/, ""); idle.textContent = (WORK / mine + 1).toFixed(1).replace(/\.0$/, ""); wait.textContent = `${Math.round(c.wait)} min`; wait.classList.toggle("is-hot", c.wait > 0); world.wake();
  };
  const start = () => { clear(); for (let t = 0; t < 420 * PACE; t += 1 / 30) move(1 / 30); };
  const go = steps(root, (step) => { [agents, mine, back] = STEPS[step]; start(); words(); });
  const set = (a, m) => { agents = a; mine = m; start(); go(text(), true); words(); };
  many.oninput = () => set(+many.value, mine);
  look.oninput = () => set(agents, +look.value);
  const seatOf = (e) => { const t = world.under(e); return t ? +t.slice(4) : -1; };
  // A tap on a free desk adds an agent, on a taken one sends one away.
  world.canvas.addEventListener("click", (e) => { const i = seatOf(e); if (i < 0) return; const on = s.all.some((a) => a.seat === i); set(Math.max(1, Math.min(MOST, agents + (on ? -1 : 1))), mine); });
  world.canvas.addEventListener("pointermove", (e) => { world.canvas.style.cursor = seatOf(e) >= 0 ? "pointer" : ""; });
  go(0);
  const frame = (dt) => { if (dt) move(dt); for (const q of seats) { q.busy.live(dt); q.waits.live(dt); } you.live(dt); show(dt); };
  world.play(frame);
  root.toy = { world, state: () => ({ agents, mine, back, waiting: s.queue.length, done: s.done.length }), frame: (seconds = 1 / 60) => { for (let t = 0; t < seconds; t += 1 / 60) move(1 / 60); frame(1 / 60); world.draw(); } };
}
