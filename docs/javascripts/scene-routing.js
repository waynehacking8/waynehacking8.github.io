/* The picture in section 8.2 of the discover and design chapter: an accounting desk and a cabinet for the approved. The
   receipts a person has to read lie on the desk, the rest move to the cabinet, past the two checks, where nobody
   reads them. Each check is done by a person until it is handed to code or to a model. The row of coins is the miss
   rate the model may have, with a share sent to a second reader: the cost line of section 8.2. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

// Of 100 receipts, about 13 are flagged at the prototype's rates and about 7 by people today (section 3.3).
const N = 100, FLAGGED = 13, TODAY = 3, MOST = 60;  // TODAY: percent of needed audits people miss
const STEPS = [[0, false], [0, true], [30, true], [60, true]];  // unsure in %, both checks handed over
// The share of needed audits the model may miss before the new system costs more than today's, or less than 0.
const limit = (q) => ((280000 - 3000 - 200000 * q) / 1e6 - 1.9 / 12) / 1.4;

const EACH = 5, SLIPS = N / EACH, COINS = 9, TOP = 0.55, SHEET = 0.06;  // one slip on the desk or cabinet is 5 receipts
const DESK = [-2.6, 0, 0.1], CABINET = [2.75, 0, 0.1], VIA = [0.3, 0.95, 0.75];  // VIA: in front of the checks
// Fanned piles, so that every sheet shows its first line: five to a pile on the desk, two piles on the cabinet. The
// cabinet fills from the last slip down, so a slip that comes back is always the top one.
const onDesk = (i, column = Math.floor(i / 5), row = i % 5) => [DESK[0] - 1.17 + column * 0.78, TOP + row * SHEET, DESK[2] - 0.28 + row * 0.14];
const onCabinet = (i) => { const m = SLIPS - 1 - i; return [CABINET[0] - 0.42 + (m % 2) * 0.84, TOP + Math.floor(m / 2) * SHEET, CABINET[2] - 0.3 + Math.floor(m / 2) * 0.07]; };
const LINES = [-0.34, -0.19, -0.04];
// A person who hands a check over walks round behind to the desk and stays there, full size. `way` is that walk. The
// machine comes in from behind, out of the picture.
const CHECKS = [
  { key: "rules", at: [-0.35, 0, -0.55], machine: "code", scale: 1.5, way: [[-0.35, -1.45], [DESK[0] + 1.1, -1.25]] },
  { key: "travel", at: [1, 0, -0.55], machine: "robot", scale: 1.5, way: [[1, -2.1], [DESK[0] - 1.1, -2.1], [DESK[0] - 1.1, -1.25]] },
];
const BACK = -8;  // as far behind as is out of the picture
/* Where `k` of the way along a path of [x, z] points is, and which way it heads there. */
function along(points, k) {
  const legs = points.slice(1).map((b, i) => Math.hypot(b[0] - points[i][0], b[1] - points[i][1]));
  let left = k * legs.reduce((a, b) => a + b, 0), i = 0;
  while (i < legs.length - 1 && left > legs[i]) left -= legs[i++];
  const [a, b] = [points[i], points[i + 1]], t = Math.min(1, left / legs[i]);
  return { x: mix(a[0], b[0], t), z: mix(a[1], b[1], t), heading: Math.atan2(b[0] - a[0], b[1] - a[1]) };
}

export async function mount(root) {
  const slider = root.querySelector("input"), out = root.querySelector("[data-unsure]"), buttons = [...root.querySelectorAll("button[data-check]")];
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [7, 36], at: [0, 0.95, 0.3], wide: 9.4 } : { from: [4, 46], at: [0, 0.9, 0.3], wide: 8.9 },
    { cast: ["/assets/toys/routing.glb", "/assets/toys/routing-desk.glb", "/assets/toys/routing-people.glb", "/assets/toys/robot.glb"], reach: 7 });
  world.put("desk", DESK); world.put("cabinet", CABINET);
  const coins = Array.from({ length: COINS }, (_, i) => world.put("coin", [-0.4 + i * 0.36, 0, 1.55], { scale: 1.25 }));
  const lever = world.put("lever", [3.5, 0, 1.45], { scale: 1.9, tap: "lever" });
  const people = CHECKS.map((c, i) => world.actor(i ? "clerk-travel" : "clerk-rules", c.at, { scale: 1.6, tap: c.key }));
  const machines = CHECKS.map((c) => c.machine === "robot" ? world.actor("robot", c.at, { scale: c.scale, tap: c.key }) : world.put(c.machine, c.at, { turn: Math.PI + 0.2, scale: c.scale, tap: c.key }));
  const accountant = world.actor("accountant", [DESK[0], 0, -1.1], { scale: 2 });
  const sheets = Object.fromEntries(["slip", "slip-ok", "slip-audit", "slip-unsure"].map((kind) => [kind, world.many(kind, SLIPS)]));
  const lines = LINES.map(() => world.many("ink", SLIPS));

  let unsure = 0, handed = [false, false], held = null, busy = 0;
  const hand = [0, 0];  // 0: the person does the check, 1: the machine does
  const both = () => handed[0] && handed[1];
  const miss = () => both() ? Math.max(0, limit(unsure / 100) * 100) : TODAY;
  let shown = miss();

  // How many receipts people handle, and how many slips on the desk stand for them.
  const handled = () => both() ? FLAGGED + unsure : N;
  const stays = () => Math.round(handled() / EACH);
  const kindOf = (i) => !both() ? "slip" : i >= stays() ? "slip-ok" : i < red ? "slip-audit" : "slip-unsure";
  const red = Math.round(FLAGGED / EACH);
  // Once both checks are handed over, the flagged have a pile of their own, beside the ones the model is unsure of.
  const deskOf = (i) => !both() ? onDesk(i) : i < red ? onDesk(i, 0, i) : onDesk(i, 1 + Math.floor((i - red) / 5), (i - red) % 5);
  const placeOf = (i) => i < stays() ? deskOf(i) : onCabinet(i);
  const slips = Array.from({ length: SLIPS }, (_, i) => ({ i, kind: kindOf(i), to: placeOf(i), from: placeOf(i), at: placeOf(i), k: 1, next: kindOf(i) }));

  /* Sends every slip whose place or state has changed, one after another: off the desk from the last, back from the first. */
  function sort() {
    const moved = slips.filter((s) => { const to = placeOf(s.i); return kindOf(s.i) !== s.next || to.some((v, a) => v !== s.to[a]); });
    if (moved.length && placeOf(moved.at(-1).i)[0] > 0) moved.reverse();
    moved.forEach((s, n) => { s.from = [...s.at]; s.to = placeOf(s.i); s.next = kindOf(s.i); s.k = -n * 0.14; });
  }
  function move(dt) {
    let flying = 0;
    for (const s of slips) {
      if (s.k >= 1) continue;
      s.k = Math.min(1, s.k + dt / 0.85); if (s.k <= 0) continue;
      const k = part(s.k, 0, 1), far = (s.to[0] > 0) !== (s.from[0] > 0);
      // A slip that changes sides passes the checks; one that stays only hops.
      s.at = s.from.map((v, a) => { const line = mix(v, s.to[a], k); return far ? line + 4 * k * (1 - k) * (VIA[a] - (s.from[a] + s.to[a]) / 2) : line + (a === 1 ? 0.2 * Math.sin(k * Math.PI) : 0); });
      if (s.k >= 0.5) s.kind = s.next;
      flying++;
    }
    busy = mix(busy, flying ? 1 : 0, 1 - Math.exp(-dt * 6));
    hand.forEach((v, i) => { hand[i] = v + Math.sign(+handed[i] - v) * Math.min(Math.abs(+handed[i] - v), dt / 2.6); });
    const goal = miss(); shown = Math.abs(goal - shown) < 0.02 ? goal : mix(shown, goal, 1 - Math.exp(-dt * 5));
  }
  const settle = () => {
    for (const s of slips) { s.to = placeOf(s.i); s.at = [...s.to]; s.from = [...s.to]; s.kind = s.next = kindOf(s.i); s.k = 1; }
    hand.forEach((_, i) => { hand[i] = +handed[i]; }); shown = miss(); busy = 0;
  };

  function show() {
    for (const p of [...Object.values(sheets), ...lines]) p.begin();
    for (const s of slips) {
      sheets[s.kind].add(s.at);
      // The third line is short, as at the foot of a receipt.
      lines.forEach((p, n) => p.add([s.at[0] - (n === 2 ? 0.1 : 0), s.at[1] + 0.04, s.at[2] + LINES[n]], 0, n === 2 ? 0.6 : 1));
    }
    for (const p of [...Object.values(sheets), ...lines]) p.end();
    CHECKS.forEach((c, i) => {
      const k = hand[i], who = people[i], it = machines[i], way = [[c.at[0], c.at[2]], ...c.way];
      const gone = part(k, 0, 0.75), here = part(k, 0.55, 1), walking = k > 0 && k < 0.75;
      const at = along(way, gone);
      who.position.set(at.x, 0, at.z);
      // Walking, the person looks the way they go, which turns round on the way back. Standing, at the reader.
      const heading = at.heading + (handed[i] ? 0 : Math.PI), turn = walking ? Math.min(1, 8 * Math.min(k, 0.75 - k)) : 0;
      who.rotation.y = Math.atan2(Math.sin(heading), Math.cos(heading)) * turn;
      who.act("walk", walking ? 1 : 0); who.act("idle", walking ? 0 : 0.5); who.act("interact-right", walking ? 0 : 0.5);
      it.visible = k > 0.55; it.position.set(c.at[0], 0, mix(BACK, c.at[2], here));
      if (it.act) { it.act("idle", 1 - busy); it.act("interact-right", busy); }
    });
    accountant.act("idle", 1 - busy); accountant.act("interact-right", busy);
    coins.forEach((o, i) => {
      const a = Math.min(1, Math.max(0, shown - i));
      o.visible = a > 0.02; o.scale.setScalar(1.25 * (a < 0.2 ? 2.6 * a : 0.4 + 0.6 * a));  // the last coin is as large as its share
    });
    lever.joint("handle").rotation.z = mix(0.6, -0.6, unsure / MOST);
    name();
  }

  function name() {
    const room = limit(unsure / 100), share = !both() ? `${TODAY}%` : room > 0 ? `may be ${(100 * room).toFixed(1)}%` : "none pays";
    world.say("desk", `accounting<br><small>${handled()} of ${N}</small>`, [DESK[0], 2.3, -1.1]);  // clear of the heads that join the desk
    world.say("done", handled() < N ? `approved<br><small>${N - handled()} unread</small>` : "", [CABINET[0], 1.35, CABINET[2] - 0.3]);
    // The two checks are named at one height on the screen, clear of the taller screen.
    const level = world.spot([CHECKS[0].at[0], 2, CHECKS[0].at[2]])[1];
    CHECKS.forEach((c, i) => {
      const low = world.spot([c.at[0], 2, c.at[2]])[1], high = world.spot([c.at[0], 3, c.at[2]])[1];
      world.say(c.key, `${i ? "travel" : "rules"}<br><small>${handed[i] ? (i ? "model" : "code") : "person"}</small>`, [c.at[0], 2 + (low - level) / (low - high), c.at[2]]);
    });
    world.say("coins", `missed audits<br><small>${share}</small>`, [-0.4 + (COINS - 1) * 0.18, 0, 1.8], "toy__hot toy__below");
    world.say("lever", `unsure<br><small>${unsure}%</small>`, [3.5, 0, 1.8], "toy__below");
  }

  const words = () => {
    slider.value = unsure; out.textContent = `${unsure}%`; slider.setAttribute("aria-valuetext", out.textContent);
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", handed[i]));
    if (world.still.matches) settle(); else sort();
    world.wake();
  };
  const go = steps(root, (step) => { [unsure] = STEPS[step]; handed = [STEPS[step][1], STEPS[step][1]]; words(); });
  // The text follows what the reader has set.
  const follow = () => go(!both() ? 0 : unsure >= MOST ? 3 : unsure ? 2 : 1, true);
  // A share of unsure receipts needs a model that says so: moving it hands both checks over.
  const share = (q) => { unsure = Math.min(MOST, Math.max(0, Math.round(q))); handed = [true, true]; follow(); words(); };
  const give = (i) => { handed[i] = !handed[i]; follow(); words(); };
  slider.oninput = () => share(+slider.value);
  buttons.forEach((button, i) => { button.onclick = () => give(i); });

  const { canvas } = world;
  canvas.addEventListener("pointerdown", (e) => {
    if (world.under(e) !== "lever") return;
    const p = world.world(e, { y: 0.5 }); if (!p) return;
    held = { x: p[0], q: unsure }; canvas.setPointerCapture(e.pointerId); e.preventDefault();
  });
  canvas.addEventListener("pointermove", (e) => {
    const what = world.under(e);
    canvas.style.cursor = held ? "grabbing" : what === "lever" ? "grab" : what ? "pointer" : "";
    if (held) { const p = world.world(e, { y: 0.5 }); if (p && Math.abs(p[0] - held.x) > 0.02) share(held.q + (p[0] - held.x) * 45); }
  });
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { held = null; });
  canvas.addEventListener("touchstart", (e) => { if (world.under(e.touches[0]) === "lever") { e.preventDefault(); e.stopPropagation(); } }, { passive: false });
  canvas.addEventListener("click", (e) => { const i = CHECKS.findIndex((c) => c.key === world.under(e)); if (i >= 0) give(i); });

  go(0); settle();
  const run = (seconds) => { for (let t = 0; t < seconds; t += 1 / 60) move(1 / 60); };
  const frame = (dt) => {
    if (dt) move(dt);
    for (const o of [...people, accountant, machines[1]]) o.live(dt);
    show();
  };
  world.play(frame);
  root.toy = { world, state: () => ({ unsure, handed, slips, miss: shown }), frame: (seconds = 1 / 60) => { run(seconds); frame(1 / 60); world.draw(); } };
}
