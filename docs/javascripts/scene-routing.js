/* The opening picture of the discover and design chapter: 100 receipts on an office floor. The ones a person has to
   read stand in stacks of ten beside the accountant, the rest lie on the mat where nobody reads them. Each of the two
   checks is done by a person until it is handed to code or to a model. The row of coins is the miss rate the model may
   have, with a share sent to a second reader: the cost line of section 8.2. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

// Of 100 receipts, about 13 are flagged at the prototype's rates and about 7 by people today (section 3.3).
const N = 100, FLAGGED = 13, TODAY = 3, MOST = 60;  // TODAY: percent of needed audits people miss
const STEPS = [[0, false], [0, true], [30, true], [60, true]];  // unsure in %, both checks handed over
// The share of needed audits the model may miss before the new system costs more than today's, or less than 0.
const limit = (q) => ((280000 - 3000 - 200000 * q) / 1e6 - 1.9 / 12) / 1.4;

const PAD = 0.5, HIGH = 0.087, COINS = 9;
// Where a slip lies on the mat, and where it stands in the stacks: the flagged in the first column, the unsure beside it.
const mat = (i) => [-1.2 + (i % 10) * 0.29, 0.01, -1.5 + Math.floor(i / 10) * 0.29];
const stack = (i) => {
  const s = Math.floor(i / 10), col = s < 2 ? 0 : 1 + Math.floor((s - 2) / 2), row = s % 2;
  return [col ? 2.55 + (col - 1) * 0.34 : 2.1, 0.01 + (i % 10) * HIGH, -0.45 + row * 0.6];
};
// The unsure are numbered after the flagged, and their stacks start a column of their own.
const spot = (i) => stack(i < FLAGGED ? i : 20 + i - FLAGGED);
const CHECKS = [
  { key: "rules", name: "Rules?", by: "code", at: [-3.8, 0, -0.1], out: [-8.4, -0.1], machine: "code", scale: 1.5 },
  { key: "travel", name: "Travel?", by: "model", at: [-2.35, 0, 0.55], out: [-8, 3], machine: "robot", scale: 1.5 },
];

export async function mount(root) {
  const slider = root.querySelector("input"), out = root.querySelector("[data-unsure]"), buttons = [...root.querySelectorAll("button[data-check]")];
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [8, 38], at: [0.15, 0.3, 0.25], wide: 10.3 } : { from: [6, 50], at: [0.1, 0.2, 0.3], wide: 9.9 },
    { cast: ["/assets/toys/routing.glb", "/assets/toys/routing-people.glb", "/assets/toys/robot.glb"], reach: 7 });
  const approved = world.put("mat", [0.1, 0.004, -0.2]), read = world.put("mat", [2.85, 0.004, -0.1]);
  approved.scale.set(3.15, 1, 3.15); read.scale.set(2.2, 1, 1.6);
  const coins = Array.from({ length: COINS }, (_, i) => world.put("coin", [-1.1 + i * 0.3, 0, 1.75], { scale: 0.9 }));
  const lever = world.put("lever", [3.15, 0, 1.55], { scale: 1.6, tap: "lever" });
  const people = CHECKS.map((c, i) => world.actor(i ? "clerk-travel" : "clerk-rules", c.at, { scale: 1.6, tap: c.key }));
  const machines = CHECKS.map((c) => c.machine === "robot" ? world.actor("robot", c.at, { scale: c.scale, tap: c.key }) : world.put(c.machine, c.at, { turn: Math.PI + 0.2, scale: c.scale, tap: c.key }));
  const accountant = world.actor("accountant", [4.35, 0, 0], { turn: -0.75, scale: 1.7 });

  // On a small canvas the labels are large beside the figures, so they stand further apart there.
  const narrow = () => world.canvas.clientWidth < 700;
  let unsure = 0, handed = [false, false], held = null, busy = 0;
  const hand = [0, 0];  // 0: the person does the check, 1: the machine does
  const both = () => handed[0] && handed[1];
  const miss = () => both() ? Math.max(0, limit(unsure / 100) * 100) : TODAY;
  let shown = miss();

  /* All the slips of one color in two draws: a pad is a base with a cap, and many() draws one mesh. */
  const pads = Object.fromEntries(["slip", "slip-ok", "slip-audit", "slip-unsure"].map((kind) => {
    const one = world.put(kind); world.scene.remove(one);
    const cap = one.children[0].children[0]; cap.updateMatrix();
    const base = world.many(kind, N), top = world.many(kind, N), m = one.matrix.clone();
    top.mesh.geometry = cap.geometry; top.mesh.material = cap.material;
    const end = () => {
      base.end();
      for (let i = 0; i < base.mesh.count; i++) { base.mesh.getMatrixAt(i, m); top.mesh.setMatrixAt(i, m.multiply(cap.matrix)); }
      top.mesh.count = base.mesh.count; top.mesh.instanceMatrix.needsUpdate = true;
    };
    return [kind, { begin: base.begin, add: base.add, end }];
  }));

  // Each slip: where it is and where it goes, and its color now and on arrival.
  const kindOf = (i) => !both() ? "slip" : i < FLAGGED ? "slip-audit" : i < FLAGGED + unsure ? "slip-unsure" : "slip-ok";
  const placeOf = (i) => !both() ? stack(i) : i < FLAGGED + unsure ? spot(i) : mat(i);
  const slips = Array.from({ length: N }, (_, i) => ({ i, kind: kindOf(i), to: placeOf(i), from: placeOf(i), at: placeOf(i), k: 1, next: kindOf(i) }));

  /* Sends every slip whose place or state has changed, the top of a stack first and the bottom of a new one first. */
  function sort() {
    const moved = slips.filter((s) => { const to = placeOf(s.i), kind = kindOf(s.i); return kind !== s.next || to.some((v, a) => v !== s.to[a]); });
    moved.sort((a, b) => b.at[1] - a.at[1] || placeOf(a.i)[1] - placeOf(b.i)[1]);
    moved.forEach((s, n) => {
      s.from = [...s.at]; s.to = placeOf(s.i); s.next = kindOf(s.i); s.turns = s.next !== s.kind;
      s.k = -n * Math.min(0.012, 0.8 / moved.length) / 0.7;
    });
  }
  function move(dt) {
    let flying = 0;
    for (const s of slips) {
      if (s.k >= 1) continue;
      s.k = Math.min(1, s.k + dt / 0.75); if (s.k <= 0) continue;
      const k = part(s.k, 0, 1), far = Math.hypot(s.to[0] - s.from[0], s.to[2] - s.from[2]), high = 0.25 + Math.min(0.35, far * 0.1);
      s.at = s.from.map((v, a) => mix(v, s.to[a], k) + (a === 1 ? high * Math.sin(k * Math.PI) : 0));
      if (s.k >= 0.5) s.kind = s.next;
      flying++;
    }
    busy = mix(busy, flying ? 1 : 0, 1 - Math.exp(-dt * 6));
    hand.forEach((v, i) => { hand[i] = v + Math.sign(+handed[i] - v) * Math.min(Math.abs(+handed[i] - v), dt / 1.5); });
    const goal = miss(); shown = Math.abs(goal - shown) < 0.02 ? goal : mix(shown, goal, 1 - Math.exp(-dt * 5));
  }
  const settle = () => {
    for (const s of slips) { s.to = placeOf(s.i); s.at = [...s.to]; s.from = [...s.to]; s.kind = s.next = kindOf(s.i); s.k = 1; }
    hand.forEach((_, i) => { hand[i] = +handed[i]; }); shown = miss(); busy = 0;
  };

  function show() {
    let people_ = 0, left = 0;
    for (const p of Object.values(pads)) p.begin();
    for (const s of slips) {
      // Turned over in the air: the new color comes round while the pad stands on its edge.
      const tip = s.turns && s.k > 0 && s.k < 1 ? Math.PI * (part(s.k, 0, 1) - (s.k < 0.5 ? 0 : 1)) : 0;
      pads[s.kind].add(s.at, 0, PAD, tip);
      if (s.at[0] > 1.75) people_++; else left++;
    }
    for (const p of Object.values(pads)) p.end();
    CHECKS.forEach((c, i) => {
      const k = hand[i], gone = part(k, 0, 0.65), up = part(k, 0.6, 1), who = people[i], it = machines[i];
      // The person walks off the left edge, then the machine grows at the same place.
      who.position.set(mix(c.at[0], c.out[0], gone), 0, mix(c.at[2], c.out[1], gone)); who.visible = k < 0.64;
      who.rotation.y = Math.atan2(c.out[0] - c.at[0], c.out[1] - c.at[2]) * part(k, 0, 0.12);
      const walk = part(k, 0, 0.1); who.act("walk", walk); who.act("idle", (1 - walk) * 0.5); who.act("interact-right", (1 - walk) * 0.5);
      it.visible = up > 0.01; it.scale.setScalar(c.scale * up);
      if (it.act) { it.act("idle", 1 - busy); it.act("interact-right", busy); }
      world.say(c.key, `${c.name}<br><small>by ${handed[i] ? c.by : "a person"}</small>`, [c.at[0], 0, c.at[2] + (narrow() ? [0.35, 0.95][i] : 0.5)], "toy__below");
    });
    accountant.act("idle", 1 - busy); accountant.act("interact-right", busy);
    coins.forEach((o, i) => {
      const a = Math.min(1, Math.max(0, shown - i));
      o.visible = a > 0.02; o.scale.setScalar(0.9 * (a < 0.2 ? 2.6 * a : 0.4 + 0.6 * a));  // the last coin is as large as its share
    });
    lever.joint("handle").rotation.z = mix(0.6, -0.6, unsure / MOST);
    const second = both() ? unsure : 0, flagged = both() ? FLAGGED : 0;
    world.say("people", `People handle ${people_} of ${N}<br><small>${!both() ? (handed[0] || handed[1] ? "one check still needs a person" : "today: every receipt") : `${flagged} to audit${second ? `, ${second} unsure` : ""}`}</small>`, narrow() ? [2.75, 1.7, -0.45] : [2.55, 1.35, -0.45], "toy__hot");
    world.say("approved", `${left} approved<br><small>nobody reads them</small>`, [narrow() ? -1.2 : -0.05, 0.1, -1.75]);
    const verdict = !both() ? `people miss ${TODAY}% today` : limit(unsure / 100) > 0 ? `model may miss ${(100 * limit(unsure / 100)).toFixed(1)}%` : "No miss rate pays";
    world.say("miss", `${verdict}<br><small>of the needed audits</small>`, [0.1, 0, narrow() ? 2.45 : 2], `toy__below${both() && limit(unsure / 100) <= 0 ? " toy__late" : ""}`);
    world.say("lever", `unsure ${unsure}%<br><small>drag the lever</small>`, [3.15, 0, 1.95], "toy__below");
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
