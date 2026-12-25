/* The opening picture of the RAG post: the 200 answers of the run lie before the reader, rust if made up and gold if
   sound. Each gate is a judge with a switch; what it blocks first hops back onto its own pile.
   One letter for each answer of the public run: bit 1 is "made up", the next five say which gate blocks it.
   From eval/report_squad_rows.json in github.com/waynehacking8/nim-agent-blueprint (unguarded answers). */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const ROWS = "AhA_JAB5A9ABgAgAfDAJxgBB9owABoQAIoAABBAKAIJ9FAl2BBRxlBAzAAAAgA_BtBJAERIBxAB3xvtAgkAAAAvR3IFABnABIAAkAhE_AB-_3BBoAIm3_AIbAAB32BBA43AJAAlNJAJlkAAA_g1E7lgAAA3gkA_A_ItJ2pRB4BgAA_AB9IBJkBxBABm3AAh5FAAAAg4_";
const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
const GATES = ["same family", "other family", "MiniCheck", "same, thinking", "other, thinking"];
const STEPS = [[], [0], [0, 1], [0, 1, 2], [0, 1, 2, 3, 4]];
const JUDGES = ["judge", "judge-other", "judge", "judge", "judge-other"], SIZE = [1.85, 1.85, 1, 1.85, 1.85];
const X = [-3.4, -1.7, 0, 1.7, 3.4], BACK = -1.7, PILE = -.5, BOX = .32, PITCH = .21;
const COLUMNS = 20, ROWS_DEEP = 10, GRID = -1.8, FRONT = .55, HOP = .7;

export async function mount(root) {
  const choose = [...root.querySelectorAll("button[data-gate]")], through = root.querySelector("[data-through]"), stopped = root.querySelector("[data-stopped]");
  // Five judges over two hundred answers need more height than the usual canvas gives.
  const phone = matchMedia("(max-width: 759px)"), low = () => { const { style } = root.querySelector(".toy"); style.height = phone.matches ? "min(86vw, 37svh)" : ""; style.aspectRatio = phone.matches ? "" : "16 / 9.4"; };
  phone.addEventListener("change", low); low();
  // Five switches in one row, so the figure still fits one screen.
  for (const b of choose) Object.assign(b.style, { flex: "1 1 0", padding: "0 .2rem" });
  const world = await stage(root.querySelector(".toy"), () => (phone.matches ? { from: [0, 46], at: [.05, 1, .1], wide: 9 } : { from: [0, 37], at: [.05, .55, .1], wide: 9.4 }),
    { cast: ["/assets/toys/rag.glb", "/assets/toys/rag-people.glb"], reach: 7 });
  const judges = X.map((x, g) => world.actor(JUDGES[g], [x - .2, 0, BACK], { scale: SIZE[g], tap: `g${g}` }));
  const levers = X.map((x, g) => world.put("lever", [x + .55, 0, BACK + .35], { scale: 1.3, tap: `g${g}` }));
  const reader = world.actor("reader", [1.15, 0, 2], { scale: 1.8 });
  // The run lists the answerable questions first; a stride of 73 mixes them.
  // The loader numbers bones that share a name across the cast.
  const bone = (part) => { let found; reader.traverse((o) => { if (!found && new RegExp(`^${part}(_\\d+)?$`).test(o.name)) found = o; }); return found; };
  const head = bone("head"), arms = [bone("arm-left"), bone("arm-right")];
  const posed = [head, ...arms].map((part) => [part, part.quaternion.clone()]);
  const all = Array.from(ROWS, (_, i) => LETTERS.indexOf(ROWS[i * 73 % ROWS.length])).map((bits, i) => ({ i, wrong: bits & 1, blocks: bits >> 1 }));
  const byKind = (a, b) => b.wrong - a.wrong || a.i - b.i;
  // Every answer keeps its own place before the reader, the made-up ones together on the left.
  [...all].sort(byKind).forEach((d, k) => { d.home = [GRID + (Math.floor(k / ROWS_DEEP) - (COLUMNS - 1) / 2) * PITCH, 0, FRONT + (k % ROWS_DEEP) * PITCH]; });
  for (const d of all) Object.assign(d, { at: d.home, from: d.home, to: d.home, age: HOP, stop: -1 });
  const meshes = [world.many("sound", 104), world.many("wrong", 96)];

  const on = new Set();
  let step = 0, clock = 0;
  const lean = X.map(() => 0);

  function aim() {
    for (const d of all) d.stop = GATES.findIndex((_, g) => on.has(g) && d.blocks >> g & 1);
    const filled = [0, 0, 0, 0, 0];
    for (const d of [...all].sort(byKind)) {
      let to = d.home;
      if (d.stop >= 0) { const k = filled[d.stop]++; to = [X[d.stop] + (k % 7 - 3) * PITCH, Math.floor(k / 28) * .18, PILE + (Math.floor(k / 7) % 4) * PITCH]; }
      if (to.some((v, a) => Math.abs(v - d.to[a]) > 1e-4)) Object.assign(d, { from: d.at, to, age: -(d.i * 37 % 100) / 125 });
    }
  }
  function move(dt) {
    clock += dt;
    for (const d of all) {
      d.age = Math.min(HOP, d.age + dt);
      const t = d.age / HOP, early = part(t, 0, .7), late = part(t, .3, 1), home = d.to === d.home;
      // Back first and sideways after (the reverse on the way home), so no box crosses the reader's head.
      d.at = [mix(d.from[0], d.to[0], home ? early : late), mix(d.from[1], d.to[1], part(t, 0, 1)) + Math.sin(part(t, 0, 1) * Math.PI) * .25, mix(d.from[2], d.to[2], home ? late : early)];
    }
    lean.forEach((v, g) => { lean[g] = v + Math.sign(on.has(g) - v) * Math.min(Math.abs(on.has(g) - v), dt * 3); });
  }
  function settle() { for (const d of all) { d.age = HOP; d.at = d.to; } lean.forEach((_, g) => { lean[g] = +on.has(g); }); }

  function show() {
    for (const m of meshes) m.begin();
    for (const d of all) meshes[d.wrong].add(d.at, 0, BOX);
    for (const m of meshes) m.end();
    const sums = [...GATES.map(() => [0, 0]), [0, 0]], busy = GATES.map(() => false);
    for (const d of all) {
      if (d.age >= HOP) sums[d.stop < 0 ? 5 : d.stop][d.wrong ? 0 : 1]++;
      else if (d.stop >= 0 && d.age > 0) busy[d.stop] = true;
    }
    judges.forEach((o, g) => {
      levers[g].joint("handle").rotation.z = mix(-.6, .6, lean[g]);
      o.act("interact-right", +busy[g]); o.act("idle", +!busy[g]);
      world.say(`gate${g}`, `${GATES[g].replace(" ", "<br>").replace("MiniCheck", "Mini<br>Check")}<br><small>${on.has(g) ? `stops ${sums[g][0] + sums[g][1]}` : "off"}</small>`, [X[g], 1.75, BACK]);
    });
    reader.act("idle", 1); reader.act("emote-yes", 0); reader.act("emote-no", 0);
    world.say("reader", `reader gets<br><small>${sums[5][0]} made up<br>${sums[5][1]} sound</small>`, [3, 0, 2.2]);
    through.textContent = `${sums[5][0]} of 96`; stopped.textContent = `${104 - sums[5][1]} of 104`;
  }

  function words() {
    choose.forEach((b, g) => b.setAttribute("aria-pressed", on.has(g)));
    aim();
    if (world.still.matches) settle();
    world.wake();
  }
  const go = steps(root, (to) => { step = to; on.clear(); STEPS[to].forEach((g) => on.add(g)); words(); });
  const flip = (g) => {
    if (!on.delete(g)) on.add(g);
    const same = STEPS.findIndex((s) => s.length === on.size && s.every((i) => on.has(i)));
    if (same >= 0) { step = same; go(same, true); }
    words();
  };
  choose.forEach((b, g) => { b.onclick = () => flip(g); });
  const { canvas } = world, under = (e) => { const tap = world.under(e); return tap ? +tap.slice(1) : -1; };
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = under(e) >= 0 ? "pointer" : ""; });
  canvas.addEventListener("click", (e) => { const g = under(e); if (g >= 0) flip(g); });

  go(0);
  const frame = (dt) => { if (dt) move(dt); judges.forEach((o) => o.live(dt));
    // The camera looks down on her: she lifts her face to it and lets her arms hang. The clip only writes
    // a bone when its value changes, so last frame's turn is taken back first.
    posed.forEach(([part, rest]) => part.quaternion.copy(rest));
    reader.live(dt);
    posed.forEach(([part, rest]) => rest.copy(part.quaternion));
    head.rotateX(-.6); arms.forEach((arm, i) => arm.rotateZ(i ? .8 : -.8));
    show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ on: [...on], step, clock }), frame: (seconds = 1 / 60) => { for (let s = 0; s < seconds; s += 1 / 60) move(1 / 60); frame(1 / 60); world.draw(); } };
}
