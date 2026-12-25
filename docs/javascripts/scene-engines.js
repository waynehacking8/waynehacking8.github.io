/* The opening picture of the engines post: every engine is a gear, parked until a machine drives it. The reader picks a
   machine; it comes to the front and the engines that run on it line up against its drive gear. The ones built from
   Strata's code mesh into one train, so that turning Strata turns them all. */
import { steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const WIDE = 1.45, DEEP = .33;  // a gear's size on the floor and its height
const MESH = 1.34;  // between the axles of two meshed gears: one outer and one root radius
const HALF = Math.PI / 8, TOOTH = Math.PI / 4;  // the gear has eight teeth
const PACE = .9;
/* name and the machines the post names for it; a family gear also has its place in the meshed train */
const ENGINES = [
  ["Xolotl", "rtx50 rtx40 rtx30", [0, 0]], ["Strata", "mac rtx50 rtx40 rtx30 spark amd", [0, 1]], ["Basalt", "rtx50 spark", [1, 1]],
  ["Basalt-Ada", "rtx40", [2, 1]], ["Adamant", "rtx40", [2, 0]], ["Halocline", "rtx40", [1, 0]],
  ["NInfer", "rtx50 spark"], ["NInfer-all", "rtx50 rtx40 rtx30 gtx"], ["ds4", "mac spark"],
  ["MTPLX", "mac"], ["Splash", "mac"], ["Kapitsa", "mac"],
  ["Seppia", "rtx50 rtx40 rtx30"], ["llm.asm", "rtx30"], ["openset-llm", "cpu"],
  ["llama.cpp", "mac rtx50 rtx40 rtx30 gtx spark amd cpu server"], ["vLLM", "server"], ["SGLang", "server"],
];
const FAMILY = ENGINES.filter((e) => e[2]).map((e) => e[0]);
/* what a running engine still asks of the machine */
const NOTES = {
  mac: { ds4: "DeepSeek first", Splash: "M3 or newer" }, rtx50: { Xolotl: "lots of RAM", NInfer: "5090 only", Seppia: "24 GB card" },
  rtx40: { Xolotl: "lots of RAM", Halocline: "4090", Seppia: "4090" }, rtx30: { Xolotl: "lots of RAM" }, cpu: { "openset-llm": "Linux, WSL2" },
};
const SAID = { mac: "on a Mac", rtx50: "on RTX 50", rtx40: "on RTX 40", rtx30: "on a 3090", gtx: "on GTX 8 GB", spark: "on DGX Spark", amd: "on AMD", cpu: "with no GPU", server: "on a server" };
const PICKS = ["mac", null, "rtx40", "server"];
const WORDS = { mac: "Mac", rtx50: "RTX 50", rtx40: "RTX 40", rtx30: "RTX 3090", gtx: "GTX 8 GB", spark: "DGX Spark", amd: "AMD card", cpu: "No GPU", server: "GPU server" };
const SHAPE = { mac: "laptop", spark: "spark", server: "rack" };  // every other pick is a desktop computer
/* the parts of each machine: name, place, scale */
const BUILT = {
  laptop: [["laptop", [0, 0, 0]]],
  pc: [["screen", [.3, 0, -.45]], ["keys", [.3, 0, .55]], ["unit", [-.95, 0, -.1], [.3, 2.4, 1]]],
  spark: [["spark", [0, 0, 0], [.62, 1, .85]]],
  rack: [0, 1, 2].map((n) => ["unit", [0, n * .5, 0], [.92, 1, 1]]),
};
/* Where things stand. Parked gears fill rows at the back; the machine, its drive gear and the running block are in front. */
const layout = (small) => small
  ? { cols: 9, gap: [1.3, 1.12], back: -1.98, front: .95, machine: -3.9, drive: -2.2, family: 1.1 }
  : { cols: 9, gap: [1.6, 1.55], back: -2.65, front: 1, machine: -3.6, drive: -1.6, family: 1.75 };
export async function mount(root) {
  const picks = [...root.querySelectorAll("[data-pick]")];
  const out = Object.fromEntries(["said", "count", "list", "also"].map((n) => [n, root.querySelector(`[data-${n}]`)]));
  const box = root.querySelector(".toy");
  const narrow = () => box.clientWidth <= 600;
  const world = await stage(box, (wide) => wide > 600 ? { from: [0, 50], at: [0, 0, .15], wide: 14.8 } : { from: [0, 55], at: [0, 0, .2], wide: 13 },
    { cast: ["/assets/toys/engines.glb", "/assets/toys/engines-machines.glb"], reach: 8 });

  const gears = { off: world.many("cog-off", ENGINES.length), on: world.many("cog", ENGINES.length), hot: world.many("cog-hot", ENGINES.length) };
  const drive = world.put("cog-drive", [0, 0, 0], { scale: WIDE });
  const machines = Object.fromEntries(Object.entries(BUILT).map(([shape, parts]) => [shape, parts.map(([part, at, size = [1, 1, 1]]) => {
    const o = world.put(part, at); o.scale.set(...size); return { o, at, size };
  })]));
  const there = Object.fromEntries(Object.keys(BUILT).map((shape) => [shape, 0]));  // how much of each machine stands there

  let pick = PICKS[0], chosen = null, shape = "laptop", turned = 0, spin = 0;
  const kindOf = ([name, needs, train]) => !pick ? train ? "on" : "off"
    : !needs.split(" ").includes(pick) ? "off" : NOTES[pick]?.[name] ? "hot" : "on";
  /* Each gear's place: parked in its row, in the block of running ones, or in Strata's train. `col, row` count from the
     drive gear for a running gear and inside the train for a family one; they say which way it turns. */
  const targets = () => {
    const at = layout(narrow());
    let n = 0;
    return ENGINES.map(([, needs, train], i) => {
      if (!pick && train) return { p: [at.family + train[0] * MESH, 0, at.front + train[1] * MESH], cell: train };
      if (pick && needs.split(" ").includes(pick)) {
        const cell = [Math.floor(n / 2), n++ % 2];
        return { p: [at.drive + (cell[0] + 1) * MESH, 0, at.front + cell[1] * MESH], cell };
      }
      return { p: [(i % at.cols - (at.cols - 1) / 2) * at.gap[0], 0, at.back + Math.floor(i / at.cols) * at.gap[1]], cell: null };
    });
  };
  // Each gear keeps where it is, the way it is going, its turn and its speed.
  const state = targets().map(({ p, cell }, i) => ({ p: [...p], from: p, to: p, k: 1, wait: 0, cell, kind: kindOf(ENGINES[i]), turn: 0, speed: 0 }));
  const ease = (k) => k * k * (3 - 2 * k);

  function change() {
    let n = 0;
    targets().forEach(({ p, cell }, i) => {
      const s = state[i];
      s.cell = cell; s.kind = kindOf(ENGINES[i]);
      if (Math.hypot(p[0] - s.to[0], p[2] - s.to[2]) < .01) return;
      // one after another, so the eye can follow which ones move
      s.from = [...s.p]; s.to = p; s.k = 0; s.wait = n++ * .06;
    });
    if (pick) shape = SHAPE[pick] ?? "pc";
  }
  function move(dt) {
    const still = world.still.matches;
    // the old machine shrinks away before the new one grows in its place
    const gone = Object.keys(there).every((k) => k === shape || there[k] === 0);
    for (const k of Object.keys(there)) there[k] = still ? +(k === shape) : Math.max(0, Math.min(1, there[k] + (k !== shape ? -dt : gone ? dt : 0) / .25));
    spin += ((still || !pick ? 0 : PACE) - spin) * (1 - Math.exp(-dt * 6));
    turned += spin * dt;
    const lead = pick ? turned : state[1].turn;  // the drive gear leads; in the family it is Strata
    state.forEach((s, i) => {
      if (still) { s.p = [...s.to]; s.k = 1; s.wait = 0; }
      else if (s.wait > 0) s.wait -= dt;
      else if (s.k < 1) {
        s.k = Math.min(1, s.k + dt / .8);
        const k = ease(s.k);
        s.p = [s.from[0] + (s.to[0] - s.from[0]) * k, .8 * Math.sin(Math.PI * k), s.from[2] + (s.to[2] - s.from[2]) * k];
      }
      const meshed = s.cell && s.k >= 1;
      // Meshed neighbors turn against each other, half a tooth apart.
      const odd = s.cell && (s.cell[0] + s.cell[1] + 1) % 2;
      s.speed += ((still || !s.cell ? 0 : odd ? -PACE : PACE) - s.speed) * (1 - Math.exp(-dt * 6));
      s.turn += s.speed * dt;
      if (meshed && (pick || i !== 1)) {
        const off = (odd ? HALF - lead : lead) - s.turn;
        s.turn += (off - TOOTH * Math.round(off / TOOTH)) * (still ? 1 : 1 - Math.exp(-dt * 10));
      }
    });
  }

  const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
  function show() {
    for (const g of Object.values(gears)) g.begin();
    for (const s of state) gears[s.kind].add(s.p, s.turn, WIDE * (s.cell ? 1 : .8));
    for (const g of Object.values(gears)) g.end();
    const small = narrow(), at = layout(small);
    drive.position.set(at.drive, 0, at.front); drive.rotation.y = turned;
    for (const [k, parts] of Object.entries(machines)) for (const { o, at: part, size } of parts) {
      const grown = ease(there[k]);
      o.visible = grown > 0;
      o.position.set(at.machine + part[0] * grown, part[1] * grown, at.front + (small ? .64 : .76) + part[2] * grown); o.scale.set(size[0] * grown, size[1] * grown, size[2] * grown);
    }

    const lit = ENGINES.filter((e) => pick ? e[1].split(" ").includes(pick) : e[2]);
    put(out.said, pick ? SAID[pick] : "family");
    put(out.count, pick ? `${lit.length} of ${ENGINES.length}` : "Strata's");
    put(out.list, (pick ? lit.map(([name]) => name) : ["Strata", ...FAMILY.filter((name) => name !== "Strata")]).map((name) => NOTES[pick]?.[name] ? `${name} (${NOTES[pick][name]})` : name).join(", "));
    put(out.also, pick === "rtx30" ? "Adamant: port planned." : "");

    const name = (key, words, under, at, kind) => world.say(key, words && `${words}<br><small>${under}</small>`, at, kind);
    name("machine", pick ? WORDS[pick] : "", `${lit.length} of ${ENGINES.length} run`, [at.machine, 0, at.front + MESH + (small ? .66 : .75)], "toy__below");
    name("parked", pick ? "parked" : "others", `${ENGINES.length - lit.length} engines`, [0, DEEP, at.back - (small ? .8 : .95)]);
    name("family", pick ? "" : "Strata family", `${FAMILY.length} engines`, [at.family + MESH, DEEP, at.front + MESH + .98], "toy__below");
    world.say("strata", !pick && chosen === null ? "Strata" : "", [(at.drive + at.family) / 2, DEEP, at.front + MESH + .2]);
    // a front gear is named under itself, any other over itself, so the name lands on the floor between the rows
    const one = chosen === null ? null : state[chosen], low = one?.cell?.[1] === 1;
    world.say("chosen", one ? ENGINES[chosen][0] : "", one ? [one.p[0], DEEP, one.p[2] + (low ? .78 : one.cell ? -.7 : -.62)] : [0, 0, 0], low ? "toy__below" : "");
  }

  const paint = () => { picks.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.pick === pick))); change(); world.wake(); };
  const go = steps(root, (i) => { pick = PICKS[i]; chosen = null; paint(); });
  picks.forEach((b) => { b.onclick = () => { const to = b.dataset.pick; go(to === "server" ? 3 : 2, true); pick = to; paint(); }; });

  // A gear tells its name: point at it, tap it, or walk along them with the arrow keys.
  const under = (e) => {
    const p = world.world(e, { y: DEEP });
    const i = p ? state.findIndex((s) => Math.hypot(s.p[0] - p[0], s.p[2] - p[2]) < .7) : -1;
    return i < 0 ? null : i;
  };
  const about = box.getAttribute("aria-label");
  const say = (i) => { if (i === chosen) return; chosen = i; box.setAttribute("aria-label", i === null ? about : `${ENGINES[i][0]}. ${about}`); world.wake(); };
  world.canvas.addEventListener("click", (e) => say(under(e)));
  world.canvas.addEventListener("pointermove", (e) => {
    const i = under(e);
    world.canvas.style.cursor = i === null ? "" : "pointer";
    if (e.pointerType === "mouse") say(i);
  });
  world.canvas.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") say(null); });
  box.addEventListener("keydown", (e) => {
    const by = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!by && e.key !== "Escape") return;
    e.preventDefault(); e.stopPropagation();
    say(by ? (chosen === null ? by > 0 ? 0 : ENGINES.length - 1 : (chosen + by + ENGINES.length) % ENGINES.length) : null);
  });
  new ResizeObserver(() => { change(); world.wake(); }).observe(box);

  go(0);
  const frame = (dt) => { move(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ pick, chosen }), frame: (seconds = 1 / 60) => { for (let s = 0; s < seconds; s += 1 / 60) move(1 / 60); show(); world.draw(); } };
}
