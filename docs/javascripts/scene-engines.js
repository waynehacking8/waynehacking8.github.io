/* The opening picture of the engines post: every engine is a gear on the floor. The ones built from Strata's code slide
   together and mesh, so that turning Strata turns them all. The reader picks a machine and its engines turn. */
import { steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const WIDE = 1.45, DEEP = .33;  // a gear's size on the floor and its height
const MESH = 1.34;  // between the axles of two meshed gears: one outer and one root radius
const HALF = Math.PI / 8, TOOTH = Math.PI / 4;  // the gear has eight teeth
const PACE = .9;
/* name and the machines the post names for it; a family gear also has its place in the meshed train */
const ENGINES = [
  ["Xolotl", "rtx50 rtx40 rtx30", [0, 0]], ["Strata", "mac rtx50 rtx40 rtx30 spark amd", [0, 1]], ["Basalt", "rtx50 spark", [1, 1]],
  ["Basalt-Ada", "rtx40", [1, 2]], ["Adamant", "rtx40", [2, 1]], ["Halocline", "rtx40", [1, 0]],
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
/* Where each gear stands: the family on the left, the rest in a rack beside it; a narrow screen packs them closer. */
const FAR = -3.65, RACK = .3;
const places = (narrow) => ENGINES.map(([, , train], i) => {
  const k = i - FAMILY.length, gap = narrow ? 1.6 : 1.8;
  return train ? [FAR + (train[0] - 1) * gap, 0, (train[1] - 1) * 1.9] : [(narrow ? .15 : RACK) + Math.floor(k / 3) * (narrow ? 1.58 : 1.75), 0, (k % 3 - 1) * 1.9];
});
export async function mount(root) {
  const picks = [...root.querySelectorAll("[data-pick]")];
  const out = Object.fromEntries(["said", "count", "list", "also"].map((n) => [n, root.querySelector(`[data-${n}]`)]));
  const box = root.querySelector(".toy");
  const narrow = () => box.clientWidth <= 600;
  const world = await stage(box, (wide) => wide > 600 ? { from: [0, 50], at: [0, 0, -.55], wide: 14.6 } : { from: [0, 55], at: [.05, 0, -.7], wide: 12.8 },
    { cast: ["/assets/toys/engines.glb"], reach: 8 });

  const gears = { off: world.many("cog-off", ENGINES.length), on: world.many("cog", ENGINES.length), hot: world.many("cog-hot", ENGINES.length) };

  let pick = PICKS[0], chosen = null;
  const kindOf = ([name, machines, train]) => !pick ? name === "Strata" ? "hot" : train ? "on" : "off"
    : !machines.split(" ").includes(pick) ? "off" : NOTES[pick]?.[name] ? "hot" : "on";
  // Each gear keeps its own turn, speed and the change it is in the middle of; `mesh` is how far the family has slid together.
  const state = ENGINES.map((e) => ({ kind: "off", to: kindOf(e), k: 0, wait: 0, turn: 0, speed: 0 }));
  let mesh = 0;
  const spot = (i) => {
    const home = places(narrow())[i], train = ENGINES[i][2];
    if (!train) return home;
    const mid = [FAR, 0], k = mesh * mesh * (3 - 2 * mesh);
    return [home[0] + (mid[0] + (train[0] - 1) * MESH - home[0]) * k, 0, home[2] + (mid[1] + (train[1] - 1) * MESH - home[2]) * k];
  };

  function change() {
    let n = 0;
    ENGINES.forEach((e, i) => {
      const s = state[i], to = kindOf(e);
      if (to === s.to) return;
      // one after another, so the eye can follow which ones start
      s.to = to; s.wait = n++ * .07; if (s.k <= 0 || s.k >= 1) s.k = 0;
    });
  }
  function move(dt) {
    const still = world.still.matches, joined = !pick;
    mesh = still ? +joined : Math.max(0, Math.min(1, mesh + (joined ? dt : -dt) / .8));
    ENGINES.forEach(([, , train], i) => {
      const s = state[i];
      if (s.kind !== s.to || (s.k > 0 && s.k < 1)) {
        if (still) { s.kind = s.to; s.k = s.wait = 0; }
        else if (s.wait > 0) s.wait -= dt;
        else { s.k = Math.min(1, s.k + dt / .4); if (s.k >= .5) s.kind = s.to; if (s.k >= 1) s.k = 0; }
      }
      // Meshed neighbors turn against each other, half a tooth apart.
      const odd = joined && train && (train[0] + train[1]) % 2;
      s.speed += ((still || s.kind === "off" ? 0 : odd ? -PACE : PACE) - s.speed) * (1 - Math.exp(-dt * 6));
      s.turn += s.speed * dt;
      if (joined && train) {
        const lead = state[1].turn, off = (odd ? HALF - lead : lead) - s.turn;  // Strata leads
        s.turn += (off - TOOTH * Math.round(off / TOOTH)) * (still ? 1 : 1 - Math.exp(-dt * 10));
      }
    });
  }

  const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
  function show() {
    for (const g of Object.values(gears)) g.begin();
    ENGINES.forEach((e, i) => {
      const s = state[i];
      gears[s.kind].add(spot(i), s.turn, WIDE * (1 - .2 * Math.sin(Math.PI * s.k)));
    });
    for (const g of Object.values(gears)) g.end();

    const lit = ENGINES.filter((e) => pick ? e[1].split(" ").includes(pick) : e[2]);
    put(out.said, pick ? SAID[pick] : "family");
    put(out.count, pick ? `${lit.length} of ${ENGINES.length}` : "Strata's");
    put(out.list, (pick ? lit.map(([name]) => name) : ["Strata", ...FAMILY.filter((name) => name !== "Strata")]).map((name) => NOTES[pick]?.[name] ? `${name} (${NOTES[pick][name]})` : name).join(", "));
    put(out.also, pick === "rtx30" ? "Adamant: port planned." : "");

    const small = narrow(), name = (key, words, under, at) => world.say(key, words && `${words}<br><small>${under}</small>`, at);
    const count = (mine) => pick ? `${lit.filter((e) => !!e[2] === mine).length} of ${mine ? FAMILY.length : ENGINES.length - FAMILY.length} run` : `${mine ? FAMILY.length : ENGINES.length - FAMILY.length} engines`;
    name("family", "Strata family", count(true), [FAR, DEEP, -2.85]);
    name("others", "others", count(false), [small ? 2.5 : 2.93, DEEP, -2.85]);
    const above = (i) => { const p = spot(i); return [p[0], DEEP, p[2] - (pick ? 1.08 : .95)]; };
    const lead = spot(1);
    world.say("strata", !pick && chosen === null ? "Strata" : "", [lead[0] - (small ? .35 : 0), DEEP, lead[2] + .95], "toy__below toy__hot");
    world.say("chosen", chosen === null ? "" : ENGINES[chosen][0], chosen === null ? [0, 0, 0] : above(chosen));
  }

  const paint = () => { picks.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.pick === pick))); change(); world.wake(); };
  const go = steps(root, (i) => { pick = PICKS[i]; chosen = null; paint(); });
  picks.forEach((b) => { b.onclick = () => { const to = b.dataset.pick; go(to === "server" ? 3 : 2, true); pick = to; paint(); }; });

  // A gear tells its name: tap it, or walk along them with the arrow keys.
  const under = (e) => {
    const p = world.world(e, { y: DEEP });
    const i = p ? ENGINES.findIndex((g, k) => { const q = spot(k); return Math.hypot(q[0] - p[0], q[2] - p[2]) < .7; }) : -1;
    return i < 0 ? null : i;
  };
  const say = (i) => { chosen = i; box.setAttribute("aria-label", i === null ? about : `${ENGINES[i][0]}. ${about}`); world.wake(); };
  const about = box.getAttribute("aria-label");
  world.canvas.addEventListener("click", (e) => say(under(e)));
  world.canvas.addEventListener("pointermove", (e) => { world.canvas.style.cursor = under(e) === null ? "" : "pointer"; });
  box.addEventListener("keydown", (e) => {
    const by = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!by && e.key !== "Escape") return;
    e.preventDefault(); e.stopPropagation();
    say(by ? (chosen === null ? by > 0 ? 0 : ENGINES.length - 1 : (chosen + by + ENGINES.length) % ENGINES.length) : null);
  });

  go(0);
  const frame = (dt) => { move(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ pick, chosen }), frame: (seconds = 1 / 60) => { for (let s = 0; s < seconds; s += 1 / 60) move(1 / 60); show(); world.draw(); } };
}
