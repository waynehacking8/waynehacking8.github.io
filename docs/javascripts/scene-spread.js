/* The picture inside the post on 3FS: seven servers, three copies of everything, one server fails. A server's normal
   load is six boxes, so half of a lost server is three boxes and a sixth of it is one. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const NAMES = [..."ABCDEFG"], SHARE = 6, FIXED = ["ABC", "DEF"], TABLE = ["ABC", "EAD", "FGA", "BDF", "GEB", "DCG", "CFE"];
const STEPS = [[FIXED, -1], [FIXED, 0], [TABLE, -1], [TABLE, 0]], GAP = 1.72, HIGH = 0.37, FLOW = 2.6;
const spot = (i) => (i - 3) * GAP;

export async function mount(root) {
  const pick = [...root.querySelectorAll(".scene__try button")], [busy, help, hit] = root.querySelectorAll("dd");
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 20], at: [0, 1.45, 0], wide: 13.4 } : { from: [0, 22], at: [0, 1.5, 0], wide: 12.4 },
    { cast: ["/assets/toys/frame.glb", "/assets/toys/servers.glb", "/assets/toys/kimi.glb"], reach: 8 });
  const servers = NAMES.map((_, i) => ({ on: world.put("server", [spot(i), 0, 0], { scale: 0.74, tap: `server${i}` }), off: world.put("server-down", [spot(i), 0, 0], { scale: 0.74, tap: `server${i}` }) }));
  const groups = FIXED.map((_, g) => { const p = world.put("pad", [spot(g * 3 + 1), 0, 0]); p.scale.set(GAP * 3 - 0.12, 0.2, 1.5); return p; });
  const reads = world.many("box", 60), moved = world.many("mark", 12);
  let chains = FIXED, down = -1, t = 0;

  const held = (i) => chains.filter((c) => c.includes(NAMES[i]));
  /* Where the six reads of the failed server go: the other members of its chains, in turn. */
  const heirs = (i) => { const all = [...new Set(held(i).join("").replaceAll(NAMES[i], ""))].sort().map((n) => NAMES.indexOf(n)); return all.length ? Array.from({ length: SHARE }, (_, k) => all[k % all.length]) : []; };

  function show() {
    reads.begin(); moved.begin(); groups.forEach((g) => { g.visible = chains === FIXED; });
    const to = down < 0 ? [] : heirs(down), base = 0.38, level = (n) => base + n * HIGH;
    NAMES.forEach((name, i) => {
      servers[i].on.visible = i !== down; servers[i].off.visible = i === down;
      const n = held(i).length ? SHARE : 0, taken = to.filter((h) => h === i).length, sink = world.still.matches || taken || !n ? 0 : part((t / FLOW + i * 0.37) % 1, 0.55, 0.85);
      // The lowest read is served, the others sink and the next one comes from above.
      if (i !== down) for (let k = 0; k < n + (sink ? 1 : 0); k++) {
        const low = k === 0 ? 1 - sink : k === n ? sink : 1;
        if (low > 0.02) reads.add([spot(i), k ? level(k - sink) : base, 0], 0, 0.68 * low);
      }
      const load = (n + taken) / SHARE;
      world.say(name, i === down ? `${name}<br><small>off</small>` : `${name}<br><small>${n ? load.toFixed(2).replace(/0$/, "") + "×" : "no data"}</small>`, [spot(i), 0, 0.72], `toy__below${i === down || load > 1.2 ? " toy__late" : ""}`);
    });
    const count = {};
    to.forEach((h, k) => {
      const n = SHARE + (count[h] = (count[h] ?? 0) + 1) - 1, go = part(t, 0.4 + (SHARE - k) * 0.16, 1.3 + (SHARE - k) * 0.16);
      moved.add([mix(spot(down), spot(h), go), mix(level(k), level(n), go) + Math.sin(go * Math.PI) * 1.1, 0], 0, 0.68);
    });
    reads.end(); moved.end();
  }

  const words = () => {
    pick.forEach((b, i) => b.setAttribute("aria-pressed", chains === [FIXED, TABLE][i]));
    const to = down < 0 ? [] : heirs(down), many = new Set(to).size, most = to.length ? 1 + 1 / many : 1;
    busy.textContent = `${most.toFixed(2).replace(/0$/, "")}×`; busy.classList.toggle("is-hot", most > 1.2); help.textContent = many || "none";
    hit.textContent = down < 0 ? "none" : held(down).length || "none"; world.wake();
  };
  const start = () => { t = world.still.matches ? 9 : 0; };
  const go = steps(root, (step) => { [chains, down] = STEPS[step]; start(); words(); });
  const set = (c, d) => { chains = c; down = d; start(); go((c === FIXED ? 0 : 2) + (d >= 0), true); words(); };
  pick.forEach((b, i) => { b.onclick = () => set([FIXED, TABLE][i], down); });
  const under = (e) => { const s = world.under(e); return s ? +s.slice(6) : -1; };
  world.canvas.addEventListener("click", (e) => { const i = under(e); if (i >= 0) set(chains, i === down ? -1 : i); });
  world.canvas.addEventListener("pointermove", (e) => { world.canvas.style.cursor = under(e) >= 0 ? "pointer" : ""; });
  go(0);
  const frame = (dt) => { t += dt; show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ down, table: chains === TABLE }), frame: (seconds = 1 / 60) => { frame(seconds); world.draw(); } };
}
