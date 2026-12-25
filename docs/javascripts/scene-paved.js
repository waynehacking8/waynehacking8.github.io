/* The opening picture of the FDE appendix: when a fix for one customer should become a product feature. One block is one
   engineer day of section 4.2: 8 for each customer by hand, or 60 for the feature and 1 for each customer it fits. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const SECONDS = [9.5, 9.5, 11, 11, 13.5, 11, 10], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, AGAIN, PAVE, NINTH, FIT, CHECK, OTHERS] = STARTS;
const OUT = 0.4, CUSTOM = 8, FEATURE = 60, CUBE = 0.4, ROW = 10;
const FITS = [1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0];  // 6 of the first 10 and 9 of 15
const HOUSES = ["house-a", "house-q", "house-o"];
const YARD = [[1.7, 0], [1.7, -2.35], [1.7, 2.35]];  // the first three customers
const STREET = -2.3, LANE = -0.35, WALLS = [-2.5, 2.5], FRONT = 3;
const GROUPS = [[9, -3.7], [20, -0.35], [25, 3.6]];  // customers before others built the feature

const VIEWS = {
  wide: [[48, 0, 0, 0.2, 10.6], [50, 0, 0, 0.2, 11.6], [48, 0, 0, 0.3, 12.4], [48, 0, 0, 0.3, 12.4], [48, 0, 0, 0.3, 12.8], [50, 0, 0, 0.2, 12], [52, 0, 0, 0.1, 12.6]],
  tall: [[50, 0, 0, 0.2, 10.6], [52, 0, 0, 0.2, 10.8], [50, 0, 0, 0.3, 11.2], [50, 0, 0, 0.3, 11.2], [50, 0, 0, 0.3, 11.6], [52, 0, 0, 0.2, 11.2], [54, 0, 0, 0.1, 12]],
};

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 50], at: [0, 0, 0], wide: 10 }),
    { cast: ["/assets/toys/roads-town.glb", "/assets/toys/roads-street.glb", "/assets/toys/roads-days.glb", "/assets/toys/routing-people.glb"], reach: 10 });
  const engineer = world.actor("accountant", [0, 0, 0]), hq = world.put("hq", [0, 0, 0]), cap = world.put("road-end", [0, 0, 0], { turn: Math.PI });
  const homes = HOUSES.map((name) => world.many(name, 24)), road = world.many("road", 20), stones = world.many("stones", 260);
  stones.mesh.castShadow = false;
  const hand = world.many("day", 260), build = world.many("day-build", FEATURE), setUp = world.many("day-setup", 20), parts = [...homes, road, stones, hand, build, setUp];

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), during = (t, from, to, soft = OUT) => ramp(t, from, soft) * (1 - ramp(t, to, soft));
  const size = (o, full, k, at) => { o.visible = k > 0.01; o.scale.setScalar(full * (0.7 + 0.3 * k)); o.position.set(...at); };
  const house = (i, x, z, scale, k, y = 0) => { if (k > 0.01) homes[i % 3].add([x, y, z], 0, scale * k); };
  const gravel = (from, to, share) => { const long = Math.hypot(to[0] - from[0], to[1] - from[1]), many = Math.ceil(long / 0.2); for (let i = 0; i < many * share; i++) { const p = (i + 0.5) / many; stones.add([from[0] + (to[0] - from[0]) * p, 0.002 + (i % 2) * 0.0002, from[1] + (to[1] - from[1]) * p], Math.atan2(to[0] - from[0], to[1] - from[1]), 1); } };
  /* `n` days as a wall, `row` in a row, the newest falling the last bit. */
  const wall = (x, z, n, row, k, meshOf, cube = CUBE) => {
    for (let i = 0; i < Math.ceil(n); i++) { const came = Math.min(1, n - i); meshOf(i).add([x + (i % row - (row - 1) / 2) * 0.6 * cube, Math.floor(i / row) * 0.55 * cube + (1 - came) * 0.35, z], 0, cube * k); }
  };

  function draw(t) {
    const tall = root.clientWidth <= 700, views = VIEWS[tall ? "tall" : "wide"], small = !tall && toy.clientWidth <= 700;
    const at = (from) => from + OUT, scene = Math.max(0, STARTS.findLastIndex((s) => t >= at(s))), here = STARTS.map((s, i) => during(t, i ? at(s) : -1, STARTS[i + 1] ?? 1e3)), k = here[scene];
    const [up, x, y, z, wide] = views[scene];
    world.look({ from: [0, up], at: [x, y, z], wide: small ? wide * 1.08 : wide });
    parts.forEach((m) => m.begin());

    let roadTo = null, came = 0, ours = 0, days = [0, 0], told = 0, walk = 0, turn = 0, stand = null;
    // Each customer by hand: a track of its own, and eight days beside the house.
    if (scene < 2) {
      const shares = scene === 0 ? [ramp(t, 1.2, 5), 0, 0] : [1, ramp(t, AGAIN + 1.2, 2.6), ramp(t, AGAIN + 4.4, 2.6)];
      YARD.forEach(([hx, hz], i) => {
        const seen = scene === 0 ? +(i === 0) : 1;
        house(i, hx, hz, 1.15, k * seen);
        gravel([-2.9, hz * 0.15], [hx - 0.75, hz + 0.5], shares[i] * k);
        wall(hx + 2.05, hz + 0.35, shares[i] * CUSTOM, 4, k, () => hand, 0.62);
      });
      const busy = shares.findLastIndex((s) => s > 0), s = busy < 0 ? 0 : shares[busy], [hx, hz] = YARD[Math.max(0, busy)];
      stand = [-2.6 + (hx - 1.25 + 2.6) * s, 0, hz * 0.15 + (hz * 0.85 + 0.6) * s + 0.2]; walk = +(s > 0 && s < 1); turn = 1.3 - hz * 0.25;
    }
    if (scene >= 2 && scene <= 4) {
      const n = scene === 2 ? 3 : scene === 3 ? 3 + 6 * ramp(t, NINTH + 1.4, 5.4) : t < FIT + 7 ? 4 + 6 * ramp(t, FIT + 1.4, 3) : 10 + 5 * ramp(t, FIT + 7.4, 2.6);
      const built = scene === 2 ? FEATURE * ramp(t, PAVE + 2, 3.6) : FEATURE, open = scene === 2 ? 3 * ramp(t, PAVE + 6.2, 1.6) : n;
      const fits = (i) => scene < 4 || FITS[i], gap = 0.95, z0 = scene === 4 ? FRONT : FRONT - 0.7;
      let paved = 0, off = 0;
      for (let i = 0; i < 15; i++) {
        const up1 = Math.min(1, Math.max(0, n - i)); if (!up1) break;
        if (fits(i)) { house(i, -3.45 + paved * gap, STREET - 0.85, 0.62, k * up1, (1 - up1) * 0.4); paved++; ours += Math.min(1, Math.max(0, open - i)); }
        else { house(i, -3.45 + off * gap, LANE - 0.45, 0.62, k * up1, (1 - up1) * 0.4); off++; days[1] += CUSTOM * up1; }
      }
      if (off) gravel([-4.6, LANE + 0.35], [-3.45 + off * gap - 0.4, LANE + 0.35], k);
      days[0] = n * CUSTOM; came = n;
      const own = days[1]; days[1] += built + ours; if (scene > 2) told = FEATURE + Array.from({ length: Math.floor(n + 1e-6) }, (_, i) => (fits(i) ? 1 : CUSTOM)).reduce((a, b) => a + b, 0); else told = days[1];
      roadTo = -4.2 + (scene === 2 ? 4 * ramp(t, PAVE + 2, 3.6) : Math.max(4, 0.2 + paved * gap));
      wall(WALLS[0], z0, days[0], ROW, k, () => hand);
      wall(WALLS[1], z0, days[1], ROW, k, (i) => (i < FEATURE ? build : i < FEATURE + own ? hand : setUp));
    }
    // Ten customers from before. Those the feature would fit step forward, one after another.
    if (scene === 5) {
      let a = 0, b = 0;
      for (let i = 0; i < 10; i++) {
        const go = ramp(t, CHECK + 2 + i * 0.42, 0.7), hx = (i - 4.5) * 0.98, fit = FITS[i], n = fit ? a++ : b++;
        // Sorted, they stand in two rows: three and three, two and two.
        const slot = fit ? (n % 3 - 1) * 1.35 - 2.5 : (n % 2 - 0.5) * 1.35 + 2.9, line = Math.floor(n / (fit ? 3 : 2)) * 1.5 - 0.5;
        const sort = ramp(t, CHECK + 7, 1);
        const z = -0.6 + go * (fit ? 1.7 : 0); house(i, hx + (slot - hx) * sort, z + (line - z) * sort, 0.64 + 0.16 * sort, k, Math.sin(go * Math.PI) * (fit ? 0.5 : 0));
      }
      const s = ramp(t, CHECK + 1.6, 4.8); const back = ramp(t, CHECK + 6.8, 1.6); stand = [-4.6 + 9.2 * s - 4.1 * back, 0, -1.75 + 2.1 * Math.max(0, back - 0.75) / 0.25]; walk = +((s > 0 && s < 1) || (back > 0 && back < 1)); turn = back > 0 ? -1.1 : 1.4;
    }
    if (scene === 6) GROUPS.forEach(([many, cx], g) => {
      for (let i = 0; i < many; i++) { const cols = g ? 5 : 3, come = ramp(t, at(OTHERS) + g * 1.7 + i * 0.05, 0.4); house(i, cx + (i % cols - (cols - 1) / 2) * 0.62, (Math.floor(i / cols) + 1 - Math.ceil(many / cols)) * 0.8 + 1.5, 0.5, k * come); }
    });

    size(hq, scene < 2 ? 1.15 : 0.85, scene < 5 ? k : 0, scene < 2 ? [-3.9, 0, -0.1] : [-4.9, 0, STREET - 0.7]);
    cap.visible = roadTo !== null && k > 0.01;
    if (roadTo !== null) { for (let r = roadTo - 0.4; r > -4.7; r -= 0.8) road.add([r, 0, STREET], 0, 0.8 * k); cap.position.set(roadTo + 0.4, 0, STREET); cap.scale.setScalar(0.8 * k); }
    parts.forEach((m) => m.end());
    size(engineer, scene === 5 ? 1.7 : 1.8, stand ? k : 0, stand || [0, 0, 0]);
    engineer.rotation.y = walk * turn; engineer.act("walk", walk); engineer.act("interact-right", 0); engineer.act("idle", 1 - walk);

    const say = (key, words, spot, kind) => world.say(key, words, spot, kind), on = (from, to) => t > from && t < to, two = (name, less) => `${name}<br><small>${less}</small>`;
    const low = "toy__below", whole = (v) => Math.round(v + 1e-6);
    say("team", on(0.5, PAVE) || on(PAVE + 1.4, CHECK) ? "the team" : "", scene < 2 ? [-3.9, 0, 1.0] : [-4.9, 0, STREET - 2.7], scene < 2 ? low : "");
    YARD.forEach(([hx, hz], i) => say(`own${i}`, on(i ? [0, AGAIN + 4, AGAIN + 7.2][i] : 6.4, PAVE) ? scene ? "8 days" : two("8 days", "for 1 customer") : "", [hx + 2.05, 0, hz + 0.75], low));
    say("sum", on(AGAIN + 7.6, PAVE) ? two("24 days", "for 3 customers") : "", [-3.6, 0, 2.2], low);
    const walls = on(PAVE + 1.4, CHECK), front = scene === 4 ? FRONT : FRONT - 0.7, whom = Math.floor(came + 1e-6);
    say("hand", walls ? two("by hand", `${whom * CUSTOM} days`) : "", [WALLS[0], 0, front + 0.4], low);
    say("feature", walls && on(PAVE + 2.4, CHECK) ? two("with the feature", `${whole(told)} days`) : "", [WALLS[1], 0, front + 0.4], low);
    const count = scene >= 2 && scene <= 4 && on(PAVE + 1.4, CHECK) && (scene < 4 || t > FIT + 1.4);
    say("count", count ? scene === 2 ? "the same 3 customers" : `${whom} customers` : "", [0, 0, STREET - 2.1]);
    say("off", scene === 4 && on(FIT + 4.6, CHECK) ? two(`${whom - FITS.slice(0, whom).filter(Boolean).length} do not fit`, "8 days each") : "", [3.7, 0, LANE - 1.0], low);
    say("old", on(CHECK + 1.3, CHECK + 7) ? two("10 old customers", "would it have fit?") : "", [0, 0, 2.2], low);
    say("yes", on(CHECK + 8.1, OTHERS) ? two("6 would fit", "1 day each") : "", [-2.5, 0, 1.7], low); say("no", on(CHECK + 8.1, OTHERS) ? two("4 would not", "8 days each") : "", [2.9, 0, 1.7], low);
    say("mine", on(OTHERS + 1.3, 1e3) ? two("this example", "pays off at 9") : "", [GROUPS[0][1], 0, 2], low);
    say("many", on(OTHERS + 3.2, 1e3) ? two("many products", "after 10 to 20") : "", [GROUPS[1][1], 0, 2], low);
    say("decagon", on(OTHERS + 5, 1e3) ? two("Decagon", "after about 25") : "", [GROUPS[2][1], 0, 2], low);
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; engineer.live(dt); });
}
