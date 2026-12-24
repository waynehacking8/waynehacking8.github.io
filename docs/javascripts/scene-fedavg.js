/* The opening picture of the federated learning post: four clients pull one shared model toward their own data.
   A small simulation in two dimensions, run in the page: every client has a quadratic loss around its own best
   point, takes its local steps, and the server averages. The reader pulls the clients apart. */
import { drag, mix, part, path, player, steps, text } from "/javascripts/scene.js";

const RATE = .3, START = [44, 262], CLIP = 46;
const SHAPE = [[1, .1, .5], [.12, 1, .2], [.9, .16, -.7], [.2, .8, 1.1]];  // how steep each loss is along its two axes, and their turn
const NEAR = [[226, 144], [256, 146], [256, 116], [226, 112]], FAR = [[118, 52], [338, 74], [196, 232], [352, 226]];
const STEPS = [[NEAR, 30, ""], [FAR, 30, ""], [FAR, 1, ""], [FAR, 30, "noise"], [FAR, 30, "mask"]];
const NAMES = "ABCD";

const matrix = ([a, b, turn]) => { const c = Math.cos(turn), s = Math.sin(turn); return [a * c * c + b * s * s, (a - b) * c * s, a * s * s + b * c * c]; };
const LOSS = SHAPE.map(matrix);
const pull = ([a, b, c], x, y) => [a * x + b * y, b * x + c * y];
// The same noise every time, so a picture can be compared with the next one.
const noise = (i) => { const u = (Math.sin(i * 127.1) * 43758.5 % 1 + 1) % 1, v = (Math.sin(i * 311.7) * 24634.6 % 1 + 1) % 1; return Math.sqrt(-2 * Math.log(u + 1e-9)) * Math.cos(2 * Math.PI * v); };

/* The point where the four losses together are lowest. */
export function best(homes) {
  let [a, b, c, x, y] = [0, 0, 0, 0, 0];
  homes.forEach(([p, q], i) => { const m = LOSS[i], [u, v] = pull(m, p, q); a += m[0]; b += m[1]; c += m[2]; x += u; y += v; });
  const d = a * c - b * b;
  return [(c * x - b * y) / d, (a * y - b * x) / d];
}
/* Each round: the shared point, the four updates, and the next shared point. */
export function train(homes, local, mode) {
  const rounds = []; let at = START;
  for (let r = 0; r < (local < 5 ? 40 : 14); r++) {  // small steps need more rounds
    const moves = homes.map((home, i) => {
      let [x, y] = at;
      for (let k = 0; k < local; k++) { const [u, v] = pull(LOSS[i], x - home[0], y - home[1]); x -= RATE * u; y -= RATE * v; }
      let move = [x - at[0], y - at[1]];
      if (mode === "noise") { const cut = Math.min(1, CLIP / Math.hypot(...move)); move = move.map((n, k) => n * cut + 15 * noise(r * 8 + i * 2 + k + 1)); }
      return move;
    });
    const next = [0, 1].map((k) => at[k] + moves.reduce((sum, m) => sum + m[k], 0) / 4);
    rounds.push({ at, moves, next }); at = next;
  }
  return rounds;
}

export function mount(root) {
  const svg = root.querySelector("svg"), size = root.querySelector("input"), out = root.querySelector("[data-size]"), play = player(root);
  let homes = NEAR, local = 30, mode = "";
  const arrow = ([x, y], [u, v], c) => {
    const long = Math.hypot(u, v); if (long < 4) return "";
    const a = Math.atan2(v, u), tip = [x + u, y + v], wing = (d) => [tip[0] - 7 * Math.cos(a + d), tip[1] - 7 * Math.sin(a + d)];
    return path([[x, y], tip], c, 1) + path([wing(.5), tip, wing(-.5)], c, 1);
  };
  const draw = (quick) => {
    const rounds = train(homes, local, mode), goal = best(homes), last = rounds.at(-1).next, off = Math.hypot(last[0] - goal[0], last[1] - goal[1]);
    out.textContent = local; size.value = local;
    // The first two rounds in full, the others fast.
    const fast = 2.4 / (rounds.length - 2), begins = rounds.map((_, r) => r < 2 ? r * 1.5 : 3 + (r - 2) * fast), all = begins.at(-1) + .7;
    const [a, b, c] = LOSS.reduce((sum, m) => sum.map((n, i) => n + m[i])), turn = Math.atan2(2 * b, a - c) / 2, half = Math.hypot((a - c) / 2, b), steep = [(a + c) / 2 + half, (a + c) / 2 - half];
    const rings = [22, 48, 78, 112, 150].map((r) => `<ellipse class="ring" rx="${r / Math.sqrt(steep[0] / steep[1])}" ry="${r}" transform="translate(${goal}) rotate(${turn * 180 / Math.PI})"/>`).join("");
    play(quick ? .01 : all, (now) => {
      const t = quick ? all : now, r = Math.max(0, begins.findLastIndex((s) => t >= s)), { at, moves, next } = rounds[r], long = r < 2 ? 1.5 : fast;
      const out = part(t, begins[r], begins[r] + long * .5), move = part(t, begins[r] + long * .6, begins[r] + long), end = t >= all;
      // Masks add up to nothing, so the server can still take the average.
      const mask = (i) => mode === "mask" ? [0, 1].map((k) => 45 * (noise(r * 9 + i * 2 + k + 3) - [0, 1, 2, 3].reduce((s, j) => s + noise(r * 9 + j * 2 + k + 3), 0) / 4)) : [0, 0];
      const arrows = moves.map((m, i) => { const [u, v] = mask(i); return (end && mode !== "mask" ? "" : mode === "mask" ? arrow(at, [(m[0] + u) * out, (m[1] + v) * out], "wire masked") : arrow(at, m.map((n) => n * out), "wire")); }).join("");
      const here = [mix(at[0], next[0], move), mix(at[1], next[1], move)];
      const trail = path([...rounds.slice(0, r + 1).map((x) => x.at), here], "hot", 1);
      svg.innerHTML = `<clipPath id="fedavg-map"><path d="M0 28H400V288H0z"/></clipPath><g clip-path="url(#fedavg-map)">${rings}</g>${mode === "noise" && !end ? `<circle class="ring clip" cx="${at[0]}" cy="${at[1]}" r="${CLIP}"/>` : ""}${arrows}${trail}`
        + path([[goal[0] - 7, goal[1] - 7], [goal[0] + 7, goal[1] + 7]], "goal", 1) + path([[goal[0] - 7, goal[1] + 7], [goal[0] + 7, goal[1] - 7]], "goal", 1)
        + homes.map(([x, y], i) => `<g class="grip" data-drag="${i}"><circle class="reach" cx="${x}" cy="${y}" r="24"/><circle cx="${x}" cy="${y}" r="12"/><text x="${x}" y="${y + 5}">${NAMES[i]}</text></g>`).join("")
        + `<circle class="ball" cx="${here[0]}" cy="${here[1]}" r="8"/>`
        + (end ? text(8, 20, off < 7 ? "Settles on the best shared point" : "Settles beside the best shared point", off < 7 ? "strong" : "strong no") : text(8, 20, `Round ${r + 1}`, "strong"))
        + `<g transform="translate(8 306)"><circle class="ball" cx="6" cy="-4" r="5"/>${path([[128, -9], [138, 1]], "goal", 1)}${path([[128, 1], [138, -9]], "goal", 1)}${text(17, 1, "shared model")}${text(145, 1, "best point for all four")}</g>`;
    });
  };
  const go = steps(root, (step) => { [homes, local, mode] = STEPS[step]; draw(); });
  size.oninput = () => { local = +size.value; draw(); };
  drag(svg, (name, x, y) => {
    homes = homes.map((home, i) => i === +name ? [Math.min(384, Math.max(16, x)), Math.min(280, Math.max(36, y))] : home);
    draw(true);
  }, () => draw());
  go(0);
}
