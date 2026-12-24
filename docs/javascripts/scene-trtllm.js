/* The opening picture of the TensorRT-LLM post: one step of the engine is a turn of a dial, on which launching and
   GPU work take turns. A CUDA Graph launches once, and what it saves stays free on the dial. The reader sets the
   load. The dial is a schematic: a launch is 1, and the work after it is WORK[load]. The speeds are measured (repo README, study 2). */
import { mix, part, path, player, steps, text } from "/javascripts/scene.js";

const OPS = 6, WORK = [.35, 9];  // operations in a step; work after each, with few and with many requests
const STEPS = [[0, 0], [1, 0], [0, 1], [1, 1]];  // graph, many
const SPEED = [[374, 300], [13802, 22783]];  // tokens a second at 1 and at 128 requests: TensorRT-LLM with CUDA Graphs, vLLM
const CX = 205, CY = 148, OUT = 122, IN = 94, TURN = 3, SWAP = .8;  // seconds for a step without a graph, and for a change
const SEATS = 24, FEW = 3, DONE = [2, 9, 16, 21];  // the seats that free up at the end of a step

const spot = (share, r) => [CX + r * Math.sin(share * 2 * Math.PI), CY - r * Math.cos(share * 2 * Math.PI)];
const sector = (from, to, c) => {
  if (to - from < .001) return "";
  const n = Math.max(2, Math.ceil((to - from) * 90)), arc = (r) => Array.from({ length: n + 1 }, (_, i) => spot(mix(from, to, i / n), r));
  return path([...arc(OUT), ...arc(IN).reverse()], c);
};
const seat = (i) => [CX - 66 + (i % 6) * 23, CY - 46 + Math.floor(i / 6) * 23];
const square = (x, y, c) => `<rect class="${c}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="18" height="18"/>`;

// The measured result under the dial. Both engines were measured with their graphs on, so without one there is nothing to show.
const speeds = ([graph, many], k) => {
  const both = SPEED[many], top = Math.max(...both);
  return text(8, 338, "Tokens a second", "strong") + text(392, 338, graph ? many ? "at 128 requests" : "at 1 request" : "measured with a CUDA Graph", "end mute")
    + ["TensorRT-LLM", "vLLM"].map((name, i) => {
      const y = 348 + i * 23, long = 205 * both[i] / top * k;
      return text(8, y + 13, name) + `<rect class="rest" x="122" y="${y}" width="205" height="16"/>`
        + (graph ? `<rect class="${both[i] === top ? "c" : "a"}" x="122" y="${y}" width="${long.toFixed(1)}" height="16"/>` + text(392, y + 13, both[i].toLocaleString("en"), "end strong") : "");
    }).join("");
};

export function mount(root) {
  const svg = root.querySelector("svg"), play = player(root), [many, graph] = root.querySelectorAll("[aria-pressed]");
  let now = [0, 0];  // as drawn: graph, many, each from 0 to 1

  const draw = (to) => {
    const from = now.slice();
    many.setAttribute("aria-pressed", !!to[1]); graph.setAttribute("aria-pressed", !!to[0]);
    const usedAt = (g, work) => mix(OPS * (1 + work), 1 + OPS * work, g) / (OPS * (1 + work));
    const turn = TURN * usedAt(to[0], WORK[to[1]]), long = SWAP + turn * Math.max(2, Math.round(5 / turn));
    play(long, (t) => {
      const k = part(t, 0, SWAP), g = mix(from[0], to[0], k), load = mix(from[1], to[1], k), work = mix(WORK[0], WORK[1], load), all = OPS * (1 + work);
      now = [g, load];
      let ring = "", gpu = false;
      const used = usedAt(g, work), end = t >= long, phase = end ? 1 : t < SWAP ? 0 : ((t - SWAP) % turn) / turn, hand = phase * used;
      for (let i = 0; i < OPS; i++) {
        const launch = i ? [mix(i * (1 + work), 1, g), mix(i * (1 + work) + 1, 1, g)] : [0, 1];
        const run = [mix(i * (1 + work) + 1, 1 + i * work, g), mix((i + 1) * (1 + work), 1 + (i + 1) * work, g)];
        ring += sector(launch[0] / all, launch[1] / all, "launch") + sector(run[0] / all, run[1] / all, "data")
          + path([spot(run[1] / all, IN), spot(run[1] / all, OUT)], "wire", 1);
        if (hand * all > run[0] && hand * all <= run[1] + .001) gpu = true;
      }
      const saved = sector(used, 1, "rest");
      const seats = Math.round(mix(FEW, SEATS, load)), busy = load > .99, free = busy && !end && phase > .7 ? part(phase, .7, 1) : null;
      let grid = "";
      for (let i = 0; i < SEATS; i++) {
        const [x, y] = seat(i), leaving = free !== null && DONE.includes(i);
        grid += square(x, y, i < seats && !leaving ? gpu ? "c" : "a" : "rest");
      }
      // A queue waits at high load, and takes each seat that frees up.
      let queue = "";
      if (load > .5) {
        for (let i = 0; i < 4; i++) queue += square(6, 214 - i * 23, "a");
        queue += text(6, 254, "waiting", "mute");
        if (free !== null) DONE.forEach((n, i) => { const [x, y] = seat(n); queue += square(mix(6, x, free), mix(214 - i * 23, y, free), "a"); });
      }
      // Live, what the GPU does under the hand; at the end, what the step was made of.
      const said = !end ? gpu ? "GPU works" : "GPU waits" : OPS * work > used * all / 2 ? "mostly GPU work" : "mostly launching";
      svg.innerHTML = text(8, 16, "One step", "strong") + ring + saved + grid + queue
        + path([spot(hand, IN - 8), spot(hand, OUT + 7)], "goal", 1)
        + text(CX, CY - 58, `${load > .5 ? "Many" : "Few"} requests`, "say") + text(CX, CY + 66, said, said === "GPU works" || said === "mostly GPU work" ? "say" : "say no")
        + `<rect class="launch" x="62" y="294" width="14" height="14"/>` + text(82, 306, "launch") + `<rect class="data" x="160" y="294" width="14" height="14"/>` + text(180, 306, "GPU work")
        + `<rect class="rest" x="286" y="294" width="14" height="14"/>` + text(306, 306, "saved") + speeds(to, part(t, SWAP, SWAP + .9));
    });
  };
  const go = steps(root, (step) => draw(STEPS[step]));
  // The two switches name a step, and the text follows.
  const set = (g, m) => { const step = STEPS.findIndex(([a, b]) => a === g && b === m); go(step, true); draw(STEPS[step]); };
  const on = (button) => +(button.getAttribute("aria-pressed") === "true");
  graph.onclick = () => set(1 - on(graph), on(many));
  many.onclick = () => set(on(graph), 1 - on(many));
  go(0);
}
