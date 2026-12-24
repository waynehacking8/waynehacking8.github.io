/* The opening picture of the Inkling post: how far back the newest token can see after six layers.
   A local layer adds one window of reach, a global layer all of it; a square's filled part is its score work. */
import { drag, part, player, steps, text } from "/javascripts/scene.js";

const SPANS = [100, 50, 20, 10, 8, 6, 5, 4, 3];  // text length in windows
const L = 18, R = 388, N = R - L, LINE = 128;
const G = [1, 1, 1, 1, 1, 1], LOCAL = [0, 0, 0, 0, 0, 0], FIVE = [0, 0, 0, 0, 0, 1];
// layers, text length in windows, how far back the fact lies as a share of the text
const STEPS = [[G, 10, .85], [LOCAL, 10, .38], [LOCAL, 10, .85], [FIVE, 10, .85], [FIVE, 100, .85]];
const percent = (k) => `${+(k * 100).toFixed(1)}%`;

export function mount(root) {
  const svg = root.querySelector("svg"), size = root.querySelector("input"), out = root.querySelector("[data-size]"), play = player(root);
  let layers = [...G], span = 10, far = .85;

  const draw = (long = 3.6) => {
    const w = 1 / span, fx = R - far * N;
    size.value = SPANS.length - 1 - SPANS.indexOf(span); out.textContent = `1/${span} of the text`;
    size.setAttribute("aria-valuetext", out.textContent);
    const focus = document.activeElement?.dataset?.layer;
    play(long, (s) => {
      const t = long < 1 ? 9 : s / .55;  // one layer every .55 s
      let reach = 0, arcs = "", hops = 0, all = false, work = 0, tiles = "";
      layers.forEach((global, i) => {
        const k = part(t, i, i + .8), x = 12 + i * 64, high = 52 * (global ? 1 : Math.max(w, .03));
        if (global && k) {
          arcs += `<path class="hot" pathLength="1" stroke-dasharray="${k} 1" d="M${R} ${LINE - 8}Q${(R + fx) / 2} ${LINE - 150} ${fx} ${LINE - 8}"/>`;
          reach = Math.max(reach, reach + (1 - reach) * k); all = true;
        } else if (!global && k && !all) {
          const from = reach, to = Math.min(1, reach + w * k);
          if (from < far) { const a = R - from * N, b = R - Math.min(to, far) * N; arcs += `<path class="wire" d="M${a} ${LINE - 8}Q${(a + b) / 2} ${LINE - 8 - Math.min(30, (a - b) * 1.1)} ${b} ${LINE - 8}"/>`; if (k > .5) hops++; }
          reach = to;
        }
        work += global ? 1 : w;
        tiles += `<g class="layer" data-layer="${i}" role="button" tabindex="0" aria-pressed="${!!global}" aria-label="Layer ${i + 1}, ${global ? "global" : "local"}">
          <rect class="top" x="${x}" y="180" width="52" height="52"/><rect class="${global ? "launch" : "data"}" x="${x}" y="${232 - high}" width="52" height="${high}" opacity="${t > i ? 1 : .35}"/>
          ${t > i && t < i + 1 ? `<rect class="goal" x="${x}" y="180" width="52" height="52"/>` : ""}${text(x + 26, 250, global ? "global" : "local", `say${global ? " no" : ""}`)}</g>`;
      });
      const seen = reach >= far - 1e-9, done = t >= layers.length;
      const said = seen ? all ? "Seen through a global layer" : `Seen after ${Math.max(1, Math.ceil(far / w - 1e-9))} local layers` : done ? "Out of sight" : "Looking back";
      svg.innerHTML = text(200, 18, said, `say big${done && !seen ? " no" : ""}`)
        + `<rect class="top" x="${L}" y="${LINE - 6}" width="${N}" height="12"/><rect class="data" x="${R - reach * N}" y="${LINE - 6}" width="${reach * N}" height="12"/>` + arcs
        + `<circle class="dot" cx="${R}" cy="${LINE}" r="7"/>` + text(R + 8, LINE + 27, "now", "end strong")
        + text(fx, LINE + 27, "old fact", `say${done && !seen ? " no" : ""}`)
        + `<g class="grip" data-drag="fact"><circle class="reach" cx="${fx}" cy="${LINE}" r="26"/><circle cx="${fx}" cy="${LINE}" r="10"/><path d="M${fx - 2} ${LINE - 4}l-4 4l4 4M${fx + 2} ${LINE - 4}l4 4l-4 4"/></g>`
        + tiles + text(200, 278, `Score work: ${percent(work / 6)} of six global`, "say big");
      if (focus !== undefined) svg.querySelector(`[data-layer="${focus}"]`)?.focus({ preventScroll: true });
    });
  };
  const which = () => {
    const global = layers.filter(Boolean).length;
    return global === 6 ? 0 : global ? span >= 100 ? 4 : 3 : far <= 6 / span ? 1 : 2;
  };
  const set = (long) => { go(which(), true); draw(long); };
  const go = steps(root, (step) => { [layers, span, far] = [[...STEPS[step][0]], STEPS[step][1], STEPS[step][2]]; draw(); });
  size.oninput = () => { span = SPANS[SPANS.length - 1 - size.value]; set(.01); };
  const flip = (e) => {
    const tile = e.target.closest("[data-layer]");
    if (!tile) return false;
    layers[+tile.dataset.layer] ^= 1; set(); return true;
  };
  svg.addEventListener("click", flip);
  svg.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && flip(e)) e.preventDefault(); });
  drag(svg, (_, x) => { far = Math.min(1, Math.max(.18, (R - x) / N)); set(.01); }, () => {});
  go(0);
}
