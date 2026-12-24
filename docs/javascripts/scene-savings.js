/* The opening picture of the prioritize chapter: a beam balance, a year of today's cost against a year of the new
   system's. The reader sets how much of today's labor is really recovered, and adds a running cost.
   Constants and the cost formula are those of section 6 of the chapter. */
import { mix, part, path, player, steps, text } from "/javascripts/scene.js";

const N = 1e6, AUDITS = 100000, FP = 1.9e6, FN = 1.4e6, LABOR = .2 * N, MODEL = .003 * N, RUN = 40000;
const TODAY = FP * .02 + FN * .03, NEW = FP / 12;  // yearly cost of the mistakes
const BEFORE = AUDITS + TODAY + LABOR;
const EVEN = (AUDITS + NEW + MODEL + LABOR - BEFORE) / LABOR, EVEN_RUN = EVEN + RUN / LABOR;  // share of labor to recover
const STEPS = [[0, false], [1, false], [EVEN, false], [EVEN_RUN, true]];
const PIVOT = [200, 54], ARM = 112, DROP = 196, WIDE = 92, SCALE = .32 / 1000, TILT = 10 * Math.PI / 180, SWING = 2.2;
const usd = (n) => Math.round(n).toLocaleString("en");
const rect = (x, y, w, h, c) => `<rect class="${c}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w}" height="${h.toFixed(1)}"/>`;

export function mount(root) {
  const svg = root.querySelector("svg"), slider = root.querySelector("input"), out = root.querySelector("[data-share]"),
    running = root.querySelector("button[data-run]"), play = player(root);
  let share = 0, run = false;
  let shown = { share: 0, run: 0, angle: 0 };  // what is on screen, where the next swing starts

  // One pan with its blocks from the bottom up; a block is [cost, class, word].
  const pan = ([x, y], blocks, name) => {
    const floor = y + DROP;
    let s = path([[x - WIDE / 2, floor], [x, y], [x + WIDE / 2, floor]], "wire", 1), at = floor, total = 0;
    blocks.forEach(([cost, c, word]) => {
      const h = cost * SCALE;
      if (h < .5) return;
      at -= h; if (c !== "a gone") total += cost;
      s += rect(x - WIDE / 2 + 4, at, WIDE - 8, h, c);
      // A word that does not fit in its block stands beside it.
      if (word) s += h >= 15 ? text(x, at + h / 2 + 5, word, "say") : h >= 8 ? text(x + WIDE / 2 + 2, at + h / 2 + 5, word) : "";
    });
    return s + path([[x - WIDE / 2 - 4, floor], [x + WIDE / 2 + 4, floor]], "goal", 1)
      + text(x, floor + 18, name, "say") + text(x, floor + 37, usd(total), "say big");
  };

  const draw = (quick) => {
    const to = { share, run: run ? 1 : 0 };
    const gain = BEFORE - (AUDITS + NEW + MODEL + LABOR * (1 - share) + RUN * to.run);
    to.angle = Math.abs(gain) < 500 ? 0 : -TILT * Math.max(-1, Math.min(1, gain / 100000));
    const from = { ...shown }, long = quick ? .01 : SWING;
    slider.value = (share * 100).toFixed(1); out.textContent = `${(share * 100).toFixed(share === 0 || share === 1 ? 0 : 1)}%`;
    slider.setAttribute("aria-valuetext", out.textContent);
    running.setAttribute("aria-pressed", run);
    play(long, (t) => {
      const end = t >= long, k = end ? 1 : part(t, 0, .7);
      // The beam overshoots and settles, as a balance does.
      const angle = end ? to.angle : to.angle + (from.angle - to.angle) * Math.exp(-2.6 * t) * Math.cos(7.5 * t);
      const now = shown = { share: mix(from.share, to.share, k), run: mix(from.run, to.run, k), angle };
      const dx = ARM * Math.cos(angle), dy = ARM * Math.sin(angle);
      const left = [PIVOT[0] - dx, PIVOT[1] - dy], right = [PIVOT[0] + dx, PIVOT[1] + dy];
      let s = path([[200, PIVOT[1]], [200, 288]], "wire", 1) + path([[172, 292], [228, 292]], "goal", 1);
      s += pan(left, [[AUDITS, "a", "audits"], [TODAY, "launch", "mistakes"], [LABOR, "data", "labor"]], "Today");
      s += pan(right, [[AUDITS, "a", "audits"], [NEW, "launch", "mistakes"], [MODEL, "data"], [LABOR * (1 - now.share), "data", "labor"],
        [RUN * now.run, "c", "running"], [LABOR * now.share, "a gone", "saved"]], "New system");
      s += path([left, right], "goal", 1) + `<circle class="dot" cx="200" cy="${PIVOT[1]}" r="6"/>`
        + [left, right].map(([x, y]) => `<circle class="dot" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.5"/>`).join("");
      const word = Math.abs(gain) < 500 ? "Level: costs the same as today" : gain > 0 ? `New system saves USD ${usd(gain)} a year` : `New system costs USD ${usd(-gain)} more a year`;
      svg.innerHTML = s + text(200, 16, word, gain < -500 ? "say no" : "say");
    });
  };
  const go = steps(root, (step) => { [share, run] = STEPS[step]; draw(); });
  // The text follows what the reader has set: the running cost, then how far the labor gets.
  const follow = () => go(run ? 3 : share >= .999 ? 1 : share >= EVEN - .001 ? 2 : 0, true);
  slider.oninput = () => { share = +slider.value / 100; follow(); draw(true); };
  running.onclick = () => { run = !run; follow(); draw(); };
  go(0);
}
