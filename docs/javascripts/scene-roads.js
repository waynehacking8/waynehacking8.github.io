/* The opening picture of the FDE appendix: a map with one paved road for the customers a product feature
   fits and a gravel road for each of the others, and the engineer days of both ways (section 4.2). */
import { part, player, steps, text } from "/javascripts/scene.js";

const BUILD = 40, UPKEEP = 10, YEARS = 2, CUSTOM = 8, CONFIG = 1, MOST = 20;  // the appendix's assumptions
const FIRST = BUILD + UPKEEP * YEARS;
const STEPS = [[3, 100], [9, 100], [12, 60], [15, 60]];  // customers, and the share the feature fits
const HOME = 28, ROAD = 170;

export function mount(root) {
  const svg = root.querySelector("svg"), count = root.querySelector("[data-count]"), fit = root.querySelector("[data-fit]");
  const [outN, outH] = [root.querySelector("[data-n]"), root.querySelector("[data-h]")], play = player(root);
  const days = (v) => `${+v.toFixed(1)}`;
  const house = (x, y, c) => `<path class="${c}" d="M${x - 9} ${y + 8}v-10l9 -8l9 8v10Z"/>`;

  const draw = () => {
    const n = +count.value, h = fit.value / 100;
    const custom = CUSTOM * n, saved = (CUSTOM - CONFIG) * h * n - FIRST, from = Math.ceil(FIRST / ((CUSTOM - CONFIG) * h));
    outN.textContent = n; outH.textContent = `${fit.value}% of them`;
    fit.setAttribute("aria-valuetext", `${fit.value}%`);
    play(2.4, (t) => {
      let gravel = "", lanes = "", homes = "";
      for (let k = 1; k <= n; k++) {
        const up = k % 2 === 1, col = Math.floor((k - 1) / 2), x = 74 + 34 * col, y = up ? 108 : 232;
        const here = part(t, (k - 1) / n * 1.6, (k - 1) / n * 1.6 + .8), paved = Math.round(k * h) > Math.round((k - 1) * h);
        if (!here) continue;
        if (paved) lanes += `<path class="data" d="M${x - 4} ${ROAD}V${(ROAD + (y - ROAD) * here).toFixed(1)}h8V${ROAD}Z"/>`;
        // Gravel: each farther customer's track swings wider, so the tracks do not run over one another.
        else gravel += `<path class="wire" style="stroke-width:3.5;stroke-linecap:round;stroke-dasharray:.1 7" opacity="${here.toFixed(2)}" d="M40 ${ROAD + (up ? -10 : 10)}Q${(40 + x) / 2} ${up ? 58 - 8 * col : 282 + 8 * col} ${x} ${up ? y - 11 : y + 9}"/>`;
        homes += house(x, y, paved ? "a" : "sound");
      }
      const wins = saved > 0;
      svg.innerHTML = text(0, 18, "all by hand", "mute") + text(0, 42, `${custom} days`, "big")
        + `<text class="end mute" x="398" y="18">with the feature</text><text class="end big${wins ? "" : " no"}" x="398" y="42">${days(custom - saved)} days</text>`
        + text(200, 30, wins ? `saves ${days(saved)}` : saved < 0 ? `loses ${days(-saved)}` : "even", "say")
        + `<path class="data" d="M${HOME} ${ROAD - 8}H398v16H${HOME}Z"/><path class="rest" d="M${HOME} ${ROAD}H398"/>`
        + gravel + lanes + homes
        + `<path class="top" d="M${HOME - 20} ${ROAD + 14}v-26l8 6v-6l8 6v-6l12 9v17Z"/>` + text(0, ROAD + 34, "team", "mute")
        + text(200, 297, from > MOST ? `does not pay within ${MOST} customers` : `pays from customer ${from}`, "say");
    });
  };
  const go = steps(root, (step) => { [count.value, fit.value] = STEPS[step]; draw(); });
  // The text follows what the reader sets.
  const said = () => {
    const pays = (CUSTOM - CONFIG) * fit.value / 100 * count.value > FIRST;
    go((fit.value < 100 ? 2 : 0) + pays, true);
    draw();
  };
  count.oninput = fit.oninput = said;
  go(0);
}
