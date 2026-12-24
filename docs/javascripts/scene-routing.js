/* The opening picture of the discover and design chapter: a rail yard seen from above. 100 receipts run past two
   checks, each done by a person on a loop off the line until it is handed to code or to a model. The miss rate the
   model may have, with a share sent to a second reader, is the cost line of section 8.2. */
import { path, player, steps, text } from "/javascripts/scene.js";

// Of 100 receipts, about 13 are flagged at the prototype's rates and about 7 by people today (section 3.3).
const N = 100, FLAGGED = 13, TODAY = 7, TRAVEL = 2.2, WAIT = .018;
const STEPS = [[0, false], [0, true], [30, true], [60, true]];  // unsure in %, both checks handed over
const LINE = 128, DESK = 90, YARD = 322, AUDIT = 176, UNSURE = 226;
const CHECKS = [[100, "Amount, math, X", "code"], [196, "Travel?", "model"]];
const f = (n) => n.toFixed(1);
// The share of needed audits the model may miss before the new system costs more than today's, or less than 0.
const limit = (q) => ((280000 - 3000 - 200000 * q) / 1e6 - 1.9 / 12) / 1.4;

// A track: its line with the sleepers across it.
const rail = (points) => path(points, "wire", 1) + points.slice(1).map(([x, y], i) => {
  const [a, b] = points[i], long = Math.hypot(x - a, y - b), sx = (b - y) / long * 3.5, sy = (x - a) / long * 3.5;
  let s = "";
  for (let d = 5; d < long; d += 9) {
    const cx = a + (x - a) * d / long, cy = b + (y - b) * d / long;
    s += path([[cx - sx, cy - sy], [cx + sx, cy + sy]], "wire", 1);
  }
  return s;
}).join("");

// The point at a share of the way along a track.
const along = (points, share) => {
  const lengths = points.slice(1).map(([x, y], i) => Math.hypot(x - points[i][0], y - points[i][1]));
  let left = share * lengths.reduce((a, b) => a + b, 0), i = 0;
  while (i < lengths.length - 1 && left > lengths[i]) left -= lengths[i++];
  const k = lengths[i] ? Math.min(1, left / lengths[i]) : 0, [a, b] = points[i], [x, y] = points[i + 1];
  return [a + (x - a) * k, b + (y - b) * k];
};

export function mount(root) {
  const svg = root.querySelector("svg"), slider = root.querySelector("input"), out = root.querySelector("[data-unsure]"),
    buttons = [...root.querySelectorAll("button[data-check]")], play = player(root);
  let unsure = 0, handed = [false, false];

  const draw = (quick) => {
    const both = handed[0] && handed[1];
    const flagged = both ? FLAGGED : TODAY, second = both ? unsure : 0, approved = N - flagged - second;
    const read = both ? flagged + second : N, allowed = limit(unsure / 100);
    slider.value = unsure; out.textContent = `${unsure}%`; slider.setAttribute("aria-valuetext", out.textContent);
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", handed[i]));

    const detour = ([x]) => handed[CHECKS.findIndex((c) => c[0] === x)] ? [] : [[x - 30, LINE], [x - 14, DESK], [x + 14, DESK], [x + 30, LINE]];
    const way = [[4, LINE], ...CHECKS.flatMap(detour)];
    // Where each receipt ends: the yard, its place there, and the track that leads to it.
    const yard = (count, y, branch) => Array.from({ length: count }, (_, s) => {
      const rows = Math.ceil(count / 10);
      return [...way, ...branch, [YARD + (s % 10) * 6, y - rows * 3 + Math.floor(s / 10) * 6]];
    });
    const trains = [
      ...yard(approved, LINE - 8, [[YARD - 4, LINE]]),
      ...yard(flagged, AUDIT, [[270, LINE], [294, AUDIT], [YARD - 4, AUDIT]]),
      ...yard(second, UNSURE, [[246, LINE], [288, UNSURE], [YARD - 4, UNSURE]]),
    ];
    // Receipts leave in a mixed order.
    const order = trains.map((track, i) => [track, (i * 37) % N]);

    let tracks = rail([[4, LINE], [YARD - 4, LINE]]) + rail([[270, LINE], [294, AUDIT], [YARD - 4, AUDIT]]);
    if (second) tracks += rail([[246, LINE], [288, UNSURE], [YARD - 4, UNSURE]]);
    CHECKS.forEach(([x, name, by], i) => {
      if (handed[i]) tracks += `<rect class="${by === "code" ? "dot" : "a"}" x="${x - 13}" y="${LINE - 10}" width="26" height="20"/>`;
      else tracks += rail(detour([x])) + `<circle class="dot" cx="${x}" cy="${DESK - 28}" r="5.5"/>`
        + path([[x - 10, DESK - 10], [x - 8, DESK - 18], [x, DESK - 20], [x + 8, DESK - 18], [x + 10, DESK - 10]], "launch");
      tracks += text(x, LINE + 28, name, "say") + text(x, LINE + 45, handed[i] ? `by ${by}` : "by a person", "say mute");
    });
    const verdict = !both ? "Today people miss 3% of needed audits"
      : allowed > 0 ? `Model may miss ${f(100 * allowed)}% of needed audits` : "No miss rate makes it pay";

    const long = quick ? .01 : TRAVEL + N * WAIT;
    play(long, (t) => {
      const end = t >= long;
      let dots = "";
      order.forEach(([track, turn]) => {
        const go = end ? 1 : (t - turn * WAIT) / TRAVEL;
        if (go <= 0) return;
        const [x, y] = along(track, Math.min(1, go));
        dots += `<rect class="data" x="${f(x - 2.5)}" y="${f(y - 2.5)}" width="5" height="5"/>`;
      });
      svg.innerHTML = tracks + dots
        + text(200, 16, `People handle ${read} of ${N}`, "say big") + text(200, 36, verdict, both && allowed <= 0 ? "say no" : "say")
        + text(4, LINE - 12, `${N} in`)
        + text(396, LINE - 46, `${approved} approved`, "end")
        + text(396, AUDIT + 20, `${flagged} to audit`, "end")
        + (second ? text(396, UNSURE + 36, `${second} unsure`, "end") : "");
    });
  };
  const go = steps(root, (step) => { [unsure] = STEPS[step]; handed = [STEPS[step][1], STEPS[step][1]]; draw(); });
  // The text follows what the reader has set.
  const follow = () => go(!(handed[0] && handed[1]) ? 0 : unsure >= 60 ? 3 : unsure ? 2 : 1, true);
  // A share of unsure receipts needs a model that says so: moving it hands both checks over.
  slider.oninput = () => { unsure = +slider.value; handed = [true, true]; follow(); draw(true); };
  buttons.forEach((button, i) => { button.onclick = () => { handed[i] = !handed[i]; follow(); draw(); }; });
  go(0);
}
