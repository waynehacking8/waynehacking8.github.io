/* The opening picture of the software factory post: a trigger starts an agent, and each run ends in a pull
   request. Unchecked ones go to your heap, which you work off one at a time; checked ones merge by themselves.
   All timings are schematic. */
import { mix, part, path, player, steps, text } from "/javascripts/scene.js";

const LONG = 6, FLY = .5, REVIEW = 1.1, CHECK = .45;  // seconds
const RATE = [["when you ask", 1.8], ["often", .6], ["all the time", .22]];  // words, seconds between runs
const STEPS = [[0, 0], [2, 0], [0, 1], [2, 1]];  // rate, the agent checks itself
const FLOOR = 266, AGENT = [200, 64];
const SLOTS = [6, 5, 4, 3, 2, 1].flatMap((n, row) => Array.from({ length: n }, (_, i) =>
  [176 + (i - (n - 1) / 2) * 40 + (row % 2 ? 3 : -2), FLOOR - 13 - row * 22, ((i * 7 + row * 5) % 9 - 4) * 2.2]));
const YOU = [42, 160], MERGED = (i) => [360, FLOOR - 7 - i * 5.6, 0];

/* A pull request: a sheet with a few lines on it, rust while nobody has checked it. */
const sheet = (x, y, turn, slop) => `<g transform="translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${turn.toFixed(1)})">`
  + `<rect class="${slop ? "launch" : "a"}" x="-19" y="-12" width="38" height="24"/>`
  + `<path class="${slop ? "slop" : "wire"}" d="M-13 -5h17M-13 0h26M-13 5h12"/></g>`;
const fly = (from, to, k, turn = 0) => [mix(from[0], to[0], k), mix(from[1], to[1], k) - 46 * Math.sin(k * Math.PI), turn * k];

/* Every run of the drawing, worked out before it plays: when each pull request lands, is picked up and is merged. */
function plan(gap, checks) {
  const runs = [], waiting = [];
  for (let t = .2; t < LONG - 1; t += gap) runs.push({ born: t, landed: t + FLY });
  if (checks) {
    runs.forEach((r, i) => { r.merged = r.born + CHECK + FLY; r.place = i; });
    return runs;
  }
  let free = 0, next = 0, merged = 0;
  for (let t = 0; t <= LONG + .001; t += .02) {
    while (next < runs.length && runs[next].landed <= t) {
      const taken = new Set(waiting.map((r) => r.slot));
      runs[next].slot = SLOTS.findIndex((_, i) => !taken.has(i));
      waiting.push(runs[next++]);
    }
    if (t >= free && waiting.length) {
      const top = waiting.reduce((a, b) => (b.slot > a.slot ? b : a));
      waiting.splice(waiting.indexOf(top), 1);
      top.picked = t; free = t + REVIEW; top.merged = free + FLY; top.place = merged++;
    }
  }
  return runs;
}

export function mount(root) {
  const svg = root.querySelector("svg"), rate = root.querySelector("input"), out = root.querySelector("[data-rate]"), own = root.querySelector("[aria-pressed]"), play = player(root);
  let now = [0, 0];

  const draw = () => {
    const [often, checks] = now, [words, gap] = RATE[often], runs = plan(gap, checks);
    rate.value = often; out.textContent = words; rate.setAttribute("aria-valuetext", words); own.setAttribute("aria-pressed", !!checks);
    play(LONG, (t) => {
      const end = t >= LONG;
      let heap = "", moving = "", done = "", held = false, waiting = 0, working = null;
      for (const r of runs) {
        if (t < r.born) continue;
        if (t >= r.merged) done += sheet(...MERGED(r.place), false);
        else if (checks) {
          if (t < r.born + CHECK) working = (t - r.born) / CHECK;
          else moving += sheet(...fly([AGENT[0] + 40, AGENT[1] + 30], MERGED(r.place), part(t, r.born + CHECK, r.merged)), false);
        } else if (t < r.landed) moving += sheet(...fly([AGENT[0], AGENT[1] + 34], SLOTS[r.slot], part(t, r.born, r.landed), SLOTS[r.slot][2]), true);
        else if (r.picked === undefined || t < r.picked) { heap += sheet(...SLOTS[r.slot], true); waiting++; }
        else if (t < r.picked + REVIEW) { held = true; moving += sheet(...fly(SLOTS[r.slot], YOU, part(t, r.picked, r.picked + .3)), true); }
        else moving += sheet(...fly(YOU, MERGED(r.place), part(t, r.picked + REVIEW, r.merged)), true);
      }
      // The trigger: a hand-started run or a clock that fires by itself.
      const since = runs.filter((r) => r.born <= t).pop(), pulse = since ? t - since.born : 9;
      const spin = often ? Math.min(t, LONG - 1) * (often === 2 ? 9 : 3.5) : 0;
      const trigger = `<rect class="${pulse < .25 ? "data" : "a"}" x="8" y="36" width="104" height="52"/>`
        + (often ? `<circle class="sound" cx="30" cy="62" r="13"/>` + path([[30, 62], [30 + 10 * Math.sin(spin), 62 - 10 * Math.cos(spin)]], "goal", 1) + path([[30, 62], [36, 62]], "goal", 1) + text(76, 67, "auto", "say")
          : text(60, 67, "you ask", "say"));
      const ring = checks ? `<circle class="wire" cx="${AGENT[0]}" cy="${AGENT[1]}" r="38"/>` + path([[AGENT[0] - 6, 20], [AGENT[0] + 2, 26], [AGENT[0] - 6, 32]], "wire", 1)
        + (working === null ? "" : `<circle class="ball" cx="${(AGENT[0] + 38 * Math.sin(working * 2 * Math.PI)).toFixed(1)}" cy="${(AGENT[1] - 38 * Math.cos(working * 2 * Math.PI)).toFixed(1)}" r="6"/>`) : "";
      const agent = ring + `<rect class="top" x="${AGENT[0] - 33}" y="${AGENT[1] - 19}" width="66" height="38"/>` + text(AGENT[0], AGENT[1] + 5, "agent", "say");
      const you = `<circle class="${held ? "data" : "a"}" cx="42" cy="199" r="18"/>` + path([[9, FLOOR], [14, 234], [28, 222], [56, 222], [70, 234], [75, FLOOR]], held ? "data" : "a");
      const said = checks ? "nothing waits for you" : !end ? "waiting for you" : waiting ? "the heap keeps growing" : "you keep up";
      svg.innerHTML = text(60, 26, "Trigger", "say") + text(AGENT[0], 14, checks ? "writes and checks" : "writes only", "say")
        + path([[114, 62], [checks ? 164 : 167, 62]], "wire", 1) + path([[157, 56], [165, 62], [157, 68]], "wire", 1)
        + trigger + agent + you
        + path([[8, FLOOR], [392, FLOOR]], "floor", 1) + done + heap + moving
        + text(42, 138, held ? "you, reading" : "you", "say") + text(360, 112, "merged", "say") + text(190, FLOOR + 22, said, said === "the heap keeps growing" ? "say no" : "say");
    });
  };
  const go = steps(root, (step) => { now = [...STEPS[step]]; draw(); });
  const set = (often, checks) => { now = [often, checks]; go(checks * 2 + +(often > 0), true); draw(); };
  rate.oninput = () => set(+rate.value, now[1]);
  own.onclick = () => set(now[0], 1 - now[1]);
  go(0);
}
