/* The opening picture of the foundations chapter: 100 receipts walk a footbridge of n steps. A plank the model walks
   has a gap, and some receipts drop through it; a plank handed to code is solid. Arrivals are 100 p^k for the k steps
   left to the model, the table of section 3.3. */
import { part, path, player, steps, text } from "/javascripts/scene.js";

const N = 100, LEFT = 62, RIGHT = 338, DECK = 122, FLOOR = 218, WALK = 3.6;
const STEPS = [[1, 95, 0], [20, 95, 0], [20, 99, 0], [20, 95, 15]];  // steps, sure per step in %, steps handed to code
const f = (n) => n.toFixed(1);
const noise = (i, k) => { const x = Math.sin(i * 12.9898 + k * 78.233) * 43758.5453; return x - Math.floor(x); };
// The gap a model step leaves at the start of its plank.
const hole = (wide) => Math.min(wide * .4, 18);
// Code planks are spread evenly along the bridge.
const byCode = (i, n, c) => Math.floor((i + 1) * c / n) > Math.floor(i * c / n);

export function mount(root) {
  const svg = root.querySelector("svg"), [count, sure] = root.querySelectorAll("input"),
    nOut = root.querySelector("[data-n]"), pOut = root.querySelector("[data-p]"),
    hand = root.querySelector("button[data-hand]"), back = root.querySelector("button[data-back-step]"), play = player(root);
  let n = 1, p = 95, code = 0;

  const draw = (quick) => {
    const wide = (RIGHT - LEFT) / n, share = p / 100, kept = share ** (n - code), arrive = Math.round(N * kept);
    // Which receipt drops where: after k model steps round(100 p^k) are left.
    const fall = [];
    let left = N, k = 0;
    const order = [...Array(N).keys()].sort((a, b) => noise(a, 1) - noise(b, 1));
    for (let i = 0; i < n; i++) {
      if (byCode(i, n, code)) continue;
      const next = Math.round(N * share ** ++k);
      for (; left > next; left--) fall[order[left - 1]] = i;
    }
    const piles = Array(n).fill(0), seats = fall.map((i) => i === undefined ? 0 : piles[i]++);
    let across = 0;
    const receipts = [...Array(N).keys()].map((r) => {
      // Both banks hold their receipts ten to a row, so a count can be read off.
      const seat = (x, s) => [x + (s % 10) * 5.6, DECK - 6 - Math.floor(s / 10) * 6];
      const start = seat(3, r), at = fall[r];
      if (at === undefined) {
        return { start, end: seat(RIGHT + 4, across++) };
      }
      const per = Math.max(1, Math.floor((wide - 1) / 5)), x = LEFT + at * wide + (wide - per * 5) / 2 + (seats[r] % per) * 5;
      return { start, gap: LEFT + at * wide + hole(wide) / 2, end: [x, FLOOR - 5 - Math.floor(seats[r] / per) * 5], small: true };
    });

    const names = `${n === 1 ? "1 step" : `${n} steps`}, ${code ? `${code} by code (solid)` : `all by the model`}`;
    let bridge = path([[0, DECK], [LEFT, DECK], [LEFT, FLOOR]], "goal", 1) + path([[400, DECK], [RIGHT, DECK], [RIGHT, FLOOR]], "goal", 1)
      + path([[LEFT, FLOOR], [RIGHT, FLOOR]], "wire", 1);
    for (let i = 0; i < n; i++) {
      const x = LEFT + i * wide, gap = byCode(i, n, code) ? 0 : hole(wide);
      bridge += `<rect class="${gap ? "a" : "dot"}" x="${f(x + gap + .5)}" y="${DECK}" width="${f(wide - gap - 1)}" height="10"/>`;
    }
    nOut.textContent = count.value = n; pOut.textContent = `${p}%`; sure.value = p;
    count.setAttribute("aria-valuetext", names); sure.setAttribute("aria-valuetext", `${p}% per model step`);
    hand.disabled = code >= n; back.disabled = !code;

    const long = quick ? .01 : WALK;
    play(long, (t) => {
      const end = t >= long;
      let dots = "", there = 0;
      receipts.forEach(({ start, gap, end: to, small }, r) => {
        const wait = noise(r, 2) * .9, go = end ? 1 : part(t, wait, wait + 2.2), lane = DECK - 5 - noise(r, 3) * 12;
        let x, y;
        if (small) {
          // Along the deck to its gap, then straight down to the pile.
          const length = gap - start[0], walked = go * (RIGHT - start[0]);
          const drop = end ? 1 : Math.max(0, Math.min(1, (walked - length) / 60));
          [x, y] = walked < length ? [start[0] + walked, lane] : [gap + (to[0] - gap) * drop, lane + (to[1] - lane) * drop * drop];
        } else {
          x = start[0] + (to[0] - start[0]) * go;
          y = go <= 0 ? start[1] : go >= 1 ? to[1] : lane;
          if (go >= 1) there++;
        }
        const size = small && y > DECK + 8 ? 4 : 5;
        dots += `<rect class="${small && y > DECK ? "launch" : "data"}" x="${f(x)}" y="${f(y)}" width="${size}" height="${size}"/>`;
      });
      svg.innerHTML = bridge + dots
        + text(200, 18, `${f(100 * kept)}% arrive`, "say big") + text(200, 38, names, "say")
        + text(4, FLOOR + 20, `${N} receipts set out`) + text(396, FLOOR + 20, `${end ? arrive : there} arrive`, "end strong")
        + (arrive < N && end ? text(200, FLOOR + 20, `${N - arrive} fell`, "say no") : "");
    });
  };
  const go = steps(root, (step) => { [n, p, code] = STEPS[step]; draw(); });
  // The text follows what the reader has set.
  const follow = () => go(code ? 3 : n <= 2 ? 0 : p >= 98 ? 2 : 1, true);
  const set = (quick) => { follow(); draw(quick); };
  count.oninput = () => { n = +count.value; code = Math.min(code, n); set(true); };
  sure.oninput = () => { p = +sure.value; set(true); };
  hand.onclick = () => { code = Math.min(n, code + 5); set(); };
  back.onclick = () => { code = Math.max(0, code - 5); set(); };
  go(0);
}
