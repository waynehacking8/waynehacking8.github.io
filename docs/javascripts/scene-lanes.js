/* The time line inside the post on one engineer with many agents: two hours, a row for you and one for each agent.
   One person serves the agents in the order in which they become ready. The rows show a run of that queue; the numbers
   beside it are its long-run averages (for irregular times those of M/M/1//N). */
import { steps } from "/javascripts/scene.js";

const WORK = 30, SEEN = 120;  // minutes alone, minutes shown
const STEPS = [[1, 10, false], [4, 10, false], [8, 10, false], [8, 4, false], [8, 4, true]];

function average(n, mine, uneven) {
  if (!uneven) { const round = Math.max(WORK + mine, n * mine); return { rate: 60 * n / round, wait: round - WORK - mine }; }
  let term = 1, sum = 1;
  for (let k = 0; k < n; k++) { term *= (n - k) * mine / WORK; sum += term; }
  const rate = 60 / mine * (1 - 1 / sum);
  return { rate, wait: 60 * n / rate - WORK - mine };
}

/* The rows of one run: [kind, from, to] for each agent and for you, cut to the two hours that begin at `from`. */
function run(n, mine, uneven, seed, from) {
  const random = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const time = (mean) => uneven ? -mean * Math.log(1 - random()) : mean;
  const agents = Array.from({ length: n }, (_, i) => ({ since: 0, ready: uneven ? time(WORK) : i * Math.max(mine, (WORK + mine) / n), rows: [] })), you = [];
  const put = (rows, kind, a, b, who) => { a = Math.max(0, a - from); b = Math.min(SEEN, b - from); if (b - a > 0.01) rows.push([kind, a, b, who]); };
  let free = 0;
  while (free < from + SEEN) {
    const i = agents.reduce((best, a, k) => a.ready < agents[best].ready ? k : best, 0), a = agents[i], start = Math.max(free, a.ready), end = start + time(mine);
    put(a.rows, "alone", a.since, a.ready); put(a.rows, "waits", a.ready, start); put(a.rows, "with", start, end); put(you, "idle", free, start); put(you, "with", start, end, i);
    a.since = free = end; a.ready = end + time(WORK);
  }
  for (const a of agents) { put(a.rows, "alone", a.since, a.ready); if (a.ready < from + SEEN) put(a.rows, "waits", a.ready, from + SEEN); }
  return { agents: agents.map((a) => a.rows), you };
}

/* Two hours of random times can be far from the average, so an ordinary stretch is looked for. */
function ordinary(n, mine) {
  const { rate, wait } = average(n, mine, true), sum = (rows, kind) => rows.reduce((s, [k, a, b]) => s + (k === kind ? b - a : 0), 0);
  let best, least = Infinity;
  for (let seed = 1; seed <= 60; seed++) {
    const r = run(n, mine, true, seed, 300), off = Math.abs(sum(r.you, "with") / SEEN - rate * mine / 60) + Math.abs(r.agents.reduce((s, a) => s + sum(a, "waits"), 0) / SEEN - rate * wait / 60);
    if (off < least) { least = off; best = r; }
  }
  return best;
}

export async function mount(root) {
  const box = root.querySelector(".lanes"), [many, long] = root.querySelectorAll("input"), odd = root.querySelector("[data-uneven]"), [rate, wait, idle] = root.querySelectorAll("dd");
  let now = [];
  const text = (n) => +n.toFixed(1);
  const row = (name, parts, own = "") => `<div class="lanes__row ${own}"><span>${name}</span><div class="lanes__time">${parts.map(([kind, a, b]) => `<i class="is-${kind}" style="left:${a / SEEN * 100}%;width:${(b - a) / SEEN * 100}%"></i>`).join("")}</div></div>`;

  function draw(n, mine, uneven) {
    now = [n, mine, uneven];
    const r = uneven ? ordinary(n, mine) : run(n, mine, false, 1, 480), c = average(n, mine, uneven), spare = Math.round(100 * (1 - c.rate * mine / 60));
    box.innerHTML = row("you", r.you, "is-you") + r.agents.map((a, i) => row(`<b>agent </b>${i + 1}`, a)).join("") + `<div class="lanes__axis"><span>0</span><span>1 hour</span><span>2 hours</span></div>`;
    many.value = n; long.value = mine; many.previousElementSibling.textContent = n; long.previousElementSibling.textContent = `${mine} min`; odd.setAttribute("aria-pressed", uneven);
    rate.textContent = text(c.rate); wait.textContent = `${text(c.wait)} min`; wait.classList.toggle("is-hot", c.wait > 5); idle.textContent = `${spare}%`;
  }
  const go = steps(root, (step) => draw(...STEPS[step]));
  const set = () => {
    draw(+many.value, +long.value, odd.getAttribute("aria-pressed") === "true");
    const same = STEPS.findIndex((s) => String(s) === String(now)); if (same >= 0) go(same, true);
  };
  many.oninput = long.oninput = set;
  odd.onclick = () => { odd.setAttribute("aria-pressed", odd.getAttribute("aria-pressed") !== "true"); set(); };
  go(0);
}
