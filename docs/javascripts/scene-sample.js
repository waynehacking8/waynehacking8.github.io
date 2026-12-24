/* The opening picture of FDE chapter 3: what the two error rates could be after so many labeled receipts.
   The cost model and the priors are those of sections 4.1 and 6.2; the shares are integrated, not sampled. */
import { mix, part, path, player, steps, text } from "/javascripts/scene.js";

// Cheaper than today only where 1.9 fp + 1.4 fn <= 0.277 (at $0.003 a receipt).
const FP = 1.9, FN = 1.4, ROOM = .277;
const SIZES = [20, 40, 60, 80, 100, 120, 160, 200, 250, 300, 400, 500];  // 40% of them should be audited
const STEPS = [0, 0, 2, 5, 8];  // the size shown at each step, as an index of SIZES
const CELLS = 2000, DOTS = 300, TOP = .4;  // the chart ends at 40% on both sides
const X = 44, Y = 256, W = 344, H = 196;

// A Beta(a, b) rate on a grid even in its square root, which stays finite for the Jeffreys prior's a = 0.5.
function beta(a, b) {
  const mass = [], upto = [0];
  for (let i = 0; i < CELLS; i++) { const t = (i + .5) / CELLS; mass.push(t ** (2 * a - 1) * (1 - t * t) ** (b - 1)); }
  const all = mass.reduce((s, m) => s + m);
  mass.forEach((m, i) => { mass[i] = m / all; upto.push(upto[i] + mass[i]); });
  const at = (i) => ((i + .5) / CELLS) ** 2;
  const below = (rate) => { const k = Math.sqrt(Math.max(0, rate)) * CELLS, i = Math.min(CELLS - 1, Math.floor(k)); return Math.min(1, upto[i] + (k - i) * mass[i]); };
  const rate = (share) => {  // the rate that so much of the distribution lies under
    let low = 0, high = CELLS;
    while (high - low > 1) { const mid = (low + high) >> 1; if (upto[mid] < share) low = mid; else high = mid; }
    return ((low + (share - upto[low]) / mass[low]) / CELLS) ** 2;
  };
  return { mass, at, below, rate };
}
// What n receipts showed: none missed, one in twelve of the others wrongly flagged (whole receipts).
function seen(n) {
  const audit = .4 * n, rest = n - audit, wrong = Math.floor(n / 20);
  const rates = (prior) => [beta(prior, audit + prior), beta(wrong + prior, rest - wrong + prior)];
  const cheaper = ([fn, fp]) => fn.mass.reduce((s, m, i) => s + m * fp.below((ROOM - FN * fn.at(i)) / FP), 0);
  const uniform = rates(1), [low, high] = [uniform, rates(.5)].map((r) => Math.round(100 * cheaper(r)));
  return { n, audit, rest, wrong, uniform, low, high };
}
const halton = (i, base) => { let f = 1, r = 0; for (; i; i = Math.floor(i / base)) { f /= base; r += f * (i % base); } return r; };

export function mount(root) {
  const svg = root.querySelector("svg"), slider = root.querySelector("input"), out = root.querySelector("[data-n]"), play = player(root);
  const known = new Map(), read = (index) => known.get(index) || known.set(index, seen(SIZES[index])).get(index);
  const spot = (fn, fp) => [X + fn / TOP * W, Y - fp / TOP * H];
  const shares = Array.from({ length: DOTS }, (_, i) => [halton(i + 1, 2), halton(i + 1, 3)]);
  let shown = null, open = false;  // where the dots are now, and whether the cloud is out

  const draw = () => {
    const s = read(+slider.value), mean = [0, s.wrong / s.rest], home = spot(...mean);
    out.textContent = s.n;
    slider.setAttribute("aria-valuetext", `${s.n} receipts`);
    root.querySelectorAll("[data-count]").forEach((e) => { e.textContent = s.n; });
    root.querySelectorAll("[data-sure]").forEach((e) => { e.textContent = `${s.low}% to ${s.high}%`; });
    const to = shares.map(([u, v]) => open ? [s.uniform[0].rate(u), s.uniform[1].rate(v)] : mean);
    const from = shown || to;
    const cost = 100000 + 1900000 * mean[1] + 3000, money = (c) => `$${Math.round(c).toLocaleString("en-US")}`;
    play(1.1, (t) => {
      const k = part(t, 0, 1.1);
      shown = to.map(([fn, fp], i) => [mix(from[i][0], fn, k), mix(from[i][1], fp, k)]);
      const dots = open ? shown.filter(([fn, fp]) => fn <= TOP && fp <= TOP).map(([fn, fp]) => {
        const [x, y] = spot(fn, fp);
        return `<circle class="${FP * fp + FN * fn <= ROOM ? "dot" : "wrong"}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="2.1"/>`;
      }).join("") : "";
      const corner = [spot(0, 0), spot(ROOM / FN, 0), spot(0, ROOM / FP)];
      svg.innerHTML = (open ? text(0, 22, `${s.low}% to ${s.high}%`, "big") + `<text class="end" x="398" y="22">sure it is cheaper</text>`
          : text(0, 22, `${money(cost)} a year`, "big") + `<text class="end" x="398" y="22">today $380,000</text>`)
        + text(0, 43, `0 of ${s.audit} missed, ${s.wrong} of ${s.rest} wrongly flagged`, "mute")
        + path(corner, "data") + path([[X, Y - H], [X, Y], [X + W, Y]], "wire", true) + dots
        + `<circle class="goal" cx="${home[0]}" cy="${home[1].toFixed(1)}" r="6"/>`
        + (open ? "" : path([[home[0] + 5, home[1] - 5], [X + 96, home[1] - 38]], "wire", true) + text(X + 132, home[1] - 39, "seen so far", "say"))
        + text(X + 112, Y - 9, "cheaper", "say") + text(X + W - 36, Y - H + 8, "costs more", "say no")
        + text(X + 8, Y - H + 8, "wrongly flagged", "mute") + `<text class="end mute" x="${X - 5}" y="${Y - H / 2 + 5}">20%</text><text class="end mute" x="${X - 5}" y="${Y - H + 8}">40%</text>`
        + [0, .2, .4].map((r) => `<text class="mute" text-anchor="middle" x="${spot(r, 0)[0]}" y="${Y + 19}">${r * 100}%</text>`).join("")
        + `<text class="end mute" x="398" y="${Y + 40}">receipts missed</text>`;
    });
  };
  const go = steps(root, (step) => { slider.value = STEPS[step]; open = step > 0; draw(); });
  // The text follows what the reader sets: the step is the one that says what this many receipts show.
  slider.oninput = () => {
    open = true;
    const { low } = read(+slider.value);
    go(low >= 95 ? 4 : low >= 80 ? 3 : low >= 60 ? 2 : 1, true);
    draw();
  };
  go(0);
}
