/* The opening picture of FDE chapter 5: receipts pass under a reading glass that follows the CSP-1 rule,
   and a curve keeps the long-run share of wrong receipts that gets through (section 3.3). */
import { player, steps, text } from "/javascripts/scene.js";

const RATES = [.005, .01, .02, .04, .06, .08, .1, .14];  // how often the system is wrong
const RUN = 50, EVERY = 10;  // good in a row before sampling, and one in how many is then read
const STEPS = [[2, 100], [3, 100], [7, 100], [7, 70]];  // index of RATES, catch rate in percent
const GLASS = 232, GAP = 34, PACE = 62;  // the glass, the room for a receipt, and receipts in one play
const X = 40, Y = 270, W = 352, H = 100, PMAX = .15, OUTMAX = .1;

// Long run: the share read, and the share of receipts that leaves wrong. A missed error looks good to the rule.
function long(p, c) {
  const seen = p * c, clean = (1 - seen) ** RUN, full = (1 - clean) / (seen * clean), sample = EVERY / seen;
  const read = (full + sample / EVERY) / (full + sample);
  return { read, out: p * (1 - c * read) };
}
const LIMIT = Math.max(...Array.from({ length: 1400 }, (_, i) => long((i + 1) / 10000, 1).out));  // 2.16%

// A short stretch of the line for the eye: which receipts are wrong is made up, the rule is the real one.
// Each step's stretch shows its own moment: the first 50, a find, a bad run.
function stretch(step, p, c) {
  const bad = new Set(step === 0 ? [] : step === 1 ? [59] : Array.from({ length: 90 }, (_, i) => i).filter((i) => (i * 61 + 1) % 100 < Math.round(100 * p)));
  let full = step !== 1, good = 0, since = 0, errors = 0;
  return Array.from({ length: 90 }, (_, i) => {
    const read = full || ++since === EVERY || (step === 1 && i === 59);
    if (read && !full) since = 0;
    const wrong = bad.has(i), caught = wrong && read && (errors++ * 37) % 100 < Math.round(100 * c);
    if (full) { good = caught ? 0 : good + 1; if (good >= RUN) { full = false; since = 0; } }
    else if (caught) { full = true; good = 0; }
    return { read, wrong, caught, full, good };
  });
}

export function mount(root) {
  const svg = root.querySelector("svg"), rate = root.querySelector("[data-wrong]"), sharp = root.querySelector("[data-catch]");
  const [outP, outC] = [root.querySelector("[data-p]"), root.querySelector("[data-c]")], play = player(root);
  let scene = 0;
  const pct = (v, digits = 2) => `${(100 * v).toFixed(digits)}%`, short = (p) => `${+(100 * p).toFixed(1)}%`;
  const spot = (p, out) => `${(X + p / PMAX * W).toFixed(1)} ${(Y - Math.min(out, OUTMAX) / OUTMAX * H).toFixed(1)}`;
  const curve = (c) => "M" + Array.from({ length: 70 }, (_, i) => spot((i + 1) * .002, long((i + 1) * .002, c).out)).join("L");

  const slip = (x, y, c) => `<path class="${c}" d="M${x - 13} ${y}h26v40l-4.3 -4l-4.3 4l-4.4 -4l-4.4 4l-4.3 -4l-4.3 4Z"/><path class="wire" d="M${x - 7} ${y + 10}h14M${x - 7} ${y + 18}h14"/>`;
  const draw = () => {
    const p = RATES[rate.value], c = sharp.value / 100, now = long(p, c), line = stretch(scene, p, c);
    outP.textContent = short(p); outC.textContent = `${sharp.value}% of errors`;
    rate.setAttribute("aria-valuetext", short(p)); sharp.setAttribute("aria-valuetext", `${sharp.value}%`);
    const ceiling = curve(c), limit = (Y - LIMIT / OUTMAX * H).toFixed(1), [dx, dy] = spot(p, now.out).split(" ");
    play(4.5, (t) => {
      const done = t / 4.5 * PACE, at = line[Math.min(line.length - 1, Math.floor(done))];
      const slips = line.map((r, i) => {
        const x = GLASS + (done - i) * GAP;
        if (x < 4 || x > 388) return "";
        const passed = x >= GLASS;
        return slip(+x.toFixed(1), 48, r.wrong && !(passed && r.caught) ? "wrong" : "a")
          + (!passed || !r.read ? "" : r.caught ? `<path class="hot" d="M${(x - 5).toFixed(1)} 94l10 10m0 -10l-10 10"/>`
            : `<path class="goal" d="M${(x - 6).toFixed(1)} 98l4 5l8 -10"/>`);
      }).join("");
      const r = at.full ? 44 : 22;
      svg.innerHTML = text(0, 18, at.full ? "reading every one" : "reading 1 in 10", "big")
        + `<text class="end mute" x="398" y="18">${at.full ? `${Math.min(RUN, at.good)} of ${RUN} good in a row` : "until one is bad"}</text>`
        + slips + `<circle class="scan" cx="${GLASS}" cy="68" r="${r}"/><path class="goal" d="M${GLASS - r * .71} ${68 + r * .71}l-15 15"/>`
        + text(0, 40, "in", "mute") + `<text class="end mute" x="398" y="40">out</text>`
        + text(0, 134, "people read", "mute") + text(0, 156, pct(now.read, 1), "big")
        + `<text class="end mute" x="398" y="134">wrong ones that get out</text><text class="end big${now.out > LIMIT + 1e-6 ? " no" : ""}" x="398" y="156">${pct(now.out)}</text>`
        + `<path class="wire" d="M${X} ${Y - H}V${Y}H${X + W}"/><path class="rest" d="M${spot(0, 0)}L${spot(OUTMAX, OUTMAX)}"/>`
        + `<path class="masked wire" d="M${X} ${limit}H${X + W}"/><path class="hot" d="${ceiling}"/>`
        + `<circle class="ball" cx="${dx}" cy="${dy}" r="5.5"/>`
        + text(X + 112, Y - H + 10, "no review", "mute") + text(352, +limit + (long(.13, c).out > LIMIT ? 16 : -6), `limit ${pct(LIMIT)}`, "say")
        + `<text class="end mute" x="${X - 5}" y="${Y - H + 5}">10%</text><text class="end mute" x="${X - 5}" y="${Y + 5}">0</text>`
        + text(X, Y + 20, "0", "mute") + `<text class="end mute" x="398" y="${Y + 20}">15% of receipts wrong</text>`;
    });
  };
  const go = steps(root, (step) => { scene = step; [rate.value, sharp.value] = STEPS[step]; draw(); });
  // The text follows what the reader sets.
  const said = () => {
    scene = sharp.value < 100 ? 3 : RATES[rate.value] >= .1 ? 2 : RATES[rate.value] >= .03 ? 1 : 0;
    go(scene, true);
    draw();
  };
  rate.oninput = sharp.oninput = said;
  go(0);
}
