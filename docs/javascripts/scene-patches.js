/* The picture on the Patches page: five merged patches, each with its own mechanism, drawn twice on one clock:
   the code before it above, with it below. Numbers are those of the pull requests the texts link to. */
import { mix, part, player, steps, text } from "/javascripts/scene.js";

const LONG = 5, LANES = [["before", 0], ["with the patch", 156]];
const end = (y, words, c = "") => `<text class="end ${c}" x="398" y="${y}">${words}</text>`;
const mid = (x, y, words, c = "") => `<text class="${c}" text-anchor="middle" x="${x.toFixed(1)}" y="${y.toFixed(1)}">${words}</text>`;
const rect = (x, y, w, h, c, more = "") => `<rect class="${c}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(0, w).toFixed(1)}" height="${Math.max(0, h).toFixed(1)}" ${more}/>`;
const thousands = (n) => Math.round(n).toLocaleString("en-US");

const gpuX = (i) => 48 + 101 * i;

/* One GPU sends its data to all the others. `from` is the GPU the code really sends from. */
function broadcast(t, y, fixed, root) {
  const from = fixed ? root : 0, x = gpuX, top = y + 72;
  let out = "";
  for (let i = 0; i < 4; i++) {
    const got = i === from ? 1 : part(t, 1.9, 2.1), right = i === root ? got < 1 || from === root : got === 1 && from === root;
    out += `${rect(x(i) - 30, top - 4, 60, 50, "sound")}${rect(x(i) - 21, top + 5, 42, 32, right ? "wrong" : "rest")}`
      + mid(x(i), top + 62, i === root ? `GPU ${i}, root` : `GPU ${i}`, i === root ? "strong" : "mute");
    if (i === from) continue;
    const k = part(t, .7, 1.9), high = 20 + 8 * Math.abs(i - from), a = x(from), b = x(i);
    out += `<path class="wire" d="M${a} ${top - 6}Q${(a + b) / 2} ${top - 6 - 2 * high} ${b} ${top - 6}"/>`;
    if (k > 0 && k < 1) out += rect(mix(a, b, k) - 8, top - 12 - 4 * high * k * (1 - k), 16, 12, from === root ? "wrong" : "sound");
  }
  return [out, from === root ? "all have the root's data" : "all have GPU 0's data", from !== root];
}

/* The list of a request's token ids, and the copy that goes into the report. */
function copy(t, y, fixed) {
  const from = 8, wide = 372, last = 14, top = y + 38, k = fixed ? 1 : part(t, .5, 4.4), cells = [];
  for (let x = from + last; x < from + wide - last; x += last) cells.push(`M${x} ${top}v24`);
  const drop = fixed ? part(t, .5, 1.1) : 1, head = from + wide * k;
  const out = rect(from, top, wide - last, 24, "data") + rect(from + wide - last, top, last, 24, "wrong") + `<path class="slop" d="${cells.join("")}"/>`
    + text(from, top + 88, "copied into the report", "mute")
    + (fixed ? rect(from + wide - last, top + 44 * drop, last, 24, "wrong")
      : rect(from, top + 44, Math.min(head - from, wide - last), 24, "data") + (k === 1 ? rect(from + wide - last, top + 44, last, 24, "wrong") : "")
        + (k < 1 ? `<path class="hot" d="M${head.toFixed(1)} ${top - 6}v80"/>` : ""));
  return [out + end(top + 88, `${thousands(fixed ? 16 * drop : 128000 * k)} token ids`, "strong"), fixed ? "0.003 ms" : "about 9 ms", !fixed];
}

/* Six calls. A kernel is compiled for the workspace of its call, and is of no use with a larger one. */
const CALLS = [1, 4, 16, 1, 4, 16];
const TIMES = [[2243.4, 2327.4, 2904.6, 1894.5, 1918.5, .5], [2234.3, 2299.3, 2871.7, .5, .4, .3]], ROWS = [[8, 32, 128, 128, 128, 128], [128, 128, 128, 128, 128, 128]];
function compile(t, y, fixed) {
  const times = TIMES[+fixed], rows = ROWS[+fixed], foot = y + 98;
  let out = `<path class="floor" d="M56 ${foot}H398"/>` + text(0, foot + 17, "tokens", "mute") + text(0, foot + 34, "rows", "mute"), wait = 0;
  times.forEach((ms, i) => {
    const x = 84 + 57 * i, k = part(t, .3 + .7 * i, .9 + .7 * i), high = 62 * ms / 3000, built = ms > 10;
    wait += ms * k;
    out += `<g opacity="${(.25 + .75 * Math.min(1, 4 * k)).toFixed(2)}">${mid(x, foot + 17, CALLS[i], "strong")}${mid(x, foot + 34, rows[i], i && rows[i] !== rows[i - 1] ? "no" : "mute")}</g>`
      + (built ? rect(x - 15, foot - high * k, 30, high * k, i > 2 ? "wrong" : "data") : k ? `<circle class="dot" cx="${x}" cy="${foot - 7}" r="${(4 * k).toFixed(1)}"/>` : "");
  });
  return [out, `${(wait / 1000).toFixed(1)} s compiling`, !fixed];
}

/* The router calls a worker, and waits twice as long after each call that fails. */
const TRIES = [0, .2, .6, 1.4, 3, 6.2, 12.6, 25.4], REMOVED = 1;
function retry(t, y, fixed) {
  const x = (s) => 12 + 14.2 * s, foot = y + 104, now = 27 * part(t, .3, 4.6), stop = fixed ? Math.min(now, REMOVED) : Math.min(now, 25.4);
  let out = `<path class="floor" d="M8 ${foot}H398"/>`;
  for (const s of [0, 5, 10, 15, 20, 25]) out += mid(x(s), foot + 18, s === 25 ? "25 s" : s, "mute");
  out += `<path class="rest" d="M${x(REMOVED)} ${foot}V${y + 36}"/>` + (now >= REMOVED ? text(x(REMOVED) + 6, y + 45, "worker removed", "mute") : "");
  const height = (gap) => 5 + 4.2 * gap;
  TRIES.forEach((at, i) => {
    if (at <= stop) out += `<circle class="${at > REMOVED ? "wrong" : "dot"}" cx="${x(at).toFixed(1)}" cy="${foot}" r="${at < REMOVED ? 2.8 : 4.5}"/>`;
    const next = TRIES[i + 1], k = next ? Math.min(1, (stop - at) / (next - at)) : 0;
    if (k <= 0) return;
    const spots = Array.from({ length: 25 }, (_, n) => n / 24 * k).map((q) => `${x(mix(at, next, q)).toFixed(1)} ${(foot - 4 * height(next - at) * q * (1 - q)).toFixed(1)}`);
    out += `<path class="${at >= .6 ? "hot" : "wire"}" style="stroke-width:1.8" d="M${spots.join("L")}"/>`;
    if (k < 1 && !(fixed && now > REMOVED)) { const [bx, by] = spots.at(-1).split(" "); out += `<circle class="ball" cx="${bx}" cy="${by}" r="5.5"/>`; }
  });
  const calls = TRIES.filter((at) => at <= stop).length;
  return [out, fixed && now > REMOVED ? "stops at once" : `${calls} ${calls === 1 ? "call" : "calls"}${calls === TRIES.length ? " in 25 s" : ""}`, !fixed];
}

/* Seven blocks wait at a gate until the count is full. The seventh looks at the count later than the others. */
function gate(t, y, fixed) {
  const door = 205, mark = fixed ? 0 : 1;  // before: the first one out empties the count
  const out = [`<path class="goal" d="M${door} ${y + 30}v78"/>`];
  let come = 0, gone = 0;
  const wipe = fixed ? 4.1 : 2.75;
  for (let i = 0; i < 7; i++) {
    const here = .3 + .2 * i, look = i === 6 ? 3.3 : 2.1 + .08 * i, stuck = mark && i === 6;
    come += t >= here + .5; gone += !stuck && t >= look + .6;
    const inn = part(t, here, here + .5), off = stuck ? 0 : part(t, look, look + .6), cy = y + 36 + 11 * i;
    const cx = mix(mix(14, door - 16, inn), 300 + 12 * (i % 2), off);
    out.push(`<circle class="${stuck && t > look ? "wrong" : "sound"}" cx="${cx.toFixed(1)}" cy="${cy}" r="5"/>`);
    if (stuck && t > look) out.push(`<circle class="hot" cx="${cx.toFixed(1)}" cy="${cy}" r="${(9 + 1.5 * Math.sin(9 * t)).toFixed(1)}" style="stroke-width:1.4"/>`);
  }
  const count = t >= wipe ? 0 : come;
  for (let i = 0; i < 7; i++) out.push(rect(136 + 20 * i, y + 118, 15, 11, i < count ? "data" : "rest"));
  out.push(text(0, y + 128, "count at the gate", "mute"), end(y + 128, t >= wipe ? "reset to 0" : `${count} of 7`, t >= wipe && mark ? "no" : "mute"));
  return [out.join(""), mark ? t > 3.3 ? "one waits forever" : `${gone} of 7 out` : `${gone} of 7 out`, mark && t > 3.3];
}

export function mount(root) {
  const svg = root.querySelector("svg"), play = player(root), kinds = [broadcast, copy, compile, retry, gate];
  let from = 2, now = 0;
  // The targets stay in the page, so a press and the keyboard focus survive the redraws. One covers a GPU in both lanes.
  svg.innerHTML = `<g data-art></g><g data-roots>` + [0, 1, 2, 3].map((i) => `<g class="layer" data-root="${i}" role="button" tabindex="0" aria-label="Make GPU ${i} the root">${rect(gpuX(i) - 46, 40, 92, 250, "reach")}</g>`).join("") + "</g>";
  const art = svg.querySelector("[data-art]"), roots = svg.querySelector("[data-roots]");
  const show = (step) => {
    now = step;
    roots.style.display = step ? "none" : "";
    play(LONG, (t) => {
      art.innerHTML = LANES.map(([name, y], i) => {
        const [picture, result, bad] = kinds[step](t, y, i === 1, from);
        return picture + text(0, y + 16, name, "mute") + end(y + 16, result, bad ? "strong no" : "strong");
      }).join("") + `<path class="ring" d="M0 146H398"/>`;
    });
  };
  const choose = (e) => { const gpu = e.target.closest("[data-root]"); if (gpu) { from = +gpu.dataset.root; show(now); } return gpu; };
  svg.addEventListener("click", choose);
  svg.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && choose(e)) e.preventDefault(); });
  root.querySelector("[data-again]").onclick = () => show(now);
  steps(root, show)(0);
}
