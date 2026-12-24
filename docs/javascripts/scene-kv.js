/* The opening picture of the agentic KV post: the pool is a belt, and its size decides how long a block rides.
   Four sessions come back after their pause and find their block still on the belt, or gone. */
import { drag, iso, mix, part, path, player, steps, text } from "/javascripts/scene.js";

const RATE = 3.5, DAY = 1440;  // TB written an hour; minutes
const DRAM = 42150, NVME = 59000;  // dollars a TB; dollars for the writes of five years, for any pool up to a day
const SHORT = .5, LONG = 2880;  // the ends of the time axis, in minutes
const PAUSES = [[900, "next morning"], [60, "a meeting"], [20, "a build", 66], [1, "a tool call"]];
const STEPS = [5, 1.8 / RATE * 60, DAY];

const span = (m) => m < 59.5 ? `${m < 2 ? m.toFixed(1) : Math.round(m)} min` : m < 1439 ? `${(m / 60).toFixed(m < 600 ? 1 : 0)} h` : "a day";
const money = (d) => d >= 1e6 ? `$${(d / 1e6).toFixed(1)} million` : `$${(Math.round(d / 1000) * 1000).toLocaleString("en")}`;

export function mount(root) {
  const svg = root.querySelector("svg"), size = root.querySelector("input"), out = root.querySelector("[data-size]"), play = player(root);
  const { at, flat, box } = iso(300, 150), OX = 178, OY = 112;
  const where = (m) => -.95 + 1.9 * Math.log(m / SHORT) / Math.log(LONG / SHORT), when = (x) => SHORT * (LONG / SHORT) ** ((x + .95) / 1.9);
  let keep = STEPS[0];

  const draw = (long = 5.2) => {
    const tb = RATE * keep / 60, end = where(keep) + .06, dram = DRAM * tb, most = Math.max(dram, NVME);
    size.value = Math.round(Math.log(keep) / Math.log(DAY) * 1000);
    out.textContent = tb < 1 ? `${Math.round(tb * 1000)} GB` : `${tb < 10 ? tb.toFixed(1) : Math.round(tb)} TB`;
    size.setAttribute("aria-valuetext", `${out.textContent}, keeps a block ${span(keep)}`);
    const bar = (y, name, cost, c) => text(8, y + 13, name) + `<rect class="${c}" x="66" y="${y}" width="${Math.max(2, cost / most * 206)}" height="17"/>`
      + text(74 + cost / most * 206, y + 13, `${c === "launch" ? "" : "about "}${money(cost)}`, "strong");
    play(long, (t) => {
      let belt = "", signs = "";
      for (let x = -.99 + (t * .4 % .1); x < end; x += .1) belt += path([at(x, -.13), at(x, .13)], "slat", 1);
      PAUSES.forEach(([pause, name, high = 34], i) => {
        const back = where(pause), kept = pause <= keep, ride = -.99 + Math.max(0, t - i * .45) * .62, here = ride >= back, off = !kept && ride > end, x = kept ? Math.min(back, ride) : ride;
        const [a, b] = at(back, -.3, 0);
        signs += path([at(back, -.3), at(back, -.3, high)], "wire", 1) + `<circle class="${here ? kept ? "a" : "ball" : "top"}" cx="${a}" cy="${b - high - 4}" r="5"/>`
          + text(a + 10, b - high - 7, name, "strong") + text(a + 10, b - high + 9, here ? kept ? "0.84 s" : "7.7 s" : span(pause), here && !kept ? "no" : "mute");
        if (t <= i * .45) return;
        const fall = off ? (x - end) / .62 : 0;
        const lift = here && kept ? part(t, i * .45 + (back + .99) / .62, i * .45 + (back + .99) / .62 + .4) * 16 : 0;
        if (fall < .7) belt += `<g opacity="${1 - fall / .7}"${off ? ' class="bad"' : ""}>${box(Math.min(x, end + fall * .06) - .05, -.07, .1, .14, 15, lift - 130 * fall * fall)}</g>`;
      });
      const [gx, gy] = at(end, 0, 0);
      svg.innerHTML = `<g transform="translate(${OX} ${OY})">${path([at(end, -.17), at(1, -.17), at(1, .17), at(end, .17)], "gone")}`
        + flat(-1, -.17, end + 1, .34, "top") + path([at(-1, .17), at(end, .17), at(end, .17, -9), at(-1, .17, -9)], "side") + path([at(end, -.17), at(end, .17), at(end, .17, -9), at(end, -.17, -9)], "side")
        + `${belt}${signs}<g class="grip" data-drag="end"><circle class="reach" cx="${gx}" cy="${gy}" r="26"/><circle cx="${gx}" cy="${gy + 16}" r="11"/><path d="M${gx - 4} ${gy + 12}l-4 4l4 4M${gx + 4} ${gy + 12}l4 4l-4 4"/></g></g>`
        + text(8, 246, `The pool keeps a block for ${span(keep)}`, "big") + bar(262, "DRAM", dram, "launch") + bar(286, "NVMe", NVME, "data");
    });
  };
  const set = (minutes, long) => { keep = Math.min(DAY, Math.max(1, minutes)); go(keep < 20 ? 0 : keep < 900 ? 1 : 2, true); draw(long); };
  const go = steps(root, (step) => { keep = STEPS[step]; draw(); });
  size.oninput = () => set(DAY ** (size.value / 1000));
  // Along the belt, a step to the right is also a step down.
  drag(svg, (_, x, y) => { const u = (x - OX) / 150, v = (y - OY - 16) / 75; set(when((u + v) / 2 - .06), .01); }, () => draw());
  go(0);
}
