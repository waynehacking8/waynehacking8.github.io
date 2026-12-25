/* One block of threads works through pieces of data: load a piece into shared memory, then compute with it.
   Loads run one after another. A load needs a free buffer, and a buffer is free when the compute step with it is done. */
import { trial } from "/javascripts/try.js";

const SEEN = 40;

export function run(load, compute, buffers) {
  const loads = [], computes = [];
  for (let k = 0; k < SEEN; k++) {
    const from = Math.max(loads[k - 1]?.[1] ?? 0, computes[k - buffers]?.[1] ?? 0);
    loads.push([from, from + load]);
    const start = Math.max(from + load, computes[k - 1]?.[1] ?? 0);
    computes.push([start, start + compute]);
  }
  return { loads, computes };
}

export async function mount(root) {
  const rows = root.querySelectorAll(".pipeline__time"), loadIn = root.querySelector("[name=load]"), computeIn = root.querySelector("[name=compute]");
  const bar = (kind, [from, to], words) => from >= SEEN ? "" : `<i class="is-${kind}" style="left:${100 * from / SEEN}%;width:${100 * (Math.min(to, SEEN) - from) / SEEN}%">${to <= SEEN && to - from > String(words).length ? words : ""}</i>`;
  trial(root, { load: 4, compute: 4, buffers: 1 }, ({ load, compute, buffers }) => {
    const { loads, computes } = run(load, compute, buffers), each = buffers === 1 ? load + compute : Math.max(load, compute), busy = Math.round(100 * compute / each);
    rows[0].innerHTML = loads.map((l, k) => bar("load", l, k + 1)).join("");
    rows[1].innerHTML = computes.map((c, k) => bar("wait", [k ? computes[k - 1][1] : 0, c[0]], "") + bar("compute", c, k + 1)).join("");
    loadIn.previousElementSibling.textContent = load; computeIn.previousElementSibling.textContent = compute;
    return {
      read: [each, `${busy}%`, buffers === 1 ? "1 piece" : "2 pieces"], hot: busy < 100 ? 1 : -1, done: busy === 100,
      title: buffers === 1 ? "One buffer: compute waits for every load" : busy === 100 ? "Two buffers: compute never stops" : "The load is the slower half",
      text: buffers === 1 ? "The next piece may not overwrite the one in use, so its load starts only when compute is done. Both times add up."
        : busy === 100 ? "While the threads compute with one buffer, the next piece arrives in the other. After the first load, only the compute time counts."
        : "Even with two buffers, compute runs out of data. Now only a faster load helps: fewer fetches, whole segments, or more work for each loaded value.",
    };
  });
}
