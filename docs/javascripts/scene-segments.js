/* One warp reads 32 values of 4 bytes from global memory, which hands out whole segments of 32 bytes. */
import { trial, times } from "/javascripts/try.js";

const THREADS = 32, WORDS = 8, SEGMENTS = 32;

export async function mount(root) {
  const box = root.querySelector(".segments");
  box.innerHTML = times(SEGMENTS, () => `<span>${"<i></i>".repeat(WORDS)}</span>`).join("");
  const segments = [...box.children], words = [...box.querySelectorAll("i")];
  trial(root, { stride: 1, start: 0 }, ({ stride, start }) => {
    const asked = new Set(times(THREADS, (t) => start + t * stride)), fetched = new Set([...asked].map((w) => Math.floor(w / WORDS)));
    words.forEach((w, i) => w.classList.toggle("is-on", asked.has(i)));
    segments.forEach((s, i) => s.classList.toggle("is-on", fetched.has(i)));
    const n = fetched.size, share = 100 * THREADS / (n * WORDS);
    root.querySelector("[name=stride]").previousElementSibling.textContent = stride === 1 ? "1, neighbors" : stride;
    root.querySelector("[name=start]").previousElementSibling.textContent = start;
    return {
      read: [n, n * 32, `${share % 1 ? share.toFixed(1) : share}%`], hot: n > 5 ? 2 : -1, done: stride === 1 && n === 5,
      title: n === 4 ? "Neighbors: nothing is wasted" : stride === 1 ? "A crooked start costs a fifth segment" : stride === 8 ? "One value from each segment" : `Every ${stride === 2 ? "second" : stride === 3 ? "third" : `${stride}th`} value: the rest is thrown away`,
      text: n === 4 ? "The 32 threads ask for 32 values in a row. They fill four segments, and the hardware fetches each segment once for all of them."
        : stride === 1 ? "The values are still neighbors, but the first one lies inside a segment. The 32 values now touch five segments."
        : stride === 8 ? "The hardware fetches 32 segments for 32 values. A larger distance cannot make it worse, and a walk down a column of a large matrix looks like this."
        : `The threads need 128 bytes. The hardware has to fetch ${n} whole segments to deliver them.`,
    };
  });
}
