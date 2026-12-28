/* Weeks of a pilot spent waiting for data access and left for building. The limit on waiting is a third of the pilot. */
import { trial } from "/javascripts/try.js";

const weeks = (n) => `${n} ${n === 1 ? "week" : "weeks"}`;

export async function mount(root) {
  const rows = root.querySelectorAll(".pipeline__time"), slider = root.querySelector("input");
  const bar = (kind, from, n) => n ? `<i class="is-${kind}" style="left:${100 * from / 12}%;width:${100 * n / 12}%">${n}</i>` : "";
  trial(root, { wait: 11, length: 12 }, (state) => {
    const { length } = state, wait = state.wait = Math.min(state.wait, length), limit = Math.ceil(length / 3), left = length - wait, late = wait - limit;
    slider.max = length;
    rows[0].innerHTML = bar("load", 0, wait) + bar("compute", wait, left);
    rows[1].innerHTML = bar("wait", 0, limit);
    return {
      read: [weeks(left), `${Math.round(100 * wait / length)}%`, `week ${limit}`], hot: 0, done: late <= 0,
      title: late <= 0 ? "The wait is within the limit" : left > length / 3 ? "The wait is past the limit" : "Access takes the pilot",
      text: `Access arrives after ${wait} of ${length} weeks, so ${weeks(left)} ${left === 1 ? "is" : "are"} left to build. ${late > 0
        ? `The limit passed ${weeks(late)} earlier.` : "Nobody has to escalate."}`,
    };
  });
}
