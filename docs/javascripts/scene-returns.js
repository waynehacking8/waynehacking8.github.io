/* Minutes of a simulated user over 24 tasks, from Table 9 of the MiniMax Code report (M4 High, three tasks at a time).
   The report prints the tokens. The returns follow from its switching minutes: 14.50 minutes at 5 seconds each. */
import { trial } from "/javascripts/try.js";

const SEPARATE = 52748, MANAGER = 45825, RETURNS = 174, WIDEST = SEPARATE / 200 + RETURNS;

export async function mount(root) {
  const rows = root.querySelectorAll(".pipeline__time");
  const bar = (kind, from, minutes) => minutes ? `<i class="is-${kind}" style="left:${100 * from / WIDEST}%;width:${100 * minutes / WIDEST}%">${minutes / WIDEST > 0.09 ? Math.round(minutes) : ""}</i>` : "";
  const draw = (row, reading, switching) => { row.innerHTML = bar("load", 0, reading) + bar("compute", reading, switching); };
  trial(root, { seconds: 5, speed: 300 }, ({ seconds, speed }) => {
    const before = SEPARATE / speed, after = MANAGER / speed, reading = before - after, switching = RETURNS * seconds / 60, saved = reading + switching, share = Math.round(100 * switching / saved);
    draw(rows[0], before, switching); draw(rows[1], after, 0); draw(rows[2], reading, switching);
    const most = switching > reading;
    return {
      read: [`${Math.round(before + switching)} min`, `${Math.round(after)} min`, `${share}%`], hot: 2, done: most,
      title: !seconds ? "Free returns: only reading is saved" : most ? "Most of the saving is switching" : "Most of the saving is reading",
      text: `The manager saves ${Math.round(saved)} minutes: ${reading.toFixed(1)} of reading and ${switching.toFixed(1)} of switching. ${most
        ? "The person mainly gains fewer returns to a session." : "The person mainly gains by seeing less text, and that text was also how they checked the work."}`,
    };
  });
}
