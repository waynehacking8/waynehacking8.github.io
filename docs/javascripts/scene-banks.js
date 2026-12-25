/* Eight rows of a tile in shared memory. A row is 128 bytes, drawn as eight pieces of 16 bytes, and 128 bytes are also one
   line across the 32 banks. The warp reads one piece from each row. Pieces that share banks are delivered in turns. */
import { trial, times } from "/javascripts/try.js";

const ROWS = 8, PIECES = 8, LINES = 12;

export function place(row, column, pad, swizzle) {  // the piece's place, counted in pieces from the start of the tile
  return swizzle ? row * PIECES + (column ^ row) : row * (PIECES + pad / 16) + column;
}

export async function mount(root) {
  const memory = root.querySelector(".banks__memory"), turnsBox = root.querySelector(".banks__turns");
  memory.innerHTML = times(LINES * PIECES, () => "<i></i>").join("");
  turnsBox.innerHTML = times(ROWS, (t) => `<span>turn ${t + 1}</span>${"<i></i>".repeat(PIECES)}`).join("");
  const cells = [...memory.children], turnCells = [...turnsBox.querySelectorAll("i")], names = [...turnsBox.querySelectorAll("span")];
  const pad = root.querySelector("[name=pad]"), column = root.querySelector("[name=column]");
  trial(root, { pad: 0, swizzle: 0, column: 0 }, (state, change) => {
    if (change.pad) state.swizzle = 0; else if (change.swizzle) state.pad = 0;  // either one alone is enough
    cells.forEach((c, i) => { c.className = i < ROWS * (PIECES + state.pad / 16) ? "is-empty" : ""; c.textContent = ""; });
    turnCells.forEach((c) => { c.className = ""; c.textContent = ""; });
    const taken = Array(PIECES).fill(0);
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < PIECES; c++) {
      const at = place(r, c, state.pad, state.swizzle), cell = cells[at];
      cell.className = r % 2 ? "is-odd" : "is-even"; cell.textContent = c;
      if (c !== state.column) continue;
      cell.classList.add("is-read"); cell.textContent = `row ${r}`;
      const turn = turnCells[taken[at % PIECES]++ * PIECES + at % PIECES];
      turn.className = "is-read"; turn.textContent = `row ${r}`;
    }
    const turns = Math.max(...taken), extra = 100 * state.pad / 128, busy = 32 / turns;
    names.forEach((n, i) => n.classList.toggle("is-off", i >= turns));
    pad.previousElementSibling.textContent = `${state.pad} bytes`; column.previousElementSibling.textContent = state.column;
    const more = extra ? `${extra % 1 ? extra.toFixed(1) : extra}%` : "none";
    return {
      read: [turns, `${busy} of 32`, more], hot: turns > 1 ? 0 : extra ? 2 : -1, done: turns === 1 && !extra,
      title: state.swizzle ? "One turn, no extra memory" : turns === 8 ? "Eight turns for one read" : turns === 1 ? "One turn, but some memory is empty" : `Padding of ${state.pad} bytes: still ${turns} turns`,
      text: state.swizzle ? "The pieces of each row are stored in another order, so column 0 of every row lies in other banks. Move the column slider: every column can be read in one turn."
        : turns === 8 ? "A row is exactly as long as one line of banks. The same column of every row then lies in the same four banks, and they deliver one row at a time."
        : turns === 1 ? "The empty bytes push each row to other banks than the row before it. All 32 banks deliver at once."
        : `Rows still meet in the same banks after ${ROWS / turns === 2 ? "two" : "four"} rows. More padding is not always better.`,
    };
  });
}
