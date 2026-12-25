/* Two 16 by 16 matrices are multiplied in tiles. A block that computes a tile of C reads the rows and columns of its
   tile once, so every input value is fetched once for each tile of C along its row or column. */
import { trial, times } from "/javascripts/try.js";

const N = 16, ROOM = 128;
const lines = (across, down, step) => times(N / step - 1, (k) => (across ? `M0 ${(k + 1) * step}H${N}` : "") + (down ? `M${(k + 1) * step} 0V${N}` : "")).join("");

export async function mount(root) {
  const grids = Object.fromEntries([..."abc"].map((name) => {
    const box = root.querySelector(`[data-grid=${name}]`);
    box.innerHTML = `<svg viewBox="0 0 ${N} ${N}"><rect class="is-on"/><path class="is-cell" d="${lines(true, true, 1)}"/><path class="is-tile"/></svg>`;
    return [name, box.firstChild];
  }));
  const [countB, countA] = root.querySelectorAll("[data-count]");
  const set = trial(root, { tile: 1, row: 5, column: 9 }, ({ tile, row, column }) => {
    const fetched = N / tile, room = 2 * tile * tile, top = row - row % tile, left = column - column % tile;
    for (const [name, svg] of Object.entries(grids)) {
      const at = { x: name === "a" ? 0 : left, width: name === "a" ? N : tile, y: name === "b" ? 0 : top, height: name === "b" ? N : tile };
      for (const [key, value] of Object.entries(at)) svg.firstChild.setAttribute(key, value);
      svg.lastChild.setAttribute("d", tile > 1 ? lines(name !== "b", name !== "a", tile) : "");
    }
    countA.textContent = countB.textContent = fetched === 1 ? "fetched once" : `fetched ${fetched} times`;
    const full = room > ROOM;
    return {
      read: [(2 * N * N * fetched).toLocaleString("en"), `${room} of ${ROOM}`], hot: full ? 1 : tile === 1 ? 0 : -1, done: tile === 8,
      title: tile === 1 ? "No tiles: the same row is fetched 16 times" : full ? "Too large: the tiles do not fit" : tile === 8 ? "The largest tile that fits" : `Tiles of ${tile} by ${tile}: ${fetched} fetches of each value`,
      text: tile === 1 ? "The marked value of C needs the marked row of A and the marked column of B. Its 15 neighbors in C need the same row of A again, and each of them fetches it from global memory."
        : full ? "One tile would now be the whole matrix. Every value would be fetched once, but shared memory has no room for it."
        : `The marked ${tile * tile} values of C share the marked rows and columns. The block fetches them once into shared memory, and all its threads read them there.${tile === 8 ? " Two fetches of each value are left." : ""}`,
    };
  });
  grids.c.onpointermove = grids.c.onclick = (e) => {
    const box = grids.c.getBoundingClientRect(), cell = (at, size) => Math.min(N - 1, Math.max(0, Math.floor(at / size * N)));
    set({ row: cell(e.clientY - box.top, box.height), column: cell(e.clientX - box.left, box.width) });
  };
}
