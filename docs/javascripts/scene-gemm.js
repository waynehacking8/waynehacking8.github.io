/* The opening picture of the CUDA GEMM post: C = A·B for a 32 by 32 toy. A block of threads fills one tile of C
   and fetches the tile of A and of B from DRAM once; each fetch darkens what it read. The reader sets the tile. */
import { drag, iso, path, player, steps, text } from "/javascripts/scene.js";

const N = 32, CELL = 4.25, WIDE = N * CELL, AX = 8, CX = 152, BY = 16, CY = 160;
const STEPS = [1, 4, 16];  // tile sides
const FLUSH = ' shape-rendering="crispEdges"';  // neighbouring bands without a seam
const count = (n) => n.toLocaleString("en");
const rect = (x, y, w, h, c, more = "") => `<rect class="${c}" x="${x}" y="${y}" width="${w}" height="${h}"${more}/>`;

export function mount(root) {
  const svg = root.querySelector("svg"), size = root.querySelector("input"), out = root.querySelector("[data-size]"), play = player(root);
  const cube = iso(80, 40);
  let tile = 1;

  const draw = (quick) => {
    const side = N / tile, blocks = side * side, wmma = tile === 16, deep = N / tile;  // blocks along a side; steps of k in a block
    size.value = Math.log2(tile); out.textContent = `${tile} × ${tile}`;
    size.setAttribute("aria-valuetext", `${tile} by ${tile}`);
    // The Tensor Core is shown one instruction at a time, the others one block after the next.
    const long = quick ? .01 : wmma ? 4 : 3.6;
    play(long, (t) => {
      const end = t >= long, done = end ? blocks : Math.floor(t / long * blocks);
      const row = Math.floor(done / side), col = done % side, step = Math.floor(t / long * blocks * deep), k = step % deep;
      // Fetches of a value so far: the finished blocks that needed it.
      const shade = (times) => ` fill-opacity="${times ? (.04 + .96 * times / N).toFixed(3) : 0}"`;
      let s = rect(AX, CY, WIDE, WIDE, "top") + rect(CX, BY, WIDE, WIDE, "top") + rect(CX, CY, WIDE, WIDE, "top");
      for (let i = 0; i < side; i++) {
        const inRow = Math.min(side, Math.max(0, done - i * side)), inCol = Math.floor(done / side) + (i < done % side ? 1 : 0);
        s += rect(AX, CY + i * tile * CELL, WIDE, tile * CELL, "launch", shade(inRow) + FLUSH) + rect(CX + i * tile * CELL, BY, tile * CELL, WIDE, "launch", shade(inCol) + FLUSH);
      }
      s += rect(CX, CY, WIDE, row * tile * CELL, "data") + rect(CX, CY + row * tile * CELL, col * tile * CELL, tile * CELL, "data");
      for (let i = tile > 1 ? 1 : side; i < side; i++) {
        const d = i * tile * CELL;
        s += path([[CX + d, CY], [CX + d, CY + WIDE]], "slat", 1) + path([[CX, CY + d], [CX + WIDE, CY + d]], "slat", 1);
      }
      {  // The end picture marks the first block, so it still shows what one block reads.
        const x = CX + (end ? 0 : col) * tile * CELL, y = CY + (end ? 0 : row) * tile * CELL, w = Math.max(5, tile * CELL), deepAt = end ? 0 : k;
        // What the block reads: its rows of A, its columns of B. With WMMA, the 16 of k that this instruction takes.
        s += rect(x, y, w, w, "scan") + (wmma
          ? rect(AX + deepAt * tile * CELL, y, w, w, "scan") + rect(x, BY + deepAt * tile * CELL, w, w, "scan")
          : rect(AX, y, WIDE, w, "scan") + rect(x, BY, w, WIDE, "scan"));
      }
      s += text(AX + WIDE / 2, CY + WIDE * .75, "A in DRAM", "say") + text(CX + WIDE / 2, BY + WIDE * .75, "B in DRAM", "say") + text(CX + WIDE * .75, CY + WIDE * .75, "C", "say");
      // Top left: where the fetched tile waits to be used.
      if (wmma) {
        s += text(AX, 30, "One warp, one mma") + `<g transform="translate(76 104)">${cube.box(-.5, -.5, 1, 1, 40)}</g>` + text(AX, 146, "16 × 16 × 16", "strong");
      } else if (tile > 1) {
        const w = tile * CELL * 2.2;
        s += text(AX, 30, "Shared memory") + rect(AX, 44, w, w, "a") + rect(AX + 72, 44, w, w, "a")
          + text(AX, 60 + w, `${tile}×${tile} of A`) + text(AX + 72, 60 + w, `${tile}×${tile} of B`);
      } else {
        s += text(AX, 30, "Shared memory") + rect(AX, 44, 128, 62, "rest") + text(AX + 64, 80, "not used", "say");
      }
      const fetched = end ? 2 * N ** 3 / tile : 2 * tile * tile * (wmma ? step + 1 : done * deep);
      s += text(296, 30, "Each value of") + text(296, 48, "A and B comes") + text(296, 66, "from DRAM") + text(296, 98, `${deep} ${deep === 1 ? "time" : "times"}`, "big no")
        + text(296, 186, "Fetches") + text(296, 208, count(fetched), "big")
        + text(296, 242, "Multiply-adds") + text(296, 264, count(N ** 3), "big")
        + (wmma ? text(296, 290, end ? "8 mma in all" : `mma ${step + 1} of 8`, "mute") : "");
      svg.innerHTML = s + `<g class="grip" data-drag="tile"><circle class="reach" cx="${CX + tile * CELL}" cy="${CY + tile * CELL}" r="26"/><circle cx="${CX + tile * CELL}" cy="${CY + tile * CELL}" r="8"/><path d="M${CX + tile * CELL - 4} ${CY + tile * CELL - 4}l8 8M${CX + tile * CELL} ${CY + tile * CELL + 4}h4v-4"/></g>`;
    });
  };
  const go = steps(root, (step) => { tile = STEPS[step]; draw(); });
  const set = (power, quick) => { tile = 2 ** power; go(tile < 4 ? 0 : tile < 16 ? 1 : 2, true); draw(quick); };
  size.oninput = () => set(+size.value);
  drag(svg, (_, x, y) => set(Math.max(0, Math.min(4, Math.round(Math.log2(Math.max(1, Math.max(x - CX, y - CY) / CELL))))), true), () => draw());
  go(0);
}
