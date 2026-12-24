/* The opening picture of the CUDA GEMM post: C = A·B for 32 by 32 matrices as the corner of a room, A and B the walls
   in DRAM and C the floor. A block of threads fills one tile of C and fetches the tile of A and of B once a step of k;
   a cell of a wall darkens with each block that fetched it. The reader sets the tile. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const N = 32, Q = 0.1, HALF = N * Q / 2, WALL = HALF + 0.07, CELL = 0.155;  // values a side, cell pitch, the floor's half side
const STEPS = [1, 4, 16];  // tile sides
const BENCH = [3.15, -2.15];  // where the fetched tiles stand
const TRACK = HALF + 0.3, slot = (power) => -HALF + 0.2 + power * 0.7;  // the handle's way along the front of C
const AGAIN = "#c96f3f";  // the lighter rust of the people kit: a whole wall of the full one is too heavy
const at = (i) => -HALF + (i + 0.5) * Q, up = (k) => 0.1 + k * Q;
const count = (n) => n.toLocaleString("en");
const shade = (times) => times > 8 ? "waste" : times > 2 ? "read" : times ? "once" : "blank";

export async function mount(root) {
  const size = root.querySelector("input"), out = root.querySelector("[data-size]");
  const [reads, fetches, work] = ["reads", "fetches", "work"].map((name) => root.querySelector(`[data-${name}]`));
  // Three results and a slider stand under the picture, so it is lower on a phone than other toys.
  const phone = matchMedia("(max-width: 759px)"), fit = () => { root.querySelector(".toy").style.height = phone.matches ? "min(86vw, 35svh)" : ""; };
  phone.addEventListener("change", fit); fit();
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [45, 30], at: [0.92, 1.4, -0.92], wide: 12.4 } : { from: [45, 30], at: [0.92, 1.15, -0.92], wide: 11 },
    { cast: ["/assets/toys/gemm.glb"], reach: 8 });
  const cells = Object.fromEntries(["blank", "once", "read", "waste", "lit"].map((name) => [name, world.many(name === "waste" ? "blank" : name, 3 * N * N, "tile")]));
  cells.waste.mesh.material = cells.waste.mesh.material.clone();
  cells.waste.mesh.material.color.set(AGAIN);
  // Thousands of small cubes: they take shadows but cast none, which halves the triangles of a frame.
  for (const m of Object.values(cells)) m.mesh.castShadow = false;
  const knob = world.put("knob", [0, 0, 0], { scale: 0.95, tap: "tile" });
  let tile = 1, t = 0, long = 0, held = false;

  function show() {
    const side = N / tile, blocks = side * side, wmma = tile === 16, deep = side;  // blocks along a side; steps of k in a block
    const end = t >= long, done = end ? blocks : Math.floor(t / long * blocks);
    const step = end ? blocks * deep - 1 : Math.floor(t / long * blocks * deep), k = step % deep;
    // The end picture marks the first block, so it still shows what one block reads.
    const row = end ? 0 : Math.floor(done / side), col = end ? 0 : done % side, deepAt = end ? 0 : k;
    const mine = (i, along) => Math.floor(i / tile) === along;
    for (const m of Object.values(cells)) m.begin();
    for (let i = 0; i < N; i++) {
      const line = Math.floor(i / tile);
      // A block row of A is fetched once by every finished block of that row of C, a block column of B likewise.
      const inRow = Math.min(side, Math.max(0, done - line * side)), inCol = Math.floor(done / side) + (line < done % side ? 1 : 0);
      for (let k2 = 0; k2 < N; k2++) {
        // One thread reads its whole row and column; a tensor core takes 16 of k at a time, and a block holds a tile.
        const slab = !wmma || mine(k2, deepAt);
        const onA = mine(i, row) && slab, onB = mine(i, col) && slab;
        cells[onA ? "lit" : shade(inRow)].add([-WALL + (onA ? 0.07 : 0), up(k2), at(i)], Math.PI / 2, CELL);
        cells[onB ? "lit" : shade(inCol)].add([at(i), up(k2), -WALL + (onB ? 0.07 : 0)], 0, CELL);
      }
      for (let j = 0; j < N; j++) {
        const now = !end && mine(i, row) && mine(j, col), made = end || line * side + Math.floor(j / tile) < done;
        cells[made || now ? "lit" : "blank"].add([at(j), now ? 0.06 : 0, at(i)], 0, CELL);
      }
    }
    // The fetched tiles of A and B, set up like a small copy of the corner. A tensor core's pair flies there.
    if (tile > 1) {
      const w = tile * Q, f = wmma && !end ? part(t / long * blocks * deep % 1, 0, 0.55) : 1, hop = Math.sin(f * Math.PI) * 0.5;
      const bx = BENCH[0] - w / 2, bz = BENCH[1] - w / 2;
      for (let a = 0; a < tile; a++) for (let b = 0; b < tile; b++) {
        const y = up(b), from = up(deepAt * tile + b);
        cells.lit.add([mix(-WALL + 0.07, bx - 0.07, f), mix(from, y, f) + hop, mix(at(row * tile + a), bz + (a + 0.5) * Q, f)], Math.PI / 2, CELL);
        cells.lit.add([mix(at(col * tile + a), bx + (a + 0.5) * Q, f), mix(from, y, f) + hop, mix(-WALL + 0.07, bz - 0.07, f)], 0, CELL);
      }
    }
    for (const m of Object.values(cells)) m.end();
    const power = Math.log2(tile);
    knob.position.set(slot(power), 0, TRACK);

    const fetched = end ? 2 * N ** 3 / tile : 2 * tile * tile * (wmma ? step + 1 : done * deep);
    reads.textContent = `${deep} times`; fetches.textContent = count(fetched);
    work.textContent = count(N ** 3);
    world.say("a", "A<br><small>in DRAM</small>", [-WALL, up(N) + 0.25, 1]);
    world.say("b", "B<br><small>in DRAM</small>", [1, up(N) + 0.25, -WALL]);
    world.say("c", "C", [HALF + 0.35, 0, 0.55], "toy__below");
    world.say("tile", `tile<br><small>${tile} × ${tile}</small>`, [slot(power), 0, TRACK + 0.35], "toy__below");
    world.say("bench", wmma ? `16 × 16 × 16<br><small>8 mma in all</small>` : tile > 1 ? `shared<br><small>${tile} × ${tile} each</small>` : "",
      [BENCH[0], 0, BENCH[1] + tile * Q / 2 + 0.35], "toy__below");  // under the tiles: clear of the shadow and of a tile in flight
  }

  /* Sets the tile; `play` fills C from the start, otherwise the picture stands at the end. */
  const set = (side, play) => {
    tile = side; size.value = Math.log2(tile); out.textContent = `${tile} × ${tile}`;
    size.setAttribute("aria-valuetext", `${tile} by ${tile}`);
    // The Tensor Core is shown one instruction at a time, the others one block after the next.
    long = tile === 16 ? 4.8 : 3.8; t = play && !world.still.matches ? 0 : long; world.wake();
  };
  const go = steps(root, (step) => set(STEPS[step], true));
  const choose = (power, play) => { go(power < 2 ? 0 : power < 4 ? 1 : 2, true); set(2 ** power, play); };
  size.oninput = () => choose(+size.value, false);

  const { canvas } = world;
  const drag = (e) => {
    const to = world.world(e, { y: 0.1 });
    if (!to) return;
    const power = Math.max(0, Math.min(4, Math.round((to[0] - slot(0)) / 0.7)));
    if (2 ** power !== tile) choose(power, false);
  };
  canvas.addEventListener("pointerdown", (e) => { if (world.under(e) !== "tile") return; held = true; canvas.setPointerCapture(e.pointerId); e.preventDefault(); });
  canvas.addEventListener("pointermove", (e) => {
    canvas.style.cursor = held ? "grabbing" : world.under(e) === "tile" ? "grab" : "";
    if (held) drag(e);
  });
  canvas.addEventListener("pointerup", () => { if (held) { held = false; set(tile, true); } });
  canvas.addEventListener("pointercancel", () => { held = false; });
  canvas.addEventListener("touchstart", (e) => { if (world.under(e.touches[0]) === "tile") { e.preventDefault(); e.stopPropagation(); } }, { passive: false });

  go(0);
  const frame = (dt) => { t = Math.min(long, t + dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ tile, t }), frame: (seconds = 1 / 60) => { for (let s = 0; s < seconds; s += 1 / 60) t = Math.min(long, t + 1 / 60); frame(1 / 60); world.draw(); } };
}
