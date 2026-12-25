/* The opening picture of the CUDA guide: global memory hands out trays of eight floats, and the 32 threads of a warp sit at
   a counter. A load is one whole tray. The wanted cups go to their threads' seats; the tray goes on a pile with the cups
   that came along unused. The rule is NVIDIA's (Best Practices Guide, 10.2.1). */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const THREADS = 32, WORDS = 8;  // floats in one load
const STEPS = [[1, 0], [1, 1], [2, 0], [8, 0]];  // stride, floats by which the start is late
const CUP = 0.25, NEAR = 0.28, SEAT = 0.42;  // a cup across, from cup to cup on a tray, from seat to seat
const TRAY = NEAR * 2;  // a tray is two square plates of this side, four cups on each
const DOOR = -3.2, LANE = -0.45, BACK = -1.45, FRONT = 0.3;  // where the memory stands; z of the trays' way, the piles, the first seats
const SQUAT = 0.62;  // a canister's height against its own shape, so that a pile of trays stays low
const SLIDE = 0.55, LEAVE = 0.5;  // seconds from the memory to the counter, and from there to the pile
const across = (i) => (i % WORDS - 3.5) * SEAT, deep = (i) => FRONT + Math.floor(i / WORDS) * SEAT;
// Used trays go on eight stacks, two rows of four, the far row first.
const pile = (n) => [(n % 4 - 1.5) * (TRAY * 2 + 0.14) - 0.1, n % 8 < 4 ? BACK - 0.45 : BACK + 0.35];
const notch = (stride) => (stride - 4.5) * 0.4;

/* A part of several meshes, drawn together like world.many. `skip` leaves out meshes of a name. */
function kit(world, Instanced, name, most, skip) {
  const o = world.put(name), meshes = [];
  o.updateMatrixWorld(true);
  o.traverse((m) => { if (m.isMesh && !skip?.test(m.parent.name + m.name)) meshes.push(m); });
  world.scene.remove(o);
  const box = meshes.map((m) => { m.geometry.computeBoundingBox(); return m.geometry.boundingBox.clone().applyMatrix4(m.matrixWorld); }).reduce((a, b) => a.union(b));
  const drawn = meshes.map((m) => {
    const d = new Instanced(m.geometry, m.material, most);
    d.castShadow = d.receiveShadow = true; d.frustumCulled = false; world.scene.add(d);
    return [d, m.matrixWorld];
  });
  const one = new o.constructor(), made = o.matrixWorld.clone();
  let n = 0;
  return {
    wide: box.max.x - box.min.x, high: box.max.y - box.min.y,
    begin: () => { n = 0; },
    add: (at, scale = 1, squat = 1) => { one.position.set(...at); one.scale.set(scale, scale * squat, scale); one.updateMatrix(); for (const [d, own] of drawn) d.setMatrixAt(n, made.multiplyMatrices(one.matrix, own)); n++; },
    end: () => { for (const [d] of drawn) { d.count = n; d.instanceMatrix.needsUpdate = true; d.boundingSphere = null; } },
  };
}

export async function mount(root) {
  const size = root.querySelector("input"), out = root.querySelector("[data-size]"), late = root.querySelector("[aria-pressed]");
  const sums = { loads: root.querySelector("[data-loads]"), used: root.querySelector("[data-used]") };
  // Two rows of controls stand under the picture, so it is lower on a phone than other toys.
  const phone = matchMedia("(max-width: 759px)"), fit = () => { Object.assign(root.querySelector(".toy").style, phone.matches ? { height: "min(86vw, 32svh)", aspectRatio: "" } : { height: "", aspectRatio: "16 / 8.3" }); };
  phone.addEventListener("change", fit); fit();
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 42], at: [0, 0.5, 0.45], wide: 8.7 } : { from: [0, 42], at: [-0.05, 0.4, 0.4], wide: 8.5 },
    { cast: ["/assets/toys/cuda.glb"], reach: 7 });
  // An empty draw of one part gives the class of instanced meshes, which toys.js does not hand out.
  const probe = world.many("memory", 0).mesh;
  world.scene.remove(probe);
  const make = (name, most, skip) => kit(world, probe.constructor, name, most, skip);
  const used = make("used", THREADS), waste = make("waste", THREADS * WORDS), tray = make("tray", THREADS * 2, /tray-button/), seat = make("seat", THREADS);
  const cup = CUP / used.wide, plate = TRAY / tray.wide, board = tray.high * plate, sat = seat.high * (SEAT * 0.8 / seat.wide), tall = used.high * cup * SQUAT;
  seat.begin(); for (let i = 0; i < THREADS; i++) seat.add([across(i), 0, deep(i)], SEAT * 0.8 / seat.wide); seat.end();
  world.put("memory", [DOOR, 0, LANE], { tap: "late" });
  const knob = world.put("knob", [0, 0, deep(31) + 0.55], { tap: "stride" });
  let stride = 1, shift = 0, order = [], gap = 0.6, t = 0, end = 0;

  function show() {
    used.begin(); waste.begin(); tray.begin();
    const heights = Array(8).fill(0);
    let served = 0, spare = false;  // spare: a cup that nobody wants is on the stage
    order.forEach(([, wants], n) => {
      const since = t - n * gap, hand = Math.min(0.4, gap), col = n % 8, [px, pz] = pile(n);
      const rest = heights[col], unused = WORDS - wants.length;
      heights[col] += board + (unused ? tall : 0);  // the next tray rests on the cups, or on this tray when it is empty
      if (since < 0) return;
      if (unused) spare = true;
      const come = part(since, 0, SLIDE), give = part(since, SLIDE, SLIDE + hand), go = part(since, SLIDE + hand, SLIDE + hand + LEAVE);
      const x = mix(mix(DOOR, 0, come), px, go), z = mix(LANE, pz, go), y = mix(0, rest, part(since, SLIDE + hand, SLIDE + hand + LEAVE * 0.55)) + Math.sin(go * Math.PI) * 0.5;
      for (const side of [-0.5, 0.5]) tray.add([x + side * TRAY, y, z], plate);
      const wanted = new Map(wants.map(([i, j]) => [j, i]));
      for (let j = 0; j < WORDS; j++) {
        const cx = x + (j % 4 - 1.5) * NEAR, cz = z + (Math.floor(j / 4) - 0.5) * NEAR, i = wanted.get(j);
        if (i === undefined) { waste.add([cx, y + board, cz], cup, SQUAT); continue; }
        used.add([mix(cx, across(i), give), mix(y + board, sat, give) + Math.sin(give * Math.PI) * 0.6, mix(cz, deep(i), give)], cup, SQUAT);
        if (give >= 1) served++;
      }
    });
    used.end(); waste.end(); tray.end();
    const unused = order.length * WORDS - THREADS;
    world.say("memory", "memory<br><small>32 bytes a tray</small>", [DOOR, 0, LANE + 0.85], "toy__below");
    world.say("warp", `32 threads<br><small>${served < THREADS ? "waiting" : "all served"}</small>`, [2.7, 0, FRONT + SEAT * 1.6], served < THREADS ? "toy__below toy__late" : "toy__below");
    world.say("waste", `unused<br><small>${unused ? `${unused} floats` : "none"}</small>`, [3.45, 0, -1.5], spare ? "toy__below toy__hot" : "toy__below");
    world.say("stride", `stride<br><small>${stride} float${stride > 1 ? "s" : ""}</small>`, [knob.position.x, 0, knob.position.z + 0.35], "toy__below");
  }

  /* Sets the read up. `play` runs the loads; otherwise every cup is where it ends. */
  const set = (play) => {
    stride = +size.value; shift = late.getAttribute("aria-pressed") === "true" ? 1 : 0;
    const loads = new Map();
    for (let i = 0; i < THREADS; i++) { const word = shift + i * stride, k = Math.floor(word / WORDS); loads.set(k, [...loads.get(k) || [], [i, word % WORDS]]); }
    order = [...loads]; gap = order.length > 8 ? 0.22 : order.length > 5 ? 0.42 : 0.6;
    end = (order.length - 1) * gap + SLIDE + Math.min(0.4, gap) + LEAVE;
    t = play && !world.still.matches ? 0 : end;
    knob.position.x = notch(stride);
    out.textContent = `${stride} float${stride > 1 ? "s" : ""}`; size.setAttribute("aria-valuetext", out.textContent);
    sums.loads.textContent = `${order.length} loads`;
    sums.used.textContent = `128 of ${(order.length * 32).toLocaleString("en")}`;
    world.wake();
  };
  const go = steps(root, (step) => { size.value = STEPS[step][0]; late.setAttribute("aria-pressed", !!STEPS[step][1]); set(true); });
  // The text follows what the reader sets.
  const own = (play) => {
    const [a, b] = [size.value, late.getAttribute("aria-pressed")];
    go(a >= 8 ? 3 : a > 1 ? 2 : b === "true" ? 1 : 0, true);
    size.value = a; late.setAttribute("aria-pressed", b); set(play);
  };
  size.oninput = () => own(true);
  const shiftBy = (on) => { if (on !== (late.getAttribute("aria-pressed") === "true")) { late.setAttribute("aria-pressed", on); own(true); } };
  late.onclick = () => shiftBy(late.getAttribute("aria-pressed") !== "true");

  /* The reader drags the stride button along the front of the counter, and taps the memory to start one float late. */
  const { canvas } = world;
  let held = false;
  const drag = (e) => {
    const hit = world.world(e, { y: 0.15 });
    if (!hit) return;
    const d = Math.min(8, Math.max(1, Math.round(hit[0] / 0.4 + 4.5)));
    if (d !== +size.value) { size.value = d; own(false); }
  };
  canvas.addEventListener("pointerdown", (e) => {
    const part = world.under(e);
    if (part === "late") late.click();
    if (part !== "stride") return;
    held = true; canvas.setPointerCapture(e.pointerId); e.preventDefault();
  });
  canvas.addEventListener("pointermove", (e) => {
    canvas.style.cursor = held ? "grabbing" : { stride: "grab", late: "pointer" }[world.under(e)] || "";
    if (held) drag(e);
  });
  for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { held = false; });
  canvas.addEventListener("touchstart", (e) => { if (world.under(e.touches[0]) === "stride") { e.preventDefault(); e.stopPropagation(); } }, { passive: false });

  go(0);
  const frame = (dt) => { t = Math.min(end, t + dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ stride, shift, t }), frame: (seconds = 1 / 60) => { for (let s = 0; s < seconds; s += 1 / 60) t = Math.min(end, t + 1 / 60); show(); world.draw(); } };
}
