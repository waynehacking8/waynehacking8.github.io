/* The opening picture of the NCCL post: a message is a train from GPU 0 to GPU 1. It stands at a barrier while it is
   launched, then crosses. The blocks in front split the time into launch and data. The worker is the launch from the
   CPU, the robot the launch from a CUDA Graph; the one in charge stands at its lever. Times from equation (1). */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const LINK = 366e9, EAGER = 23.1, GRAPH = 13.7;  // bytes a second, microseconds
const PLAY = 3.2;  // seconds for the time that the transfer takes today, at any size
const STEPS = [[13, 1, 0], [13, 2, 0], [13, 1, 1], [24, 1, 0], [30, 2, 0]];  // size as a power of 2, links, graph

const BARRIER = 0.05, NOSE = BARRIER - 0.2, SCALE = 0.65, LOCO = 1.59, CAR = 1.81, RAIL = 0.097, RAILS = 0.75;
const Z = [-0.5, 0.42], BACK = 0.4;  // the two tracks, and how far the launcher out of charge steps back
const TILES = 10, STEP = 0.52;  // each block is a tenth of the time that one all-reduce takes today
/* Where things stand: a long line on a computer, a shorter one on a phone. gpu: how far out and how big,
   who: the CPU and the CUDA Graph, row: the time. */
const WIDE = { gpu: [3.7, 1.35], who: [-0.4, 0.95], back: -2.5, row: 1.75 };
const NARROW = { gpu: [2.8, 1.3], who: [-0.45, 0.85], back: -2.4, row: 1.55 };
const bytes = (power) => `${2 ** (power % 10)} ${["", "KB", "MB", "GB"][Math.floor(power / 10)]}`;
const time = (us) => us >= 1000 ? `${(us / 1000).toFixed(2)} ms` : us >= 100 ? `${us.toFixed(0)} μs` : us >= .1 ? `${us.toFixed(1)} μs` : `${us.toFixed(2)} μs`;
const cars = (power) => 1 + Math.round(7 * Math.min(1, Math.max(0, (power - 13) / 17)) ** 1.3);
const near = (v, to, by) => v + Math.sign(to - v) * Math.min(Math.abs(to - v), by);

export async function mount(root) {
  const size = root.querySelector("input"), out = root.querySelector("[data-size]");
  const [wide, graph] = root.querySelectorAll("[aria-pressed]");
  const [all, crossing, row] = root.querySelectorAll("dd");
  const phone = matchMedia("(max-width: 759px)"), narrow = phone.matches, P = narrow ? NARROW : WIDE;
  // Three rows of controls and text stand under the picture, so it is lower here than other toys to fit one screen.
  const fit = () => { root.querySelector(".toy").style.height = phone.matches ? "min(86vw, 33svh)" : ""; };
  phone.addEventListener("change", fit); fit();
  const GPU0 = -P.gpu[0], GPU1 = P.gpu[0], [CPU, GRAPHAT] = P.who, ROW = P.row;
  const world = await stage(root.querySelector(".toy"), (w) => w > 600 ? { from: [0, 45], at: [0, 0.45, -0.2], wide: 11 } : { from: [0, 50], at: [0, 0.5, -0.2], wide: 8.8 }, { cast: ["/assets/toys/nccl.glb", "/assets/toys/train.glb", "/assets/toys/factory.glb", "/assets/toys/robot.glb", "/assets/toys/worker.glb"], reach: 7.5 });

  world.put("gpu", [GPU0, 0, 0], { scale: P.gpu[1], tap: "link" }); world.put("gpu", [GPU1, 0, 0], { scale: P.gpu[1] });
  const rails = Z.map(() => Array.from({ length: Math.round((GPU1 - GPU0 - RAILS) / RAILS) + 1 }, (_, i) => world.put("rail", [GPU0 + (i + 0.5) * RAILS, 0, 0], { turn: Math.PI / 2, scale: RAILS })));
  rails.forEach((all, t) => all.forEach((o) => { o.position.z = Z[t]; }));
  const barriers = Z.map((z) => world.put("barrier", [BARRIER, 0, z], { scale: 0.65 }));
  const train = Z.map((z) => ({ loco: world.put("loco", [0, RAIL, z], { turn: Math.PI / 2, scale: SCALE, tap: "train" }), wagons: Array.from({ length: 8 }, () => world.put("wagon", [0, RAIL, z], { turn: Math.PI / 2, scale: SCALE, tap: "train" })) }));
  const you = world.actor("worker", [CPU, 0, P.back], { scale: 1.6, tap: "cpu" }), bot = world.actor("robot", [GRAPHAT, 0, P.back], { scale: 1.6, tap: "graph" });
  const lever = world.put("lever", [CPU, 0, P.back + 0.55], { turn: Math.PI / 2, scale: 1.45, tap: "cpu" }), auto = world.put("lever", [GRAPHAT, 0, P.back + 0.55], { turn: Math.PI / 2, scale: 1.45, tap: "graph" });
  const lamps = world.many("lamp", TILES), bytesRow = world.many("byte", TILES), blanks = world.many("blank", TILES);

  let power = 13, links = 1, launcher = EAGER;
  // One transfer: the train rolls out to the barrier, waits for its launch, runs into GPU 1, stands there, and the next one follows.
  const s = { phase: "in", t: 0, head: GPU0 - 0.3, cars: 1, second: 0, lay: 0, shut: 1, by: 0 };
  const want = () => {
    const data = 2 ** power / LINK * 1e6, today = EAGER + data;
    return { data, today, now: launcher + data / links, wait: launcher / today * PLAY, run: data / links / today * PLAY, links, n: cars(power) };
  };
  let now = want(), stale = false;
  // Where the train stands at the end, the last of it still coming out of the link, and where all of it is inside GPU 1.
  const arrive = () => GPU1 - 0.35 + (s.cars - 1) * CAR, tail = () => GPU1 + 0.7 + s.cars * CAR + 0.6;

  function load() { now = want(); s.cars = Math.ceil(now.n / now.links); s.second = now.links - 1; stale = false; }
  function move(dt) {
    s.t += dt;
    s.lay = near(s.lay, links - 1, dt * 1.5);
    s.by = near(s.by, launcher === GRAPH ? 1 : 0, dt * 2);
    if (stale && (s.phase === "in" || s.phase === "wait")) {
      // Back into GPU 0, and the new one comes out.
      s.head = near(s.head, GPU0 - 0.3, dt * 9); s.shut = near(s.shut, 1, dt * 5); s.t = 0;
      if (s.head === GPU0 - 0.3) { load(); s.phase = "in"; }
    } else if (s.phase === "in") {
      if (!s.t || s.head < NOSE) s.head = Math.min(NOSE, mix(s.head, NOSE + 0.02, 1 - Math.exp(-dt * 5)));
      s.shut = near(s.shut, 1, dt * 5);
      if (s.head >= NOSE - 1e-3 && s.lay === links - 1) { s.head = NOSE; s.phase = "wait"; s.t = 0; }
    } else if (s.phase === "wait") {
      if (s.t >= now.wait) { s.phase = "run"; s.t = 0; }
    } else if (s.phase === "run") {
      s.shut = near(s.shut, 0, dt * 9);
      const long = now.run + 0.9 / now.links;
      s.head = mix(NOSE, arrive(), Math.min(1, s.t / long));
      if (s.t >= long || stale) { s.phase = stale ? "leave" : "rest"; s.t = 0; }
    } else if (s.phase === "rest") {
      if (stale || s.t > 3) { s.phase = "leave"; s.t = 0; }
    } else {
      s.head = near(s.head, tail(), dt * (stale ? 30 : 5));
      if (s.head === tail()) { s.head = GPU0 - 0.3; load(); s.phase = "in"; s.t = 0; }
    }
  }

  /* How far the two parts of the time have run, in shares of what the transfer takes today. */
  function spent() {
    const launch = launcher / now.today, data = now.data / now.links / now.today;
    if (s.phase === "wait") return [launch * Math.min(1, s.t / now.wait), 0];
    if (s.phase === "run") return [launch, data * Math.min(1, s.t / Math.max(0.25, now.run))];
    if (s.phase === "rest" || s.phase === "leave") return [launch, data];
    return [0, 0];
  }

  function show() {
    train.forEach((track, i) => {
      const on = i === 0 || s.second === 1, z = Z[i];
      track.loco.position.x = s.head - LOCO / 2; track.loco.visible = on && s.head - LOCO / 2 > GPU0 && s.head - LOCO / 2 < GPU1;
      track.wagons.forEach((o, k) => {
        o.position.x = s.head - LOCO - (k + 0.5) * CAR;
        o.visible = on && k < s.cars && o.position.x > GPU0 && o.position.x < GPU1;
      });
    });
    // The second track slides out of GPU 0.
    const laid = part(s.lay, 0, 1), out = (1 - laid) * 9;
    rails[1].forEach((o, i) => { o.position.x = GPU0 + (i + 0.5) * RAILS - out; o.visible = o.position.x >= GPU0; });
    barriers.forEach((o, i) => { const up = i === 0 ? part(s.shut, 0, 1) : part(s.shut, 0, 1) * laid; o.position.y = (up - 1) * 0.42; o.visible = up > 0.01; });

    // The hand on the lever: slow by hand, quicker from a recorded graph.
    const k = s.phase === "wait" ? s.t / now.wait : s.phase === "in" ? 0 : 1, pulled = s.phase === "rest" ? 1 - part(s.t, 0.2, 0.8) : part(k, 0.05, 1);
    const byGraph = launcher === GRAPH, work = s.phase === "wait" ? part(s.t, 0, 0.25) * (1 - part(k, 0.9, 1)) : 0;
    lever.joint("handle").rotation.x = mix(-0.55, 0.55, byGraph ? 0 : pulled);
    auto.joint("handle").rotation.x = mix(-0.55, 0.55, byGraph ? pulled : 0);
    const hopping = s.by !== (byGraph ? 1 : 0);
    for (const [who, mine, z] of [[you, !byGraph, s.by], [bot, byGraph, 1 - s.by]]) {
      who.position.z = P.back - BACK * part(z, 0, 1); who.position.y = 0.1 * Math.sin(Math.PI * s.by);  // one hop to change places
      const pull = mine && !hopping ? work : 0;
      who.act("interact-right", pull); who.act("idle", 1 - pull);
    }

    const [a, b] = spent(), today = (share) => share * TILES;
    const rust = Math.max(1, Math.round(today(launcher / now.today))), tan = Math.min(TILES - rust, Math.round(today(now.data / now.links / now.today)));
    const lit = a ? Math.min(rust, Math.ceil(today(a) - 1e-6)) : 0, fed = b ? Math.min(tan, Math.ceil(today(b) - 1e-6)) : 0;
    lamps.begin(); bytesRow.begin(); blanks.begin();
    for (let i = 0; i < TILES; i++) {
      const x = (i - (TILES - 1) / 2) * STEP, what = i < lit ? lamps : i >= rust && i < rust + fed ? bytesRow : blanks;
      what.add([x, what === blanks ? 0 : 0.08, ROW], 0, 0.8);
    }
    lamps.end(); bytesRow.end(); blanks.end();

    // The two parts of the time are named under their blocks, far enough apart to be read.
    const middle = (from, n) => (from + (n - TILES) / 2) * STEP, moving = middle(rust, tan), waiting = middle(0, rust);
    world.say("waiting", "waiting", [tan ? Math.min(waiting, moving - (narrow ? 1.7 : 1.35)) : waiting, 0, ROW + 0.4], "toy__hot toy__below");
    world.say("moving", tan ? "moving data" : "", [moving, 0, ROW + 0.4], "toy__below");

    // Each launcher's measured floor under its name; the one in charge turns rust while the launch outlasts the data.
    const slow = launcher > now.data / now.links ? "toy__hot" : "";
    world.say("gpu0", "GPU 0", [GPU0, narrow ? 1.4 : 1.7, -0.9]); world.say("gpu1", "GPU 1", [GPU1, narrow ? 1.4 : 1.7, -0.9]);
    world.say("cpu", `CPU<br><small>${time(EAGER)}</small>`, [CPU - 1.05, 0.65, P.back], byGraph ? "" : slow);
    world.say("graph", `CUDA Graph<br><small>${time(GRAPH)}</small>`, [GRAPHAT + (narrow ? 1.4 : 1.25), 0.65, P.back], byGraph ? slow : "");
  }

  /* The end of a transfer as a still: the train on the link and every block of the time filled. */
  const settle = () => { load(); s.lay = links - 1; s.by = launcher === GRAPH ? 1 : 0; s.phase = "rest"; s.t = 0; s.head = arrive(); s.shut = 0; };
  const words = () => {
    size.value = power; out.textContent = bytes(power); size.setAttribute("aria-valuetext", bytes(power));
    const data = 2 ** power / LINK * 1e6;
    all.textContent = time(launcher + data / links); crossing.textContent = time(data / links); row.textContent = time(EAGER + data);
    wide.setAttribute("aria-pressed", links === 2); graph.setAttribute("aria-pressed", launcher === GRAPH);
    if (world.still.matches) settle(); else { stale = true; now = want(); }
    world.wake();
  };
  const go = steps(root, (step) => { const [p, l, fast] = STEPS[step]; power = p; links = l; launcher = fast ? GRAPH : EAGER; words(); });
  /* The text follows what the reader sets. */
  const set = (p, l, g) => {
    power = p; links = l; launcher = g;
    go(power <= 16 ? launcher === GRAPH ? 2 : links > 1 ? 1 : 0 : power < 27 ? 3 : 4, true); words();
  };
  size.oninput = () => set(+size.value, links, launcher);
  wide.onclick = () => set(power, 3 - links, launcher);
  graph.onclick = () => set(power, links, launcher === GRAPH ? EAGER : GRAPH);

  const { canvas } = world;
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = world.under(e) ? "pointer" : ""; });
  canvas.addEventListener("click", (e) => {
    const what = world.under(e);
    if (what === "link") wide.onclick();
    else if (what === "graph") graph.onclick();
    else if (what === "cpu" || what === "train") { if (launcher === GRAPH) graph.onclick(); else words(); }
  });

  go(0); settle(); if (!world.still.matches) { s.phase = "wait"; s.t = 0; s.head = NOSE; s.shut = 1; }
  const run = (seconds) => { for (let t = 0; t < seconds; t += 1 / 60) move(1 / 60); };
  const frame = (dt) => { if (dt) move(dt); you.live(dt * 1.4); bot.live(dt * 1.4); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ ...s, power, links, launcher, stale }), frame: (seconds = 1 / 60) => { run(seconds); frame(1 / 60); world.draw(); } };
}
