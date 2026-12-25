/* The picture in section 3.3 of FDE chapter 4: four gates on one path, one for each class of criterion in section 3.2. A gate
   opens when its line passes and stays shut until then, and the release walks only as far as the open gates let it. */
import { mix, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const TESTS = [0, 8, 59, 120, 200, 299, 600, 1000, 2995];  // failure-free trials on offer
const LIMIT = 0.01;
const bound = (n) => 1 - 0.05 ** (1 / n);  // the one-sided 95% upper bound of section 3.3
// tests (an index of TESTS), shadow run done, access checked, signed (0 missing, 1 signed, 2 void), a failure
const STEPS = [[3, 0, 0, 0, 0], [5, 0, 0, 0, 0], [5, 1, 1, 1, 0], [0, 0, 1, 2, 0], [5, 1, 1, 1, 1]];
const NAMES = ["cheaper", "errors", "access", "owners"];
// A desktop sets the gates close and looks along the path, so that it runs across the canvas from corner to corner. A
// phone sets them wider apart, for the names under them.
const WIDE = { first: -2.6, gap: 2, start: -4.1, end: 4.4 }, NARROW = { first: -3, gap: 2.4, start: -4.6, end: 5.3 };
const BEFORE = 1;  // the release waits BEFORE a shut gate
const under = (x) => [x - 0.45, 0, 1.22];  // where a name lands straight below its gate on the screen
const OPEN = 1.3, TILE = 1.215;  // an open leaf stands almost along the path, its painted face to the reader

export async function mount(root) {
  const slider = root.querySelector("input"), out = root.querySelector("[data-n]"), said = root.querySelector("dd");
  const pinned = [...root.querySelectorAll("button[data-pin]")], swap = root.querySelector("[data-swap]"), fail = root.querySelector("[data-fail]");
  // On a phone the models fill only the middle of the usual canvas, and the controls under it need the room.
  const phone = matchMedia("(max-width: 759px)"), low = () => { root.querySelector(".toy").style.height = phone.matches ? "min(62vw, 31svh)" : ""; };
  phone.addEventListener("change", low); low();
  const { first, gap, start: START, end: END } = phone.matches ? NARROW : WIDE, X = (i) => first + i * gap;
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [-32, 20], at: [-1.2, 0.6, 0.4], wide: 10 } : { from: [-30, 19], at: [-0.75, 0.3, 0.4], wide: 10.4 },
    { cast: ["/assets/toys/lock.glb", "/assets/toys/lock-robot.glb"], reach: 8 });
  const tiles = Math.round((END - START) / TILE) + 1;
  for (let k = 0; k < tiles; k++) world.put(k === tiles - 1 ? "path-end" : "path", [START - 0.45 + k * TILE, 0, 0], { turn: Math.PI / 2, scale: 1.35 });
  const gates = NAMES.map((_, i) => {
    const [stop, go] = ["gate-stop", "gate-go"].map((name) => world.put(name, [X(i), 0, 0], { turn: -Math.PI / 2, scale: 2.2, tap: `p${i}` }));
    // The leaves stand on the stage by themselves, so that each is turned like any other part.
    const [stopDoor, goDoor] = [[stop, "gate-stop"], [go, "gate-go"]].map(([o, name]) => { const door = o.getObjectByName(`${name}-door`); world.scene.attach(door); door.userData.tap = `p${i}`; return door; });
    return { stop, go, stopDoor, goDoor, up: 0 };
  });
  const release = world.actor("runner", [START, 0.06, 0], { scale: 1.45 });

  let tests = 3, shadow = 0, access = 0, signed = 0, failed = false, model = 0, at = START, walking = 0;
  /* For each line: whether its gate is open (1 passes) and what it says. */
  const lines = () => {
    const n = TESTS[tests], most = n ? bound(n) : 1;
    return [
      shadow ? [1, "98% sure"] : [0, "30% sure"],
      failed ? [0, "failed"] : most <= LIMIT ? [1, `under ${(100 * most).toFixed(1)}%`] : [0, n ? `up to ${(100 * most).toFixed(1)}%` : "not run"],
      access ? [1, "checked"] : [0, "not yet"],
      signed === 1 ? [1, "signed"] : [0, signed ? "void" : "missing"],
    ];
  };
  const verdict = () => failed ? "NO-GO" : lines().some(([up]) => !up) ? "HOLD" : "GO";
  /* Where the release belongs: before the first gate that does not pass, or at the end of the path. */
  const goal = () => { const k = lines().findIndex(([up]) => !up); return k < 0 ? END : k ? X(k) - BEFORE : START; };
  // A gate the release stands at or behind stays open until it has walked back through.
  const wanted = (i) => at > X(i) - BEFORE + 0.02 ? 1 : lines()[i][0];

  function show() {
    const now = lines();
    gates.forEach((g, i) => {
      const passed = !!now[i][0];
      g.go.visible = g.goDoor.visible = passed; g.stop.visible = g.stopDoor.visible = !passed;
      // The frame that is away is also of no size: the scenes check tells steps apart by where parts stand and how large they are.
      g.go.scale.setScalar(passed ? 2.2 : 0); g.stop.scale.setScalar(passed ? 0 : 2.2);
      for (const door of [g.goDoor, g.stopDoor]) door.rotation.set(0, g.up * OPEN - Math.PI / 2, 0);
      world.say(`line${i}`, `${NAMES[i]}<br><small>${now[i][1]}</small>`, under(X(i)), passed ? "toy__below" : "toy__late toy__below");
    });
    world.say("release", `release<br><small>model ${"AB"[model]}</small>`, under(START), "toy__below");
    release.position.x = at;
    const v = verdict(), stands = 1 - walking;
    release.act("walk", walking); release.act("emote-yes", v === "GO" ? stands : 0); release.act("emote-no", v === "NO-GO" ? stands : 0); release.act("idle", v === "HOLD" ? stands : 0);
  }

  function words() {
    const n = TESTS[tests], short = lines().filter(([up]) => !up).length, v = verdict();
    slider.value = tests; out.textContent = n.toLocaleString("en-US"); slider.setAttribute("aria-valuetext", `${n} tests`);
    [shadow, 0, access, signed === 1].forEach((on, i) => pinned.find((b) => +b.dataset.pin === i)?.setAttribute("aria-pressed", !!on));
    fail.setAttribute("aria-pressed", failed);
    said.textContent = `${v}, ${failed ? "a line failed" : short ? `${short} ${short > 1 ? "lines" : "line"} not passed` : "every line passed"}`;
    if (world.still.matches) settle();
    world.wake();
  }
  // The release stands at its place, faces the reader, and every gate is as far open as its line.
  const settle = () => { at = goal(); walking = 0; release.rotation.y = -0.3; gates.forEach((g, i) => { g.up = wanted(i); }); };
  const go = steps(root, (step) => {
    const [t, run, checked, sign, bad] = STEPS[step]; tests = t; shadow = run; access = checked; signed = sign; failed = !!bad;
    if (step === 3) model = 1; else if (!step) model = 0;
    words();
  });
  // The text follows what the reader sets.
  const follow = () => {
    const passed = TESTS[tests] && bound(TESTS[tests]) <= LIMIT, keep = [tests, shadow, access, signed, failed, model];
    go(failed ? 4 : passed && shadow && access && signed === 1 ? 2 : signed === 2 ? 3 : passed ? 1 : 0, true);
    [tests, shadow, access, signed, failed, model] = keep; words();
  };
  const tap = (i) => {
    if (i === 0) shadow = !shadow;
    else if (i === 1) tests = tests < 5 ? 5 : 3;
    else if (i === 2) access = !access;
    else signed = signed === 1 ? 0 : 1;
    follow();
  };
  slider.oninput = () => { tests = +slider.value; follow(); };
  pinned.forEach((b) => { b.onclick = () => tap(+b.dataset.pin); });
  fail.onclick = () => { failed = !failed; follow(); };
  swap.onclick = () => { model = 1 - model; tests = 0; shadow = 0; signed = 2; failed = false; follow(); };

  const { canvas } = world, gate = (e) => { const t = world.under(e); return t ? +t.slice(1) : -1; };
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = gate(e) >= 0 ? "pointer" : ""; });
  canvas.addEventListener("click", (e) => { const i = gate(e); if (i >= 0) tap(i); });

  go(0); settle();
  function move(dt) {
    gates.forEach((g, i) => { const to = wanted(i); g.up = Math.abs(to - g.up) < 0.002 ? to : mix(g.up, to, 1 - Math.exp(-dt * 6)); });
    // It never walks into a leaf that is still in the way.
    const shut = gates.findIndex((g, i) => g.up < 0.97 && X(i) - BEFORE >= at - 0.02);
    const to = shut < 0 || goal() < at ? goal() : Math.min(goal(), shut ? X(shut) - BEFORE : START), far = to - at;
    const speed = Math.min(3.2, Math.abs(far) * 5);
    at = Math.abs(far) < 0.01 ? to : at + Math.sign(far) * Math.min(Math.abs(far), speed * dt);
    walking = mix(walking, Math.abs(far) < 0.03 ? 0 : 1, 1 - Math.exp(-dt * 10));
    // Walking it looks where it goes, standing it looks at the reader.
    const face = Math.abs(far) < 0.03 ? -0.3 : far > 0 ? 1.25 : -1.45;
    release.rotation.y = mix(release.rotation.y, face, 1 - Math.exp(-dt * 8));
  }
  const frame = (dt) => { if (dt) move(dt); release.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ tests, shadow, access, signed, failed, model, at, up: gates.map((g) => g.up) }), frame: (seconds = 1 / 60) => { for (let t = 0; t < seconds; t += 1 / 60) move(1 / 60); frame(1 / 60); world.draw(); } };
}
