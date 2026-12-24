/* The opening picture of FDE chapter 4: four shutter doors, one for each class of criterion in section 3.2. A door
   rises as far as its evidence goes, and the release may go only when all four stand open. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const TESTS = [0, 8, 59, 120, 200, 299, 600, 1000, 2995];  // failure-free trials on offer
const LIMIT = 0.01;
const bound = (n) => 1 - 0.05 ** (1 / n);  // the one-sided 95% upper bound of section 3.3
// tests (an index of TESTS), shadow run done, access checked, signed (0 missing, 1 signed, 2 void), a failure
const STEPS = [[3, 0, 0, 0, 0], [5, 0, 0, 0, 0], [5, 1, 1, 1, 0], [0, 0, 1, 2, 0], [5, 1, 1, 1, 1]];
const NAMES = ["Cheaper", "Errors", "Access", "Owners"];
const SIZE = 0.75, LIFT = 1.2, X = (i) => -1.95 + i * 1.6;

export async function mount(root) {
  const slider = root.querySelector("input"), out = root.querySelector("[data-n]"), said = root.querySelector("dd");
  const pinned = [...root.querySelectorAll("button[data-pin]")], swap = root.querySelector("[data-swap]"), fail = root.querySelector("[data-fail]");
  // On a phone the models fill only the middle of the usual canvas, and the controls under it need the room.
  const phone = matchMedia("(max-width: 759px)"), low = () => { root.querySelector(".toy").style.height = phone.matches ? "min(62vw, 31svh)" : ""; };
  phone.addEventListener("change", low); low();
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [6, 8], at: [-0.35, 0.65, 0.4], wide: 9.6 } : { from: [3, 9], at: [-0.35, 0.7, 0.4], wide: 9.0 },
    { cast: ["/assets/toys/lock.glb", "/assets/toys/robot.glb"], reach: 7 });
  const doors = NAMES.map((_, i) => {
    world.put("structure-frame", [X(i), 0, 0], { scale: SIZE, tap: `p${i}` });
    return { shut: world.put("door-shut", [X(i), 0, 0], { scale: SIZE, tap: `p${i}` }), up: 0 };
  });
  const bad = world.put("door-bad", [X(1), 0, 0], { scale: SIZE, tap: "p1" });
  const release = world.actor("robot", [-3.55, 0, 1.1], { scale: 2, turn: 0.35 });

  let tests = 3, shadow = 0, access = 0, signed = 0, failed = false, model = 0, spin = 1;
  /* For each line: how far its door stands open (1 passes) and what it says. */
  const lines = () => {
    const n = TESTS[tests], most = n ? bound(n) : 1;
    return [
      shadow ? [1, "98% sure"] : [0.35, "30% sure"],
      failed ? [0, "failed"] : most <= LIMIT ? [1, `under ${(100 * most).toFixed(1)}%`] : [0.75 * n / 299, n ? `up to ${(100 * most).toFixed(1)}%` : "not run"],
      access ? [1, "checked"] : [0, "unchecked"],
      signed === 1 ? [1, "signed"] : [0, signed ? "void" : "missing"],
    ];
  };
  const verdict = () => failed ? "NO-GO" : lines().some(([up]) => up < 1) ? "HOLD" : "GO";

  function show() {
    const now = lines();
    doors.forEach((d, i) => {
      d.shut.position.y = d.up * LIFT * SIZE; d.shut.visible = !(failed && i === 1);
      world.say(`line${i}`, `${NAMES[i]}<br><small>${now[i][1]}</small>`, [X(i), 0, 0.95], now[i][0] < 1 ? "toy__late toy__below" : "toy__below");
    });
    bad.visible = failed;
    world.say("release", `Release<br><small>model ${"AB"[model]}</small>`, [-3.55, 0, 1.7], "toy__below");
    const v = verdict();
    release.act("emote-yes", v === "GO" ? 1 : 0); release.act("emote-no", v === "NO-GO" ? 1 : 0); release.act("idle", v === "HOLD" ? 1 : 0);
    // A new model comes in with a turn.
    release.rotation.y = 0.35 + 2 * Math.PI * part(spin, 0, 1);
  }

  function words() {
    const n = TESTS[tests], short = lines().filter(([up]) => up < 1).length, v = verdict();
    slider.value = tests; out.textContent = n.toLocaleString("en-US"); slider.setAttribute("aria-valuetext", `${n} tests`);
    [shadow, 0, access, signed === 1].forEach((on, i) => pinned.find((b) => +b.dataset.pin === i)?.setAttribute("aria-pressed", !!on));
    fail.setAttribute("aria-pressed", failed);
    said.textContent = `${v}, ${failed ? "a line failed" : short ? `${short} ${short > 1 ? "lines" : "line"} not passed` : "every line passed"}`;
    if (world.still.matches) settle();
    world.wake();
  }
  const settle = () => { lines().forEach(([up], i) => { doors[i].up = up; }); spin = 1; };
  const go = steps(root, (step) => {
    const [t, run, checked, sign, bad_] = STEPS[step]; tests = t; shadow = run; access = checked; signed = sign; failed = !!bad_;
    const was = model; if (step === 3) model = 1; else if (!step) model = 0; if (model !== was) spin = 0;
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
  swap.onclick = () => { model = 1 - model; spin = 0; tests = 0; shadow = 0; signed = 2; failed = false; follow(); };

  const { canvas } = world, door = (e) => { const t = world.under(e); return t ? +t.slice(1) : -1; };
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = door(e) >= 0 ? "pointer" : ""; });
  canvas.addEventListener("click", (e) => { const i = door(e); if (i >= 0) tap(i); });

  go(0); settle();
  function move(dt) {
    const now = lines();
    doors.forEach((d, i) => { d.up = Math.abs(now[i][0] - d.up) < 0.002 ? now[i][0] : mix(d.up, now[i][0], 1 - Math.exp(-dt * 4)); });
    spin = Math.min(1, spin + dt / 1.2);
  }
  const frame = (dt) => { if (dt) move(dt); release.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ tests, shadow, access, signed, failed, model, up: doors.map((d) => d.up) }), frame: (seconds = 1 / 60) => { for (let t = 0; t < seconds; t += 1 / 60) move(1 / 60); frame(1 / 60); world.draw(); } };
}
