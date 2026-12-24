/* The opening picture of the meta-RL post: two arms as two machines, of which the reader says which one pays, and an
   agent that pulls ten times. Each step keeps what the agent learned in another place: a box it sets down, the lever
   of its belief, the cogs of its weights, or nowhere because a hint gave the task away. The two rows of buttons are
   the pulls of a rule that ignores the rewards and of the agent. The bandit is the post's own toy task. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const PULLS = 10, EACH = .24, LEAN = .75, SUNK = -.11;  // SUNK: the button all under the floor
const ARM = [-2.7, .7], STAND = [-1.3, -.7], LEVER = [-1.9, -.1], BACK = -1.6, WEIGHTS = 3.25;
// The two rows: how far forward each lies, and where its buttons and name stand on the front row of the screen.
const ROWS = { z: [.6, 1.7], first: -2.35, pitch: .5, size: 1.48, names: -3.5 }, NARROW = { z: [.82, 2.16], first: -2.28, pitch: .465, size: 1.37, names: -3.45 };
const TOP = 2.05;
const GRADIENT = [.6, .27, .13];  // three steps, each smaller than the last
const COGS = [[-.26, -.27], [.26, .12], [-.26, .51]];  // on the roof of the weights

export async function mount(root) {
  const choose = [...root.querySelectorAll("button[data-arm]")], average = root.querySelector("[data-avg]");
  // On a phone the models fill only the middle of the usual canvas, and the controls under it need the room.
  const phone = matchMedia("(max-width: 759px)"), low = () => { root.querySelector(".toy").style.height = phone.matches ? "min(74vw, 32svh)" : ""; };
  phone.addEventListener("change", low); low();
  const world = await stage(root.querySelector(".toy"), () => (phone.matches ? { from: [0, 44], at: [-.2, 1.45, .2], wide: 9.3 } : { from: [0, 33], at: [-.2, .85, 0], wide: 9.4 }),
    { cast: ["/assets/toys/metarl.glb", "/assets/toys/courier.glb"], reach: 7 });
  const levers = ARM.map((x, a) => {
    world.put("machine", [x, 0, BACK], { scale: 1.1, tap: `a${a}` });
    return world.put("lever", [LEVER[a], 0, -.4], { scale: 1.6, tap: `a${a}` });
  });
  world.put("machine", [WEIGHTS, 0, BACK], { scale: 1.1 });
  const cogs = COGS.map(([x, z]) => world.put("cog", [WEIGHTS + x, 1.54, BACK + z], { scale: .6 }));
  const policy = world.put("lever", [WEIGHTS, 0, -.45], { scale: 2.1 });
  const hint = world.put("hint", [0, -2, -1], { scale: .85 });
  const robot = world.actor("courier", [STAND[0], 0, -.75], { scale: 1.9 }), state = world.put("state", [0, -2, 0], { scale: .75 });
  // Each place of a row has the button that paid and the one that missed; only one of the two is shown.
  const rows = ROWS.z.map(() => Array.from({ length: PULLS }, (_, i) => ({ paid: world.put("paid", [0, 0, ROWS.z[0]]), miss: world.put("miss", [0, 0, ROWS.z[0]]), hit: true, y: SUNK })));

  let pays = 1, step = 0, t = 0;
  const now = { x: STAND[0], lean: 0, turn: 0, hold: 0, hint: 0, walk: 0 };

  /* What the agent does in this step: the arm and the time of each of its ten pulls, and when it knows the task. */
  function plan() {
    const leak = step === 4, fixed = step === 0;
    const know = fixed ? Infinity : leak ? .5 : step === 3 ? 2 : 1.25;
    const first = leak ? (pays ? 2.1 : 1.3) : .8;
    const later = fixed ? first + EACH : leak ? first + EACH : (step === 3 ? 2.3 : 1.6) + (pays ? .9 : 0);
    return { know, arm: (i) => fixed || (!i && !leak) ? 0 : pays, at: (i) => i ? later + (i - 1) * EACH : first };
  }
  const long = () => plan().at(PULLS - 1) + .8;
  // The rule that ignores the rewards has played once the first step is over.
  const pulled = (row, i) => row ? step > 0 && t >= plan().at(i) : step > 0 || t >= plan().at(i);
  const paid = (row, i) => (row ? plan().arm(i) : 0) === pays;
  const gradient = () => step === 3 ? GRADIENT.reduce((sum, s, i) => sum + s * part(t, 1 + i * .4, 1.3 + i * .4), 0) : 0;

  function goals() {
    const { know, arm, at } = plan();
    let next = 0; while (next < PULLS - 1 && t > at(next) + .12) next++;
    const to = step !== 0 && t > know + (step === 3 ? .1 : .2) ? STAND[pays] : STAND[step === 4 ? 0 : arm(next)];
    const side = pays ? 1 : -1;
    const lean = step === 0 ? -1 : step === 3 ? side * gradient() : t >= know ? side : 0;
    return { x: to, lean, turn: gradient() * 4, hold: +((step === 1 || step === 4) && t >= know), hint: +(step === 4) };
  }
  const toward = (v, to, by) => v + Math.sign(to - v) * Math.min(Math.abs(to - v), by);
  function move(dt) {
    t = Math.min(long(), t + dt);
    const g = goals(), was = now.x;
    now.x = toward(now.x, g.x, dt * .8);
    now.walk = toward(now.walk, +(Math.abs(now.x - was) > 1e-4), dt * 6);
    now.lean = toward(now.lean, g.lean, dt * 2.5); now.turn = mix(now.turn, g.turn, 1 - Math.exp(-dt * 8));
    now.hold = toward(now.hold, g.hold, dt * 1.6); now.hint = toward(now.hint, g.hint, dt * 1.8);
    rows.forEach((row, r) => row.forEach((o, i) => {
      // A button changes its color only while it is down.
      const want = paid(r, i), up = pulled(r, i);
      if (o.y <= SUNK + 1e-4) o.hit = want;
      o.y = toward(o.y, up && o.hit === want ? 0 : SUNK, dt * .8);
    }));
  }
  function settle() {
    t = long();
    const g = goals();
    Object.assign(now, { x: g.x, lean: g.lean, turn: g.turn, hold: g.hold, hint: g.hint, walk: 0 });
    rows.forEach((row, r) => row.forEach((o, i) => { o.hit = paid(r, i); o.y = pulled(r, i) ? 0 : SUNK; }));
  }

  function show() {
    const { arm, at } = plan();
    // How far into a pull each machine's lever is.
    const down = [0, 0]; let pulling = 0;
    for (let i = 0; i < PULLS; i++) {
      const k = (t - at(i) + .1) / .22;
      if (k > 0 && k < 1) { down[arm(i)] = Math.sin(k * Math.PI); pulling = Math.max(pulling, down[arm(i)]); }
    }
    levers.forEach((o, a) => { o.joint("handle").rotation.z = (a ? 1 : -1) * (.35 - .8 * down[a]); });
    // The cogs turn and grow with each gradient step: the weights are no longer what they were.
    const size = .6 + .14 * now.turn / 4;
    cogs.forEach((o, i) => {
      o.scale.setScalar(size); o.position.set(WEIGHTS + COGS[i][0] * size / .6, 1.44 + .15 * size, BACK + COGS[i][1] * size / .6);
      o.rotation.y = (i % 2 ? -1 : 1) * now.turn + (i % 2 ? .3 : 0);
    });
    policy.joint("handle").rotation.z = -LEAN * now.lean;
    hint.position.set(beside(), mix(-1.3, 0, part(now.hint, 0, 1)), -1.1);
    // The robot faces the reader, turned towards the lever it pulls.
    const near = (now.x - STAND[0]) / (STAND[1] - STAND[0]), face = mix(-1, 1, near);
    robot.position.x = now.x; robot.rotation.y = mix(face, Math.sign(STAND[pays] - STAND[0] || 1) * 1.2, now.walk);
    // What the state holds leaves the machine and is set down between the arms, on the side the agent is not on.
    const k = part(now.hold, 0, 1), from = ARM[step === 4 ? pays : 0];
    state.visible = k > .001;
    state.position.set(mix(from, STAND[0] + STAND[1] - STAND[pays], k), mix(.3, 0, k) + Math.sin(k * Math.PI) * .8, mix(BACK, -1.15, k));
    robot.act("walk", now.walk); robot.act("interact-right", (1 - now.walk) * pulling); robot.act("idle", (1 - now.walk) * (1 - pulling));
    const lay = phone.matches ? NARROW : ROWS, places = lay.z.map(onScreen(lay));
    rows.forEach((row, r) => row.forEach((o, i) => {
      const { x, size } = places[r](lay.first + i * lay.pitch);
      for (const b of [o.paid, o.miss]) { b.position.x = x; b.position.z = lay.z[r]; b.scale.setScalar(lay.size * size); }
    }));
    for (const row of rows) for (const o of row) {
      o.paid.visible = o.hit; o.miss.visible = !o.hit;
      (o.hit ? o.paid : o.miss).slide("button", "y", o.y);
    }
    name(lay, places);
  }
  /* A nearer row would look wider than the front one: each place and size is taken back to what the front row shows. */
  const onScreen = (lay) => {
    const line = (z) => { const at = world.spot([0, 0, z])[0]; return [at, world.spot([1, 0, z])[0] - at]; }, [left, each] = line(lay.z[0]);
    return (z) => { const [from, per] = line(z); return (x) => ({ x: (left + each * x - from) / per, size: each / per }); };
  };
  // Between the second arm and the weights, or left of the first arm.
  const beside = () => (pays ? (ARM[1] + WEIGHTS) / 2 - .11 : ARM[0] - 1.2);

  function name(lay, places) {
    const knows = now.hold > .5;
    ARM.forEach((x, a) => world.say(`arm${a}`, `Arm ${a + 1}<br><small>pays ${+(pays === a)}</small>`, [x, TOP, BACK]));
    world.say("agent", `Agent<br><small>${step === 1 || step === 4 ? `arm ${knows ? pays + 1 : "?"}` : "10 pulls"}</small>`, [(ARM[0] + ARM[1]) / 2, TOP, BACK]);
    world.say("weights", `Weights<br><small>${step === 3 ? "3 gradient steps" : "fixed"}</small>`, [WEIGHTS, TOP, BACK]);
    const two = Math.round((now.lean + 1) * 50), share = two >= 50 ? `arm 2: ${two}%` : `arm 1: ${100 - two}%`;
    world.say("policy", `${step === 2 ? "Belief" : "Policy"}<br><small>${two === 50 ? "50 : 50" : share}</small>`, [WEIGHTS, 0, lay.z[0] + .3]);
    world.say("hint", now.hint > .9 ? "Hint" : "", [beside(), 1.25, -1.1], "toy__hot");
    const titles = ["Fixed rule", step === 4 ? "Reads a hint" : "Adapts"];
    rows.forEach((row, r) => {
      let shown = 0, got = 0;
      row.forEach((o) => { if (o.y > SUNK / 2) { shown++; got += o.hit; } });
      world.say(`row${r}`, `${titles[r]}<br><small>${shown ? `${got} of ${shown}` : "no pulls yet"}</small>`, [places[r](lay.names).x, 0, lay.z[r] + .3]);
    });
  }

  function words() {
    choose.forEach((b, a) => b.setAttribute("aria-pressed", pays === a));
    average.textContent = step === 0 ? "5 of 10" : step === 4 ? "10 of 10" : "9.5 of 10";
    if (world.still.matches) settle();
    world.wake();
  }
  const go = steps(root, (to) => { step = to; t = 0; words(); });
  const set = (arm) => { if (arm !== pays) { pays = arm; t = 0; words(); } };
  choose.forEach((b, a) => { b.onclick = () => set(a); });
  const { canvas } = world, under = (e) => { const tap = world.under(e); return tap ? +tap.slice(1) : -1; };
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = under(e) >= 0 ? "pointer" : ""; });
  canvas.addEventListener("click", (e) => { const a = under(e); if (a >= 0) set(a); });

  go(0);
  const frame = (dt) => { if (dt) move(dt); robot.live(dt); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ pays, step, t }), frame: (seconds = 1 / 60) => { for (let s = 0; s < seconds; s += 1 / 60) move(1 / 60); frame(1 / 60); world.draw(); } };
}
