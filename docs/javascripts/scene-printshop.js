/* The opening picture of the software factory post, as a shop that prints a mountain on shirts. A shirt is a fix, the press
   is the agent, the hand is the person, the motor is the trigger and the wooden gauge is the checks. The stamp is loose at
   first, so a print can lean. Pegs: plain for a shirt nobody has looked at, green for a straight print, rust for a leaning
   one. Every count here is an example. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const SECONDS = [14, 12, 10, 14, 11, 12, 13], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0));
const OUT = 0.4, ALL = 30, LINES = [7.2, 5.55, 3.9], PITCH = 1.28, HANG = 0.1, BIG = 1.5, DROP = 0.9;
// the press's hinge, and the middle of the print on the press, in the gauge and in the basket's mouth
const HINGE = -0.6, PRESS = [HINGE + 1.25, 1.3, 0.09], GAUGE = [3.7, 1.3, 0.05], BASKET = [3.7, 0.7, 0.1], OPEN = -Math.PI * 0.93;
// Of thirty shirts the person looks at the first three. Of the rest, fourteen lean, some to the left and some to the right.
const READ = 3, WRONG = [3, 5, 6, 9, 10, 12, 15, 16, 18, 21, 22, 24, 27, 28], LEFT = 0.62, RIGHT = -0.55;
// pitch, middle, units across
const VIEWS = { wide: { near: [7, 0.45, 1.35, 9], gauge: [7, 0.7, 1.5, 10.2], all: [7, 0, 3.05, 15], row: [7, 0, 2.05, 13.6], who: [7, 0, 1.4, 11.5] }, tall: { near: [7, 0.55, 1.4, 8.4], gauge: [7, 0.75, 1.5, 9.4], all: [7, 0, 3.2, 13.8], row: [7, 0, 2.2, 13.2], who: [7, 0, 1.3, 9.6] } };
const LOOKS = [[0, "near"], [11.4, "near"], [12.8, "all"], [STARTS[3] + OUT, "all"], [STARTS[3] + 1.4, "gauge"], [STARTS[4] + OUT, "gauge"], [STARTS[4] + 1.5, "row"], [STARTS[5] + OUT, "row"], [STARTS[5] + 1.5, "all"], [STARTS[6] + OUT, "all"], [STARTS[6] + 1.6, "who"]];

export async function mount(root) {
  const toy = root.querySelector(".toy"), world = await stage(toy, () => ({ from: [0, 7], at: [0, 2, 0], wide: 14 }), { cast: ["/assets/toys/printshop.glb"], reach: 10 });
  world.scene.children.find((o) => o.geometry?.type === "PlaneGeometry").position.y = -0.45;
  const thing = (name, at) => world.put(name, at);
  thing("room").traverse((o) => { o.castShadow = false; }); const press = [thing("bed", [HINGE, 0, 0])], leaf = thing("leaf", [HINGE, 0, 0]), stamp = thing("stamp"), motor = thing("motor", [-4.4, 0, 0]), bolt = thing("bolt", [-4.1, 1.25, 0.1]), gauge = thing("frame", GAUGE), hand = thing("hand"), basket = thing("basket", [BASKET[0], 0, 0.15]), dummy = thing("dummy", [4, 0, 0]);
  leaf.add(stamp); stamp.position.set(1.25, 1.3, 0.09); press.push(leaf);
  const jars = [["jar-ink", -6.5], ["jar-red", -5.95]].map(([n, x]) => thing(n, [x, 0, 0.1])), lamps = Object.fromEntries(["off", "go", "stop"].map((n) => [n, thing(`lamp-${n}`)]));
  const pools = Object.fromEntries([["shirt", 34], ["shirt-good", 34], ["shirt-left", 20], ["shirt-right", 20], ["peg", 70], ["peg-good", 70], ["peg-bad", 40]].map(([n, most]) => [n, world.many(n, most)]));

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), mix = (a, b, k) => a.map((v, i) => v + (b[i] - v) * k), clamp = (v) => Math.max(0, Math.min(1, v));
  const place = (n) => [(n % 10 - 4.5) * PITCH, LINES[Math.floor(n / 10)], HANG];
  const kind = (n) => (WRONG.includes(n) ? (WRONG.indexOf(n) % 2 ? "shirt-right" : "shirt-left") : "shirt-good");
  /* A shirt by the middle of its print, `big` times its size on the line. */
  const wear = (name, [x, y, z], big, turn = 0, roll = 0) => pools[name].add([x - Math.sin(roll) * -0.6 * big, y + 0.6 * big * Math.cos(roll), z], turn, big, 0, roll);
  const hang = (n, name, turn = 0, tone = "peg", away = 0) => { const [x0, y, z] = place(n), x = x0 + away; pools[name].add([x, y, z], turn); for (const k of [-1, 1]) pools[tone].add([x + k * 0.2 * Math.cos(turn), y, z]); };
  const middle = (n) => { const [x, y, z] = place(n); return [x, y - 0.6, z]; };
  /* From the press, or from the gauge, up to its place on the line. */
  const fly = (n, name, from, k, turn = 0) => { const at = mix(from, middle(n), k); at[2] += Math.sin(k * Math.PI) * 1.4; wear(name, at, BIG + (1 - BIG) * k, turn * k); };
  const swing = (k) => { leaf.rotation.y = OPEN * (1 - k); };
  const lamp = (which) => { for (const [n, o] of Object.entries(lamps)) { o.visible = n === which; o.position.set(GAUGE[0], GAUGE[1] + 1.14, GAUGE[2] + 0.07); } };
  /* One pull of the press: how far it is shut. */
  const pull = (t, from) => track(t, [[from, 0], [from + 0.7, 1], [from + 0.9, 1], [from + 1.5, 0]]);

  function draw(t) {
    const scene = Math.max(0, STARTS.findLastIndex((s) => t >= s + (s ? OUT : 0))), since = t - STARTS[scene], small = toy.clientWidth <= 480, views = VIEWS[small ? "tall" : "wide"];
    const [up, x, y, wide] = track(t, LOOKS.map(([s, v]) => [s, views[v]])); world.look({ from: [0, up], at: [x, y, 0], wide: wide * (!small && toy.clientWidth < 700 ? 1.06 : 1) });
    Object.values(pools).forEach((p) => p.begin()); lamp("");
    const gone = 17 * ramp(since, OUT, 0.9), leaving = gone < 16.9; press.forEach((o) => { o.visible = scene < 6 || leaving; o.position.x = HINGE - (scene === 6 ? gone : 0); }); motor.visible = bolt.visible = [1, 2, 5].includes(scene) || ([3, 6].includes(scene) && leaving); gauge.visible = scene > 2; basket.visible = scene === 0 || (scene === 1 && leaving); basket.position.x = BASKET[0] + (scene === 1 ? gone : 0); dummy.visible = scene === 6; jars.forEach((o, i) => { o.visible = scene < 6 || leaving; o.position.x = -6.5 + 0.55 * i - (scene === 6 ? gone : 0); }); hand.visible = false;
    motor.position.x = -4.4 - (scene === 3 || scene === 6 ? gone : 0); bolt.position.x = motor.position.x + 0.3; gauge.position.set(...GAUGE); gauge.rotation.z = 0; stamp.rotation.z = 0; swing(0);
    const point = (at, above) => { hand.visible = at[1] > -2.4 && at[1] < 12; hand.rotation.z = above ? 2.1 : 0; hand.position.set(...at); };
    const away = [4.6, -2.6, 1.4], handle = (k) => { const a = OPEN * (1 - k); return [HINGE + 2.62 * Math.cos(a) + 0.05, 1.35, -2.62 * Math.sin(a) + 0.35]; };

    // The shirts of the step before leave along their lines.
    if (scene && leaving && scene !== 2) for (const n of scene === 1 ? [0] : scene === 4 ? [20] : [...Array(scene === 5 ? 10 : ALL).keys()].map((i) => i + (scene === 5 ? 20 : 0))) { const bad = scene === 3 && WRONG.includes(n); hang(n, scene === 3 ? kind(n) : "shirt-good", 0, bad ? "peg-bad" : "peg-good", gone); }

    if (scene === 0) {
      const one = pull(since, 1.7), two = pull(since, 8.9), shut = Math.max(one, two); swing(shut); stamp.rotation.z = LEFT * (1 - ramp(since, 7.5, 0.9));
      const tossed = ramp(since, 5.7, 0.9), next = ramp(since, 6.5, 0.6);
      if (tossed < 0.98) { const at = mix(PRESS, BASKET, tossed); at[1] += Math.sin(tossed * Math.PI) * 1; at[2] += Math.sin(tossed * Math.PI) * 0.8; wear(since < 2.5 ? "shirt" : "shirt-left", at, BIG * (1 - 0.75 * tossed), 0, -tossed * 1.6); }
      const up2 = ramp(since, 11.9, 1.2); if (next > 0) { if (up2 < 1) fly(0, since < 9.7 ? "shirt" : "shirt-good", mix([PRESS[0], PRESS[1] + 4, PRESS[2]], PRESS, next), up2); else hang(0, "shirt-good", 0, "peg-good"); }
      const show = [2.2, 0.9, 1], turning = [HINGE - 0.85, 1.05, 1.1];
      point(track(since, [[0.4, away], [1.6, handle(0)], [1.7, handle(0)]])); if (since > 1.7 && since < 3.2) point(handle(one));
      if (since >= 3.2) point(track(since, [[3.2, handle(0)], [4.1, show], [5.6, show], [5.8, [1.4, 1, 1]], [6.5, [3, 1.2, 1]], [7.4, turning], [8.4, [turning[0] + 0.3, 1.35, 1.1]], [8.9, handle(0)]]));
      if (since > 8.9 && since < 10.4) point(handle(two)); if (since >= 10.4) point(track(since, [[10.4, handle(0)], [11.2, show], [11.9, show], [12.8, away]]));
    }
    if (scene === 1 || scene === 2) {
      // The motor starts slowly and then prints shirt after shirt.
      const made = scene === 1 ? track(since, [[1.6, 0], [3.4, 2.2]]) + Math.max(0, since - 3.4) * 4.6 : 99, count = Math.min(ALL, made);
      if (count < ALL) { const beat = count / 2 % 1; swing(Math.sin(beat * Math.PI) ** 2); stamp.rotation.z = WRONG.includes(Math.floor(count)) ? LEFT : 0; } else stamp.rotation.z = RIGHT;
      motor.position.x = -4.4 + (count > 0 && count < ALL ? Math.sin(t * 60) * 0.012 : 0) - (scene === 1 ? (1 - ramp(since, OUT, 0.8)) * 5 : 0); bolt.position.x = motor.position.x + 0.3;
      for (let n = 0; n < Math.ceil(count); n++) {
        const k = clamp((made - n) / 3), read = n < READ, opened = scene === 2 ? ramp(since, 1 + (n - READ) * 0.13, 0.5) : 0, seen = read ? ramp(since, 5 + n * 1.5, 0.6) : opened;
        const turn = Math.PI * (1 - (scene === 2 && read ? 1 : seen)); if (k < 1) { fly(n, kind(n), PRESS, k, Math.PI); continue; }
        hang(n, kind(n), turn, turn > 1.5 ? "peg" : WRONG.includes(n) ? "peg-bad" : "peg-good");
      }
      if (made < ALL) wear("shirt", PRESS, BIG);
      if (scene === 1) { const spot = (n) => { const [a, b, c] = middle(n); return [a + 0.2, b + 0.02, c + 0.5]; }; point(track(since, [[3.6, [-2, 12, 0.8]], [4.9, spot(0)], [5.7, spot(0)], [6.4, spot(1)], [7.2, spot(1)], [7.9, spot(2)], [9, spot(2)]]), true); }
      else point(track(since, [[OUT, [middle(2)[0] + 0.2, middle(2)[1] + 0.02, middle(2)[2] + 0.5]], [1.4, [-2, 12, 0.8]]]), true);
    }
    if (scene === 3) {
      const one = pull(since, 2.2), two = pull(since, 8.4); swing(Math.max(one, two)); stamp.rotation.z = RIGHT * (1 - ramp(since, 7.4, 0.8));
      gauge.position.y = GAUGE[1] + (1 - ramp(since, 0.5, 0.8)) * 5;
      const across = since < 6 ? ramp(since, 3.9, 0.8) : 1 - ramp(since, 6.2, 0.8), across2 = ramp(since, 10, 0.8), behind = [GAUGE[0], GAUGE[1], 0.02], up2 = ramp(since, 12.2, 1.2);
      if (since < 7) wear(since < 3 ? "shirt" : "shirt-right", mix(PRESS, behind, across), BIG); else if (since < 7.4) wear("shirt-right", mix(PRESS, [PRESS[0], -3, 1.5], ramp(since, 7, 0.4)), BIG); else if (up2 < 1) fly(20, since < 9.2 ? "shirt" : "shirt-good", mix(mix([PRESS[0], PRESS[1] + 4, PRESS[2]], PRESS, ramp(since, 7.4, 0.6)), behind, across2), up2); else hang(20, "shirt-good", 0, "peg-good");
      lamp(since < 1.2 ? "" : (since > 4.7 && since < 6.6) ? "stop" : since > 10.9 ? "go" : "off");
      if (since < 3) point(track(since, [[0.9, away], [1.8, [HINGE - 2.2, 1.2, 0.9]], [2.2, [HINGE - 2.2, 1.2, 0.9]], [3, away]]));
    }
    if (scene === 4 || scene === 5) {
      const many = scene === 4 ? 10 : ALL, first = scene === 4 ? 20 : 0, made = scene === 4 ? Math.max(0, (since - 1.7) / 0.62) : track(since, [[2, 0], [3.4, 3]]) + Math.max(0, since - 3.4) * 4.6, behind = [GAUGE[0], GAUGE[1], 0.02];
      const count = Math.min(many, made); if (count < many) swing(Math.sin((scene === 4 ? count % 1 : count / 2 % 1) * Math.PI) ** 2);
      if (scene === 5) { motor.position.x = -4.4 + (count > 0 && count < many ? Math.sin(t * 60) * 0.012 : 0) - (1 - ramp(since, 0.6, 0.9)) * 5; bolt.position.x = motor.position.x + 0.3; }
      for (let n = 0; n < Math.ceil(count + 0.001) && n < many; n++) { const k = clamp((made - n) / (scene === 4 ? 1.8 : 4)); if (k >= 1) hang(first + n, "shirt-good", 0, "peg-good"); else if (k > 0) { if (k < 0.45) wear("shirt-good", mix(PRESS, behind, k / 0.45), BIG); else fly(first + n, "shirt-good", behind, (k - 0.45) / 0.55); } }
      if (made < many) wear("shirt", PRESS, BIG); lamp(made > 1 ? "go" : "off");
    }
    if (scene === 6) {
      const spots = small ? [-3.05, 0, 3.05] : [-3.7, 0, 3.7], into = (i) => (1 - ramp(since, 0.6 + i * 2.6, 0.9)) * 5, at = (i) => [spots[i], (i === 1 ? LINES[2] - DROP : GAUGE[1]) + into(i), 0.05], from = ramp(since, OUT, 1);
      const g = [GAUGE[0] + (spots[0] - GAUGE[0]) * from, GAUGE[1], GAUGE[2]]; gauge.position.set(...g); if (since > 1.3) wear("shirt-good", [g[0], g[1] + (1 - ramp(since, 1.3, 0.7)) * 5, 0.02], BIG); lamps[since > 2 ? "go" : "off"].visible = true; for (const o of Object.values(lamps)) o.position.set(g[0], g[1] + 1.14, 0.12);
      wear("shirt-good", at(1), BIG); for (const k of [-1, 1]) pools.peg.add([spots[1] + 0.3 * k, at(1)[1] + DROP, 0.05]); if (since > 3.2) point(track(since, [[3.4, [spots[1] + 2, -2.6, 1.4]], [4.4, [spots[1] + 0.35, 2.6, 0.7]], [5.4, [spots[1] - 0.2, 2.9, 0.7]], [6.4, [spots[1] + 0.35, 2.6, 0.7]]]));
      dummy.position.set(spots[2], into(2), 0); wear("shirt-good", [spots[2], 1.12 + into(2), 0.28], BIG, 0.25 * Math.sin(Math.max(0, since - 7) * 1.6)); dummy.rotation.y = 0.25 * Math.sin(Math.max(0, since - 7) * 1.6);
    }
    Object.values(pools).forEach((p) => p.end());

    const on = (from, to = SECONDS[scene] + OUT) => since > from && since < to, two = (a, b) => `${a}<br><small>${b}</small>`, late = "toy__below toy__late", words = {}, put = (key, when, text, x, style = "toy__below") => { if (when) words[key] = [text, [x, -0.62, 0.8], style]; };
    if (scene === 0) {
      put("agent", on(3.6, 8.7), two("an AI agent", "prints what you ask for"), HINGE - 1.2); put("you", on(0.5, 3.4), two("you", "start it"), small ? 4 : 4.3);
      put("test", on(3.7, 5.7), two("it leans", "you send it back"), 2.3, late); put("ok", on(10.6, 11.3), "it works", 2.3);
      put("fix", on(13), two("a shirt", "is one fix"), 0);
    }
    if (scene === 1) { put("motor", on(1.5), two("a trigger", "starts every run"), -4.2); put("wait", on(10.2), two("27 wait for you", "you looked at 3"), 2.6, late); }
    if (scene === 2) put("wrong", on(5.4), two("14 of 27 lean", "nobody had looked"), 0, late);
    if (scene === 3) { put("agent", on(1.6), "the agent", HINGE - 1.2); put("check", on(1.6, 4.7) || on(6.8), two("checks", "straight prints fit"), 3.4); put("stop", on(4.8, 6.7), two("stopped", "and told why"), 3.4, late); }
    if (scene === 4) { put("ready", on(8.6), two("10 of 10 fit", "and nobody helped"), 0); }
    if (scene === 5) { put("motor", on(1.8), two("a trigger", "the same one"), -4.2); put("done", on(9.8), two("30 done", "0 wait for you"), 2.6); }
    if (scene === 6) { const spots = small ? [-3.05, 0, 3.05] : [-3.7, 0, 3.7]; put("code", on(1.6), two("checks", "Lauren Tan"), spots[0]); put("person", on(4.4), two("a person", "Stripe"), spots[1]); put("worn", on(7), two("test scenarios", "StrongDM"), spots[2]); }
    for (const key of ["agent", "you", "test", "ok", "fix", "motor", "wait", "wrong", "check", "stop", "ready", "done", "code", "person", "worn"]) world.say(key, ...(words[key] ?? ["", [0, 0, 0]]));
  }
  story(root, world, SECONDS, draw);
}
