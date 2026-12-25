/* The opening picture of the penetration testing post: one invoice that the wrong company can open, why a scanner misses
   it, the permission, the proof, a fix that blocks one request, and the fix that holds. White: a request, or a page nobody
   has judged. Green: a page its owner opens. Rust: a page that went to somebody else. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", GREEN = "#b7cb9d", RUST = "#d98a62";
const SECONDS = [14, 11, 13, 13, 11, 16, 19], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, SWAP, SCAN, PAPER, PROOF, PATCH, CAUSE] = STARTS;
const OUT = 0.4, LEFT = -3.5, APP = 3.4, REST = -1.1, ROWS = [-1.5, 1.7], LANES = [-1.2, 1.6], DOOR = 1.45, HALT = 1.1;
const VIEWS = { wide: [50, 0, 0, 0.1, 11.8], tall: [54, 0, 0, 0.1, 10.8] };

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 50], at: [0, 0, 0], wide: 10 }),
    { cast: ["/assets/toys/fed-a.glb", "/assets/toys/fed-b.glb", "/assets/toys/routing-people.glb", "/assets/toys/engines-machines.glb", "/assets/toys/fed-d.glb", "/assets/toys/robot.glb", "/assets/toys/lock.glb"], reach: 10 });
  await document.fonts.load("600 20px Mulish");
  const pen = document.createElement("canvas").getContext("2d"); pen.font = "600 100px Mulish";
  const card = (words, tone = WHITE, size = 0.48) => { const o = world.card(words, { w: pen.measureText(words).width / 100 * size + 0.36, d: size * 1.75, size }); o.paint({ tone }); return o; };
  const a = world.actor("a", [0, 0, 0]), b = world.actor("b", [0, 0, 0]), tester = world.actor("accountant", [0, 0, 0]), owner = world.actor("d", [0, 0, 0]), scanner = world.actor("robot", [0, 0, 0]);
  const app = world.put("laptop", [0, 0, 0]), paper = card("you may test this", WHITE, 0.48);
  const gate = world.put("gate-go", [0, 0, 0], { turn: -Math.PI / 2 + 0.95 }), door = gate.getObjectByName("gate-go-door");
  const ask41 = card("show 41"), ask42 = card("show 42"), own41 = card("invoice 41", GREEN), own42 = card("invoice 42", GREEN), ask = card("show 41"), leak = card("invoice 41", RUST);
  const pageA = card("41 for A"), pageB = card("41 for B"), badB = card("41 for B", RUST), made = card("invoice 99"), ask99 = card("show 99"), got99 = card("invoice 99", RUST), own99 = card("invoice 99", GREEN);
  const other = card("other spelling"), tries = ["show 99", "other spelling", "other type", "other role"].map((w) => card(w));
  const people = [a, b, tester, owner, scanner], parts = [...people, app, paper, gate, ask41, ask42, own41, own42, ask, leak, pageA, pageB, badB, made, ask99, got99, own99, other, ...tries];

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]);
  const size = (o, full, k, at) => { o.visible = k > 0.01; o.scale.setScalar(full * (0.7 + 0.3 * k)); if (at) o.position.set(...at); };

  function draw(t) {
    const tall = root.clientWidth <= 700, [up, x, y, z, wide] = VIEWS[tall ? "tall" : "wide"];
    world.look({ from: [0, up], at: [x, y, z], wide: !tall && toy.clientWidth <= 700 ? wide * 1.08 : wide });
    const scene = Math.max(0, STARTS.findLastIndex((s) => t >= s + OUT)), from = STARTS[scene], s = (n) => from + n;
    parts.forEach((o) => { o.visible = false; });
    // The two companies stay from the first step to the second.
    const gone = scene === 0 ? 1 : 1 - ramp(t, STARTS[scene + 1] ?? 1e3, OUT), near = gone * (scene < 2 ? 1 : ramp(t, from + OUT, 0.3));
    const slide = (o, stops, row, k = 1) => size(o, 1, near * k, [track(t, stops.map(([n, v]) => [s(n), v])), 0, row]);
    // A request goes to the app at `n` and its page comes back; both cards change places inside the app.
    const trade = (request, page, n, row) => {
      if (t < s(n + 1.9)) slide(request, [[n + 0.5, REST], [n + 1.9, HALT]], row, ramp(t, s(n), 0.3) * (1 - ramp(t, s(n + 1.6), 0.3)));
      else slide(page, [[n + 2.4, HALT], [n + 3.8, REST]], row, ramp(t, s(n + 2.3), 0.3));
    };

    if (scene < 2) {
      size(a, 1.75, near, [LEFT, 0, ROWS[0]]); size(b, 1.75, near, [LEFT, 0, ROWS[1]]); size(app, 0.95, near, [APP, 0, 0.1]);
      if (scene === 0) { trade(ask41, own41, 1.6, ROWS[0]); trade(ask42, own42, 6.6, ROWS[1]); }
      else {
        size(own41, 1, near, [REST, 0, ROWS[0]]);
        if (t < s(1.4)) size(own42, 1, 1 - ramp(t, s(1), 0.4), [REST, 0, ROWS[1]]); else trade(ask, leak, 1.6, ROWS[1]);
      }
    }
    if (scene === 2) {
      size(scanner, 2, near, [0, 0, -1]);
      size(pageA, 1.15, near * ramp(t, s(1.4), 0.4), [-1.9, 0, 0.9]); size(t < s(8.4) ? pageB : badB, 1.15, near * ramp(t, s(4), 0.4), [1.9, 0, 0.9]);
    }
    if (scene === 3) {
      size(owner, 1.9, near, [LEFT, 0, -0.2]); size(tester, 1.9, near, [-LEFT, 0, -0.2]);
      size(paper, 1, near * ramp(t, s(1.2), 0.4), [0, 0, -1.3]); size(made, 1, near * ramp(t, s(7.2), 0.4), [0, 0, 1.6]);
    }
    if (scene === 4) { size(tester, 1.9, near, [LEFT, 0, 0.4]); size(app, 0.95, near, [APP, 0, 0.1]); trade(ask99, got99, 1.8, 0.4); }
    if (scene === 5) {
      size(tester, 1.9, near, [LEFT - 0.2, 0, 0.3]); size(app, 0.95, near, [APP + 0.2, 0, 0.1]); size(gate, 1.9, near, [DOOR, 0, LANES[0]]); door.rotation.y = 0;
      slide(ask99, [[1.8, -1.6], [2.9, -0.4]], LANES[0], ramp(t, s(1.2), 0.3));
      if (t < s(9.4)) slide(other, [[7.6, REST], [9.3, 0.8]], LANES[1], ramp(t, s(6.8), 0.3) * (1 - ramp(t, s(9.1), 0.3)));
      else slide(got99, [[9.9, HALT], [11.3, REST]], LANES[1], ramp(t, s(9.8), 0.3));
    }
    if (scene === 6) {
      const asks = 13, back = 15.6;
      size(tester, 1.8, near, [LEFT - 0.5, 0, -1]); size(app, 0.95, near, [APP + 0.3, 0, -0.3]); size(gate, 2, near, [DOOR, 0, -0.4]);
      tries.forEach((o, i) => { const n = 0.9 + i * 2.2; slide(o, [[n + 0.3, -1.3], [n + 1.1, -0.4], [n + 1.6, -0.4], [n + 2.1, -1.1]], -0.4, ramp(t, s(n), 0.25) * (1 - ramp(t, s(n + 1.8), 0.3))); });
      door.rotation.y = 1.75 * (ramp(t, s(asks), 0.4));
      size(a, 1.75, near * ramp(t, s(11), 0.4), [LEFT - 0.5, 0, 2.1]);
      if (t < s(14.6)) { const go = track(t, [[s(12.2), 0], [s(13), 0.45], [s(13.4), 0.45], [s(14.5), 1]]); size(ask99, 1, near * ramp(t, s(11.4), 0.3) * (1 - ramp(t, s(14.2), 0.3)), [-1.6 + 4.4 * go, 0, 2 - 2.4 * Math.min(1, go / 0.45)]); }
      else { const go = track(t, [[s(14.8), 0], [s(back), 1]]); size(own99, 1, near * ramp(t, s(14.7), 0.3), [2.2 - 3.8 * go, 0, -0.4 + 2.4 * Math.max(0, (go - 0.5) * 2)]); }
    }

    const say = (key, words, at, kind = "toy__below") => world.say(key, words, at, kind), on = (p, q) => t > p && t < q, two = (name, small) => `${name}<br><small>${small}</small>`, late = "toy__late toy__below";
    const foot = [0, 0, 2.75];
    say("a", on(0.6, SCAN) ? "company A" : on(CAUSE + 11.6, 1e3) ? "company A" : "", [t < SCAN ? LEFT : LEFT - 0.3, 0, (t < SCAN ? ROWS[0] : 2.1) + 0.55]);
    say("b", on(0.6, SCAN) ? "company B" : "", [LEFT, 0, ROWS[1] + 0.55]);
    say("app", on(0.6, SCAN) || on(PROOF + 0.9, PATCH) ? "the app" : on(PATCH + 0.9, CAUSE) || on(CAUSE + 0.9, 1e3) ? "the app" : "", [t < PATCH ? APP : t < CAUSE ? APP + 0.2 : APP + 0.3, 0, t < CAUSE ? 1.2 : 0.85]);
    say("own", on(11, SWAP) ? two("each opens its own", "41 is A’s, 42 is B’s") : "", foot);
    say("leak", on(SWAP + 6, SCAN) ? two("A’s invoice, shown to B", "B only changed the number") : "", foot, late);
    say("scanner", on(SCAN + 0.9, PAPER) ? "the scanner" : "", [0, 2.3, -1.4], "");
    say("fineA", on(SCAN + 2.8, PAPER) ? "no error found" : "", [-1.9, 0, 1.5]); say("fineB", on(SCAN + 5.4, SCAN + 8.3) ? "no error found" : "", [1.9, 0, 1.5]);
    say("wrong", on(SCAN + 8.6, PAPER) ? two("not B’s to see", "the scanner cannot know") : "", [1.9, 0, 1.5], late);
    say("owner", on(PAPER + 0.9, PROOF) ? "the app’s owner" : "", [LEFT, 0, 0.45]);
    say("tester", on(PAPER + 0.9, PROOF) ? "the tester" : on(PROOF + 0.9, PATCH) ? two("the tester", "logged in as B") : on(PATCH + 0.9, CAUSE) ? "the tester" : on(CAUSE + 0.9, 1e3) ? "the tester" : "", t < PROOF ? [-LEFT, 0, 0.45] : t < PATCH ? [LEFT, 0, 1] : t < CAUSE ? [LEFT - 0.2, 0, 0.9] : [LEFT - 0.4, 0, -0.45]);
    say("note", on(PAPER + 1.8, PROOF) ? two("the permission", "what, how and when") : "", [0, 0, -0.75]);
    say("made", on(PAPER + 8.2, PROOF) ? two("a made-up invoice of A", "no customer’s data is touched") : "", [0, 0, 2.15]);
    say("proof", on(PROOF + 6, PATCH) ? two("proven", "one invoice is enough") : "", foot, late);
    say("stop", on(PATCH + 3.4, CAUSE) ? "blocked" : "", [-0.4, 0, LANES[0] + 0.55]);
    say("part", on(PATCH + 11.6, CAUSE) ? two("partially fixed", "another spelling still gets it") : "", foot, late);
    say("check", on(CAUSE + 0.9, 1e3) ? "whose is it?" : "", [DOOR - 0.2, 0, 0.5]);
    say("done", on(CAUSE + 2.2, CAUSE + 9.8) ? two(`${Math.min(4, 1 + Math.floor((t - CAUSE - 2) / 2.2))} of 4 blocked`, "the tester is not the owner") : on(CAUSE + 9.8, CAUSE + 15.6) ? two("all 4 blocked", "the tester is not the owner") : on(CAUSE + 16, 1e3) ? two("fixed", "only A opens A’s invoice") : "", [0.9, 0, 2.75]);
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; people.forEach((o) => { if (o !== scanner) o.act("walk", 0); o.act("idle", 1); o.live(dt); }); });
}
