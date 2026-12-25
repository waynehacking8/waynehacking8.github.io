/* The opening picture of the post on one engineer with many agents. A row is two hours of one agent, and the front row is
   the person's. Beige: the agent works alone. Green: it has the person. Rust: it waits for the person. The minutes are the
   post's example: 30 alone, and 10 or 4 of the person for each change. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const SECONDS = [10, 10, 11, 10, 11, 11, 10], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, FOUR, EIGHT, TEN, LESS, AGAIN, WRONG] = STARTS;
const OUT = 0.4, ALONE = 30, LONG = 120, MINUTE = 0.066, LEFT = -3.65, WIDTH = 0.62;  // minutes, and how wide one is
const FREE = 0, YOURS = 1, WAITS = 2;
const ROWS = { 0: [1, 10, 0, 2.3], 1: [4, 10, 1.05, 1.75], 2: [8, 10, 0.66, 1.0], 5: [8, 4, 0.66, 1.0] };  // agents, minutes of the person, row to row, size of an agent
const PARTS = [["the brief", 2], ["approvals", 3], ["the check", 5]];
const SENT = [3, 6, 10];  // the ones of twelve that come back

const VIEWS = {
  wide: [[48, 0, 0, 0.3, 10.8], [48, 0, 0, 0.3, 11], [50, 0, 0, 0.35, 11.2], [48, 0, 0, 0.2, 11], [48, 0, 0, 0.2, 11], [50, 0, 0, 0.35, 11.2], [48, 0, 0, 0.1, 10.4]],
  tall: [[50, 0, 0, 0.3, 10.4], [50, 0, 0, 0.3, 10.4], [52, 0, 0, 0.35, 10.4], [50, 0, 0, 0.2, 10.4], [50, 0, 0, 0.2, 10.6], [52, 0, 0, 0.35, 10.4], [50, 0, 0, 0.1, 10]],
};

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 50], at: [0, 0, 0], wide: 10 }),
    { cast: ["/assets/toys/rag-people.glb", "/assets/toys/routing-people.glb", "/assets/toys/routing-desk.glb", "/assets/toys/sample-slips.glb"], reach: 10 });
  const agents = Array.from({ length: 8 }, () => world.actor("judge", [0, 0, 0])), second = world.actor("judge-other", [0, 0, 0]), you = world.actor("accountant", [0, 0, 0]);
  const kinds = [world.many("slip-alt", 120), world.many("slip-ok", 120), world.many("slip-wrong", 60)];

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), during = (t, from, to, soft = OUT) => ramp(t, from, soft) * (1 - ramp(t, to, soft));
  const size = (o, full, k, at) => { o.visible = k > 0.01; o.scale.setScalar(full * (0.7 + 0.3 * k)); o.position.set(...at); };
  const used = [0, 0, 0], slip = (kind, x, y, z, scale) => { kinds[kind].add([x, y, z], 0, scale); used[kind]++; };
  /* A stretch of time in a row, from minute a to minute b, as one long piece. */
  const bar = (kind, a, b, z, scale) => {
    a = Math.max(0, a); b = Math.min(LONG, b); if (b - a < 0.4) return;
    slip(kind, LEFT + (a + b) / 2 * MINUTE, 0, z, scale);
    const m = kinds[kind].mesh, at = m.matrix.clone(), n = used[kind] - 1; m.getMatrixAt(n, at);
    const wide = ((b - a) * MINUTE - 0.05) / (WIDTH * scale); for (const e of [0, 1, 2]) at.elements[e] *= wide; m.setMatrixAt(n, at);
  };

  /* The rows of a scene up to the minute `now`. The visits go round, so that agent i has the person i visits later. */
  function rows([many, mine, pitch, big], now, k, zYou) {
    const round = Math.max(ALONE + mine, many * mine), gap = round / many, tile = pitch ? Math.min(0.82, pitch * 1.12) : 1;
    for (let i = 0; i < many; i++) {
      const z = (i - (many - 1) / 2) * pitch - 0.75;
      size(agents[i], big, k, [-4.35, 0, z - 0.1]);
      const first = many === 1 ? ALONE : i * gap;
      for (let from = first - round; from < now; from += round) {
        bar(YOURS, from, Math.min(now, from + mine), z, tile * k); bar(YOURS, from, Math.min(now, from + mine), zYou, tile * k);
        bar(FREE, from + mine, Math.min(now, from + mine + ALONE), z, tile * k); bar(WAITS, from + mine + ALONE, Math.min(now, from + round), z, tile * k);
      }
    }
  }

  function draw(t) {
    const tall = root.clientWidth <= 700, views = VIEWS[tall ? "tall" : "wide"], small = !tall && toy.clientWidth <= 700;
    const at = (from) => from + OUT, scene = Math.max(0, STARTS.findLastIndex((s) => t >= at(s))), k = during(t, scene ? at(STARTS[scene]) : -1, STARTS[scene + 1] ?? 1e3);
    const [up, x, y, z, wide] = views[scene];
    world.look({ from: [0, up], at: [x, y, z], wide: small ? wide * 1.08 : wide });

    kinds.forEach((m) => m.begin()); used.fill(0);
    agents.forEach((a) => { a.visible = false; }); second.visible = false;
    const set = ROWS[scene], zYou = scene === 0 ? 2.35 : scene === 1 ? 2.3 : 2.75, now = set ? 25 + 95 * ramp(t, STARTS[scene] + 1, scene ? 5 : 6) : 0;
    if (set) rows(set, now, k, zYou);
    // The ten minutes one by one. What others can do flies to them and is no longer the person's.
    if (scene === 3 || scene === 4) {
      let n = 0;
      PARTS.forEach(([, many], p) => { for (let j = 0; j < many; j++, n++) {
        const home = [-3.55 + n * 0.62 + p * 0.5, 0, 0.75], goes = scene === 4 && (p === 1 || (p === 2 && j > 1)), far = p === 1 ? [-0.9 + (j - 1) * 0.55, 0, -0.75] : [2.4 + (j - 3) * 0.55, 0, -0.75];
        const fly = goes ? ramp(t, LESS + (p === 1 ? 1.8 : 3.6) + j * 0.18, 1) : 0, seen = scene === 3 ? ramp(t, TEN + 0.3 + n * 0.12, 0.3) : 1;
        if (seen > 0.01) slip(fly > 0.5 ? FREE : YOURS, home[0] + (far[0] - home[0]) * fly, Math.sin(fly * Math.PI) * 0.8, home[2] + (far[2] - home[2]) * fly, 0.88 * k * seen);
      } });
      if (scene === 4) { size(second, 1.7, k, [-0.9, 0, -2]); size(agents[0], 1.7, k, [2.4, 0, -2]); } else size(agents[0], 1.7, k, [2.4, 0, -1.4]);
    }
    if (scene === 6) for (let i = 0; i < 12; i++) {
      const bad = SENT.includes(i), looked = t > WRONG + 1.6 + i * 0.28, back = bad ? ramp(t, WRONG + 5.8 + SENT.indexOf(i) * 0.3, 1) : 0;
      const home = [-1.0 + (i % 4) * 0.92, 0, (Math.floor(i / 4) - 1) * 0.92 + 0.2], to = [3.3, 0, (SENT.indexOf(i) - 1) * 0.92 + 0.2];
      slip(looked ? bad ? WAITS : YOURS : FREE, home[0] + (to[0] - home[0]) * back, Math.sin(back * Math.PI) * 0.8, home[2], 1.2 * k);
    }
    kinds.forEach((m) => m.end());

    size(you, scene === 0 ? 2 : set ? 1.35 : 1.9, k, set ? [-4.35, 0, zYou] : scene === 6 ? [-3.2, 0, 0.3] : [-3.0, 0, -1.4]);
    const looks = scene === 0 ? +((now % 40) > 30) : scene === 6 ? during(t, WRONG + 1, WRONG + 5) : set ? 1 : 0, yes = scene === 4 ? ramp(t, LESS + 6, 0.4) : 0;
    you.act("walk", 0); you.act("interact-right", looks); you.act("idle", 1 - looks);
    [...agents, second].forEach((a) => a.act("idle", 1));

    const say = (key, words, spot, kind) => world.say(key, words, spot, kind), on = (from, to) => t > from && t < to, two = (name, less) => `${name}<br><small>${less}</small>`;
    const low = "toy__below", late = "toy__late", mid = (a, b) => LEFT + (a + b) / 2 * MINUTE;
    say("agent", on(0.5, FOUR) ? "an agent" : "", [-4.1, 0, -0.15], low); say("you", on(0.5, FOUR) ? "you" : "", [-4.35, 0, 2.85], low);
    say("alone", on(1.6, FOUR) ? two("30 minutes", "it works alone") : "", [mid(10, 30), 0, -1.4]);
    say("with", on(3.2, FOUR) ? two("10 minutes", "it needs you") : "", [mid(30, 40), 0, -0.25], low);
    say("free", on(6.6, FOUR) ? two("30 minutes free", "you wait for it") : "", [mid(40, 70), 0, 2.8], low);
    say("many", on(FOUR + 1, EIGHT) ? "4 agents" : on(EIGHT + 1, TEN) ? "8 agents" : on(AGAIN + 1, WRONG) ? "8 agents" : "", [mid(0, 25), 0, scene === 1 ? -3 : -3.65]);
    say("wait", on(EIGHT + 4, TEN) ? two("40 minutes waiting", "for each change") : on(AGAIN + 5, WRONG) ? "nobody waits" : "", [mid(85, 95), 0, -3.65], scene === 2 ? late : "");
    say("busy", on(FOUR + 5, EIGHT) ? two("your row", "no gap left") : on(EIGHT + 5, TEN) ? two("your row", "full, as before") : on(AGAIN + 5, WRONG) ? two("your row", "nearly full") : "", [mid(15, 25), 0, zYou + 0.42], low);
    say("rate", on(FOUR + 6, EIGHT) ? two("6 changes", "in an hour") : on(EIGHT + 6, TEN) ? two("6 changes", "still, in an hour") : on(AGAIN + 6, WRONG) ? two("14 changes", "in an hour") : "", [mid(85, 95), 0, zYou + 0.42], low);
    const middles = [-3.24, -1.19, 1.79];
    PARTS.forEach(([name, min], p) => say(`part${p}`, on(TEN + 2 + p * 1.2, LESS) ? two(name, `${min} minutes`) : "", [middles[p], 0, 1.25], low));
    say("me", on(TEN + 1, AGAIN) ? "you" : "", [-4.15, 0, -1.7]); say("it", on(TEN + 1, LESS) ? "the agent" : "", [4.15, 0, -1.7]);
    say("second", on(LESS + 1, AGAIN) ? two("a second model", t > LESS + 3.2 ? "approves commands" : "can approve") : "", [-0.95, 0, -4.05]);
    say("shows", on(LESS + 1, AGAIN) ? two("the agent", t > LESS + 5.2 ? "shows its test" : "can test") : "", [2.5, 0, -4.05]);
    say("brief", on(LESS + 5.8, AGAIN) ? two("the brief", "2 minutes") : "", [middles[0], 0, 1.25], low); say("read", on(LESS + 5.8, AGAIN) ? two("the check", "now 2 minutes") : "", [0.86, 0, 1.25], low);
    say("checked", on(WRONG + 0.9, WRONG + 5.8) ? two("12 changes", "from those agents") : on(WRONG + 7.4, 1e3) ? two("9 are done", "11 an hour, was 14") : "", [0.38, 0, 1.75], low);
    say("back", on(WRONG + 7.4, 1e3) ? two("3 come back", "checked twice") : "", [3.3, 0, 1.75], `${late} ${low}`);
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; [...agents, second, you].forEach((o) => o.visible && o.live(dt)); });
}
