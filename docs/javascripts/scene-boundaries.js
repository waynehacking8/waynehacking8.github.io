/* The opening picture of the three-runtimes post: one repair task goes round the same loop, and the outlines of who
   owns what redraw for each runtime. The reader breaks the loop at a handoff and adds or removes a sandbox. */
import { drag, mix, part, path, player, steps, text } from "/javascripts/scene.js";

// Two outlines a runtime: the part that keeps policy and state, and the part the loop runs in. Six corners each, paired so
// that every edge stays level or upright while one shape turns into another.
const SERVICE = [[2, 56], [344, 56], [344, 112], [167, 112], [167, 268], [2, 268]];
const LOOP = [[170, 116], [308, 116], [308, 140], [308, 140], [308, 164], [170, 164]];
const RUNTIMES = [
  { owner: "TypeScript host", loop: "Python kernel", gate: "extension gate", weak: "not proven default", runs: "your OS account", boxed: "external sandbox",
    outer: SERVICE, inner: [[172, 116], [304, 116], [304, 170], [398, 170], [398, 268], [172, 268]],
    kept: ["Python namespace", "session artifact", "Continual Harness"], check: { loop: ["kernel state"], kept: ["child registry"], runs: ["file side effects"] } },
  { owner: "One personal service", loop: "AIAgent loop", gate: "command approval", runs: "local terminal", boxed: "container backend",
    outer: SERVICE, inner: LOOP,
    kept: ["session database", "MEMORY.md", "skills"], check: { kept: ["session write", "index", "memory scope"], runs: ["terminal backend"] } },
  { owner: "Gateway", loop: "embedded runtime", gate: "exec policy", runs: "Gateway host", boxed: "sandbox",
    outer: SERVICE, inner: LOOP,
    kept: ["transcript", "workspace files", "memory index"], check: { owner: ["session routing"], kept: ["transcript", "memory provenance", "plugin state"] } },
];
// The loop, as corners, and the four handoffs where it can break: how far along the loop, and what has happened by then.
const ROUND = [[250, 18], [322, 18], [322, 176], [322, 219], [232, 219], [162, 219], [24, 219], [24, 18], [150, 18]];
const STOPS = [
  { at: [322, 46], name: "model call", files: "files unchanged", record: "no result yet" },
  { at: [322, 146], name: "tool", files: "files half done?", record: "no result yet" },
  { at: [197, 219], name: "result write", files: "files changed", record: "result not written" },
  { at: [24, 118], name: "next context", files: "files changed", record: "result written" },
];
const LONG = 2.6;

const long = ROUND.slice(1).map((p, i) => Math.hypot(p[0] - ROUND[i][0], p[1] - ROUND[i][1]));
const along = ([x, y]) => {
  let gone = 0;
  for (let i = 0; i < long.length; i++) {
    const [a, b] = [ROUND[i], ROUND[i + 1]];
    if (Math.hypot(x - a[0], y - a[1]) + Math.hypot(x - b[0], y - b[1]) < long[i] + .5) return gone + Math.hypot(x - a[0], y - a[1]);
    gone += long[i];
  }
  return gone;
};
const spot = (gone) => {
  let i = 0;
  while (i < long.length - 1 && gone > long[i]) gone -= long[i++];
  const k = Math.min(1, gone / long[i]);
  return [mix(ROUND[i][0], ROUND[i + 1][0], k), mix(ROUND[i][1], ROUND[i + 1][1], k)];
};
const rect = (x, y, w, h, c) => `<rect class="${c}" x="${x}" y="${y}" width="${w}" height="${h}"/>`;
const dot = (x, y, r, c) => `<circle class="${c}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}"/>`;

export function mount(root) {
  const svg = root.querySelector("svg"), play = player(root);
  const picks = [...root.querySelectorAll("[data-run]")], wall = root.querySelector("[data-box]");
  let run = 0, step = 0, stop = 2, boxed = false, shape = RUNTIMES[0];

  // The four handoffs stay in the page, so a press and the keyboard focus survive the redraws.
  svg.innerHTML = "<g></g>" + STOPS.map(({ at: [x, y], name }, i) => `<g class="layer" data-stop="${i}" role="button" tabindex="0" aria-label="Break the loop at the ${name}">${dot(x, y, 6, "a")}${dot(x, y, 22, "reach")}</g>`).join("");
  const scene = svg.firstChild, stops = [...svg.querySelectorAll("[data-stop]")];

  const draw = () => {
    const now = RUNTIMES[run], was = shape, halted = step === 1, reach = step >= 2;
    picks.forEach((b, i) => b.setAttribute("aria-pressed", i === run));
    wall.setAttribute("aria-pressed", boxed);
    stops.forEach((g, i) => { g.style.display = halted && i !== stop ? "" : "none"; });
    const end = halted ? along(STOPS[stop].at) : reach ? along([322, 176]) : along([150, 18]);
    play(LONG, (t) => {
      const k = part(t, 0, .6), blend = (a, b) => a.map((p, i) => [mix(p[0], b[i][0], k), mix(p[1], b[i][1], k)]);
      shape = { outer: blend(was.outer, now.outer), inner: blend(was.inner, now.inner) };
      const gone = end * part(t, .5, 1.9), [x, y] = spot(gone), passed = part(gone, along([322, 40]), along([322, 66]));
      // What the reader has to look at again after a stop, one item after another.
      let count = 0;
      const ask = (where, x, y, anchor = "") => (now.check[where] || []).map((words, i) => t < 1.9 + count++ * .1 ? "" : text(x, y + i * 18, `? ${words}`, `no strong ${anchor}`)).join("");

      let out = path(shape.outer, "goal") + path(shape.inner, "wire masked") + path(ROUND, "wire", 1);
      out += rect(150, 4, 100, 28, "a") + text(200, 23, "Model", "say");
      out += rect(6, 176, 156, 88, "top") + rect(232, 176, 162, 88, boxed ? "side" : "a") + (boxed ? rect(227, 171, 172, 98, "goal") : "");
      out += text(34, shape.outer[0][1] + 18, now.owner, "strong");
      // The gate: a bar that lifts when the action is let through.
      const lift = passed * 1.25;
      out += path([[310, 80], [310 + 28 * Math.cos(lift), 80 - 28 * Math.sin(lift)]], now.weak ? "hot masked" : "hot", 1) + dot(310, 80, 4, "dot")
        + text(298, 85, now.gate, "end") + (now.weak ? text(298, 103, now.weak, "mute end") : "");
      out += text(239, 129, "the loop", "say mute") + text(239, 146, now.loop, "say");
      out += halted ? ask("owner", 34, shape.outer[0][1] + 38) + ask("loop", 239, 163, "say") : "";
      // What is kept, and where the tool runs.
      out += halted
        ? text(14, 195, STOPS[stop].record, "strong") + ask("kept", 14, 216)
        : text(14, 195, "keeps", "mute") + now.kept.map((words, i) => text(14, 216 + i * 18, words)).join("");
      out += text(240, 195, "runs in", "mute") + text(240, 214, boxed ? now.boxed : now.runs, "strong")
        + (halted ? text(240, 234, STOPS[stop].files) + ask("runs", 240, 254) : "");
      if (reach) {
        // Without a wall the tool touches what the account can. With one, only what the sandbox is given.
        const spread = part(t, 1.8, 2.3);
        ["files", "network", "credentials"].forEach((words, i) => {
          const to = [236, 291, 362][i];
          out += boxed ? "" : path([[to, 264], [to, mix(264, 281, spread)]], "hot", 1);
          out += text(to, 296, words, boxed || spread < 1 ? "say mute" : "say no");
        });
        if (boxed) out += text(240, 240, "reach: what you") + text(240, 257, "mount and allow");
      }
      if (halted) {
        const [a, b] = STOPS[stop].at;
        out += `<g class="grip" data-drag="stop">${dot(a, b, 24, "reach")}${dot(a, b, 11, "")}<path d="M${a - 4} ${b - 4}l8 8M${a + 4} ${b - 4}l-8 8"/></g>`;
      }
      scene.innerHTML = out + (halted && gone >= end - .5 ? "" : dot(x, y, 7, "ball"));
    });
  };

  const PRESET = [[2, false], [2, false], [2, false], [2, true]];
  const go = steps(root, (to) => { step = to; [stop, boxed] = PRESET[to]; draw(); });
  const show = (to) => { step = to; go(to, true); draw(); };
  const halt = (i) => { if (i !== stop || step !== 1) { stop = i; show(1); } };
  picks.forEach((b, i) => { b.onclick = () => { run = i; draw(); }; });
  wall.onclick = () => { boxed = !boxed; show(boxed ? 3 : 2); };
  stops.forEach((g, i) => {
    g.onclick = () => halt(i);
    g.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); halt(i); } };
  });
  drag(svg, (_, x, y) => {
    const near = STOPS.map(({ at }) => Math.hypot(x - at[0], y - at[1]));
    halt(near.indexOf(Math.min(...near)));
  }, () => {});
  go(0);
}
