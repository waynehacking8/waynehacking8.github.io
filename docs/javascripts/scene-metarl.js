/* The opening picture of the meta-RL post: the reader says which of two arms pays, and a rule that ignores the
   rewards pulls ten times beside an agent that adapts. Each step keeps what the agent learned in another place.
   The bandit is the post's own toy task. */
import { mix, part, path, player, steps, text } from "/javascripts/scene.js";

const PULLS = 10, FIRST = .9, EACH = .16;  // seconds: the first pull is slow, it is the one that teaches
const ARM = [104, 296];  // where the two arms stand

export function mount(root) {
  const svg = root.querySelector("svg"), play = player(root);
  let pays = 1, step = 0;
  const dot = (x, y, r, c) => `<circle class="${c}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}"/>`;
  const box = (x, y, w, h, c) => `<rect class="${c}" x="${x}" y="${y}" width="${w}" height="${h}"/>`;
  const knob = (x, y, turn) => dot(x, y, 11, "a") + path([[x, y], [x + 10 * Math.sin(turn), y - 10 * Math.cos(turn)]], "goal", 1);

  /* What changes inside the agent. `know` runs from 0 (nothing yet) to 1, `t` is the clock. */
  const inside = (know, t) => {
    const arm = `arm ${pays + 1}`;
    if (step === 0) return text(8, 108, "Weights", "strong") + [0, 1, 2, 3].map((i) => knob(106 + i * 32, 103, -.6 + i * .5)).join("")
      + text(8, 148, "Nothing inside changes", "mute");
    if (step === 1 || step === 4) {
      // The loop: the state is handed from each pull to the next.
      const a = Math.min(t, FIRST + EACH * 9) * 5, cx = 268, cy = 130;
      const loop = `<ellipse class="wire" cx="${cx}" cy="${cy}" rx="92" ry="31"/>` + dot(cx + 92 * Math.cos(a), cy + 31 * Math.sin(a), 5, "ball");
      return text(8, 108, "Weights", "strong") + [0, 1, 2, 3].map((i) => knob(20 + i * 30, 132, -.6 + i * .5)).join("") + text(8, 166, "fixed", "mute")
        + loop + box(cx - 60, cy - 17, 120, 34, "a") + text(cx, cy + 5, know > .5 ? `${arm} pays` : "state: ?", "say") + text(cx, 93, "Recurrent state", "say");
    }
    if (step === 2) {
      const share = mix(.5, pays ? 0 : 1, know), x = 20, w = 360;
      return text(8, 104, "Belief: which arm pays?", "strong") + box(x, 112, w * share, 30, "data") + box(x + w * share, 112, w * (1 - share), 30, "launch") + box(x, 112, w, 30, "wire")
        + path([[x + w * share, 108], [x + w * share, 146]], "hot", 1)
        + text(x, 163, `arm 1: ${Math.round(share * 100)}%`) + text(x + w, 163, `arm 2: ${100 - Math.round(share * 100)}%`, "end");
    }
    // Three gradient steps, each smaller than the last.
    const lean = (pays ? 1 : -1) * know, y = 150;
    return text(8, 104, "Weights", "strong") + [0, 1, 2, 3, 4, 5].map((i) => knob(108 + i * 34, 99, -.6 + i * .3 + lean * (i % 2 ? 1.3 : .8))).join("")
      + path([[20, y], [380, y]], "wire", 1) + path([[200, y - 9], [200, y + 9]], "wire", 1) + dot(200 + 172 * lean, y, 9, "ball")
      + text(20, y - 14, "arm 1", "mute") + text(380, y - 14, "arm 2", "mute end") + text(200, y - 14, "policy", "say");
  };

  // The arms stay in the page, so a press and the keyboard focus survive the redraws.
  svg.innerHTML = text(8, 13, "You decide which arm pays", "mute") + ARM.map((x, i) => `<g class="layer" data-arm="${i}" role="button" tabindex="0" aria-label="Make arm ${i + 1} the paying arm">`
    + box(x - 72, 22, 144, 52, "a") + dot(x + 46, 48, 12, "ball") + text(x - 58, 46, `arm ${i + 1}`, "strong") + text(x - 58, 65, "") + "</g>").join("") + "<g></g>";
  const arms = [...svg.querySelectorAll("[data-arm]")], rest = svg.lastChild;

  const draw = () => {
    arms.forEach((g, i) => {
      const [face, coin, , says] = g.children, on = pays === i;
      g.setAttribute("aria-pressed", on);
      face.setAttribute("class", on ? "a" : "side"); coin.style.display = on ? "" : "none";
      says.setAttribute("class", on ? "no strong" : "mute"); says.textContent = `pays ${on ? 1 : 0}`;
    });
    const leak = step === 4;
    play(FIRST + EACH * (PULLS - 1) + .3, (t) => {
      const done = t < FIRST ? 0 : Math.min(PULLS, 1 + Math.floor((t - FIRST) / EACH));
      // What the agent knows: before the first pull for a leak, after it otherwise.
      const know = leak ? part(t, .05, .5) : step === 3 ? [0, 1, 2].reduce((sum, i) => sum + [.6, .27, .13][i] * part(t, FIRST + i * .3, FIRST + i * .3 + .22), 0) : part(t, FIRST, FIRST + .4);
      const fixed = Array.from({ length: PULLS }, () => 0), adapts = fixed.map((_, i) => i ? pays : leak ? pays : 0);
      const row = (y, name, pulls, shown, note) => {
        const got = pulls.slice(0, shown).filter((a) => a === pays).length;
        return text(8, y, name, "strong") + text(392, y, shown ? `${got} of ${shown === PULLS ? PULLS : shown}` : "", "end strong")
          + pulls.map((a, i) => {
            const x = 25 + i * 38.9, hit = a === pays;
            return i < shown ? dot(x, y + 22, 14, hit ? "ball" : "a") + text(x, y + 27, a + 1, "say") : dot(x, y + 22, 14, "rest");
          }).join("") + (note ? text(8, y + 55, note, "mute") : "");
      };
      // The first pull travels to its arm.
      const flight = leak || step === 0 || t >= FIRST ? "" : dot(mix(25, ARM[0], part(t, .1, FIRST)), mix(278, 74, part(t, .1, FIRST)), 9, "ball");
      const hint = leak && t < .7 ? dot(mix(ARM[pays], 268, part(t, 0, .6)), mix(74, 116, part(t, 0, .6)), 7, "ball") : "";
      rest.innerHTML = inside(know, t)
        + row(194, "Ignores the rewards", fixed, done, "Average of your two choices: 5")
        + (step === 0 ? "" : row(272, leak ? "Reads a hint" : "Adapts", adapts, done, leak ? "Average: 10, first pull included" : "Average of your two choices: 9.5"))
        + flight + hint;
    });
  };
  const go = steps(root, (to) => { step = to; draw(); });
  const choose = (arm) => { if (arm !== pays) { pays = arm; draw(); } };
  arms.forEach((g, i) => {
    g.onclick = () => choose(i);
    g.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); choose(i); } };
  });
  go(0);
}
