/* The opening picture of the engines post: each engine as a line from the month it started, with the forks between
   them. The reader picks a machine and the lines that run on it light up. Months and machines are the post's. */
import { mix, part, path, player, steps, text } from "/javascripts/scene.js";

/* name, start (months after January 2023) and the machines the post names for it */
const ROWS = [
  ["Xolotl", 45, "rtx40"], ["Strata", 44, "mac rtx50 rtx40 rtx30 spark amd"], ["Basalt", 45, "rtx50 spark"],
  ["Basalt-Ada", 46, "rtx40"], ["Adamant", 46, "rtx40"], ["Halocline", 46, "rtx40"],
  ["NInfer", 41, "rtx50 spark"], ["NInfer-all", 43, "rtx50 rtx40 rtx30 gtx"], ["Seppia", 47, "rtx50 rtx40 rtx30"], ["llm.asm", 46, "rtx30"],
  ["ds4", 40, "mac spark"], ["MTPLX", 40, "mac"], ["Splash", 44, "mac"], ["Kapitsa", 45, "mac"],
  ["openset-llm", 46, "cpu"], ["llama.cpp", 2, "mac rtx50 rtx40 rtx30 gtx spark amd cpu server"], ["vLLM, SGLang", 1, "server"],
];
/* what a lit line, or one that is nearly lit, still asks of the machine */
const NOTES = {
  mac: { ds4: "DeepSeek first", Splash: "M3 or newer" }, rtx50: { NInfer: "5090 only", Seppia: "24 GB card" },
  rtx40: { Xolotl: "4090, 110 GB RAM", Halocline: "4090", Seppia: "4090" }, rtx30: { Adamant: "planned" }, cpu: { "openset-llm": "Linux, WSL2" },
};
const SAID = { mac: "on a Mac", rtx50: "on RTX 50", rtx40: "on RTX 40", rtx30: "on a 3090", gtx: "on GTX 8 GB", spark: "on DGX Spark", amd: "on AMD", cpu: "with no GPU", server: "on a server" };
/* child, parent, and how far the fork sits from the child's month, so that three forks of one month stay apart */
const FORKS = [["Xolotl", "Strata", 0], ["Basalt", "Strata", 0], ["Basalt-Ada", "Basalt", -6], ["Adamant", "Basalt", 0], ["Halocline", "Basalt", 6], ["NInfer-all", "NInfer", 0]];
const FAMILY = ["Strata", "Xolotl", "Basalt", "Basalt-Ada", "Adamant", "Halocline"];
const END = 336, NOW = 47.5;
/* 2023 and early 2024 sit left of a break, May 2026 onwards takes the room. */
const at = (month) => month < 24 ? 102 + month * 1.2 : 154 + (month - 40) * 24.2;
const month = (k) => k < .1 ? mix(0, 13, k * 10) : mix(40, NOW, (k - .1) / .9);
const Y = (i) => 44 + i * 15.5;

export function mount(root) {
  const svg = root.querySelector("svg"), play = player(root), picks = [...root.querySelectorAll("[data-pick]")];
  let pick = null, family = false;

  const draw = () => {
    picks.forEach((b) => b.setAttribute("aria-pressed", b.dataset.pick === pick));
    play(1.6, (t) => {
      const k = part(t, 0, 1.5), now = month(k), all = !pick && !family;
      const lit = ([name, , machines]) => pick ? machines.split(" ").includes(pick) : family && FAMILY.includes(name);
      let g = text(102, 12, "2023", "mute") + text(154, 12, "2026", "mute") + path([[134, 16], [128, 30]], "wire", true) + path([[141, 16], [135, 30]], "wire", true);
      [["May", 40], ["Jul", 42], ["Sep", 44], ["Nov", 46]].forEach(([m, n]) => { g += text(at(n), 28, m, "mute") + path([[at(n), 34], [at(n), 302]], "slat", true); });
      const from = (name) => at(ROWS.find((r) => r[0] === name)[1]);
      FORKS.forEach(([child, parent, by]) => {
        const i = ROWS.findIndex((r) => r[0] === child), p = ROWS.findIndex((r) => r[0] === parent), x = from(child) + by;
        if (all && ROWS[i][1] > now) return;
        const hot = family && FAMILY.includes(child);
        g += path([[x, Y(p)], [x, hot ? mix(Y(p), Y(i), part(t, .2, 1.1)) : Y(i)]], `${hot ? "hot" : "wire"}${child === "Halocline" ? " masked" : ""}`, true);
      });
      ROWS.forEach((row, i) => {
        const [name, start] = row, on = lit(row), by = FORKS.find((f) => f[0] === name)?.[2] ?? 0, x = at(start) + by, y = Y(i);
        g += text(4, y + 4.5, name, on ? "strong" : all ? "" : "mute");
        if (all && start > now) return;
        const to = all ? (start < 24 ? Math.min(at(now < 24 ? now : 13), 126) : at(now)) : END;
        if (start < 24) {
          g += path([[x, y], [all && now < 24 ? to : 126, y]], on ? "hot" : all ? "wire" : "gone", true);
          if (!all || now >= 40) g += path([[143, y], [all ? Math.max(143, at(now)) : END, y]], on ? "hot" : all ? "wire" : "gone", true);
        } else if (on) g += path([[x, y], [END, y]], "gone", true) + path([[x, y], [mix(x, END, k), y]], "hot", true);
        else g += path([[x, y], [to, y]], all || family ? "wire" : "gone", true);
        g += `<circle class="${on ? "ball" : "dot"}" cx="${x}" cy="${y}" r="${on ? 4.2 : 2.6}"/>`;
        const note = NOTES[pick]?.[name];
        if (note) g += text(x - 8, y + 4.5, note, "say no end");
      });
      if (pick) {
        const n = ROWS.filter(lit).reduce((sum, r) => sum + r[0].split(", ").length, 0);
        g += text(4, 14, `${n} of 18`, "no strong") + text(4, 28, SAID[pick], "strong");
      } else g += text(4, 14, family ? "Strata's" : "18 engines,", "strong") + text(4, 28, family ? "family" : "Dec 2026", "strong");
      svg.innerHTML = g;
    });
  };
  const go = steps(root, (step) => { family = step === 1; pick = [null, null, "rtx40", "server"][step]; draw(); });
  picks.forEach((b) => { b.onclick = () => { pick = b.dataset.pick; family = false; go(pick === "server" ? 3 : 2, true); draw(); }; });
  go(0);
}
