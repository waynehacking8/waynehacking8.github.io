/* The opening picture of the RAG post: 200 answers fall through the gates that are switched on.
   One letter for each answer of the public run: bit 1 is "made up", the next five say which gate blocks it.
   From eval/report_squad_rows.json in github.com/waynehacking8/nim-agent-blueprint (unguarded answers). */
import { player, steps, text } from "/javascripts/scene.js";

const ROWS = "AhA_JAB5A9ABgAgAfDAJxgBB9owABoQAIoAABBAKAIJ9FAl2BBRxlBAzAAAAgA_BtBJAERIBxAB3xvtAgkAAAAvR3IFABnABIAAkAhE_AB-_3BBoAIm3_AIbAAB32BBA43AJAAlNJAJlkAAA_g1E7lgAAA3gkA_A_ItJ2pRB4BgAA_AB9IBJkBxBABm3AAh5FAAAAg4_";
const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
const GATES = [["Same family", "judges itself"], ["Other family", "judges it"], ["MiniCheck", "reads the source"], ["Same family", "thinks first"], ["Other family", "thinks first"]];
const STEPS = [[], [0], [0, 1], [0, 1, 2], [0, 1, 2, 3, 4]];
const COLUMNS = 40, LEFT = 152, GAP = 6.1, TOP = 14, FIRST = 104, EACH = 58, FLOOR = 412, FALL = 420;

export function mount(root) {
  const svg = root.querySelector("svg"), play = player(root), on = new Set();
  // The run lists the answerable questions first; a stride of 73 mixes them.
  const dots = Array.from(ROWS, (_, i) => LETTERS.indexOf(ROWS[i * 73 % ROWS.length])).map((bits, i) => ({ wrong: bits & 1, blocks: bits >> 1, column: i % COLUMNS, row: Math.floor(i / COLUMNS), late: (i * 37 % 100) / 90 }));
  const line = (gate) => FIRST + gate * EACH;
  svg.innerHTML = GATES.map(([name, how], i) => `<g class="sieve" data-gate="${i}" role="button" tabindex="0" aria-label="${name}, ${how}">
      <rect class="reach" x="0" y="${line(i) - 40}" width="400" height="${EACH - 4}"/><path d="M${LEFT - 6} ${line(i)}H398"/>
      <text class="strong" y="${line(i) - 22}">${name}</text><text class="how" y="${line(i) - 6}">${how}</text><text class="count" y="${line(i) + 10}"></text></g>`).join("")
    + `<path class="floor" d="M${LEFT - 6} ${FLOOR}H398"/><g>${dots.map((d) => `<circle class="${d.wrong ? "wrong" : "sound"}" r="2.6"/>`).join("")}</g><g></g>`;
  const gates = [...svg.querySelectorAll(".sieve")], circles = [...svg.querySelectorAll("circle")], words = svg.lastChild;

  const draw = () => {
    gates.forEach((g, i) => g.setAttribute("aria-pressed", on.has(i)));
    const piles = {};
    for (const d of [...dots].sort((a, b) => b.row - a.row)) {
      d.stop = GATES.findIndex((_, i) => on.has(i) && d.blocks >> i & 1);
      const pile = `${d.stop} ${d.column}`; piles[pile] = (piles[pile] || 0) + 1;
      d.from = TOP + d.row * 6.4; d.to = (d.stop < 0 ? FLOOR : line(d.stop)) - 4 - (piles[pile] - 1) * 6;
      d.lands = d.late + Math.sqrt(2 * (d.to - d.from) / FALL);
    }
    play(3, (t) => {
      const sum = { "-1": [0, 0] }; GATES.forEach((_, i) => { sum[i] = [0, 0]; });
      dots.forEach((d, i) => {
        const y = Math.min(d.to, d.from + FALL / 2 * Math.max(0, t - d.late) ** 2);
        circles[i].setAttribute("transform", `translate(${LEFT + d.column * GAP} ${y})`);
        if (t >= d.lands) sum[d.stop][d.wrong ? 0 : 1]++;
      });
      gates.forEach((g, i) => { g.lastElementChild.textContent = on.has(i) ? `${sum[i][0]} made up, ${sum[i][1]} sound` : ""; });
      words.innerHTML = `<circle class="wrong" cx="5" cy="17" r="3.6"/><circle class="sound" cx="5" cy="35" r="3.6"/>` + text(15, 22, "made up") + text(15, 40, "sound")
        + text(0, FLOOR - 24, "Reader gets", "strong") + text(0, FLOOR - 8, `${sum[-1][0]} made up`, "no strong") + text(0, FLOOR + 8, `${sum[-1][1]} sound`);
    });
  };
  const go = steps(root, (step) => { on.clear(); STEPS[step].forEach((i) => on.add(i)); draw(); });
  const flip = (gate) => {
    if (!on.delete(gate)) on.add(gate);
    const same = STEPS.findIndex((s) => s.length === on.size && s.every((i) => on.has(i)));
    if (same >= 0) go(same, true);
    draw();
  };
  svg.onclick = (e) => { const g = e.target.closest(".sieve"); if (g) flip(+g.dataset.gate); };
  svg.onkeydown = (e) => { const g = e.target.closest(".sieve"); if (g && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); flip(+g.dataset.gate); } };
  go(0);
}
