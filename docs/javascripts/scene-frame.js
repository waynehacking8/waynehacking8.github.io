/* The opening picture of the harness interview post: agent, booking tool and database pass messages, the reply to
   the first booking gets lost, and the done check counts the rows. The reader places the control and says whether
   the model follows it. The post gives no rates, so a run is one story and nothing is counted but its rows. */
import { mix, part, path, player, steps, text } from "/javascripts/scene.js";

const FRAME = ["Task", "Parts", "Failures", "Controls", "Eval"];  // the post's five steps
const FRAME_AT = [1, 3, 4, 4, 5];  // which of them each step of the picture is about
const AGENT = 46, TOOL = 200, DB = 346, EACH = .42;
const PRESET = [{ lost: false, control: 0, skips: false }, { lost: true, control: 0, skips: false }, { lost: true, control: 1, skips: true },
  { lost: true, control: 2, skips: true }, { lost: true, control: 2, skips: true }];

export function mount(root) {
  const svg = root.querySelector("svg"), play = player(root);
  const lose = root.querySelector("[data-lose]"), controls = [...root.querySelectorAll("[data-control]")], skip = root.querySelector("[data-skip]");
  let step = 0, set = { ...PRESET[0] };

  // The messages of one run: from, to, words, and whether it adds a row or never arrives.
  const messages = () => {
    const { lost, control, skips } = set, list = [
      { from: AGENT, to: TOOL, words: step === 4 ? "book, fare too high" : "book" },
      { from: TOOL, to: DB, words: control === 2 ? "write, key K" : "write", row: true },
      { from: DB, to: AGENT, words: lost ? "" : "booked", lost },
    ];
    if (!lost) return list;
    if (control === 1 && !skips) return [...list, { from: AGENT, to: DB, words: "booked already?" }, { from: DB, to: AGENT, words: "yes, one" }];
    return [...list, { from: AGENT, to: TOOL, words: "book again" },
      { from: TOOL, to: DB, words: control === 2 ? "write, key K" : "write", row: control !== 2 },
      { from: DB, to: AGENT, words: control === 2 ? "the first booking" : "booked" }];
  };

  const draw = () => {
    const { lost, control, skips } = set, over = step === 4;
    lose.setAttribute("aria-pressed", lost);
    controls.forEach((b, i) => b.setAttribute("aria-pressed", control === i + 1));
    skip.setAttribute("aria-pressed", control === 1 && skips);
    skip.disabled = control !== 1;
    const list = messages(), rows = list.filter((m) => m.row).length, done = .2 + list.length * EACH;
    play(done + (over ? 1.2 : .3), (t) => {
      // The five steps of the frame along the top, and the way back from the fifth to the third.
      const back = over ? part(t, done, done + .8) : 0, here = over && back > .5 ? 3 : FRAME_AT[step];
      let out = FRAME.map((name, i) => {
        const x = [34, 108, 192, 284, 364][i];
        return text(x, 14, `${i + 1} ${name}`, `say ${here === i + 1 ? "no" : "mute"}`) + (here === i + 1 ? path([[x - 30, 21], [x + 30, 21]], "hot", 1) : "");
      }).join("");
      if (back) {
        const bend = (k) => [mix(364, 192, k), 23 + Math.sin(Math.PI * k) * 17];
        out += path(Array.from({ length: 21 }, (_, i) => bend(back * i / 20)), "hot", 1);
        if (back === 1) out += path([[203, 25], [192, 23], [197, 33]], "hot", 1);
      }
      for (const [x, name, w] of [[AGENT, "Agent", 80], [TOOL, "Booking tool", 108], [DB, "Database", 92]]) {
        out += path([[x, 92], [x, 224]], "rest", 1) + `<rect class="a" x="${x - w / 2}" y="42" width="${w}" height="26"/>` + text(x, 60, name, "say");
      }
      // The control sits where it is enforced: a sentence the agent may read past, or a record beside the rows.
      if (control === 1) out += text(200, 85, `Prompt: “check before retrying”${skips ? " is skipped" : ""}`, `say ${skips ? "no" : ""}`);
      if (control === 2) out += text(200, 85, "The database keeps key K", "say");
      list.forEach((m, i) => {
        const k = part(t, .2 + i * EACH, .2 + (i + 1) * EACH);
        if (!k) return;
        const y = 110 + i * 22, stop = m.lost ? 122 : m.to, x = mix(m.from, stop, k), way = Math.sign(m.to - m.from);
        out += path([[m.from, y], [x, y]], m.lost ? "wire masked" : "wire", 1);
        if (k < 1) out += `<circle class="ball" cx="${x.toFixed(1)}" cy="${y}" r="5"/>`;
        else if (m.lost) out += path([[stop - 6, y - 6], [stop + 6, y + 6]], "hot", 1) + path([[stop - 6, y + 6], [stop + 6, y - 6]], "hot", 1) + text(stop - 12, y - 6, "lost", "no end strong");
        else out += path([[m.to - 8 * way, y - 5], [m.to, y], [m.to - 8 * way, y + 5]], "wire", 1);
        if (m.words && k > .5) out += text((m.from + m.to) / 2 + (Math.abs(m.to - m.from) > 200 ? 73 : 0), y - 5, m.words, "say");
      });
      // The rows the database now holds, and the done check that counts them.
      let shown = 0;
      list.forEach((m, i) => {
        if (!m.row || t < .2 + (i + 1) * EACH) return;
        const y = 232 + shown * 30;
        out += `<rect class="${shown ? "gate" : "a"}" x="262" y="${y}" width="10" height="24"/><rect class="a" x="272" y="${y}" width="122" height="24"/>`
          + text(280, y + 17, over ? "1 over budget" : `booking ${shown + 1}`, shown || over ? "no strong" : "");
        shown++;
      });
      out += text(4, 244, "Done check", "mute") + text(4, 262, "one booking, in budget");
      if (t >= done) out += text(4, 290, over ? "fails: over budget" : rows === 1 ? "passes: 1 row" : `fails: ${rows} rows`, `big ${rows === 1 && !over ? "" : "no"}`);
      svg.innerHTML = out;
    });
  };

  const go = steps(root, (to) => { step = to; set = { ...PRESET[to] }; draw(); });
  // The text follows what the reader set; a new failure stays on the last step.
  const change = (what) => {
    Object.assign(set, what);
    if (step !== 4) step = !set.lost ? 0 : set.control + 1;
    go(step, true); draw();
  };
  lose.onclick = () => change({ lost: !set.lost });
  controls.forEach((b, i) => { b.onclick = () => change({ control: set.control === i + 1 ? 0 : i + 1 }); });
  skip.onclick = () => change({ skips: !set.skips });
  go(0);
}
