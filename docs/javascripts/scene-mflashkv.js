/* The opening picture of the MFlashKV post: a timeline that a playhead runs through. Where the SSD read is not
   over when attention of layer ℓ should start, the GPU's own lane fills with waiting. Time is counted in layers. */
import { drag, part, player, steps, text } from "/javascripts/scene.js";

const LAYER = 812;  // µs, one decode layer
const PICK = .36;    // schematic: a pick, and the fix reads after a guess
const S = 104;    // width of one layer; the picture begins at layer ℓ−2's MoE, half a layer in
const X = (t) => 10 + (t - .5) * S;
const STEPS = [[0, false, 600], [1, false, 600], [2, false, 600], [2, true, 600], [2, false, 1100]];

/* What runs when, for a pick made `lead` layers early and a read of `r` layers. */
function plan(lead, poll, r) {
  const main = [], side = [], ssd = [];
  const layer = (from, last) => { main.push([from, from + .5, "a", "Attn"]); if (!last) main.push([from + .5, from + 1, "top", "MoE"]); };
  main.push([.5, 1, "top", "MoE"]);
  let start, attn;
  if (lead === 2 && poll) {
    side.push([.55, .95]); start = 1;
    main.push([1, 1 + r, "launch"]); layer(1 + r); attn = 2 + r;
  } else if (lead === 2) {
    side.push([.55, .95]); start = 1; layer(1);
    attn = Math.max(2, 1 + r);
    if (attn > 2) main.push([2, attn, "launch"]);
  } else if (lead === 1) {
    side.push([1, 1 + PICK]); start = 1 + PICK; layer(1);
    const fix = Math.max(2 + PICK, start + r);
    main.push([2, 2 + PICK, "b", "pick"]);
    attn = fix + PICK;
    main.push([2 + PICK, attn, "launch"]);
    ssd.push([fix, attn, "launch"]);
  } else {
    layer(1); main.push([2, 2 + PICK, "b", "pick"]); start = 2 + PICK; attn = start + r;
    main.push([start, attn, "launch"]);
  }
  layer(attn, true);
  ssd.unshift([start, start + r, "data"]);
  return { main, side, ssd, start, attn, end: attn + .5 };
}

export function mount(root) {
  const svg = root.querySelector("svg"), read = root.querySelector("input"), out = root.querySelector("[data-size]"), play = player(root);
  const leads = [...root.querySelectorAll("[data-lead]")], polls = root.querySelector("[data-poll]");
  let lead = 0, poll = false, us = 600;

  const draw = (long = 3.4) => {
    const p = plan(lead, poll, us / LAYER), rate = p.end / 3.1;
    read.value = us; out.textContent = `${Math.round(us)} µs`;
    leads.forEach((b) => b.setAttribute("aria-pressed", +b.dataset.lead === lead));
    polls.setAttribute("aria-pressed", poll); polls.disabled = lead !== 2;
    play(long, (s) => {
      const t = long < 1 ? p.end : Math.min(p.end, s * rate);
      const bar = (from, to, y, h, c) => t > from ? `<rect class="${c}" x="${X(from).toFixed(1)}" y="${y}" width="${Math.max(0, X(Math.min(to, t)) - X(from) - 1).toFixed(1)}" height="${h}"/>` : "";
      const ghost = (from, to, y, h) => t >= to ? "" : (from = Math.max(from, t), `<rect class="rest" x="${X(from).toFixed(1)}" y="${y}" width="${(X(to) - X(from) - 1).toFixed(1)}" height="${h}"/>`);
      let g = "";
      // The names of the layers ride with their blocks when waiting pushes them right.
      [.5, ...p.main.filter((b) => b[3] === "Attn").map((b) => b[0])].forEach((from, i) => { g += text(X(from), 18, ["ℓ−2", "ℓ−1", "layer ℓ"][i], i === 2 ? "strong" : "mute"); });
      p.main.forEach(([from, to, c, name]) => {
        g += ghost(from, to, 28, 42) + bar(from, to, 28, 42, c);
        if (name && t > from + .12) g += text((X(from) + X(to)) / 2, 54, name, "say");
      });
      const waits = p.main.filter((b) => b[2] === "launch");
      waits.forEach(([from, to]) => { if (t > from && X(to) - X(from) > 24) g += text(X(from), 87, poll && lead === 2 ? "polls" : "waits", "no strong"); });
      p.side.forEach(([from, to]) => {
        g += bar(from, to, 108, 22, "b") + (t > from ? text(X(from), 102, lead === 2 ? "pick ℓ" : "guess ℓ") : "");
        if (t > to) g += `<path class="wire" d="M${X(to) - 1} 119H${X(p.start) + 1}V152"/>`;
      });
      if (!p.side.length && t > p.start) g += `<path class="wire" d="M${X(p.start)} 70V152"/>`;
      p.ssd.forEach(([from, to, c], i) => { g += ghost(from, to, 152, 30) + bar(from, to, 152, 30, c) + (!i && t > from ? text(X(from) + 6, 147, "SSD read", "strong") : "") + (i && t > from ? text(X(from), 199, "fix", "no") : ""); });
      // The window: all the time the read has before attention of layer ℓ needs it.
      if (lead === 2) g += `<path class="wire" d="M${X(1)} 188v8H${X(2)}v-8"/>` + text(X(1.5), 213, "window 812 µs", "say");
      const gone = waits.reduce((sum, [from, to]) => sum + Math.max(0, Math.min(to, t) - from), 0);
      const said = lead === 1 ? (t > 2.25 ? "Waits for a second pick and fix reads" : "Reading a guess")
        : gone > 0 ? `GPU waits ${Math.round(Math.min(us, gone * LAYER))} µs` : t >= p.end ? "GPU never waits" : "GPU busy";
      g += text(200, 248, said, `say big${gone > 0 ? " no" : ""}`);
      if (t < p.end) g += `<path class="floor" d="M${X(t).toFixed(1)} 24V184"/>`;
      if (t >= p.end) {
        const x = X(p.start + us / LAYER) - 1;
        g += `<g class="grip" data-drag="read"><circle class="reach" cx="${x}" cy="167" r="24"/><circle cx="${x}" cy="167" r="11"/><path d="M${x - 3} 163l-4 4l4 4M${x + 3} 163l4 4l-4 4"/></g>`;
      }
      svg.innerHTML = g;
    });
  };
  const which = () => lead < 2 ? lead : poll ? 3 : us > LAYER ? 4 : 2;
  const set = () => { go(which(), true); draw(.01); };
  const go = steps(root, (step) => { [lead, poll, us] = STEPS[step]; draw(); });
  read.oninput = () => { us = +read.value; set(); };
  leads.forEach((b) => { b.onclick = () => { lead = +b.dataset.lead; poll = false; go(which(), true); draw(); }; });
  polls.onclick = () => { poll = !poll; go(which(), true); draw(); };
  drag(svg, (_, x) => {
    const start = plan(lead, poll, us / LAYER).start;
    us = Math.round(Math.min(1100, Math.max(50, ((x + 1 - 10) / S + .5 - start) * LAYER)) / 10) * 10; set();
  }, () => {});
  go(0);
}
