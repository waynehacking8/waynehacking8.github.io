/* The opening picture of the inference engine lessons post: eight slots of GPU memory shared by experts and KV,
   twelve experts in host memory, and 24 tokens that want four of them. A miss either copies the expert up over
   PCIe or sends the work down to the CPU. All costs and sizes are schematic. */
import { drag, mix, part, player, steps, text } from "/javascripts/scene.js";

const SLOTS = 8, TOKENS = 24, COPY = 3, CPU = 1, HIT = .25;  // a copy is drawn as three runs on the CPU
const NAMES = "ABCDEFGHIJKL";
const STEPS = [[2, 4, "copy"], [2, 4, "cpu"], [5, 2, "copy"], [5, 4, "copy"]];  // KV slots, tokens in a row, what a miss does
const SX = (i) => 6 + i * 46, HX = (e) => 6 + e * 31;  // left edge of a GPU slot, of an expert in host memory
const SY = 56, HY = 188;

/* The 24 tokens one by one: what each asks for, what moves, and what the slots hold afterwards. */
function run(kv, row, way) {
  const room = SLOTS - kv, held = Array.from({ length: Math.min(4, room) }, (_, i) => ({ e: i, used: i - 9 }));
  const slots = Array.from({ length: room }, (_, i) => held[i] || { idle: true });
  const events = [];
  let cost = 0;
  for (let n = 0; n < TOKENS; n++) {
    const e = 4 + Math.floor(n / row) % 4, hit = slots.findIndex((s) => s.e === e);
    const before = slots.map((s) => ({ ...s }));
    let to = hit, out = null;
    if (hit >= 0) slots[hit].used = n;
    else if (way === "copy") {
      // Experts that are wanted now rank above kept conversations, so those go first, then the expert unused the longest.
      to = slots.findIndex((s) => s.idle);
      if (to < 0) to = slots.reduce((best, s, i) => s.used < slots[best].used ? i : best, 0);
      out = slots[to]; slots[to] = { e, used: n };
    }
    const took = hit >= 0 ? HIT : way === "copy" ? COPY : CPU;
    if (hit < 0) cost += way === "copy" ? COPY : CPU;
    events.push({ e, hit: hit >= 0, to, out, before, took, cost });
  }
  return { events, slots, cost, long: events.reduce((sum, v) => sum + v.took, 0) };
}

export function mount(root) {
  const svg = root.querySelector("svg"), rowIn = root.querySelector("input"), rowOut = root.querySelector("label b"), play = player(root);
  const ways = [...root.querySelectorAll("[data-way]")];
  let kv = 2, row = 4, way = "copy";

  const tile = (x, y, w, h, c, name) => `<rect class="${c}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w}" height="${h}"/>` + (name ? text(x + w / 2, y + h / 2 + 5, name, "say") : "");
  const expert = (x, y, e, extra = "") => tile(x, y, 42, 46, "a", NAMES[e]) + extra;
  const talk = (x, y) => `<rect class="rest" x="${x}" y="${y}" width="42" height="46"/><path class="wire" d="M${x + 8} ${y + 10}h26M${x + 8} ${y + 17}h18"/>` + text(x + 21, y + 37, "idle", "say");

  const draw = (long) => {
    const now = run(kv, row, way), other = run(kv, row, way === "copy" ? "cpu" : "copy");
    const unit = Math.min(.24, 6 / now.long), full = now.long * unit + .1;
    rowIn.value = row; rowOut.textContent = `${row} token${row > 1 ? "s" : ""}`;
    ways.forEach((b) => b.setAttribute("aria-pressed", b.dataset.way === way));
    play(long ?? full, (t) => {
      const done = t >= full || long === .01;
      let at = done ? TOKENS : 0, left = t / unit;
      while (at < TOKENS && left >= now.events[at].took) left -= now.events[at++].took;
      const ev = at < TOKENS ? now.events[at] : null, k = ev ? left / ev.took : 1;
      const moving = ev && !ev.hit && way === "copy";
      let g = text(6, 14, "The next 24 tokens want", "mute");
      now.events.forEach((v, n) => { g += text(11 + n * 15.6, 33, NAMES[v.e], `say${n < at && !v.hit ? " no" : ""}`); });
      if (ev) g += `<path class="hot" d="M${5 + at * 15.6} 39h12"/>`;
      // GPU memory
      g += text(6, 52, "GPU memory", "strong") + text(374, 52, "KV in use", "mute end");
      const held = ev ? ev.before : now.slots;
      for (let i = 0; i < SLOTS - kv; i++) {
        const s = moving && i === ev.to ? null : held[i];
        g += s ? s.idle ? talk(SX(i), SY) : expert(SX(i), SY, s.e) : `<rect class="gone" x="${SX(i)}" y="${SY}" width="42" height="46"/>`;
        if (ev && ev.hit && i === ev.to) g += `<rect class="hot" x="${SX(i) - 2}" y="${SY - 2}" width="46" height="50"/>`;
      }
      for (let i = SLOTS - kv; i < SLOTS; i++) g += `<rect class="c" x="${SX(i)}" y="${SY}" width="42" height="46"/><path class="wire" d="M${SX(i) + 6} ${SY + 9}h30M${SX(i) + 6} ${SY + 16}h30M${SX(i) + 6} ${SY + 23}h30"/>` + text(SX(i) + 21, SY + 39, "KV", "say");
      // The wall between experts and KV can be pulled.
      const wx = SX(SLOTS - kv) - 2;
      g += `<g class="grip" data-drag="kv" role="slider" tabindex="0" aria-label="Slots held by KV in use" aria-valuemin="2" aria-valuemax="6" aria-valuenow="${kv}"><circle class="reach" cx="${wx}" cy="${SY + 23}" r="24"/><circle cx="${wx}" cy="${SY + 23}" r="10"/><path d="M${wx - 3} ${SY + 19}l-4 4l4 4M${wx + 3} ${SY + 19}l4 4l-4 4"/></g>`;
      if (done) {
        const parked = now.events.filter((v) => v.out?.idle).length, evicted = now.events.filter((v) => v.out && !v.out.idle).length;
        g += text(6, 119, way === "cpu" ? "Nothing on the GPU moved" : [parked && `${parked} idle parked`, `experts evicted ${evicted} times`].filter(Boolean).join(", "), "no");
      }
      // PCIe and the host
      g += `<path class="wire" d="M0 126H380M0 164H380"/>` + text(6, 150, "PCIe", "mute");
      g += text(6, 181, "Host memory and CPU: 12 experts", "strong");
      for (let e = 0; e < 12; e++) {
        const busy = ev && !ev.hit && way === "cpu" && ev.e === e && k > .3 && k < .75;
        g += tile(HX(e), HY, 27, 38, busy ? "launch" : "b", NAMES[e]);
        const times = now.events.slice(0, at).filter((v) => v.e === e && !v.hit).length;
        if (times) g += text(HX(e) + 14, HY + 54, `×${times}`, "say no");
      }
      // The traveller: a whole expert going up, or a small activation going down and back.
      if (moving) {
        const up = part(k, 0, .9);
        if (ev.out) {
          const o = SX(ev.to);
          g += ev.out.idle ? `<g opacity="${(1 - k).toFixed(2)}">${talk(o, SY - 30 * k)}</g>` + text(374, 150, "idle parked", "end")
            : `<g opacity="${(1 - k).toFixed(2)}">${expert(mix(o, HX(ev.out.e), part(k, 0, 1)), mix(SY, HY, part(k, 0, 1)), ev.out.e)}</g>` + text(374, 150, `${NAMES[ev.out.e]} evicted`, "no end");
        }
        g += tile(mix(HX(ev.e), SX(ev.to), up), mix(HY, SY, up), 42, 46, "launch", NAMES[ev.e]);
      } else if (ev && !ev.hit) {
        const down = k < .5 ? part(k, 0, .4) : 1 - part(k, .65, 1);
        g += `<circle class="ball" cx="${mix(SX(1.5), HX(ev.e) + 14, down).toFixed(1)}" cy="${mix(SY + 52, HY - 4, down).toFixed(1)}" r="6"/>`;
      }
      // Time spent on misses, the way that is on against the other one.
      const spent = ev ? (at ? now.events[at - 1].cost : 0) : now.cost;
      [["copy", "Copy weights", 262], ["cpu", "CPU computes", 286]].forEach(([w, name, y]) => {
        const mine = w === way, cost = mine ? spent : other.cost, best = (mine ? now.cost : other.cost) < (mine ? other.cost : now.cost);
        g += text(6, y + 12, name, mine ? "strong" : "mute") + `<rect class="${mine ? "launch" : "data"}" x="112" y="${y}" width="${(cost * 2.6).toFixed(1)}" height="15"/>`;
        if (done && best) g += text(118 + cost * 2.6, y + 12, "less time", "no strong");
        if (done && !mine && now.cost === other.cost) g += text(118 + cost * 2.6, y + 12, "a tie", "strong");
      });
      const focused = svg.contains(document.activeElement);
      svg.innerHTML = g;
      if (focused) svg.querySelector('[data-drag="kv"]').focus({ preventScroll: true });
    });
  };
  const which = () => way === "cpu" ? 1 : kv + 4 <= SLOTS ? 0 : row < 4 ? 2 : 3;
  const set = () => { go(which(), true); draw(.01); };
  const go = steps(root, (step) => { [kv, row, way] = STEPS[step]; draw(); });
  rowIn.oninput = () => { row = +rowIn.value; set(); };
  ways.forEach((b) => { b.onclick = () => { way = b.dataset.way; go(which(), true); draw(); }; });
  const wall = (n) => { kv = Math.max(2, Math.min(6, n)); set(); };
  drag(svg, (_, x) => wall(SLOTS - Math.round((x - 6) / 46)), () => {});
  // The arrows push the wall the way they point.
  svg.addEventListener("keydown", (event) => {
    const by = { ArrowLeft: 1, ArrowUp: 1, ArrowRight: -1, ArrowDown: -1 }[event.key];
    if (by) { event.preventDefault(); wall(kv + by); }
  });
  go(0);
}
