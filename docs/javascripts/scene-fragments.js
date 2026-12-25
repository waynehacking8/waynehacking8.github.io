/* The opening picture of the post on 3FS: one block of the KV cache is cut into 10 pieces of data and 2 of parity, each
   on its own server. A read asks 11 servers and takes the first 10 answers. A tap switches a server off and on. */
import { mix, part, steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const DATA = 10, ALL = 12, ASK = 11, FLY = 0.9, LOOP = 6.5;  // pieces, seconds
const STEPS = [["whole", []], ["stored", []], ["read", []], ["read", [2, 9]], ["read", [2, 5, 9]]];
const LATE = [0.5, 0.15, 0.6, 0.3, 0.75, 0.45, 1.9, 0.2, 0.65, 0.35, 0.8, 0.55];  // when each server answers; one is slow
const seat = (i) => { const a = (15 + 30 * i) * Math.PI / 180; return [5 * Math.sin(a), 0, -3.15 * Math.cos(a)]; };
const slot = (i) => [(i % 5 - 2) * 0.5, 0.1 + Math.floor(i / 5) * 0.45, 0];
const SPARE = [[1.95, 0.1, 0], [1.95, 0.55, 0]], arc = (a, b, k, up) => [mix(a[0], b[0], k), mix(a[1], b[1], k) + Math.sin(k * Math.PI) * up, mix(a[2], b[2], k)];

export async function mount(root) {
  const [fail, repair] = root.querySelectorAll(".scene__try button"), [upOut, askOut, blockOut] = root.querySelectorAll("dd");
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 44], at: [0, 0.2, 0.15], wide: 13.6 } : { from: [0, 50], at: [0, 0.2, 0.15], wide: 12 },
    { cast: ["/assets/toys/frame.glb", "/assets/toys/servers.glb"], reach: 8 });
  const servers = Array.from({ length: ALL }, (_, i) => ({ on: world.put("server", seat(i), { scale: 0.68, tap: `server${i}` }), off: world.put("server-down", seat(i), { scale: 0.68, tap: `server${i}` }) }));
  world.put("pad", [0, 0, 0]).scale.set(3.1, 0.55, 1.25);
  const data = world.many("box", 40), parity = world.many("box-checked", 20);
  let mode = "whole", down = new Set(), t = 0;
  const up = () => servers.map((_, i) => i).filter((i) => !down.has(i));

  /* Who answers and where each piece lies in the block: data in its own place, parity in the places left open. */
  function answers() {
    const asked = up().slice(0, ASK).sort((a, b) => LATE[a] - LATE[b]), used = asked.slice(0, DATA), open = slotsOpen(used);
    return asked.map((i, n) => ({ i, spare: n >= DATA, to: n >= DATA ? SPARE[0] : slot(i < DATA ? i : open.shift()), at: LATE[i] }));
  }
  const slotsOpen = (used) => Array.from({ length: DATA }, (_, i) => i).filter((i) => !used.includes(i));

  function show() {
    data.begin(); parity.begin();
    const kind = (i) => i < DATA ? data : parity, top = (i) => { const [x, , z] = seat(i); return [x, 0.34, z]; };
    servers.forEach((s, i) => { s.on.visible = !down.has(i); s.off.visible = down.has(i); });
    if (mode === "whole") {
      for (let i = 0; i < DATA; i++) data.add(slot(i), 0, 0.82);
      for (let i = 0; i < 2; i++) { const k = part(t % LOOP, 0.6 + i * 0.5, 1.3 + i * 0.5) * (1 - part(t % LOOP, LOOP - 0.5, LOOP)); if (k > 0.01) parity.add(arc(slot(4 + 5 * i), SPARE[i], k, 0.7), 0, 0.82 * k); }
    } else if (mode === "stored") {
      const s = t % LOOP, gone = part(s, LOOP - 0.5, LOOP);
      for (let i = 0; i < ALL; i++) { const k = part(s, 0.7 + i * 0.13, 0.7 + i * 0.13 + FLY); kind(i).add(arc(i < DATA ? slot(i) : SPARE[i - DATA], top(i), k, 1.4), 0, 0.82 * Math.max(0.01, 1 - gone)); }
    } else {
      const s = t % LOOP, all = answers(), whole = all.length >= DATA, end = 1 - part(s, LOOP - 0.5, LOOP), ready = Math.max(...all.slice(0, DATA).map((a) => a.at)) + FLY;
      for (const i of up()) kind(i).add(top(i), 0, 0.82);
      for (const a of all) {
        const k = part(s, a.at, a.at + FLY); if (k <= 0) continue;
        const solved = whole && !a.spare && a.i >= DATA ? part(s, ready + 0.2, ready + 0.6) : 0;  // the block is computed back
        const at = arc(top(a.i), a.to, k, 1.4), size = 0.82 * Math.max(0.01, end);
        if (solved < 0.5) kind(a.i).add(at, solved * Math.PI, size); else data.add(at, solved * Math.PI + Math.PI, size);
      }
    }
    data.end(); parity.end();
    for (const i of servers.keys()) { const [x, , z] = seat(i); world.say(`off${i}`, down.has(i) ? "off" : "", Math.abs(x) > 4 ? [x * 1.27, 0.2, z] : [x, 0, z + (z > 0 ? 0.5 : 0.62)], "toy__below toy__late"); }
    const n = Math.min(DATA, up().length);
    world.say("block", mode === "whole" ? "one block<br><small>440 KiB</small>" : mode === "stored" ? "each piece<br><small>44 KiB</small>" : n < DATA ? `pieces left<br><small>${n} of 10</small>` : "block again<br><small>any 10 pieces</small>", [0, 0, 0.78], `toy__below${mode === "read" && n < DATA ? " toy__late" : ""}`);
    world.say("spare", mode === "whole" ? "parity<br><small>2 pieces</small>" : "", [2.05, 0, 0.78], "toy__below");
    world.say("servers", "servers<br><small>12</small>", [0, 0.6, -3.7]);
  }

  const words = () => {
    const n = up().length, lost = n < DATA;
    upOut.textContent = `${n} of 12`; askOut.textContent = mode === "read" ? Math.min(ASK, n) : 0; blockOut.textContent = lost ? "lost" : "safe"; blockOut.classList.toggle("is-hot", lost);
    fail.disabled = !n; repair.disabled = !down.size; world.wake();
  };
  const start = () => { t = mode === "whole" ? 3 : mode === "stored" ? 4 : 3.6; };  // a still picture shows the result
  const go = steps(root, (step) => { mode = STEPS[step][0]; down = new Set(STEPS[step][1]); start(); words(); });
  const flip = (i) => { if (down.has(i)) down.delete(i); else down.add(i); mode = "read"; start(); go(down.size > 2 ? 4 : down.size ? 3 : 2, true); words(); };
  fail.onclick = () => flip([2, 9, 5, 0, 7, 11, 3, 8, 1, 10, 4, 6].find((i) => !down.has(i)));
  repair.onclick = () => { down.clear(); mode = "read"; start(); go(2, true); words(); };
  const hit = (e) => { const s = world.under(e); return s ? +s.slice(6) : -1; };
  world.canvas.addEventListener("click", (e) => { const i = hit(e); if (i >= 0) flip(i); });
  world.canvas.addEventListener("pointermove", (e) => { world.canvas.style.cursor = hit(e) >= 0 ? "pointer" : ""; });
  go(0);
  const frame = (dt) => { t += dt; show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ mode, down: [...down] }), frame: (seconds = 1 / 60) => { frame(seconds); world.draw(); } };
}
