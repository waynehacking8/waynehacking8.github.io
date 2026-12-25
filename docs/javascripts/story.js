/* A story: a 3D picture that tells one thing in steps by itself. Everything on it is a function of the time, so any moment
   can be shown at once. The names of the steps beside it are the only control. */
import { control, mix, part } from "/javascripts/scene.js";

/* The value at time t of a part that rests at each [time, value] and moves on to the next one: [t0, a], [t1, a], [t2, b]. */
export function track(t, keys) {
  let i = keys.length - 1; while (i > 0 && t < keys[i][0]) i--;
  const [from, a] = keys[i], next = keys[i + 1];
  if (!next || t <= from) return a;
  const k = part(t, from, next[0]);
  return Array.isArray(a) ? a.map((v, j) => mix(v, next[1][j], k)) : mix(a, next[1], k);
}

/* seconds: the length of each step. draw(time, step) shows a moment, and returns true while something the reader set off still moves. */
export function story(root, world, seconds, draw) {
  const still = world.still;
  const starts = seconds.map((_, i) => seconds.slice(0, i).reduce((a, b) => a + b, 0)), length = seconds.reduce((a, b) => a + b, 0), end = (i) => (starts[i + 1] ?? length) - 0.01;
  let time = 0, playing = false, begun = false, now = -1, moves = false;
  function paint() {
    const step = starts.findLastIndex((s) => time >= s);
    moves = draw(time, step) === true && !still.matches;
    now = step; mark(step, Math.min(1, (time - starts[step]) / seconds[step])); return moves;
  }
  const label = () => { root.dataset.state = playing ? "playing" : "paused"; };
  const run = (on) => { playing = on && !still.matches; label(); world.wake(); };
  const seek = (t) => { time = Math.max(0, Math.min(length - 0.01, t)); paint(); label(); world.wake(); };
  const show = (i) => { begun = true; seek(still.matches ? end(i) : starts[i]); run(true); };

  const toggle = () => { if (still.matches) return show(now === seconds.length - 1 ? 0 : now + 1); if (!playing && time >= length - 0.02) seek(0); run(!playing); };
  const mark = control(root, { at: () => now, pick: show, toggle, seen: (part) => { if (part >= 0.6 && !begun) { begun = true; run(true); } } });
  root.querySelector(".toy").onclick = toggle;

  /* Says whether there is more to draw. */
  const frame = (dt) => { if (playing) { time = Math.min(length - 0.01, time + dt); if (time >= length - 0.02) { playing = false; label(); } } return paint() || playing; };
  seek(still.matches ? length : 0);
  world.play(frame);
  root.story = { plain: world.plain, seek: (t) => { run(false); seek(t); world.draw(); }, show, state: () => ({ time, step: now, playing, moves, length, starts }) };
}
