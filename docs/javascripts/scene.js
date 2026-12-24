/* What the opening pictures of the posts share: the steps beside a picture, a clock, and a few ways to draw.
   A picture is overrides/partials/scenes/NAME.html (its words) and javascripts/scene-NAME.js (its drawing, mount()). */
export const part = (t, from, to) => { const k = Math.min(1, Math.max(0, (t - from) / (to - from))); return k * k * (3 - 2 * k); };
export const mix = (a, b, k) => a + (b - a) * k;
export const path = (points, c, open) => `<path class="${c}" d="M${points.map((p) => p.map((n) => n.toFixed(1)).join(" ")).join("L")}${open ? "" : "Z"}"/>`;
export const text = (x, y, words, c = "") => `<text class="${c}" x="${x.toFixed(1)}" y="${y.toFixed(1)}">${words}</text>`;

/* Seen from above at an angle: x runs to the lower right, y to the lower left, z is up, in pixels. */
export function iso(W, D) {
  const at = (x, y, z = 0) => [(x - y) * W / 2, (x + y) * D / 2 - z];
  const flat = (x, y, w, d, c, z = 0) => path([at(x, y, z), at(x + w, y, z), at(x + w, y + d, z), at(x, y + d, z)], c);
  const box = (x, y, w, d, h, z = 0) => flat(x, y, w, d, "a", z + h)
    + path([at(x, y + d, z + h), at(x + w, y + d, z + h), at(x + w, y + d, z), at(x, y + d, z)], "b")
    + path([at(x + w, y, z + h), at(x + w, y + d, z + h), at(x + w, y + d, z), at(x + w, y, z)], "c");
  return { at, flat, box };
}

/* Runs one drawing at a time: draw(seconds since it began). With reduced motion only its end is drawn. */
export function player(root) {
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  let run = 0;
  return (long, draw) => {
    const mine = ++run, start = performance.now();
    const frame = (time) => {
      if (mine !== run || !root.isConnected) return;
      const t = still.matches ? long : Math.min(long, Math.max(0, time - start) / 1000);
      draw(t);
      if (t < long) requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  };
}

/* The texts beside the picture, one at a time, with Back and Next, the arrow keys and a swipe over the picture.
   show(step) draws; the result moves to a step, or with quiet only changes the text. */
export function steps(root, show) {
  const texts = [...root.querySelectorAll("li")], last = texts.length - 1;
  const back = root.querySelector("[data-back]"), next = root.querySelector("[data-next]"), count = root.querySelector("output");
  let now = 0;
  const go = (to, quiet) => {
    now = Math.max(0, Math.min(last, to));
    texts.forEach((li, i) => li.classList.toggle("is-on", i === now));
    back.disabled = !now; next.textContent = now === last ? "Start again" : "Next"; count.value = `${now + 1} of ${texts.length}`;
    if (!quiet) show(now);
  };
  next.onclick = () => go(now === last ? 0 : now + 1);
  back.onclick = () => go(now - 1);
  // Only while the reader is in the figure, and never in a control that has its own use for the arrows.
  root.addEventListener("keydown", (e) => {
    if (e.target.closest("input, [role=slider]")) return;
    if (e.key === "ArrowRight") go(now + 1); else if (e.key === "ArrowLeft") go(now - 1);
  });
  const stage = root.querySelector(".toy, svg");
  // Back to top would lie on the picture, a short scroll from the top.
  new IntersectionObserver(([seen]) => root.classList.toggle("is-seen", seen.isIntersecting)).observe(stage);
  let from = null;
  stage.addEventListener("touchstart", (e) => { from = e.target.closest("[data-drag]") ? null : [e.touches[0].clientX, e.touches[0].clientY]; }, { passive: true });
  stage.addEventListener("touchend", (e) => {
    if (!from) return;
    const dx = e.changedTouches[0].clientX - from[0], dy = e.changedTouches[0].clientY - from[1];
    if (Math.abs(dx) > 50 && Math.abs(dx) > 2 * Math.abs(dy)) go(now + (dx < 0 ? 1 : -1));
  }, { passive: true });
  return go;
}

/* Pulls [data-drag] parts of the picture: move(name, x, y) in units of the drawing, done(name) when let go. */
export function drag(svg, move, done) {
  let held = null;
  const spot = (e) => { const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse()); return [p.x, p.y]; };
  svg.addEventListener("pointerdown", (e) => {
    const part = e.target.closest("[data-drag]");
    if (!part) return;
    held = part.dataset.drag; svg.setPointerCapture(e.pointerId); e.preventDefault();
  });
  svg.addEventListener("pointermove", (e) => { if (held !== null) move(held, ...spot(e)); });
  const drop = () => { if (held !== null) { const name = held; held = null; done(name); } };
  svg.addEventListener("pointerup", drop);
  svg.addEventListener("pointercancel", drop);
}
