/* What the opening pictures of the posts share: the steps beside a picture and two ways to move from one state to the next.
   A picture is overrides/partials/scenes/NAME.html (its words) and javascripts/scene-NAME.js (its drawing, mount()). */
export const part = (t, from, to) => { const k = Math.min(1, Math.max(0, (t - from) / (to - from))); return k * k * (3 - 2 * k); };
export const mix = (a, b, k) => a + (b - a) * k;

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
  const stage = root.querySelector(".toy");
  // Back to top would lie on the picture, a short scroll from the top.
  new IntersectionObserver((all) => root.classList.toggle("is-seen", all.at(-1).isIntersecting)).observe(stage);
  let from = null;
  stage.addEventListener("touchstart", (e) => { from = e.target.closest("[data-drag]") ? null : [e.touches[0].clientX, e.touches[0].clientY]; }, { passive: true });
  stage.addEventListener("touchend", (e) => {
    if (!from) return;
    const dx = e.changedTouches[0].clientX - from[0], dy = e.changedTouches[0].clientY - from[1];
    if (Math.abs(dx) > 50 && Math.abs(dx) > 2 * Math.abs(dy)) go(now + (dx < 0 ? 1 : -1));
  }, { passive: true });
  return go;
}
