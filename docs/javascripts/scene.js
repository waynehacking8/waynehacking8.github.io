/* What the opening pictures of the posts share: the steps beside a picture and two ways to move from one state to the next.
   A picture is overrides/partials/scenes/NAME.html (its words) and javascripts/scene-NAME.js (its drawing, mount()). */
export const part = (t, from, to) => { const k = Math.min(1, Math.max(0, (t - from) / (to - from))); return k * k * (3 - 2 * k); };
export const mix = (a, b, k) => a + (b - a) * k;

/* The names of the steps are the control: a list beside the picture, on a phone a row of short lines above it.
   A name goes to its step, the open one pauses and plays; a swipe over the picture and the arrow keys move by one.
   at() is the open step, pick(step) opens one, seen(part) hears how much of the picture is in view.
   The result marks the open step and how much of it is over (0 to 1). */
export function control(root, { at, pick, toggle, seen }) {
  const items = [...root.querySelectorAll("li")], stage = root.querySelector(".scene__stage");
  root.style.setProperty("--n", items.length);
  const names = items.map((li, i) => {
    const name = document.createElement("button"), title = li.querySelector(".scene__title");
    li.style.setProperty("--i", i); name.type = "button";
    title.id ||= `${root.dataset.scene.match(/([\w-]+)\.js/)[1]}-${i}`; name.setAttribute("aria-labelledby", title.id);
    name.onclick = () => (i === at() ? toggle() : pick(i));
    li.prepend(name); return name;
  });
  const move = (by) => pick(Math.max(0, Math.min(items.length - 1, at() + by)));
  // Only while the reader is in the figure, and never in a control that has its own use for the arrows.
  root.addEventListener("keydown", (e) => {
    if (e.target.closest("input, [role=slider]")) return;
    if (e.key === "ArrowRight") move(1); else if (e.key === "ArrowLeft") move(-1);
  });
  let from = null;
  stage.addEventListener("touchstart", (e) => { from = e.target.closest("[data-drag], input") ? null : [e.touches[0].clientX, e.touches[0].clientY]; }, { passive: true });
  stage.addEventListener("touchend", (e) => {
    if (!from) return;
    const dx = e.changedTouches[0].clientX - from[0], dy = e.changedTouches[0].clientY - from[1];
    if (Math.abs(dx) > 50 && Math.abs(dx) > 2 * Math.abs(dy)) move(dx < 0 ? 1 : -1);
  }, { passive: true });
  // Back to top would lie on the picture, a short scroll from the top.
  new IntersectionObserver((all) => { const last = all.at(-1); root.classList.toggle("is-seen", last.isIntersecting); seen?.(last.intersectionRatio); }, { threshold: [0, 0.6] }).observe(stage);
  return (step, over = 0) => {
    items.forEach((li, i) => { li.classList.toggle("is-on", i === step); li.style.setProperty("--done", i < step ? 1 : i > step ? 0 : over); });
    names.forEach((b, i) => (i === step ? b.setAttribute("aria-current", "step") : b.removeAttribute("aria-current")));
  };
}

/* The steps of a picture that the reader can also change by hand. They go on by themselves, each for as long as its text takes
   to read, until the reader touches the picture. show(step) draws; the result moves to a step, or with quiet only changes the text. */
export function steps(root, show) {
  const texts = [...root.querySelectorAll("li")], last = texts.length - 1, still = matchMedia("(prefers-reduced-motion: reduce)");
  const long = texts.map((li) => 3 + li.textContent.trim().split(/\s+/).length / 3);
  let now = 0, playing = false, begun = false, inView = false, spent = 0, before = 0;
  const tick = (t) => {
    if (!playing || !root.isConnected) return;
    if (inView) spent += Math.min(0.1, Math.max(0, t - before) / 1000);
    before = t;
    if (spent >= long[now]) { if (now === last) run(false); else go(now + 1); }
    mark(now, Math.min(1, spent / long[now]));
    requestAnimationFrame(tick);
  };
  const run = (on) => {
    const start = on && !still.matches && !playing;
    playing = on && !still.matches; root.dataset.state = playing ? "playing" : "paused";
    if (start) { before = performance.now(); requestAnimationFrame(tick); }
  };
  const go = (to, quiet) => {
    now = Math.max(0, Math.min(last, to)); spent = 0; mark(now, still.matches ? 1 : 0);
    if (quiet) { begun = true; run(false); } else show(now);
  };
  const pick = (to) => { begun = true; go(to); run(true); };
  const toggle = () => { begun = true; if (still.matches || spent >= long[now]) pick(now === last ? 0 : now + 1); else run(!playing); };
  const mark = control(root, { at: () => now, pick, toggle, seen: (part) => { inView = part > 0; if (part >= 0.6 && !begun) { begun = true; run(true); } } });
  const hand = () => { begun = true; run(false); };
  root.querySelector(".scene__stage").addEventListener("click", hand); root.addEventListener("input", hand);
  return go;
}
