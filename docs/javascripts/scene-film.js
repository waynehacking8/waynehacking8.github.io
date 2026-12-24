/* An opening picture that is a film: one page of its own (data-film), several MB, loaded into a frame when the reader starts it.
   The film draws, takes the taps on itself and says "step" when its step changes. It offers window.film:
   { next, back, start, steps, step }. The bar under it drives that, and the list says each step to a screen reader. */
export function mount(root) {
  if (!document.createElement("canvas").getContext("webgl2")) throw new Error("no WebGL2: the list of the steps stays");
  const stage = root.querySelector(".scene__stage"), begin = root.querySelector("[data-start]"), texts = [...root.querySelectorAll("li")];
  const back = root.querySelector("[data-back]"), next = root.querySelector("[data-next]"), count = root.querySelector("output");
  let film = null;

  const say = () => {
    const now = film.step, last = film.steps - 1;
    texts.forEach((li, i) => li.classList.toggle("is-on", i === now));
    back.disabled = !now; next.disabled = false; next.textContent = now === last ? "Start again" : "Next"; count.value = `${now + 1} of ${film.steps}`;
  };
  begin.addEventListener("click", () => {
    const frame = document.createElement("iframe");
    frame.title = root.querySelector("img").alt; frame.allowFullscreen = true; frame.src = root.dataset.film;
    begin.disabled = true; begin.textContent = "Loading";
    // The film loads itself again when a phone took its graphics memory, so this can run more than once.
    frame.addEventListener("load", () => {
      const inside = frame.contentWindow;
      const ready = () => {
        if (!root.isConnected || frame.contentWindow !== inside) return;
        if (!inside.film) { setTimeout(ready, 50); return; }
        if (!film) { stage.classList.add("is-started"); inside.focus(); }
        film = inside.film; inside.addEventListener("step", say); say();
      };
      ready();
    });
    stage.append(frame);
  });
  next.addEventListener("click", () => { if (film.step === film.steps - 1) film.start(); else film.next(); });
  back.addEventListener("click", () => film.back());
  root.addEventListener("keydown", (e) => {
    if (!film) return;
    if (e.key === "ArrowRight") film.next(); else if (e.key === "ArrowLeft") film.back();
  });
  // Back to top would lie on the picture, a short scroll from the top.
  new IntersectionObserver((all) => root.classList.toggle("is-seen", all.at(-1).isIntersecting)).observe(stage);
}
