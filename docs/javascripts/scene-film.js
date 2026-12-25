/* An opening picture that is a film: one page of its own (data-film), several MB, loaded into a frame when the reader starts it.
   The film draws, takes the taps on itself and says "step" when its step changes. It offers window.film:
   { next, back, start, steps, step }. The lines above it, one for each step, drive that, and the list says each step to a screen reader. */
import { control } from "/javascripts/scene.js";

export function mount(root) {
  if (!document.createElement("canvas").getContext("webgl2")) throw new Error("no WebGL2: the list of the steps stays");
  const stage = root.querySelector(".scene__stage"), begin = root.querySelector("[data-start]");
  let film = null;

  const pick = (to) => { if (film) for (let i = film.steps; i-- && film.step !== to;) film.step < to ? film.next() : film.back(); };
  const mark = control(root, { at: () => film?.step ?? 0, pick, toggle: () => { if (!film) begin.click(); } });
  const say = () => mark(film.step, 1);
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
}
