/* What the pictures to try share (scene--try): the reader's controls, the numbers beside the picture and the sentence
   that follows them. `show(state, change)` draws one state and returns { read: [...], hot, title, text, done }. */
export function trial(root, start, show) {
  const state = { ...start }, dds = root.querySelectorAll("dd"), [title, text] = root.querySelectorAll(".try__say p"), goal = root.querySelector(".try__goal");
  const inputs = root.querySelectorAll("input"), buttons = root.querySelectorAll("button[data-set]");
  function draw(change = {}) {
    const now = show(state, change);
    now.read.forEach((words, i) => { dds[i].textContent = words; dds[i].classList.toggle("is-hot", i === now.hot); });
    title.textContent = now.title; text.textContent = now.text;
    goal.classList.toggle("is-done", !!now.done);
    inputs.forEach((i) => { i.value = state[i.name]; });
    buttons.forEach((b) => b.setAttribute("aria-pressed", String(state[b.dataset.set]) === b.value));
  }
  const set = (change) => { Object.assign(state, change); draw(change); };
  inputs.forEach((i) => { i.oninput = () => set({ [i.name]: +i.value }); });
  buttons.forEach((b) => { b.onclick = () => set({ [b.dataset.set]: +b.value }); });
  draw();
  root.trial = { state, set };
  return set;
}

export const times = (n, make) => Array.from({ length: n }, (_, i) => make(i));
