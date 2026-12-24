/* The opening picture of the NCCL post: a message waits at a gate for its launch, then runs over the link.
   The reader sets its size and tries a faster link or a cheaper launch. Times from equation (1) of the post. */
import { iso, mix, part, path, player, steps, text } from "/javascripts/scene.js";

const LINK = 366e9, EAGER = 23.1, GRAPH = 13.7;  // bytes a second, microseconds
const PLAY = 3;  // seconds for the time that the transfer takes today, at any size
const STEPS = [[13, 1, 0], [13, 2, 0], [13, 1, 1], [24, 1, 0], [30, 2, 0]];  // size as a power of 2, link, graph

const bytes = (power) => `${2 ** (power % 10)} ${["", "KB", "MB", "GB"][Math.floor(power / 10)]}`;
const time = (us) => us >= 1000 ? `${(us / 1000).toFixed(2)} ms` : us >= 100 ? `${us.toFixed(0)} μs` : us >= .1 ? `${us.toFixed(1)} μs` : `${us.toFixed(2)} μs`;

export function mount(root) {
  const svg = root.querySelector("svg"), size = root.querySelector("input"), out = root.querySelector("[data-size]");
  const [wide, graph] = root.querySelectorAll("[aria-pressed]"), play = player(root);
  const { at, flat, box } = iso(290, 120), GATE = -.46, END = .62, SPEED = 2.2;

  const draw = () => {
    const link = wide.getAttribute("aria-pressed") === "true" ? 2 : 1, launch = graph.getAttribute("aria-pressed") === "true" ? GRAPH : EAGER;
    const data = 2 ** size.value / LINK * 1e6, today = EAGER + data, now = launch + data / link;
    const wait = launch / today * PLAY, run = data / link / today * PLAY, long = data / today * PLAY * SPEED;
    const cross = (END - GATE) / SPEED / link;
    out.textContent = bytes(+size.value);
    size.setAttribute("aria-valuetext", bytes(+size.value));
    play(Math.max(wait + run + cross, wait + .8), (t) => {
      const head = GATE + Math.max(0, t - wait) * SPEED * link, to = Math.min(END, head);
      // The end picture keeps the message on the link, as long as it was.
      const from = Math.max(GATE, Math.min(head, END) - Math.max(.07, long));
      const up = 34 * (1 - part(t, wait - .02, wait + .12)), done = Math.min(1, t / (wait + run)) * (wait + run) / PLAY;
      const gate = path([at(GATE, -.17), at(GATE, .17), at(GATE, .17, up), at(GATE, -.17, up)], "gate");
      const load = to > from ? box(from, -.09, to - from, .18, 13) : "";
      const x = (share) => 8 + share * 384, w = launch / today, shut = t < wait;
      svg.innerHTML = `<g transform="translate(200 116)">${flat(-.62, -.17, 1.24, .34, "top")}${box(-1, -.26, .4, .52, 44)}${load}${gate}${box(.6, -.26, .4, .52, 44)}`
        + text(...at(-.8, 0, 39), "GPU 0", "say") + text(...at(.8, 0, 39), "GPU 1", "say")
        + (shut ? text(...at(GATE + .1, -.1, 52), "launching", "say no") : "") + "</g>"
        + `<rect class="rest" x="8" y="232" width="384" height="26"/>`
        + `<rect class="launch" x="8" y="232" width="${Math.min(done, w) * 384}" height="26"/>`
        + (done > w ? `<rect class="data" x="${x(w)}" y="232" width="${(done - w) * 384}" height="26"/>` : "")
        + text(8, 222, `launch ${time(launch)}`, "no") + `<text class="end" x="392" y="222">data ${time(data / link)}</text>`
        + text(8, 282, `One all-reduce: ${time(now)}`, "strong") + `<text class="end mute" x="392" y="282">${now < today * .995 ? `was ${time(today)}` : now < today ? "nothing saved" : ""}</text>`;
    });
  };
  const go = steps(root, (step) => {
    const [power, link, fast] = STEPS[step];
    size.value = power; wide.setAttribute("aria-pressed", link === 2); graph.setAttribute("aria-pressed", !!fast);
    draw();
  });
  // The text follows what the reader sets.
  const said = () => {
    const small = size.value <= 16, link = wide.getAttribute("aria-pressed") === "true", fast = graph.getAttribute("aria-pressed") === "true";
    go(small ? fast ? 2 : link ? 1 : 0 : size.value < 27 ? 3 : 4, true);
    draw();
  };
  size.oninput = said;
  for (const button of [wide, graph]) button.onclick = () => { button.setAttribute("aria-pressed", button.getAttribute("aria-pressed") !== "true"); said(); };
  go(0);
}
