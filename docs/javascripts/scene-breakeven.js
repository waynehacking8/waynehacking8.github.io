/* The picture inside the post on TEPD: the vLLM project's test at its four loads. Each end of the plank carries what one
   GPU yields, a box for 1,000 tokens a second, and the plank leans by the difference in percent. */
import { steps } from "/javascripts/scene.js";
import { stage } from "/javascripts/toys.js";

const RUNS = [[16, 4896, 4095], [32, 6773, 6776], [64, 7565, 8287], [128, 7823, 8342]];  // requests at once, tokens/s per GPU without and with encoders
const LEAN = 0.72 * Math.PI / 180, HALF = 3.6, TOP = 1.16, FRONT = 1.9;  // radians for one percent

export async function mount(root) {
  const load = root.querySelector("input"), loadOut = root.querySelector("label b"), [less, more, change] = root.querySelectorAll("dd");
  const world = await stage(root.querySelector(".toy"), (wide) => wide > 600 ? { from: [0, 32], at: [0, 0.6, 0.75], wide: 13.4 } : { from: [0, 36], at: [0, 0.6, 0.75], wide: 13.6 },
    { cast: ["/assets/toys/frame.glb", "/assets/toys/servers.glb", "/assets/toys/kimi.glb", "/assets/toys/layers.glb"], reach: 8 });
  const plank = world.put("pad", [0, TOP, 0]); plank.scale.set(2 * HALF + 1.6, 0.9, 1.25);
  world.put("piston", [0, 0, 0], { scale: 1.12 });
  const left = world.many("box", 12), right = world.many("plate", 12), gpus = world.many("server", 16), extra = world.many("server-extra", 4), asks = world.many("box-checked", 128);
  let run = 0, lean = 0, speed = 0, t = 0;
  const gain = () => (RUNS[run][2] / RUNS[run][1] - 1) * 100;

  function move(dt) { const aim = -gain() * LEAN; speed += ((aim - lean) * 30 - speed * 3.2) * dt; lean += speed * dt; }
  function show() {
    for (const m of [left, right, gpus, extra, asks]) m.begin();
    plank.rotation.z = lean;
    const stack = (kind, side, tokens) => {
      for (let i = 0; i < Math.ceil(tokens / 1000); i++) {
        const size = Math.min(1, tokens / 1000 - i), x = side * HALF + (i % 2 - 0.5) * 0.6, y = 0.15 + Math.floor(i / 4) * 0.5, z = (Math.floor(i / 2) % 2 - 0.5) * 0.52;
        kind.add([x * Math.cos(lean) - y * Math.sin(lean), TOP + x * Math.sin(lean) + y * Math.cos(lean), z], 0, 0.92 * Math.cbrt(size), 0, lean);
      }
    };
    stack(left, -1, RUNS[run][1]); stack(right, 1, RUNS[run][2]);
    for (let i = 0; i < 8; i++) for (const side of [-1, 1]) gpus.add([side * HALF + (i % 4 - 1.5) * 0.62 - (side > 0 ? 0.3 : 0), 0, FRONT + Math.floor(i / 4) * 0.75], 0, 0.3);
    for (let i = 0; i < 4; i++) extra.add([HALF + 1.3 + (i % 2) * 0.62, 0, FRONT + Math.floor(i / 2) * 0.75], 0, 0.3);
    // The requests in progress, 16 to a row; a ripple runs through them.
    for (let i = 0; i < RUNS[run][0]; i++) asks.add([(i % 16 - 7.5) * 0.2, world.still.matches ? 0 : Math.max(0, Math.sin(t * 2.2 - (i % 16) * 0.5 - Math.floor(i / 16) * 0.6)) * 0.09, FRONT - 0.35 + Math.floor(i / 16) * 0.21], 0, 0.27);
    for (const m of [left, right, gpus, extra, asks]) m.end();
    world.say("less", `8 GPUs<br><small>no encoders</small>`, [-HALF, 0, FRONT + 1.4], "toy__below");
    world.say("more", `8 + 4 GPUs<br><small>4 encode</small>`, [HALF + 0.32, 0, FRONT + 1.4], "toy__below");
    world.say("asks", `requests<br><small>${RUNS[run][0]} at once</small>`, [0, 0, FRONT + 1.4], "toy__below");
  }

  const words = () => {
    const [n, a, b] = RUNS[run], c = Math.round(gain()); load.value = run; loadOut.textContent = n; load.setAttribute("aria-valuetext", `${n} requests`);
    less.textContent = a.toLocaleString("en-US"); more.textContent = b.toLocaleString("en-US"); change.textContent = `${c > 0 ? "+" : c < 0 ? "−" : ""}${Math.abs(c)}%`; change.classList.toggle("is-hot", c < 0);
    if (world.still.matches) { lean = -gain() * LEAN; speed = 0; } world.wake();
  };
  const go = steps(root, (step) => { run = step; words(); });
  load.oninput = () => go(+load.value);
  lean = -gain() * LEAN; go(0);
  const frame = (dt) => { t += dt; for (let s = 0; s < dt; s += 1 / 120) move(1 / 120); show(); };
  world.play(frame);
  root.toy = { world, state: () => ({ run, lean }), frame: (seconds = 1 / 60) => { frame(seconds); world.draw(); } };
}
