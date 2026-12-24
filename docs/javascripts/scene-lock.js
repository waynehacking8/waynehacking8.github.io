/* The opening picture of FDE chapter 4: a pin lock with one pin for each class of criterion in section 3.2.
   A pin that is not yet measured stops short of the shear line, a failed one stands past it, and the lock
   turns only when all four meet it. */
import { mix, part, player, steps, text } from "/javascripts/scene.js";

const TESTS = [0, 8, 59, 120, 200, 299, 600, 1000, 2995];  // failure-free trials on offer
const LIMIT = .01, SHEAR = 126;
const bound = (n) => 1 - .05 ** (1 / n);  // the one-sided 95% upper bound of section 3.3
const PINS = [["cheaper", "value"], ["errors", "serious errors"], ["access", "permissions"], ["owners", "operations and sign-offs"]];
// tests (an index of TESTS), shadow run done, access checked, signed (0 missing, 1 signed, 2 void), a failure
const STEPS = [[3, 0, 0, 0, 0], [5, 0, 0, 0, 0], [5, 1, 1, 1, 0], [0, 0, 1, 2, 0], [5, 1, 1, 1, 1]];

export function mount(root) {
  const svg = root.querySelector("svg"), slider = root.querySelector("input"), out = root.querySelector("[data-n]");
  const swap = root.querySelector("[data-swap]"), fail = root.querySelector("[data-fail]"), play = player(root);
  let shadow, access, signed, model = 0;
  const x = (i) => 50 + i * 100;

  svg.innerHTML = `<rect class="top" x="4" y="50" width="392" height="${SHEAR - 50}"/><rect class="a" x="4" y="${SHEAR}" width="392" height="82"/>`
    + PINS.map(([name, full], i) => `<g class="layer" data-pin="${i}" role="button" tabindex="0" aria-label="${full}">
      <rect class="reach" x="${x(i) - 48}" y="50" width="96" height="248"/><rect class="sound" x="${x(i) - 17}" y="58" width="34" height="150"/>
      <path class="wire"/><rect class="c" x="${x(i) - 14}" width="28" height="30"/><rect x="${x(i) - 14}" width="28" height="38"/>
      <text class="strong" text-anchor="middle" x="${x(i)}" y="267">${name}</text><text text-anchor="middle" x="${x(i)}" y="287"></text></g>`).join("")
    + `<path class="goal" d="M4 ${SHEAR}H396"/><path class="top"/><g></g>`;
  const pins = [...svg.querySelectorAll("[data-pin]")], key = svg.querySelector("path.top"), top = svg.lastChild;
  let shown = [34, 34, 34, 34], turn = 0;

  const draw = () => {
    const n = TESTS[slider.value], failed = fail.getAttribute("aria-pressed") === "true";
    out.textContent = n.toLocaleString("en-US");
    slider.setAttribute("aria-valuetext", `${n} tests`);
    const most = n ? bound(n) : 1;
    // For each pin: how far under the shear line its break stands (negative is past it), and what it says.
    const lines = [
      shadow ? [0, "98% sure"] : [20, "30% sure"],
      failed ? [-24, "failed"] : most <= LIMIT ? [0, `under ${(100 * most).toFixed(1)}%`] : [8 + 26 * (1 - n / 299), n ? `up to ${(100 * most).toFixed(1)}%` : "not run"],
      access ? [0, "checked"] : [34, "unchecked"],
      signed === 1 ? [0, "signed"] : [34, signed ? "void" : "missing"],
    ];
    const short = lines.filter(([off]) => off > 0).length, verdict = failed ? "NO-GO" : short ? "HOLD" : "GO";
    const why = failed ? "a line failed" : short ? `${short} ${short > 1 ? "lines" : "line"} not passed` : "every line passed";
    const from = shown, was = turn, to = verdict === "GO" ? 90 : 0;
    play(1.3, (t) => {
      shown = lines.map(([off], i) => mix(from[i], off, part(t, 0, .8)));
      turn = mix(was, to, to ? part(t, .8, 1.3) : part(t, 0, .25));
      shown.forEach((off, i) => {
        const g = pins[i], [, , spring, driver, keyPin, , status] = g.children, at = SHEAR + off;
        driver.setAttribute("y", at - 30); keyPin.setAttribute("y", at);
        keyPin.setAttribute("class", lines[i][0] < 0 ? "wrong" : "b");
        const room = at - 30 - 58;
        spring.setAttribute("d", `M${x(i)} 58` + [1, 2, 3, 4, 5].map((k) => `L${x(i) + (k % 2 ? 9 : -9)} ${58 + room * k / 6}`).join("") + `L${x(i)} ${at - 30}`);
        status.textContent = lines[i][1];
        status.setAttribute("class", lines[i][0] ? "no" : "");
      });
      // The key: its cuts are what has been shown so far, so its edge runs under the pins.
      const under = shown.map((off, i) => `L${x(i) - 16} ${SHEAR + off + 38}H${x(i) + 16}`).join("");
      key.setAttribute("d", `M28 204${under}H380L396 218L380 232H28V240H4V196H28ZM11 211V225H19V211Z`);
      top.innerHTML = text(4, 30, verdict, verdict === "GO" ? "big strong" : "big count") + text(92, 22, why)
        + text(92, 41, `release with model ${"AB"[model]}`, "mute")
        + `<circle class="a" cx="374" cy="25" r="22"/><g transform="rotate(${turn.toFixed(1)} 374 25)"><rect class="${failed ? "wrong" : "dot"}" x="371" y="9" width="6" height="32" rx="2"/></g>`;
    });
  };
  const set = ([tests, run, checked, sign, failed]) => {
    slider.value = tests; shadow = run; access = checked; signed = sign;
    fail.setAttribute("aria-pressed", !!failed);
  };
  const go = steps(root, (step) => { set(STEPS[step]); if (step === 3) model = 1; else if (!step) model = 0; draw(); });
  // The text follows what the reader sets.
  const said = () => {
    const passed = TESTS[slider.value] && bound(TESTS[slider.value]) <= LIMIT;
    go(fail.getAttribute("aria-pressed") === "true" ? 4 : passed && shadow && access && signed === 1 ? 2 : signed === 2 ? 3 : passed ? 1 : 0, true);
    draw();
  };
  slider.oninput = said;
  fail.onclick = () => { fail.setAttribute("aria-pressed", fail.getAttribute("aria-pressed") !== "true"); said(); };
  swap.onclick = () => { model = 1 - model; set([0, 0, access, 2, 0]); said(); };
  const tap = (pin) => {
    if (pin === 0) shadow = !shadow;
    else if (pin === 1) slider.value = +slider.value < 5 ? 5 : 3;
    else if (pin === 2) access = !access;
    else signed = signed === 1 ? 0 : 1;
    said();
  };
  svg.onclick = (e) => { const g = e.target.closest("[data-pin]"); if (g) tap(+g.dataset.pin); };
  svg.onkeydown = (e) => { const g = e.target.closest("[data-pin]"); if (g && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); tap(+g.dataset.pin); } };
  go(0);
}
