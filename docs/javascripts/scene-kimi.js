/* The opening picture of the Kimi K3 post: a row of tokens is read, and either all of them are kept (full attention)
   or they are written into a state of four channels, each fading at its own speed: S = G * S + U of the post.
   The reader reads along the row and pulls how far back each channel remembers. Words and rates are schematic. */
import { drag, mix, part, path, player, steps, text } from "/javascripts/scene.js";

const COUNT = 24, MARK = 3, FADE = .15, ALL = 60;  // tokens; the one to remember; what is left at a channel's reach
const LANES = [134, 174, 214, 254], TALL = 30;
const STEPS = [null, [3, 3, 3, 3], [ALL, ALL, ALL, ALL], [2, 6, 14, ALL]];  // reach of each channel, in tokens
const at = (i) => 16 + i * 16;

export function mount(root) {
  const svg = root.querySelector("svg"), size = root.querySelector("input"), out = root.querySelector("[data-size]"), play = player(root);
  let now = COUNT - 1, full = true, reach = STEPS[1];

  // head walks along the row (walk), or stays while the channels change their reach (from).
  const draw = (walk, from) => {
    size.value = now + 1; out.textContent = now + 1;
    play(walk ? 3.2 : from ? 1.1 : .01, (t) => {
      const head = walk ? Math.min(now, t / 3 * now) : now, last = Math.floor(head + 1e-6);
      const long = from ? from.map((n, c) => mix(n, reach[c], part(t, 0, 1))) : reach;
      let words = "";
      for (let i = 0; i < COUNT; i++) words += `<rect class="${i > last ? "rest" : i === MARK ? "wrong" : "sound"}" x="${at(i) - 6}" y="64" width="12" height="12"${i === last ? ' stroke-width="2.6"' : ""}/>`;
      const marked = text(at(MARK) - 8, 96, "word to remember", "no");
      let under = "";
      if (full) {
        for (let i = 0; i < last; i++) under += `<path class="${i === MARK ? "hot" : "wire"}" d="M${at(i)} 62Q${(at(i) + at(last)) / 2} ${62 - (last - i) * 1.7} ${at(last)} 62"/>`;
        for (let i = 0; i <= last; i++) under += `<rect class="${i === MARK ? "launch" : "data"}" x="${at(i) - 6}" y="112" width="12" height="62"/><rect class="${i === MARK ? "launch" : "data"}" x="${at(i) - 6}" y="178" width="12" height="62"/>`;
        under += text(8, 16, "Every new token looks back at all") + text(8, 262, "Kept: a key and a value for every token", "strong")
          + text(8, 286, "Token 1,000,000 reads 999,999 others", "no strong");
      } else {
        let kept = 0;
        under += path([[at(MARK), 102], [at(MARK), LANES[3]]], "wire masked", 1);
        LANES.forEach((base, c) => {
          const rate = FADE ** (1 / long[c]), left = (i) => rate ** (head - i), top = [];
          for (let i = 0; i <= last; i++) top.push([at(i), base - TALL * left(i)]);
          under += path([[at(0), base], ...top, [at(last), base]], "c") + path([[8, base], [392, base]], "wire", 1);
          if (last >= MARK) { under += `<rect class="launch" x="${at(MARK) - 4}" y="${base - TALL * left(MARK)}" width="8" height="${TALL * left(MARK)}"/>`; if (left(MARK) > .25) kept++; }
          const x = long[c] >= head ? at(0) : at(head - long[c]);
          under += `<g class="grip" data-drag="${c}"><circle class="reach" cx="${x}" cy="${base}" r="20"/><circle cx="${x}" cy="${base}" r="8"/><path d="M${x - 2} ${base - 3}l-3 3l3 3M${x + 2} ${base - 3}l3 3l-3 3"/></g>`;
        });
        under += text(8, 16, "The state: four channels, always four") + text(8, 40, "Height: how much of a token is left", "mute")
          + (last >= MARK ? text(8, 286, `Marked word still in ${kept} of 4 channels`, kept ? "strong" : "strong no") : text(8, 286, "Marked word not read yet", "mute"));
      }
      svg.innerHTML = under + words + marked;
    });
  };
  const go = steps(root, (step) => {
    const was = full ? null : reach;
    full = !STEPS[step]; reach = STEPS[step] || reach; now = COUNT - 1;
    // The first look at each kind of memory reads the row; after that only the channels move.
    if (full || !was || step === 1) draw(true); else draw(false, was);
  });
  size.oninput = () => { now = size.value - 1; draw(); };
  drag(svg, (name, x) => {
    const i = (x - 16) / 16;
    reach = reach.map((n, c) => c === +name ? i < .5 ? ALL : Math.max(1, now - i) : n);
    const same = reach.every((n) => n === reach[0]);
    go(same ? reach[0] >= 20 ? 2 : 1 : 3, true);
    draw();
  }, () => {});
  go(0);
}
