/* The opening picture of the poteto post: seven plates and human review stay on screen as a map, the plate
   of the current step opens and plays its own way to stop a mistake, once. SVG, no library.
   The words are in overrides/partials/scenes/layers.html. */
import { iso, mix, part, path, player, steps } from "/javascripts/scene.js";

export function mount(root) {
  const scene = root.querySelector("svg"), play = player(root);
  const NAMES = ["Codebase shape", "Static analysis", "Testing", "Formal methods", "Runtime", "Feedback loop", "Agent judgment", "Human review"];
  const X = 273, W = 122, D = 50, THICK = 7, SHUT = 25, OPEN = 140, EVEN = 38, MOVE = 0.6;
  const { at, flat, box } = iso(W, D);

  // Drawing on a plate: x and y run from -1 to 1.
  const cube = (x, y, z = 0, s = 0.3) => box(x - s / 2, y - s / 2, s, s, 17, z);
  const bad = (what) => `<g class="bad">${what}</g>`;
  const ball = (x, y, z = 0, r = 8) => { const [a, b] = at(x, y, z + r - 1); return `<circle class="ball" cx="${a}" cy="${b}" r="${r}"/>`; };
  const say = (words, x, y, z, no) => { const [a, b] = at(x, y, z); return `<text class="say${no ? " no" : ""}" x="${a}" y="${b}">${words}</text>`; };
  const note = (x, y, z = 0, tall = 40) => path([at(x, y - .32, z), at(x, y + .32, z), at(x, y + .32, z + tall), at(x, y - .32, z + tall)], "a")
    + [.72, .5, .28].map((k) => path([at(x, y - .2, z + tall * k), at(x, y + .2, z + tall * k)], "wire", 1)).join("");
  // One scene for each step: how long it plays, and the picture at a moment.
  const SCENES = [
    [0, () => ""],
    [3.6, (t) => {  // square places, square blocks; the round one finds none and rolls away
      const places = [-.62, 0, .62], down = (from) => mix(62, 1, part(t, from, from + .5));
      const roll = part(t, 2.2, 3.6), hop = t > 1.6 && t < 2.2 ? Math.sin((t - 1.6) / .6 * Math.PI) * 12 : 0;
      return places.map((x) => flat(x - .19, -.19, .38, .38, "pit")).join("")
        + (t > .1 ? cube(-.62, 0, down(.1)) : "") + (t > .6 ? cube(0, 0, down(.6)) : "")
        + (t > 1.1 ? ball(.62 - roll * .2, roll * .78, t < 1.6 ? mix(62, 2, part(t, 1.1, 1.6) ** 2) : hop + 2 - roll * 2, 12) : "") + (t > 2.4 ? say("no place for it", 0, 0, 58, 1) : "");
    }],
    [4, (t) => {  // a line passes over the code, stops at one row, and the row is put right
      const y = t < 1.6 ? mix(-.9, .22, part(t, 0, 1.6)) : mix(.22, .92, part(t, 3, 4)), wrong = t < 2.7;
      const rows = [[-.72, 1.1], [-.42, 1.45], [-.12, .8], [.18, 1.3], [.48, 1], [.78, .6]].map(([row, long], i) => {
        const strip = box(-.8, row - .07, i === 3 ? mix(1.5, long, part(t, 2.4, 3)) : long, .14, 5);
        return i === 3 && wrong ? bad(strip) : strip;
      }).join("");
      const sheet = path([at(-.95, y), at(.95, y), at(.95, y, 34), at(-.95, y, 34)], "scan");
      return rows + sheet + (t > 1.6 ? say(wrong ? "no allocating here" : "reuse it instead", 0, .1, 52, wrong) : "");
    }],
    [3.6, (t) => {  // something goes in, the wrong answer comes out
      const into = mix(-.95, -.1, part(t, .2, 1.2)), out = mix(.1, .85, part(t, 1.8, 2.7)), shake = t > 1.2 && t < 1.8 ? Math.sin(t * 60) * .012 : 0;
      return (t < 1.25 ? cube(into, 0, 0, .24) : "") + (t > 1.75 && out < .45 ? bad(cube(out, 0, 0, .24)) : "") + box(-.36 + shake, -.4, .72, .8, 44)
        + (out >= .45 ? bad(cube(out, 0, 0, .24)) : "") + (t < 1.8 ? say("2 + 2", 0, 0, 72) : t > 2.7 ? say("5, expected 4", 0, 0, 72, 1) : "");
    }],
    [4, (t) => {  // the orders branch out; every one is walked, one of them breaks
      const x = [-.88, -.42, .1, .72], spot = (level, i) => [x[level], ((i + .5) / 2 ** level - .5) * 1.75], end = 5;
      let wires = "", dots = "", hot = "";
      for (let level = 0; level < 4; level++) for (let i = 0; i < 2 ** level; i++) {
        const [a, b] = spot(level, i), walked = level < 3 ? .3 + level * .6 : 2 + i * .12;
        if (t < walked - .1) continue;
        const [px, py] = at(a, b), broken = level === 3 && i === end;
        dots += broken && t > walked ? ball(a, b, 0, 7) : `<circle class="dot" cx="${px}" cy="${py}" r="3.2"/>`;
        if (level < 3) for (const n of [2 * i, 2 * i + 1]) {
          const [c, d] = spot(level + 1, n), k = part(t, walked, walked + .6), leg = [at(a, b), at(mix(a, c, k), mix(b, d, k))];
          wires += path(leg, "wire", 1);
          if (t > 3 && n === end >> (2 - level)) hot += path(leg, "hot", 1);
        }
      }
      return wires + hot + dots + (t > 3 ? say("this order breaks", .1, -.1, 44, 1) : "");
    }],
    [4.6, (t) => {  // the first run stops halfway; the second starts over and ends in the place meant for it
      const first = mix(-.85, .05, part(t, .2, 1.2)), second = mix(-.85, .68, part(t, 2.4, 3.9)), gone = part(t, 1.9, 2.4);
      const [a, b] = at(.68, 0), ends = t > 3.9;
      return path([at(-.85, 0), at(.68, 0)], "wire", 1) + `<ellipse class="${ends ? "hot" : "wire"}" cx="${a}" cy="${b}" rx="24" ry="${24 * D / W}"/>`
        + (gone < 1 ? `<g opacity="${1 - gone}">${t > 1.2 ? bad(cube(first, 0)) : cube(first, 0)}</g>` : "") + (t > 2.3 ? cube(second, 0) : "")
        + (t > 1.2 && t < 2.3 ? say("breaks off", 0, 0, 40, 1) : t > 2.4 ? say(ends ? "same end state" : "runs again", 0, 0, 44) : "");
    }],
    [5, (t) => {  // round and round through the same gates; on the second lap the old mistake is back
      const R = .7, spot = (turn) => [Math.cos(turn * 2 * Math.PI) * R, Math.sin(turn * 2 * Math.PI) * R];
      const lap = t < 2.4 ? part(t, 0, 2.4) : 0, back = t < 2.4 ? 0 : mix(0, .56, part(t, 2.5, 4)), here = t < 2.4 ? lap : back, stop = t > 3.9;
      const ring = path(Array.from({ length: 40 }, (_, i) => at(...spot(i / 40))), "wire");
      const parts = [.12, .37, .62, .87].map((turn, i) => { const [x, y] = spot(turn); return [x + y, (stop && i === 2 ? bad : String)(box(x - .06, y - .06, .12, .12, 32))]; });
      const [x, y] = spot(here); parts.push([x + y, t < 2.4 ? cube(x, y, 0, .24) : bad(cube(x, y, 0, .24))]);
      return ring + parts.sort((a, b) => a[0] - b[0]).map((p) => p[1]).join("") + (t > 2.5 ? say(stop ? "caught again" : "next change", 0, 0, 62, stop) : "");
    }],
    [3.4, (t) => {  // it comes to the note, waits a moment, and goes round it
      const x = t < 1.4 ? mix(.95, .36, part(t, .1, 1.1)) : mix(.36, -.8, part(t, 1.8, 3.2)), y = mix(0, .62, part(t, 1.5, 2.2));
      return note(.05, 0, 0, 44) + ball(x, y) + say("please don't", .05, 0, 58);
    }],
    [4.2, (t) => {  // one after the other falls down to the same person
      const fall = (from) => mix(100, 0, part(t, from, from + .55) ** 2), go = (from) => part(t, from + .6, from + 1.1);
      const [a, b] = at(-.3, -.3);
      const person = `<path class="a" d="M${a - 17} ${b + 6}q0 -36 17 -36q17 0 17 36q-17 9 -34 0Z"/><circle class="a" cx="${a}" cy="${b - 41}" r="10.5"/>`;
      return person + [0, 1.2, 2.4].map((from, i) => t > from ? ball(mix(.45, .02 + i * .3, go(from)), mix(.1, .62 - i * .3, go(from)), fall(from)) : "").join("")
        + (t > 1.9 ? say(t > 3.1 ? "and again" : "again", .5, -.5, 34, 1) : "");
    }],
    [4.6, (t) => {  // the note leaves layer 7, lands in layer 2 and is a gate there
      const y = mix((ys[6] - ys[1]) * -1, 0, part(t, .3, 1.8)), solid = t > 2.1, come = mix(.95, .3, part(t, 2.8, 3.8)), hop = t > 3.8 && t < 4.2 ? Math.sin((t - 3.8) / .4 * Math.PI) * .12 : 0;
      return (solid ? box(.02, -.75, .1, 1.5, 34) : note(.05, 0, y, 44)) + (t > 2.7 ? ball(come + hop, 0) : "") + (t > 3.8 ? say("fails by itself", 0, 0, 58) : "");
    }],
  ];

  const plate = (i) => `<g class="layer${i === 6 ? " prose" : ""}" data-step="${i + 1}">${path([at(-1, -1), at(1, -1), at(1, 1), at(-1, 1)], "top")}`
    + path([at(-1, 1), at(1, 1), at(1, 1, -THICK), at(-1, 1, -THICK)], "side") + path([at(1, -1), at(1, 1), at(1, 1, -THICK), at(1, -1, -THICK)], "side") + "<g></g></g>";
  scene.innerHTML = NAMES.map((_, i) => plate(i)).reverse().join("") + "<g></g>" + NAMES.map((name, i) => `<text class="name" data-step="${i + 1}" x="2">${i < 7 ? i + 1 + "  " : ""}${name}</text>`).join("");
  const plates = [...scene.querySelectorAll(".layer")].reverse(), names = [...scene.querySelectorAll(".name")], air = scene.querySelector(":scope > g:not(.layer)");
  const LAST = SCENES.length - 1, open = (step) => step === LAST ? 2 : step;
  const goal = (step) => { let y = step ? 34 : 24; return NAMES.map((_, i) => y += !step ? EVEN : i + 1 === open(step) ? OPEN : SHUT); };
  let ys = goal(0);
  const place = (all) => { ys = all; all.forEach((y, i) => { plates[i].setAttribute("transform", `translate(${X} ${y})`); names[i].setAttribute("y", y + 5); }); };
  let now = 0;
  const go = steps(root, (step) => {
    now = step;
    const from = ys, end = goal(now), [long, picture] = SCENES[now];
    names.forEach((name, i) => name.classList.toggle("is-on", i + 1 === open(now)));
    plates.forEach((g) => { g.lastChild.innerHTML = ""; }); air.innerHTML = "";
    // The note of the last step flies in front of every plate, so its scene is drawn above them all.
    const target = now === LAST ? air : now ? plates[now - 1].lastChild : air;
    play(MOVE + long, (t) => {
      place(from.map((y, i) => mix(y, end[i], part(t, 0, MOVE))));
      if (now === LAST) air.setAttribute("transform", `translate(${X} ${ys[1]})`);
      if (t >= MOVE) target.innerHTML = picture(t - MOVE);
    });
  });
  scene.onclick = (e) => { const g = document.elementFromPoint(e.clientX, e.clientY)?.closest("[data-step]"); if (g) go(now === LAST && g.dataset.step === "2" ? LAST : +g.dataset.step); };
  go(0);
}
