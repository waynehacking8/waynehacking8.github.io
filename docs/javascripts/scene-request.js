/* The whole path in the post on 3FS, told with one short chat that is read, put away and taken up again. A card is a line of
   the chat. White: the model still has to read it. Gold: the notes the model made when it read the line, which is its cache. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", GOLD = "#f2b452", PALE = "#fbe7bd", LINES = [["system", "Be helpful."], ["user", "Why are there tides?"], ["model", "The moon pulls the sea."], ["user", "Say it to a child."]], ANSWER = "The moon tugs the sea.";
const SECONDS = [6.2, 5.2, 5.4, 4.6, 5, 8, 6, 8.6], OLD = 3, STORE = 8, UNITS = [-4.3, 0, 4.3], W = 3.9;
const STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, KEEP, BACK, PICK, LOAD, READ, WRITE, OTHERS] = STARTS;
const shelf = (i) => [(i - (STORE - 1) / 2) * 1.32, 0.42, -4.1], home = [1, 5, 3, 4, 6];  // the server that keeps each line, the answer last
const chat = (i, big = 1) => [0, 0, 2.75 + (big - 1) * 0.5 + i * 0.72 * big], tray = (n, i) => [UNITS[n], 0, 0.75 + i * 0.72];
const arc = (at, k, high) => [at[0], at[1] + Math.sin(k * Math.PI) * high, at[2]];

/* Where the camera looks: from above by this angle, at this point, and how wide. */
const ALL = [50, 0, 0, 0.35, 14.6], ANSWERS = [50, 0.35, 0, -0.1, 14.8], CHAT = [50, 0, 0, 1.3, 13.6], PLACES = [48, -1.6, 0, -1.8, 16.2];
// On a phone three servers side by side leave the lines too small to read, so it looks at two.
const PAIR = [54, -2.05, 0, -0.54, 10.7], WRITER = [54, 2.3, 0, -0.1, 11.5];
const VIEWS = { wide: [[56, -4.3, 0, 0.4, 8], ALL, ALL, ALL, ALL, [64, -2.15, 0, 1.2, 9.8], ANSWERS, PLACES], tall: [[56, -4.3, 0, 0.35, 6], PAIR, CHAT, PAIR, PAIR, [64, -2.15, 0, 1.2, 8.9], WRITER, [48, -2.1, 0, -1.8, 18]] };

export async function mount(root) {
  const world = await stage(root.querySelector(".toy"), () => ({ from: [0, 50], at: [0, 0, 0], wide: 17 }), { cast: ["/assets/toys/servers.glb", "/assets/toys/engines-machines.glb"], reach: 11 });
  await document.fonts.load("600 20px Mulish");
  const store = Array.from({ length: STORE }, (_, i) => world.put("server", [shelf(i)[0], 0, shelf(i)[2]], { scale: 0.62 }));
  const units = UNITS.map((x) => world.put("unit", [x, 0, -1], { scale: 1.35 }));
  const shared = world.put("server-extra", [-7.6, 0, -1], { scale: 1.1 });
  const row = (all) => all.map(([who, words]) => world.card(words, { w: W, who })), blank = (n, words) => Array.from({ length: n }, () => world.card(words, { w: W }));
  const lines = row(LINES), twin = row(LINES), notes = row([...LINES, ["model", ANSWER]]), kept = row(LINES.slice(0, OLD)), [answer] = row([["model", ANSWER]]), other = Array.from({ length: 2 }, () => world.card("another chat", { w: W, size: 0.42 })), spare = blank(4, ""), [trip] = blank(1, "notes");
  [...notes, ...kept, ...spare, trip].forEach((n) => n.paint({ tone: GOLD })); other.forEach((o, i) => o.paint({ tone: i ? WHITE : GOLD }));
  const place = (o, at, size = 1) => { o.visible = size > 0.01; o.position.set(...at); o.scale.setScalar(Math.max(size, 0.01)); };
  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]);

  function draw(t, step) {
    const small = root.clientWidth <= 700, views = VIEWS[small ? "tall" : "wide"], big = small ? 1.6 : 1, beside = W / 2 * big + (small ? 1 : 0.55);
    // The first step is about one server, so the others come with the store.
    const rest = ramp(t, KEEP - 0.1, 0.6); [...store, ...units.slice(1)].forEach((o) => { o.visible = rest > 0.01; o.scale.setScalar((store.includes(o) ? 0.62 : 1.35) * (0.7 + 0.3 * rest)); });
    // A server that a close view would cut in half is put away while the view lasts.
    const away = (n, from, to) => units[n].scale.setScalar(1.35 * (n ? 0.7 + 0.3 * rest : 1) * Math.max(0.01, 1 - ramp(t, from, 0.5) * (1 - ramp(t, to, 0.5))));
    away(2, READ - 0.1, WRITE); if (small) away(0, WRITE, OTHERS);
    const [up, x, y, z, wide] = track(t, views.flatMap((v, i) => { const wait = small && i === 3 ? 1.1 : 0; return i ? [[STARTS[i] - 0.1 + wait, views[i - 1]], [STARTS[i] + 1.2 + wait, v]] : [[0, v]]; }));
    world.look({ from: [0, up], at: [x, y, z], wide });

    const mine = OTHERS + 0.9, pool = OTHERS + 2.7, own = OTHERS + 4.5, all = OTHERS + 6.4, last = t >= OTHERS;
    const gone = 1 - ramp(t, OTHERS, 0.6), stored = last ? ramp(t, own, 0.5) : 1, race = READ + 1.5, LINE = 1.2;
    LINES.forEach((_, i) => {
      const old = i < OLD, back = BACK + 0.2 + i * 0.3, go = PICK + 1.3 + i * 0.12, on = WRITE + 0.5 + i * 0.1;
      if (t < BACK) {
        // The first visit: two lines are read, the third is the answer.
        const from = i === 2 ? 3.6 : 0.9 + i * 1.3, k = ramp(t, from, 1.2), size = !old || (i === 2 && t < from) ? 0 : 1 - ramp(t, KEEP + 2.2, 0.6);
        lines[i].paint({ tone: WHITE, fill: GOLD, over: k, share: i === 2 ? k : 1 }); place(lines[i], tray(0, i), size);
      } else {
        // The chat comes in again, goes to a free server, and on to the one that writes.
        const rise = ramp(t, back, 0.5), k = ramp(t, go, 1.3), over = ramp(t, on, 1.1);
        const at = t < on ? arc(track(t, [[go, chat(i, big)], [go + 1.3, tray(1, i)]]), k, 1.2) : arc(track(t, [[on, tray(1, i)], [on + 1.1, tray(2, i)]]), over, 1.1);
        lines[i].paint({ tone: WHITE, fill: GOLD, over: old ? 0 : track(t, [[race, 0], [race + LINE, 1]]) });
        place(lines[i], [at[0], at[1] + (1 - rise) * 0.8, at[2]], rise * gone * (big + (1 - big) * k));
      }
      // The same chat without notes: every line is read again.
      twin[i].paint({ tone: WHITE, fill: GOLD, over: ramp(t, race + i * LINE, LINE) });
      place(twin[i], tray(0, i), ramp(t, READ + 0.3, 0.6) * (1 - ramp(t, WRITE, 0.5)));
      if (!old) return;
      // While the two are compared, the notes that were only loaded are paler than the line that is read.
      notes[i].paint({ tone: GOLD, fill: PALE, over: ramp(t, READ + 0.3, 0.6) * (1 - ramp(t, WRITE, 0.5)) });
      // Its notes fly to a storage server, hop when they are found, and lie down on the line.
      const put = KEEP + 0.9 + i * 0.3, found = BACK + 2 + i * 0.5, hop = Math.sin(ramp(t, found, 0.6) * Math.PI) * 0.7, fly = LOAD + 0.9 + i * 0.3, down = fly + 1.7;
      place(kept[i], shelf(home[i]), t > fly ? 0.3 * stored : 0);  // the store keeps its own copy
      const top = lines[i].position.toArray(), bed = (n) => [tray(n, i)[0], 0.07, tray(n, i)[2]];
      if (t < BACK) place(notes[i], arc(track(t, [[put, bed(0)], [put + 1.6, shelf(home[i])]]), ramp(t, put, 1.6), 1.5), t < put ? 0 : track(t, [[put, 1], [put + 1.6, 0.3]]));
      else { const at = track(t, [[fly, shelf(home[i])], [down, bed(1)]]); place(notes[i], t < down ? arc([at[0], at[1] + hop, at[2]], ramp(t, fly, 1.7), 1.5) : [top[0], top[1] + 0.07, top[2]], track(t, [[fly, 0.3], [down, 1]]) * gone); }
      world.say(`mark${i}`, t > found && t < PICK + 0.9 ? "found" : "", [beside, 0, chat(i, big)[2] + 0.25]);
    });
    world.say("mark3", t > BACK + 3.8 && t < PICK + 0.9 ? "new" : "", [beside, 0, chat(3, big)[2] + 0.25], "toy__late");
    const racing = t > READ + 1.2 && t < WRITE, label = tray(0, 3)[2] + 0.55;
    world.say("without", racing ? `without notes<br><small>${t < race + 4 * LINE ? "still reading" : "had to read 4 lines"}</small>` : "", [UNITS[0], 0, label], "toy__below");
    world.say("with", racing ? `with notes<br><small>${t < race + LINE ? "reading" : "had to read 1 line"}</small>` : "", [UNITS[1], 0, label], "toy__below toy__late");

    // The answer is written, and what was new goes to the store.
    const wrote = track(t, [[WRITE + 1.8, 0], [WRITE + 3.4, 1]]);
    answer.paint({ tone: WHITE, fill: GOLD, over: wrote, share: wrote }); place(answer, tray(2, 4), ramp(t, WRITE + 1.8, 0.2) * gone);
    [3, 4].forEach((i) => {
      const go = WRITE + 3.7 + (i - 3) * 0.35;
      place(notes[i], arc(track(t, [[go, [tray(2, i)[0], 0.07, tray(2, i)[2]]], [go + 1.4, shelf(home[i])]]), ramp(t, go, 1.4), 1.5), t < go ? 0 : track(t, [[go, 1], [go + 1.4, 0.3]]) * stored);
    });
    const busy = ramp(t, KEEP + 3, 0.6) * (1 - ramp(t, READ - 0.2, 0.4)); other.forEach((o, i) => place(o, tray(0, i), busy));

    // Three systems, one after the other, each with the notes in its own place, and then all of them.
    const shown = (from, to) => 0.36 * Math.max(ramp(t, from, 0.5) * (1 - ramp(t, to, 0.4)), ramp(t, all, 0.5));
    UNITS.forEach((u, i) => place(spare[i], [u, 0.86, -1], shown(mine, pool - 0.4))); place(spare[3], [-7.6, 0.8, -1], shown(pool, own - 0.4));
    // In each of them the notes travel to the middle GPU server.
    const [leave, from] = t < pool ? [mine + 0.5, [UNITS[2], 0.86, -1]] : t < own ? [pool + 0.4, [-7.6, 0.8, -1]] : [own + 0.4, shelf(home[2])], way = ramp(t, leave, 1.1);
    place(trip, arc(track(t, [[leave, from], [leave + 1.1, tray(1, 0)]]), way, 1.3), t < leave || t > all + 0.6 ? 0 : track(t, [[leave, 0.36], [leave + 1.1, 0.8]]) * (t > own ? 1 : 1 - ramp(t, leave + 1.35, 0.3)));
    shared.visible = t > pool - 0.6; shared.scale.setScalar(1.1 * Math.max(0.01, ramp(t, pool - 0.6, 0.6)));
    world.say("store", last ? (t > own ? "DeepSeek 3FS<br><small>in storage servers</small>" : "") : t > KEEP + 1.3 && (t < READ || t > WRITE + 1.2) ? "storage servers" : "", [0, 0.9, -4.8], t > own ? "toy__late" : "");
    world.say("pool", t > pool ? "NVIDIA CMX<br><small>in a shared box</small>" : "", [-7.6, 0, 1.2], "toy__below");
    world.say("mine", t > mine ? "Mooncake<br><small>in the GPU servers themselves</small>" : "", [0, 0, 1.2], "toy__below");
    // "GPU servers" comes when the notes on their way to the store have passed its place.
    const words = t > KEEP + 2.5 && t < PICK + 0.5 ? ["", "GPU servers", ""] : t > PICK + 0.7 && t < LOAD + 0.6 ? ["busy", t > PICK + 2.7 ? "free" : "", ""] : step === 6 && t > WRITE + 1.3 ? ["", "", "writes the answer"] : ["", "", ""];
    words.forEach((w, i) => world.say(`unit${i}`, w, w === "GPU servers" ? [UNITS[i], 1, -1.8] : [UNITS[i], 0, tray(i, w === "writes the answer" ? 4 : 3)[2] + 0.55], w === "GPU servers" ? "" : w === "busy" ? "toy__below" : "toy__below toy__late"));
  }
  story(root, world, SECONDS, draw);
}
