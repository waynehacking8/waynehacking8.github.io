/* The whole path in the post on 3FS, told with one short chat. A card is a line of the chat. White: the model still has
   to read it. Gold: the notes the model made when it read the line, which is its cache. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5", GOLD = "#f2b452", LINES = [["system", "You are a helpful assistant."], ["user", "Why does the sea rise and fall?"], ["model", "The moon pulls on the water."], ["user", "Say it to a child."]], ANSWER = "The moon tugs at the sea.";
const SECONDS = [4.6, 5, 4.4, 5, 3.8, 6, 6.4], OLD = 3, STORE = 8, UNITS = [-4.3, 0, 4.3], W = 3.9;
const [ASK, FIND, PICK, LOAD, READ, WRITE, OTHERS] = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0));
const shelf = (i) => [(i - (STORE - 1) / 2) * 1.32, 0.42, -4.9], home = [1, 6, 3, 4, 0];  // the server that keeps each line, the answer last
const chat = (i) => [0, 0, 3.2 + i * 0.72], tray = (n, i) => [UNITS[n], 0, 0.75 + i * 0.72];
const arc = (at, k, high) => [at[0], at[1] + Math.sin(k * Math.PI) * high, at[2]];

/* Where the camera looks: from above by this angle, at this point, and how wide. The first is for a wide stage, the second for a phone. */
const VIEWS = {
  wide: [[54, 0, 0, 4.3, 6.4], [50, 0, 0, 0.1, 15.4], [50, 0, 0, -0.9, 14.6], [50, 0, 0, -1.1, 14.6], [54, 0, 0, 1.6, 6.6], [50, 0.6, 0, -0.7, 14.8], [48, -1.6, 0, -2.2, 16.4]],
  tall: [[56, 0, 0, 4.3, 4.7], [50, -0.5, 0, 0.1, 13], [50, -0.5, 0, -0.9, 12.8], [50, -0.5, 0, -1.1, 12.8], [56, 0, 0, 1.6, 4.7], [50, 1.1, 0, -0.7, 12.6], [48, -1.6, 0, -2.2, 16.4]],
};

export async function mount(root) {
  const world = await stage(root.querySelector(".toy"), () => ({ from: [0, 50], at: [0, 0, 0], wide: 17 }), { cast: ["/assets/toys/servers.glb", "/assets/toys/engines-machines.glb"], reach: 11 });
  await document.fonts.load("600 20px Mulish");
  for (let i = 0; i < STORE; i++) world.put("server", [shelf(i)[0], 0, shelf(i)[2]], { scale: 0.62 });
  for (const x of UNITS) world.put("unit", [x, 0, -1], { scale: 1.35 });
  const shared = world.put("server-extra", [-7.6, 0, -1], { scale: 1.1 });
  const lines = LINES.map(([who, words]) => world.card(words, { w: W, who })), notes = [...LINES, ["model", ANSWER]].map(([who, words]) => world.card(words, { w: W, who }));
  const answer = world.card(ANSWER, { w: W, who: "model" }), kept = LINES.slice(0, OLD).map(([who, words]) => world.card(words, { w: W, who })), other = [0, 1].map(() => world.card("somebody else's chat", { w: W })), spare = [0, 1, 2, 3].map(() => world.card("", { w: W }));
  [...notes, ...kept].forEach((n) => n.paint({ tone: GOLD })); other.forEach((o, i) => { o.paint({ tone: i ? WHITE : GOLD }); o.position.set(...tray(0, i)); }); spare.forEach((s) => s.paint({ tone: GOLD }));
  const place = (o, at, size = 1) => { o.visible = size > 0.01; o.position.set(...at); o.scale.setScalar(Math.max(size, 0.01)); };

  function draw(t, step) {
    const small = root.clientWidth <= 700, views = VIEWS[small ? "tall" : "wide"], beside = W / 2 + (small ? 1.05 : 0.55), starts = [ASK, FIND, PICK, LOAD, READ, WRITE, OTHERS];
    const [up, x, y, z, wide] = track(t, views.flatMap((v, i) => { const from = starts[i] + (i === 2 ? 1.4 : -0.1); return i ? [[from, views[i - 1]], [from + 1.3, v]] : [[0, v]]; }));
    world.look({ from: [0, up], at: [x, y, z], wide });

    const gone = track(t, [[OTHERS, 1], [OTHERS + 0.6, 0]]), moved = WRITE + 0.5;
    LINES.forEach((_, i) => {
      // The chat comes in line by line, goes to the free server, and on to the one that writes.
      const from = i * 0.55 - 0.5, go = PICK + 1.5 + i * 0.12, on = moved + i * 0.1;
      const rise = track(t, [[from, 0], [from + 0.5, 1]]), k = track(t, [[go, 0], [go + 1.3, 1]]), over = track(t, [[on, 0], [on + 1.1, 1]]);
      const at = t < on ? arc(track(t, [[go, chat(i)], [go + 1.3, tray(1, i)]]), k, 1.4) : arc(track(t, [[on, tray(1, i)], [on + 1.1, tray(2, i)]]), over, 1.1);
      place(lines[i], [at[0], at[1] + (1 - rise) * 0.8, at[2]], rise * gone);
      const read = i < OLD ? 0 : track(t, [[READ + 1, 0], [READ + 2.9, 1]]);
      lines[i].paint({ tone: WHITE, fill: GOLD, over: read });
      // Its notes wait on a storage server, hop when they are found, and lie down on the line.
      const found = FIND + 1.5 + i * 0.55, hop = Math.sin(track(t, [[found, 0], [found + 0.6, 1]]) * Math.PI) * 0.7, fly = LOAD + 1.1 + i * 0.3, down = fly + 1.5;
      if (i < OLD) {
        const k = track(t, [[fly, 0], [down, 1]]), top = lines[i].position.toArray();
        place(kept[i], shelf(home[i]), t > fly ? 0.3 : 0);  // the store keeps its own copy
        const lie = track(t, [[fly, shelf(home[i])], [down, [tray(1, i)[0], 0.07, tray(1, i)[2]]]]);
        place(notes[i], t < down ? arc([lie[0], lie[1] + hop, lie[2]], k, 1.5) : [top[0], top[1] + 0.07, top[2]], track(t, [[fly, 0.3], [down, 1]]) * gone);
        world.say(`mark${i}`, t > found && t < PICK + 0.2 ? "found" : "", [beside, 0, chat(i)[2] + 0.25]);
      }
    });
    world.say("mark3", t > FIND + 3.4 && t < PICK + 0.2 ? "new" : "", [beside, 0, chat(3)[2] + 0.25], "toy__late");

    // The answer is written, and what was new goes to the store.
    const wrote = track(t, [[WRITE + 1.8, 0], [WRITE + 3.4, 1]]);
    place(answer, tray(2, 4), track(t, [[WRITE + 1.5, 0], [WRITE + 1.8, 1]]) * gone); answer.paint({ tone: WHITE, fill: GOLD, over: wrote, share: wrote });
    [3, 4].forEach((i) => {
      const go = WRITE + 3.8 + (i - 3) * 0.35, k = track(t, [[go, 0], [go + 1.4, 1]]);
      place(notes[i], arc(track(t, [[go, [tray(2, i)[0], 0.07, tray(2, i)[2]]], [go + 1.4, shelf(home[i])]]), k, 1.5), t < go ? 0 : track(t, [[go, 1], [go + 1.4, 0.3]]));
    });
    const busy = track(t, [[FIND, 0], [FIND + 0.6, 1], [READ, 1], [READ + 0.6, 0]]); other.forEach((o) => place(o, o.position.toArray(), busy));

    // The same notes in the three places where others keep them.
    const mine = OTHERS + 0.9, pool = OTHERS + 2.3, own = OTHERS + 3.7, pop = (from) => track(t, [[from, 0], [from + 0.5, 0.36]]);
    UNITS.forEach((u, i) => place(spare[i], [u, 0.86, -1], pop(mine + i * 0.12)));
    place(spare[3], [-7.6, 0.8, -1], pop(pool)); shared.visible = t > OTHERS; shared.scale.setScalar(1.1 * Math.max(0.01, track(t, [[OTHERS, 0], [OTHERS + 0.6, 1]])));
    const last = step === 6;
    world.say("store", last ? (t > own ? "DeepSeek 3FS<br><small>servers of its own</small>" : "") : t > FIND + 1.2 && (t < READ || t > WRITE + 1.2) ? "storage servers" : "", [0, 0.9, -5.6], last ? "toy__late" : "");
    world.say("pool", last && t > pool ? "NVIDIA CMX<br><small>a shared box</small>" : "", [-7.6, 0, 0.1], "toy__below");
    world.say("mine", last && t > mine ? "Mooncake<br><small>in the GPU servers themselves</small>" : "", [0, 0, 0.1], "toy__below");
    const words = t > PICK + 0.8 && t < LOAD + 0.9 ? ["busy", "free", ""] : step === 5 && t > WRITE + 1 ? ["", "", "writes the answer"] : t > FIND + 1.2 && t < PICK + 0.6 ? ["", "GPU servers", ""] : ["", "", ""];
    words.forEach((w, i) => world.say(`unit${i}`, w, [UNITS[i], 1, -1.8], i && w !== "GPU servers" ? "toy__late" : ""));
  }
  story(root, world, SECONDS, draw);
}
