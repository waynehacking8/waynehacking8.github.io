// Opening pictures of the posts: every step has one text and its own picture, fits one screen, and says the post's numbers.
// Run through drive.sh (it fills __BASE__ and __OUT__).
// Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__";
const OUT = "__OUT__";

const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail: typeof detail === "string" ? detail : JSON.stringify(detail) });

// A tab: its page, the moves on it, and the posts' own checks bound to it. Four tabs share the posts.
const tab = (page) => {
  const size = (width, height) => page.cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
  // A machine without a graphics chip takes most of a minute to start a toy scene; a wait ends as soon as it is met.
  const until = (fn, arg, timeout = 60000) => page.waitForFunction(fn, arg, { timeout }).catch(() => {});
  const motion = (value) => page.cdp("Emulation.setEmulatedMedia", { features: value ? [{ name: "prefers-reduced-motion", value }] : [] });
  // A page that was swapped a moment ago may miss its first capture.
  const shot = (name) => page.screenshot({ path: `${OUT}/${name}.png` }).catch(() => page.screenshot({ path: `${OUT}/${name}.png` }));
  // A post may hold more pictures than its first: the one under check carries the class.
  const mark = (scene) => page.evaluate((scene) => {
    // The largest share of a line of words that lies on a model. The floor is the paper mixed with the brown of its shadow
    // (tools/figs/toys/src/stage.js), so a color off that line, or darker than a shadow gets, is a model.
    // A line is taller than its letters: the blank band above and below them may touch one.
    const light = (v) => ((v /= 255) > 0.04045 ? ((v + 0.055) / 1.055) ** 2.4 : v / 12.92), tone = (v) => 255 * (v > 0.0031308 ? 1.055 * v ** (1 / 2.4) - 0.055 : 12.92 * v);
    const paper = [250, 241, 220].map(light), brown = [90, 63, 34].map(light);
    const floor = (r, g, b) => { const a = (paper[0] - light(r)) / (paper[0] - brown[0]), at = (i) => tone(paper[i] + (brown[i] - paper[i]) * Math.max(0, a)); return a < 0.55 && r < 253 && Math.abs(g - at(1)) < 6 && Math.abs(b - at(2)) < 9; };
    window.__covered = (canvas, label) => {
      const gl = canvas.getContext("webgl2"), c = canvas.getBoundingClientRect(), k = canvas.width / c.width, words = document.createRange(); words.selectNodeContents(label);
      return Math.max(0, ...[...words.getClientRects()].map((b) => {
        const w = Math.max(1, Math.round(b.width * k)), h = Math.max(1, Math.round(b.height * 0.7 * k)), px = new Uint8Array(4 * w * h);
        gl.readPixels(Math.round((b.left - c.left) * k), Math.round((c.bottom - b.bottom + b.height * 0.15) * k), w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
        let on = 0; for (let i = 0; i < px.length; i += 4) if (px[i + 3] && !floor(px[i], px[i + 1], px[i + 2])) on++;  // past the canvas there is nothing to read
        return +(on / w / h).toFixed(2);
      }));
    };
    const f = document.querySelector(scene ? `[data-scene*="/scene-${scene}.js"]` : ".scene"); f.classList.add("is-checked"); if (scene) f.scrollIntoView(); }, scene ?? null);
  // A picture at rest draws nothing, and a background window without a new frame has no capture to give: one pixel keeps them coming.
  const flicker = () => page.evaluate(() => {
    const dot = document.createElement("i"); dot.style.cssText = "position:fixed;left:0;top:0;width:1px;height:1px;background:#a98";
    document.documentElement.append(dot); setInterval(() => { dot.style.opacity = Math.random(); }, 16);
  });
  const open = async (post, scene) => { await page.goto(`${BASE}/blog/${post}/?nc=${Date.now()}`, { timeout: 90000 }); await flicker(); await mark(scene); };
  // Four pages start their pictures at once and share the processor of the machine, so this wait is a longer one.
  const drawn = async () => {
    const there = () => { const root = document.querySelector(".is-checked.is-live"); return !!(root?.toy || root?.querySelector(".lanes__row")); };
    await until(there, null, 240000);
    if (!await page.evaluate(there)) throw new Error(`the picture did not start in 240 seconds: ${await page.evaluate(() => `${location.pathname}, ${document.querySelector(".is-checked").className}`)}`);
  };
  const settled = () => page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(done)))).then(() => {
    // A weight that is used for the first time loads only when it is drawn, so each one in the picture is asked for.
    const used = new Set([...document.querySelectorAll(".is-checked, .is-checked *")].map((e) => { const c = getComputedStyle(e); return `${c.fontStyle} ${c.fontWeight} ${c.fontSize} ${c.fontFamily}`; }));
    return Promise.all([...used].map((font) => document.fonts.load(font)));
  }).then(() => document.fonts.ready).then(() => {}));
  const next = async () => { await page.evaluate(() => { const all = [...document.querySelectorAll(".is-checked li")]; all[(all.findIndex((li) => li.classList.contains("is-on")) + 1) % all.length].querySelector("button").click(); }); await settled(); };
  const state = () => page.evaluate(() => {
    const root = document.querySelector(".is-checked"), stage = root.querySelector(".toy, .lanes"), box = stage.getBoundingClientRect(), side = root.querySelector(".scene__text").getBoundingClientRect(), rows = [...root.querySelectorAll("li")], read = rows.filter((li) => { const p = li.querySelector("p:last-child"); return p.getClientRects().length && getComputedStyle(p).visibility !== "hidden"; });
    const words = [...stage.querySelectorAll("span"), ...root.querySelectorAll(".scene--toy dl > div")].filter((t) => t.textContent).map((t) => ({ words: t.textContent, b: t.getBoundingClientRect() }));
    const parts = () => root.toy.world.scene.children.map((o) => [...o.position, ...o.scale, o.count, o.instanceMatrix?.array.slice(0, 16 * o.count)]).join();
    // Each label with its place, its style, and the share of its ground that a model covers.
    const labels = () => {
      root.toy.world.draw();
      return [...stage.querySelectorAll(".toy__notes span")].map((n) => {
        const css = getComputedStyle(n), low = n.querySelector("small"), under = low && getComputedStyle(low);
        return { words: n.textContent, name: n.firstChild?.textContent ?? "", style: [css.fontFamily, css.fontSize, css.fontWeight].join(), small: under ? [under.fontFamily, under.fontSize, under.fontWeight].join() : "", covers: window.__covered(root.toy.world.canvas, n) };
      });
    };
    const over = [];
    // Every word of the picture and beside it is set in one of the site's two fonts, and that font has arrived.
    const own = [...root.querySelectorAll("*")].filter((e) => [...e.childNodes].some((n) => n.nodeType === 3 && n.data.trim()) && e.getClientRects().length).flatMap((e) => {
      const css = getComputedStyle(e), family = css.fontFamily.split(",").map((f) => f.replace(/"/g, "").trim()).find((f) => f !== "PB Digits");
      return ["Mulish", "Marcellus"].includes(family) && document.fonts.check(`${css.fontWeight} 16px "${family}"`) ? [] : [`${family}: ${e.textContent.trim().slice(0, 30)}`];
    });
    words.forEach((p, i) => words.slice(i + 1).forEach((q) => {
      if (Math.min(p.b.right, q.b.right) - Math.max(p.b.left, q.b.left) > 2 && Math.min(p.b.bottom, q.b.bottom) - Math.max(p.b.top, q.b.top) > 5) over.push(`${p.words} / ${q.words}`);
    }));
    return { on: read.map((li) => rows.indexOf(li)), marked: rows.findIndex((li) => li.querySelector("button").getAttribute("aria-current") === "step"), bar: Boolean(root.querySelector("output, [data-next], .scene__steps")),
      picture: root.toy ? parts() : stage.innerHTML, own, labels: root.toy && labels(),  // a time line is plain page, without a model
       words: words.map((w) => w.words).join(" | "), over, // A total below the picture ends where the text column does.
      out: words.filter(({ b }) => b.left < 0 || b.right > innerWidth).map((w) => w.words).concat([...root.querySelectorAll("dl > div")].filter((d) => d.getBoundingClientRect().right > root.getBoundingClientRect().right + 1).map((d) => `past the column: ${d.textContent}`)),
      drawing: Math.round(box.height), place: Math.round(box.top - root.getBoundingClientRect().top), foot: Math.round(Math.max(box.bottom, side.bottom) - Math.min(box.top, side.top)), wide: document.documentElement.scrollWidth - innerWidth };
  });
  const slide = async (value) => { await page.evaluate((v) => { const i = document.querySelector(".is-checked input"); i.value = v; i.dispatchEvent(new Event("input", { bubbles: true })); }, value); await settled(); };
  // Pulls a part of the picture by so many pixels, the way a hand does.
  const pull = async (part, dx, dy) => {
    const [x, y] = await page.evaluate((part) => {
      const root = document.querySelector(".is-checked");
      root.querySelector(".toy").scrollIntoView({ block: "center" });
      const { world } = root.toy, { x, y, z } = world.scene.children.find((o) => o.userData.tap === part && !o.isInstancedMesh).position, at = world.spot([x, y + 0.3, z]), c = world.canvas.getBoundingClientRect();
      return [c.x + at[0] * c.width, c.y + at[1] * c.height];
    }, part);
    await page.mouse.move(x, y); await page.mouse.down(); await page.mouse.move(x + dx / 2, y + dy / 2); await page.mouse.move(x + dx, y + dy); await page.mouse.up(); await settled();
  };


  // What each step has to say, and what the reader's own hand does. `has` is one list of words for each step.
  const SCENES = [
    { post: "deepseek-3fs", steps: 5, has: [["12 of 12", "one block440 KiB", "parity2 pieces"], ["each piece44 KiB"], ["Asked11", "block again"], ["10 of 12", "Asked10", "Blocksafe"], ["9 of 12", "Blocklost", "pieces left9 of 10"]], async own() {
      const fail = () => page.click(".is-checked .scene__try button:first-child", { label: "fail a server" });
      await pull("server4", 0, 0); let s = await state(); check("fragments: a tap switches a server off", s.words.includes("11 of 12") && s.words.includes("Blocksafe"), s.words);
      await fail(); await fail(); await settled(); s = await state(); check("fragments: the third failure loses the block", s.words.includes("Blocklost") && s.on[0] === 4, s.words);
      await pull("server4", 0, 0); s = await state(); check("fragments: a repaired server brings it back", s.words.includes("10 of 12") && s.words.includes("Blocksafe"), s.words);
    } },
    { post: "deepseek-3fs", scene: "spread", steps: 4, has: [["Busiest1.0×", "Gno data"], ["Busiest1.5×", "Helpers2", "Chains hit1"], ["Busiest1.0×", "G1.0×"], ["Busiest1.17×", "Helpers6", "Chains hit3"]], async own() {
      await pull("server6", 0, 0); let s = await state(); check("spread: G fails and has no helpers in fixed groups", s.words.includes("Goff") && s.words.includes("Helpersnone"), s.words);
      await page.click(".is-checked .scene__try button:nth-child(2)", { label: "balanced table" }); await settled(); s = await state(); check("spread: in the table six help G", s.words.includes("Helpers6") && s.words.includes("1.17×"), s.words);
    } },
    { post: "deepseek-3fs", scene: "request", steps: 8, story: [["reads a chat"], ["storage servers", "GPU servers"], ["found", "new"], ["busy", "free"], ["Load the notes", "storage servers"], ["without notes", "with notes"], ["writes the answer"], ["Mooncake", "NVIDIA CMX", "DeepSeek 3FS"]] },
    { post: "tepd-disaggregation", steps: 4, has: [["496", "2,496", "one machine"], ["Text behindwaits"], ["Text behindpasses", "language model"], ["1,984", "3,984", "Text behindpasses"]], async own() {
      await slide(3); let s = await state(); check("stages: three pages take 1,488 places", s.words.includes("1,488") && s.words.includes("3,488"), s.words);
      await page.click(".is-checked [data-own='1']", { label: "own encoder" }); await settled(); s = await state(); check("stages: an encoder of its own lets the text pass", s.words.includes("Text behindpasses"), s.words);
    } },
    { post: "tepd-disaggregation", scene: "skip", steps: 4, has: [["Covered0 of 5", "Encoded5"], ["2 of 5", "Encoded3", "40%"], ["2.4 pages", "2 of 5", "Encoded3"], ["5 of 5", "Encoded0", "100%", "no work"]], async own() {
      await slide(39); let s = await state(); check("skip: 3.9 pages cover three", s.words.includes("3 of 5") && s.words.includes("Encoded2"), s.words);
      await pull("end", 90, 0); s = await state(); check("skip: pulling the end covers more", /[45] of 5/.test(s.words), s.words);
    } },
    { post: "tepd-disaggregation", scene: "breakeven", steps: 4, has: [["4,896", "4,095", "−16%"], ["6,773", "6,776", "Change0%"], ["7,565", "8,287", "+10%"], ["7,823", "8,342", "+7%"]], async own() {
      await slide(2); const s = await state(); check("breakeven: the slider moves the load", s.words.includes("+10%") && s.on[0] === 2, s.words);
    } },
    { post: "one-engineer-many-agents", scene: "irregular", steps: 5, has: [["Changes an hour6", "waits0 min", "idle0%"], ["4.76", "10.4 min", "21%"], ["2.82", "2.5 min", "53%"], ["5.69", "23.3 min", "5%"], ["5.95", "40.7 min", "1%"]], async own() {
      await page.click(".is-checked [data-uneven='1']", { label: "irregular times" }); await page.click(".is-checked [data-agents='6']", { label: "pick six agents" }); await settled();
      const s = await state(); check("irregular: six agents", s.words.includes("5.69") && s.words.includes("23.3 min") && s.on[0] === 3, s.words);
    } },
    { post: "one-engineer-many-agents", steps: 7, story: [["a change"], ["4 agents", "6 changes"], ["8 agents", "40 minutes waiting", "6 changes"], ["the brief", "approvals", "the check"], ["a second model", "now 2 minutes"], ["nobody waits", "14 changes"], ["11 are done", "3 come back"]] },
    { post: "one-engineer-many-agents", scene: "attention", steps: 5, has: [["1.5", "limit4", "waits0 min"], ["Changes an hour6", "always busy"], ["Changes an hour6", "waits40 min"], ["14.1", "8.5", "waits0 min"], ["10.6"]], async own() {
      await slide(12); let s = await state(); check("attention: twelve agents wait 80 minutes each", s.words.includes("waits80 min"), s.words);
    } },
    { post: "one-engineer-many-agents", scene: "lanes", steps: 5, flat: true, has: [["hour1.5", "each0 min", "idle75%"], ["hour6", "each0 min", "idle0%"], ["hour6", "each40 min", "idle0%"], ["hour14.1", "each0 min"], ["hour11.9", "each6.4 min"]], async own() {
      await page.click(".is-checked [data-uneven]", { label: "irregular times" }); await slide(4); const s = await state(); check("lanes: four irregular agents", s.words.includes("hour4.8") && s.words.includes("each10.4 min"), s.words);
    } },
    { post: "poteto-seven-layers", steps: 6, story: [["an AI agent", "the price it wrote"], ["you", "the shop"], ["a note", "it got through"], ["a test"], ["the only way"], ["only one way"]] },
    { post: "poteto-seven-layers", scene: "layers", steps: 10, has: [["a mistake"], ["1 of 7"], ["2 of 7"], ["3 of 7"], ["4 of 7"], ["5 of 7"], ["6 of 7"], ["only if it is read"], ["caught 3"], ["2 of 7"]], async own() {
      await pull("4", 0, 0); let s = await state(); check("poteto: a tap on a machine sends the mistake into it", s.on[0] === 4, s.count);
      const [x, y] = await page.evaluate(() => {
        const { world } = document.querySelector(".is-checked").toy, c = world.canvas.getBoundingClientRect(), at = world.spot([0.55, 0, -0.45]);
        return [c.x + at[0] * c.width, c.y + at[1] * c.height];
      });
      const from = await page.evaluate(() => {
        const { world } = document.querySelector(".is-checked").toy, c = world.canvas.getBoundingClientRect(), at = world.spot([-1.05, 0.3, 1.9]);
        return [c.x + at[0] * c.width, c.y + at[1] * c.height];
      });
      await pull("7", x - from[0], y - from[1]); s = await state(); check("poteto: the note dropped on a machine becomes its check", s.on[0] === 9 && s.words.includes("3 of 7"), s.count);
    } },
    { post: "nccl-nvlink-bandwidth", steps: 5, has: [["23.1 μs", "0.03 μs"], ["23.1 μs", "0.02 μs"], ["13.7 μs", "23.1 μs"], ["92.1 μs", "69.0 μs"], ["2.23 ms", "2.21 ms", "4.44 ms"]], async own() {
      const said = await page.evaluate(() => document.querySelector(".is-checked ol").textContent);
      check("nccl: 160 launches a token", said.includes(`${(160 * 23.1 / 1000).toFixed(2)} ms`) && said.includes(`${(160 * 13.7 / 1000).toFixed(2)} ms`), "3.70 and 2.19 ms");
      await slide(24); let s = await state(); check("nccl: the size moves the text", s.on[0] === 3, s.count);
      await slide(30); s = await state(); check("nccl: a 1 GB message is all data", s.words.includes("4.42 ms") && s.on[0] === 4, s.words);
      await slide(13); await pull("graph", 0, 0); s = await state(); check("nccl: a tap on the robot records a graph", s.words.includes("13.7 μs") && s.on[0] === 2, s.words);
    } },
    { post: "agentic-kv-cache-on-ssd", steps: 3, has: [["kept 5 minutes", "$12,000", "about $59,000"], ["kept 31 minutes", "$76,000"], ["kept a day", "$3.5 million"]], async own() {
      const late = async () => ((await state()).words.match(/7\.7 s/g) || []).length;
      const seen = [await late()]; await next(); seen.push(await late()); await next(); seen.push(await late());
      check("kv: 3, 2 and 0 sessions come back too late", String(seen) === "3,2,0", seen);
      await pull("end", -160, 0); const s = await state(); check("kv: pulling the belt end shortens it", !s.words.includes("kept a day") && await late() > 0, s.words);
      await pull("end", 0, 0); check("kv: taking hold of the belt alone changes nothing", (await state()).words === s.words, (await state()).words);
    } },
    { post: "rag-groundedness-guardrail", steps: 8, story: [["the model"], ["documents"], [], ["lets it pass"], ["stops it"], ["53 wrong, 31 good", "43 wrong, 73 good"], ["the first model"], ["86 of 100 made up", "50 of 100 made up"]] },
    { post: "rag-groundedness-guardrail", scene: "rag", steps: 5, has: [["96 made up", "104 sound"], ["70 made up", "97 sound"], ["53 made up", "89 sound"], ["41 made up", "73 sound"], ["29 made up", "61 sound"]], async own() {
      await page.click(".is-checked [data-gate='1']", { label: "switch on the second gate" }); await settled();
      const s = await state(); check("rag: a gate can be switched on alone", s.words.includes("stops 53") && s.words.includes("14 of 104"), s.words);
    } },
    { post: "notes-federated-learning-dp", steps: 7, story: [["person A", "the server’s model", "they stay on each phone"], ["the average"], ["the average", "13 suits nobody"], ["1 wrong", "10 wrong", "7 wrong"], ["a photo of person A", "from the +2 alone"], ["the sum", "the same as 2 + 4 + 3"], ["1 wrong", "9 wrong"]] },
    { post: "notes-federated-learning-dp", scene: "fedavg", steps: 5, has: [["point?Yes"], ["point?No, beside it"], ["point?Yes"], ["point?No, beside it"], ["point?No, beside it"]], async own() {
      const goal = async () => String(await page.evaluate(() => document.querySelector(".is-checked").toy.state().best)), before = await goal();
      await pull("c", 60, -30); check("fedavg: pulling a client moves the best point", await goal() !== before, before);
    } },
    { post: "mflashkv-ssd-sparse-kv", steps: 6, clear: true, story: [["passes its stations"], ["another machine", "down the rope"], ["the GPU waits"], ["the same trip, run both ways", "two layers early"], ["picks again at the layer", "the only one"], ["LMCache and HiCache", "HiSparse", "Drag the gold lantern"]],
      boards: [["layer 15", "layer 16"], ["the whole chat", "layer 18", "layer 19"], ["on arrival", "layer 19", "layer 20"], ["on arrival", "two ahead", "layer 19", "layer 20"], ["MFlashKV", "layer 19", "layer 20"], ["MFlashKV", "layer 19", "layer 20", "layer 21"]], hand: ["lantern", -260, 0] },
    { post: "inkling-975b-architecture", steps: 5, has: [["Seen, global", "100%"], ["Seen in 4 hops", "10%"], ["Out of sight", "10%"], ["Seen, global", "25%"], ["17.5%"]], async own() {
      const tap = async (i) => { const at = await page.evaluate((i) => { const root = document.querySelector(".is-checked"); root.querySelector(".toy").scrollIntoView({ block: "center" }); const { world } = root.toy, o = world.scene.children.find((o) => o.userData.tap === `layer${i}`), a = world.spot([o.position.x, 0.2, o.position.z]), c = world.canvas.getBoundingClientRect(); return [c.x + a[0] * c.width, c.y + a[1] * c.height]; }, i); await page.mouse.click(...at); await settled(); };
      await next(); await next();
      await tap(2);
      let s = await state(); check("inkling: one global layer brings the fact back", s.words.includes("Seen, global") && s.words.includes("25%"), s.words);
      await tap(2);
      await pull("fact", 150, 0); s = await state(); check("inkling: pulling the fact closer brings it into reach", /Seen in [1-6] hops/.test(s.words), s.words);
    } },
    { post: "pp-intro", steps: 6, clear: true, story: [["the CPU calls once"], [], ["32 cards, four boxes"], ["neighbors: 4 boxes", "scattered: 32 boxes"], ["one box for 24 seats"], ["4 boxes for a row"]], hand: ["bar", 0, 60] },
    { post: "kimi-k3-architecture", steps: 8, clear: true, story: [["6 boxes to read"], ["never grows", "forgets fast", "forgets slowly"], ["more each time", "one read each time"], ["the name is gone"], ["memory", "every box"], ["second chat", "drop two", "taken out"], ["a copy without", "only these are read"], ["fixed memory", "a few layers keep every word"]] },
    { post: "notes-cuda-tensor-core-gemm", steps: 3, has: [["32 times", "65,536", "32,768"], ["8 times", "16,384", "32,768"], ["2 times", "4,096", "16 × 16 × 16", "8 mma in all"]], async own() {
      await slide(1); let s = await state(); check("gemm: the slider sets the tile", s.words.includes("16 times") && s.words.includes("32,768"), s.words);
      await pull("tile", 120, 120); s = await state(); check("gemm: dragging the corner grows the tile", s.words.includes("2 times") && s.on[0] === 2, s.words);
    } },
    { post: "notes-trtllm-triton-serving", steps: 4, has: [["few requests", "launch"], ["few requests", "374", "300"], ["many requests", "waiting"], ["13,802", "22,783", "at 128 requests"]], async own() {
      const [many, graph] = [".scene__try button:nth-child(1)", ".scene__try button:nth-child(2)"];
      await page.click(graph, { label: "launch with a CUDA Graph" }); await settled();
      const a = await state(); await page.click(many, { label: "add requests" }); await settled();
      const b = await state(); check("trtllm: the switches choose the step", a.on[0] === 1 && b.on[0] === 3 && b.words.includes("many requests"), [a.count, b.count]);
    } },
    { post: "meta-rl", steps: 5, has: [["0 of 10", "weightsfixed"], ["0 of 10", "9 of 10", "agentarm 2"], ["belief", "arm 2: 100%"], ["9 of 10", "3 gradient steps"], ["10 of 10", "uses hint"]], async own() {
      await next(); await page.evaluate(() => document.querySelector(".is-checked .toy").scrollIntoView({ block: "center" }));
      await page.click(".is-checked [data-arm='0']", { label: "make the first arm pay" }); await settled();
      const s = await state(); check("meta: with arm 1 paying both rows get 10", (s.words.match(/10 of 10/g) || []).length === 2, s.words);
      await page.evaluate(() => document.querySelector(".is-checked [data-arm='1']").focus()); await page.keyboard.press("Enter"); await settled();
      check("meta: the keyboard chooses an arm and stays on it", (await state()).words.includes("9 of 10") && await page.evaluate(() => document.activeElement.dataset.arm === "1"), "arm 2");
    } },
    { post: "inference-engine-lessons", steps: 4, has: [["2 + 2", "12 units", "faster"], ["8, 8, 4, 4", "faster"], ["Experts out12", "faster"], ["Experts out6", "faster"]], async own() {
      const set = async (n, value) => { await page.evaluate(([n, v]) => { const i = document.querySelectorAll(".is-checked input")[n]; i.value = v; i.dispatchEvent(new Event("input", { bubbles: true })); }, [n, value]); await settled(); };
      await set(0, 3); let s = await state(); check("experts: with room for all four, three tokens a run still favor copying", s.words.includes("faster") && !s.words.includes("a tie") && s.on[0] === 0, s.words);
      await pull("kv", -90, 0); s = await state(); check("experts: pulling the post gives KV the experts' room", s.words.includes("Experts out8") && s.words.includes("a tie") && s.on[0] === 2, s.words);
      await page.evaluate(() => document.querySelector(".is-checked [data-in=room]").focus()); await page.keyboard.press("ArrowRight"); await until(() => document.querySelector(".is-checked [data-in=room]").value === "4"); await settled();
      check("experts: an arrow key gives the experts a slot back and stays on the slider", await page.evaluate(() => document.activeElement.dataset.in === "room" && document.activeElement.value === "4"), "4 slots");
    } },
    { post: "inference-engines-talked-about", steps: 4, has: [["6 of 18", "on a Mac", "M3 or newer"], ["Strata's", "family"], ["8 of 18", "on RTX 40", "lots of RAM"], ["3 of 18", "on a server"]], async own() {
      const lit = () => page.evaluate(() => document.querySelector(".is-checked [data-list]").textContent.replace(/ \([^)]*\)/g, ""));
      // Who runs where, as the post's table and last section say it.
      for (const [pick, names] of [
        ["mac", "Strata, ds4, MTPLX, Splash, Kapitsa, llama.cpp"], ["rtx50", "Xolotl, Strata, Basalt, NInfer, NInfer-all, Seppia, llama.cpp"],
        ["rtx40", "Xolotl, Strata, Basalt-Ada, Adamant, Halocline, NInfer-all, Seppia, llama.cpp"], ["rtx30", "Xolotl, Strata, NInfer-all, Seppia, llm.asm, llama.cpp"],
        ["gtx", "NInfer-all, llama.cpp"], ["spark", "Strata, Basalt, NInfer, ds4, llama.cpp"], ["amd", "Strata, llama.cpp"], ["cpu", "openset-llm, llama.cpp"], ["server", "llama.cpp, vLLM, SGLang"],
      ]) {
        await page.click(`.is-checked [data-pick='${pick}']`, { label: `pick ${pick}` });
        await until((pick) => document.querySelector(`.is-checked [data-pick='${pick}']`).getAttribute("aria-pressed") === "true" && document.querySelector(".is-checked [data-list]").textContent, pick); await settled();
        const seen = await lit(), s = await state();
        check(`engines: ${pick} lights its engines`, seen === names && s.on[0] === (pick === "server" ? 3 : 2), seen);
      }
    } },
    { post: "poteto-software-factory", steps: 7, story: [["a shirt"], ["a trigger", "27 wait for you"], ["14 of 27"], ["checks"], ["10 of 10"], ["30 done", "0 wait for you"], ["Lauren Tan", "Stripe", "StrongDM"]] },
    { post: "poteto-software-factory", scene: "factory", steps: 4, has: [["you ask", "merged"], ["trigger", "waiting for you"], ["you ask", "checks itself"], ["trigger", "checks itself"]], async own() {
      const own = ".scene__try button", merged = (s) => +s.words.match(/merged(\d+)/)[1];
      await slide(2); let s = await state(); const alone = merged(s); check("factory: the trigger alone grows the heap", s.on[0] === 1 && /waiting for you\d\d/.test(s.words), s.words);
      await page.click(own, { label: "let the agent check" }); await settled(); s = await state(); check("factory: a loop that checks itself leaves no heap", s.on[0] === 3 && !s.words.includes("waiting for you") && merged(s) > alone, s.words);
    } },
    { post: "pentest-intro", steps: 7, story: [["each opens its own", "company A"], ["shown to B"], ["not B’s to see"], ["the permission", "made-up invoice"], ["proven", "logged in as B"], ["blocked", "partially fixed"], ["fixed", "whose is it?"]] },
    { post: "pentest-intro", scene: "pentest", steps: 5, has: [["exposed?", "not proven", "not in scope"], ["gets in", "proven"], ["403", "not retested"], ["gets in", "partially fixed"], ["403", "reads it", "fixed", "owner check"]], async own() {
      await settled();  // the camera has another view at each width
      await pull("block", 0, 0); let s = await state(); check("pentest: a tap on the loose bars blocks the one request", s.on[0] === 2 && s.words.includes("403"), s.words);
      await pull("d1", 0, 0); s = await state(); check("pentest: a neighbor gets past a narrow fix", s.on[0] === 3 && s.words.includes("partially fixed"), s.words);
      await page.click(".is-checked [data-fix] >> nth=1", { label: "check the owner" }); await settled(); s = await state(); check("pentest: two requests are no retest", s.words.includes("not retested"), s.words);
      for (const tag of ["d0", "d2", "d3", "d4", "a"]) await pull(tag, 0, 0);
      s = await state(); check("pentest: every way in replayed, it is fixed", s.words.includes("Findingfixed") && s.words.includes("reads it"), s.words);
    } },
    { post: "fde/1-prioritize", steps: 8, story: [["a person", "20 cents"], ["1 cent"], ["$2", "$30"], ["$38"], ["$44", "$33"], ["$26", "$16", "30¢"], ["$46"], ["$38", "$12"]] },
    { post: "fde/1-prioritize", scene: "savings", steps: 4, has: [["Costs USD 81,333 more", "461,333"], ["Saves USD 118,667", "261,333"], ["Level"], ["Level", "running"]], async own() {
      const said = async () => (await state()).words;
      await slide(100); let s = await said(); check("savings: all the labor recovered saves 118,667", s.includes("Saves USD 118,667"), s);
      await page.click(".is-checked [data-run]", { label: "add the running cost" }); await settled(); s = await said(); check("savings: running cost leaves 78,667", s.includes("Saves USD 78,667"), s);
      const at = async (share) => { await slide(share); return (await said()).includes("Saves USD"); };
      const run = [await at(60), await at(61)];
      await page.click(".is-checked [data-run]", { label: "drop the running cost" }); await settled();
      const bare = [await at(40), await at(41)];
      check("savings: pays from 40.7% of the labor, 60.7% with running cost", String([bare, run]) === "false,true,false,true", [bare, run]);
    } },
    { post: "fde/0-foundations", steps: 7, story: [["the receipt"], ["the model's copy"], ["says the math is right"], ["52.61 is not 54.96"], ["finds two misread prices"], ["36 of 100", "77 of 100"], ["a model", "code", "a person"]] },
    { post: "fde/0-foundations", scene: "errors", steps: 4, has: [["95.0%"], ["35.8%", "64 of 100"], ["81.8%"], ["77.4%", "15 of 20"]], async own() {
      const set = async (i, value) => { await page.evaluate(([i, value]) => { const input = document.querySelectorAll(".is-checked input")[i]; input.value = value; input.dispatchEvent(new Event("input", { bubbles: true })); }, [i, value]); await settled(); return (await state()).words; };
      const table = [];
      for (const [p, n] of [[95, 5], [95, 10], [95, 20], [99, 10], [99, 20]]) { await set(1, p); table.push((await set(0, n)).match(/([\d.]+)%/)?.[1]); }
      check("errors: the sliders give the table of 3.3", String(table) === "77.4,59.9,35.8,90.4,81.8", table);
      await page.click(".is-checked [data-hand]", { label: "hand 5 steps to code" }); await settled(); const s = (await state()).words;
      check("errors: 15 steps left at 99% give 86.0%", s.includes("86.0%") && s.includes("5 of 20"), s);
    } },
    { post: "fde/2-discover-design", steps: 7, story: [["a person", "100 of 100"], ["the policy says", "the expert"], ["AI model", "applies the rules"], ["approved", "over $50"], ["100", "23"], ["$38", "60 of 100 are unsure"], ["accounting", "internal audit"]] },
    { post: "fde/2-discover-design", scene: "routing", steps: 4, has: [["100 of 100", "3%"], ["13 of 100", "8.5%"], ["43 of 100", "4.2%"], ["73 of 100", "none pays"]], async own() {
      const said = async () => (await state()).words;
      const table = [];
      for (const q of [0, 10, 30, 60]) { await slide(q); const m = (await said()).match(/([\d.]+)%|none pays/); table.push(m?.[1] ?? m?.[0]); }
      check("routing: the slider gives the table of 8.2", String(table) === "8.5,7.0,4.2,none pays", table);
      await page.click(".is-checked [data-check] + [data-check]", { label: "give travel back to a person" }); await settled(); const s = await said();
      check("routing: one check by a person still means every receipt", s.includes("100 of 100"), s);
    } },
    { post: "agent-harness-boundaries", steps: 7, story: [["AI model", "the file", "its request"], ["a gate", "a tool", "the record"], ["it stops here"], ["added twice", "already done"], ["other files", "passwords", "a sandbox"], ["Prime", "Hermes", "OpenClaw"], ["the record", "the loop", "a new one"]] },
    { post: "agent-harness-boundaries", scene: "boundaries", steps: 4, has: [["TypeScript host", "Python kernel", "Python namespace"], ["not written", "changed", "breakresult"], ["your OS account", "credentials"], ["external sandbox", "mount and allow"]], async own() {
      const said = () => page.evaluate(() => document.querySelector(".is-checked li.is-on").textContent);
      await page.click(".is-checked [data-run]:nth-child(2)", { label: "pick Hermes" }); await next(); await settled();
      let s = await state(); check("boundaries: Hermes has four things to confirm", (await said()).includes("session write, index, memory scope and terminal backend"), await said());
      for (let i = 0; i < 2; i++) await page.click(".is-checked [data-stop]", { label: "move the break on" });
      await settled(); s = await state(); check("boundaries: a break at the model call leaves the files alone", s.words.includes("unchanged") && s.on[0] === 1, s.words);
      await pull("break", 260, 0); s = await state(); check("boundaries: the cone dragged along the loop moves the break", !s.words.includes("unchanged") && s.on[0] === 1, s.words);
      await page.click(".is-checked [data-box]", { label: "add a sandbox" }); await settled(); s = await state(); check("boundaries: the sandbox switch moves the text", s.on[0] === 3 && s.words.includes("container backend"), s.words);
    } },
    { post: "agent-harness-design-frame", steps: 7, story: [["you", "an AI agent", "how we know"], ["one ticket"], ["no reply", "two tickets"], ["a sentence", "10 tries"], ["one ticket", "still $450"], ["a weaker model", "5 of 10", "0 of 10"], ["task", "failures", "a new failure"]] },
    { post: "agent-harness-design-frame", scene: "frame", steps: 5, has: [["passes: 1 row"], ["fails: 2 rows"], ["skips the rule", "fails: 2 rows"], ["key K", "passes: 1 row"], ["fails: budget"]], async own() {
      await next(); await next(); await page.click(".is-checked [data-skip]", { label: "let the model follow the rule" }); await settled();
      let s = await state(); check("frame: a followed rule leaves one row", s.words.includes("passes: 1 row") && s.on[0] === 2, s.words);
      await page.click(".is-checked [data-control]:nth-child(3)", { label: "put the key in code" }); await settled();
      s = await state(); check("frame: the key leaves one row", s.words.includes("passes: 1 row") && s.on[0] === 3, s.words);
      await page.click(".is-checked [data-control]:nth-child(3)", { label: "take the key out" }); await settled();
      s = await state(); check("frame: with no control the retry books twice", s.words.includes("fails: 2 rows") && s.on[0] === 1, s.words);
    } },
    { post: "fde/3-build-evaluate", steps: 7, story: [["the expert", "8 bad", "12 good"], ["0 of 8", "1 of 12"], ["$38", "$26"], ["$47", "15 of 100"], ["the worse system", "0 of 8", "2 of 8"], ["0 of 100", "15 of 100"], ["30% or 54%", "98% or 99%"]] },
    { post: "fde/3-build-evaluate", scene: "sample", steps: 5, has: [["$261,333", "$380k", "0/8", "1/12"], ["30% to 54%"], ["63% to 78%", "0/24", "3/36"], ["84% to 91%"], ["98% to 99%", "0/100", "12/150"]], async own() {
      await slide(11); let s = await state(); check("sample: 500 receipts leave no doubt", s.words.includes("over 99%") && !s.words.includes("100% to") && s.on[0] === 4, s.words);
      await slide(5); s = await state(); check("sample: 120 receipts are 84% to 91%", s.words.includes("84% to 91%") && s.on[0] === 3, s.words);
      await slide(2); s = await state(); check("sample: 60 receipts are 63% to 78%", s.words.includes("63% to 78%") && s.on[0] === 2, s.words);
      const [x, y] = await page.evaluate(() => { const { world } = document.querySelector(".is-checked").toy; world.canvas.scrollIntoView({ block: "center" }); const at = world.spot([-4.17, 0.15, 1.35]), c = world.canvas.getBoundingClientRect(); return [c.x + at[0] * c.width, c.y + at[1] * c.height]; });
      await page.mouse.move(x, y); await page.mouse.down(); await page.mouse.up(); await settled(); s = await state(); check("sample: a tap on the slips checks the next receipts", s.words.includes("80 checked"), s.words);
    } },
    { post: "fde/4-go-live", steps: 7, story: [["cheaper", "tricks", "access", "signed"], ["over $50", "written by hand", "still audited"], ["120 tricks", "5 of 200"], ["299 tricks", "2 of 200"], ["HOLD", "120 failed", "2 of 6"], ["GO", "299 failed", "6 of 6"], ["HOLD", "model B", "0 of 6"]] },
    { post: "fde/4-go-live", scene: "lock", steps: 5, has: [["HOLD", "4 lines not passed", "up to 2.5%", "30% sure"], ["HOLD", "3 lines not passed", "under 1.0%"], ["GO, every line passed", "98% sure", "signed"], ["HOLD", "model B", "void", "not run"], ["NO-GO", "failed"]], async own() {
      await slide(1); let s = await state(); check("lock: 8 clean tests leave up to 31.2%", s.words.includes("up to 31.2%"), s.words);
      await slide(2); s = await state(); check("lock: 59 clean tests leave up to 5.0%", s.words.includes("up to 5.0%"), s.words);
      await slide(8); s = await state(); check("lock: 2,995 clean tests reach 0.1%", s.words.includes("under 0.1%") && s.on[0] === 1, s.words);
      for (const i of [0, 2, 3]) await page.evaluate((i) => document.querySelector(`.is-checked [data-pin='${i}']`).dispatchEvent(new MouseEvent("click", { bubbles: true })), i);
      await settled(); s = await state(); check("lock: the reader's own taps open it", s.words.includes("every line passed") && s.on[0] === 2, s.words);
      await page.click(".is-checked [data-swap]", { label: "change the model" }); await settled(); s = await state(); check("lock: a new model voids the signatures", s.words.includes("void") && s.words.includes("HOLD") && s.on[0] === 3, s.words);
    } },
    { post: "fde/5-sustain", steps: 7, story: [["decides", "reads each one"], ["7 sent to audit", "93 let pass", "2 mistakes"], ["50 in a row", "then 1 in 10"], ["1 mistake", "found", "50 again"], ["23 read", "all read"], ["a careful reader", "14 found", "a tired reader", "5 get out"], ["the new version", "all 21 right"]] },
    { post: "fde/5-sustain", scene: "sampling", steps: 4, has: [["1 in 10", "23.4%", "1.53%"], ["every one", "46.1%", "2.16%", "Limit2.16%"], ["99.5%", "0.07%"], ["4.68%"]], async own() {
      const set = async (name, value) => { await page.evaluate(([name, v]) => { const i = document.querySelector(`.is-checked [data-${name}]`); i.value = v; i.dispatchEvent(new Event("input", { bubbles: true })); }, [name, value]); await settled(); };
      await set("wrong", 0); let s = await state(); check("sampling: 0.5% wrong reads 12.5% and lets 0.44% out", s.words.includes("12.5%") && s.words.includes("0.44%") && s.on[0] === 0, s.words);
      await set("wrong", 5); s = await state(); check("sampling: 8% wrong reads 87.8% and lets 0.98% out", s.words.includes("87.8%") && s.words.includes("0.98%"), s.words);
      await set("wrong", 3); await set("catch", 70); s = await state(); check("sampling: at 4% and 7 in 10, 3.12% get out", s.words.includes("3.12%") && s.on[0] === 3, s.words);
    } },
    { post: "fde/appendix", steps: 7, story: [["the team", "8 days"], ["24 days", "for 3 customers"], ["24 days", "63 days"], ["9 customers", "72 days", "69 days"], ["15 customers", "120 days", "117 days", "6 do not fit"], ["6 would fit", "4 would not"], ["pays off at 9", "10 to 20", "Decagon"]] },
    { post: "fde/appendix", scene: "roads", steps: 4, has: [["24 days", "63 days", "loses 39", "customer 9"], ["saves 3"], ["loses 9.6", "customer 15"], ["saves 3"]], async own() {
      const set = async (name, value) => { await page.evaluate(([name, v]) => { const i = document.querySelector(`.is-checked [data-${name}]`); i.value = v; i.dispatchEvent(new Event("input", { bubbles: true })); }, [name, value]); await settled(); };
      await set("count", 12); let s = await state(); check("roads: 12 customers that all fit save 24 days", s.words.includes("saves 24") && s.on[0] === 1, s.words);
      await set("count", 4); s = await state(); check("roads: 4 customers lose 32 days", s.words.includes("loses 32") && s.on[0] === 0, s.words);
      await set("fit", 60); await set("count", 8); s = await state(); check("roads: 8 customers at 60% fit lose 26.4 days", s.words.includes("loses 26.4") && s.on[0] === 2, s.words);
    } },
  ];

  return { page, mark, SCENES, size, until, motion, shot, open, drawn, settled, next, state, pull };
};

const still = async ({ page, size, shot, open, drawn, settled, next, state }, { post, scene, steps, has, own }) => {
  const name = [post.replace("/", "-"), scene].filter(Boolean).join("-");  // a chapter lies in a folder, a capture does not
  await size(1470, 830);
  await open(post, scene);
  await drawn();
  for (const [w, h] of [[1470, 830], [1024, 700], [390, 664]]) {
    await size(w, h);
    const seen = [];
    for (let i = 0; i < steps; i++) {
      await settled();
      seen.push(await state());
      if (i === Math.min(4, steps - 2)) { await page.evaluate(() => document.querySelector(".is-checked").scrollIntoView()); await shot(`${name}-${w}`); }
      await next();  // the last one starts again
    }
    const at = `${name} ${w}px`;
    check(`${at}: one text a step`, seen.every((s, i) => s.on.length === 1 && s.on[0] === i && s.marked === i && !s.bar), seen.map((s) => [s.on, s.marked, s.bar]));
    check(`${at}: every step has its own picture`, new Set(seen.map((s) => s.picture)).size === steps, `${new Set(seen.map((s) => s.picture)).size} of ${steps}`);
    check(`${at}: the picture stays in place`, new Set(seen.map((s) => s.place)).size === 1, seen.map((s) => s.place));
    check(`${at}: drawing and text fit one screen`, seen.every((s) => s.drawing > 200 && s.foot <= h), seen.map((s) => [s.drawing, s.foot]));
    if (seen[0].labels) {
      const all = seen.flatMap((s) => s.labels), by = (key) => new Set(all.map((l) => l[key]).filter(Boolean)).size;
      check(`${at}: the labels share one style`, by("style") === 1 && by("small") <= 1, all.map((l) => [l.words, l.style, l.small]));
      // MiniCheck and the engines are names of their own.
      const capital = all.filter((l) => /^[A-Z][a-z]/.test(l.name) && !l.words.startsWith("MiniCheck") && post !== "inference-engines-talked-about");
      check(`${at}: the labels are written in lower case`, !capital.length, capital.map((l) => l.words));
      check(`${at}: no label lies on a model`, all.every((l) => l.covers < 0.05), all.filter((l) => l.covers >= 0.05).map((l) => [l.words, l.covers]));
    }
    check(`${at}: every word is in the site's fonts`, seen.every((s) => !s.own.length), seen.flatMap((s) => s.own));
    check(`${at}: nothing runs off the page or over other words`, seen.every((s) => s.wide <= 0 && !s.out.length && !s.over.length), seen.map((s) => [s.wide, s.out, s.over]));
    if (has && w === 1470) check(`${name}: every step says the post's numbers`, has.every((words, i) => words.every((x) => seen[i].words.includes(x))), seen.map((s) => s.words));
  }
  await size(1470, 830);
  await settled();  // the camera follows the new size with the next frame, and a tap is aimed through it
  await own();
};

const moving = async ({ page, until, open, drawn }, { post, scene }) => {
  await open(post, scene);
  await drawn();
  await page.evaluate(() => {
    window.__frames = new Set();
    // Formulas and pictures above may have arrived since the page opened and pushed it off the screen, where it rests.
    document.querySelector(".is-checked").scrollIntoView({ behavior: "instant" });
    // A tenth of the speed: a step takes less than a second, in which a busy machine may draw only two pictures.
    const now = performance.now.bind(performance), from = now(), frame = window.requestAnimationFrame.bind(window);
    performance.now = () => from + (now() - from) / 10;
    // A toy moves on its canvas, so its pictures are told apart by where its parts and their joints stand. Figures also
    // breathe while nothing happens: of them only the place counts.
    const toy = document.querySelector(".is-checked").toy, pose = (o) => [...o.position, ...o.rotation, ...o.scale, o.visible, o.count, o.instanceMatrix?.array.slice(0, 16 * o.count), ...(o.act ? [] : o.children.map(pose))].join(), parts = () => toy.world.scene.children.map(pose).join();
    window.requestAnimationFrame = (draw) => frame(() => { draw(performance.now()); window.__frames.add(parts()); });
    // On a slow machine a story may have reached this step by itself, and a click on the current step is a pause.
    document.querySelector(".is-checked").story?.seek(0);
    document.querySelector(".is-checked li:nth-child(2) button").click();
  });
  // A jump is one or two pictures at any speed.
  await until(() => window.__frames.size > 3, null, 180000);
  const frames = await page.evaluate(() => window.__frames.size);
  const plays = await page.evaluate(() => document.querySelector(".is-checked").dataset.state);
  check(`${post}: a chosen step plays on`, plays === "playing", plays);
  check(`${post}: a step plays`, frames > 3, `${frames} pictures${scene ? ` of ${scene}` : ""}, ${JSON.stringify(await page.evaluate(() => { const b = document.querySelector(".is-checked .toy").getBoundingClientRect(); return { top: Math.round(b.top), bottom: Math.round(b.bottom), screen: innerHeight }; }))}`);
  // Every triangle is drawn again for the shadow and the depth, so a phone feels a heavy part that is there a thousand times.
  const triangles = await page.evaluate(() => { let n = 0; document.querySelector(".is-checked").toy.world.scene.traverse((o) => { const g = o.isMesh && o.geometry; if (g?.attributes?.position) n += (g.index ?? g.attributes.position).count / 3 * (o.isInstancedMesh ? o.count : 1); }); return Math.round(n); });
  check(`${post}: light enough for a phone`, triangles < 500000, `${triangles} triangles`);
};

// A story plays by itself (javascripts/story.js): any moment can be asked for, so every quarter second is read.
const film = async ({ page, size, until, motion, shot, open, settled, pull }, { post, scene, steps, story, clear, boards, hand }) => {
  const name = scene ? `${post}-${scene}` : post, ready = () => until(() => document.querySelector(".is-checked").story), run = () => page.evaluate(() => document.querySelector(".is-checked").story.state());
  for (const [w, h] of [[1470, 830], [1024, 700], [390, 664]]) {
    await size(w, h); await open(post, scene); await ready(); await page.evaluate(() => document.fonts.ready); await settled();
    const at = `${name} ${w}px`, rest = await run();
    check(`${at}: less motion shows the end and plays nothing`, !rest.playing && rest.time > rest.length - 0.1, rest);
    await page.evaluate(([clear, boards]) => {
      const root = document.querySelector(".is-checked"), { story } = root, box = (e) => e.getBoundingClientRect(), faults = new Set(), ends = [], on = {};
      // A row with `clear` also keeps its labels off the edge, where the canvas fades out.
      const edge = clear ? 8 : -1;
      story.plain(true);
      window.__film = { faults, ends, on, read(t) {
        story.seek(t); const s = box(root.querySelector(".toy")), labels = [...root.querySelectorAll(".toy__notes > *")].filter((e) => e.textContent.trim()).map((e) => { const r = document.createRange(); r.selectNodeContents(e); return { words: e.textContent, b: r.getBoundingClientRect(), covers: window.__covered(root.querySelector(".toy canvas"), e) }; });
        for (const p of labels) {
          if (p.covers >= 0.05) (on[p.words] ??= []).push([+t.toFixed(2), p.covers]);
          if (p.b.left < s.left + edge || p.b.right > s.right - edge || p.b.top < s.top + Math.max(edge, 0) || p.b.bottom > s.bottom - Math.max(edge, 0)) faults.add(`off the picture: ${p.words}`);
          for (const q of labels) if (p !== q && Math.min(p.b.right, q.b.right) - Math.max(p.b.left, q.b.left) > 2 && Math.min(p.b.bottom, q.b.bottom) - Math.max(p.b.top, q.b.top) > 4) faults.add(`${p.words} / ${q.words} at ${t.toFixed(2)}`);
        }
        // Nor may the open step's text push a title of the list out below the picture.
        if (clear) for (const h of root.querySelectorAll(".scene__title")) if (box(h).bottom > s.bottom + 1) faults.add(`title below the picture: ${h.textContent}`);
        // A row with `clear` asks its picture what lies over a label or a card, which only the picture knows.
        if (clear && !boards) for (const fault of story.covered()) faults.add(`${fault} at ${t.toFixed(2)}`);
        return [root.querySelector("li.is-on").textContent, ...labels.map((p) => p.words)].join(" | ");
      } };
    }, [!!clear, !!boards]);
    // One call in the page may take 14 seconds, and a slow machine reads a few moments a second.
    for (let from = 0; from < rest.length; from += 2) await page.evaluate(([from, to]) => { for (let t = from; t < to; t += 0.25) window.__film.read(t); }, [from, Math.min(from + 2, rest.length)]);
    for (let i = 0; i < rest.starts.length; i++) await page.evaluate((t) => { window.__film.ends.push(window.__film.read(t)); }, (rest.starts[i + 1] ?? rest.length) - 0.05);
    const seen = await page.evaluate(() => {
      const root = document.querySelector(".is-checked"), box = (e) => e.getBoundingClientRect(), { faults, ends, on } = window.__film;
      root.story.plain(false); root.story.seek(root.story.state().time);
      const stage = box(root.querySelector(".toy")), text = box(root.querySelector(".scene__text"));
      return { faults: [...faults], ends, on: Object.entries(on).map(([words, at]) => [words, at.length, at[0][0], at.at(-1)[0], Math.max(...at.map((x) => x[1]))]), height: Math.round(Math.max(stage.bottom, text.bottom) - Math.min(stage.top, text.top)), wide: document.documentElement.scrollWidth - innerWidth, apart: text.left >= stage.right || text.bottom <= stage.top };
    });
    check(`${at}: no label overlaps another or leaves the picture${clear ? ", no title is pushed out, no card is covered or cut" : ""}`, !seen.faults.length, seen.faults);
    check(`${at}: no label lies on a model`, !seen.on.length, seen.on);
    check(`${at}: the drawing and its steps fit one screen`, seen.height > 200 && seen.height <= h - 48 && seen.wide <= 0, [seen.height, seen.wide]);
    check(`${at}: the text stands clear of the drawing`, seen.apart);
    check(`${at}: every step shows its own things`, seen.ends.length === steps && story.every((words, i) => words.every((x) => seen.ends[i].includes(x))), seen.ends);
    // Boards that stand in the world as things are no labels: the stage measures them (boards() in tools/figs/toys/src/stage.js), at the end of each step.
    if (boards) {
      const wrong = [];
      for (const [i, words] of boards.entries()) {
        const shown = await page.evaluate((t) => { const { story } = document.querySelector(".is-checked"); story.seek(t); return story.boards(); }, (rest.starts[i + 1] ?? rest.length) - 0.05);
        for (const word of words) {
          const o = shown.find((o) => o.words === word), say = (what) => wrong.push(`${word} ${what} at the end of step ${i + 1}`);
          if (!o) { say("is missing"); continue; }
          if (o.corners.flat().some((v) => v < 0.005 || v > 0.995)) say("is cut off");
          if (o.letters < 12) say(`has letters of ${o.letters.toFixed(1)} px`);
          if (o.hidden > 0.1) say(`is ${Math.round(o.hidden * 100)}% covered`);
        }
      }
      check(`${at}: the boards are in the picture, 12 px or more, and not covered`, !wrong.length, wrong);
    }
    await shot(`${name}-${w}`);
  }
  await size(1470, 830); await motion(""); await open(post, scene); await ready(); await page.evaluate(() => document.querySelector(".is-checked").story.plain(true));
  await until(() => document.querySelector(".is-checked").story.state().time > 0.5);
  check(`${name}: plays by itself in view`, (await run()).playing, await run());
  await page.click(".is-checked li:nth-child(2) button", { label: "choose the third step" }); const chosen = await run();
  check(`${name}: a chosen step starts and plays on`, chosen.step === 1 && chosen.playing, chosen);
  await page.click(".is-checked .toy", { label: "pause" }); await until(() => !document.querySelector(".is-checked").story.state().playing); const halt = (await run()).time; await settled(); const after = await run();
  check(`${name}: pause holds the picture`, !after.playing && after.time === halt, [halt, after.time]);
  await page.evaluate(() => document.querySelector(".is-checked li.is-on button").focus()); await page.keyboard.press("ArrowRight");
  check(`${name}: the arrow keys change the step`, (await run()).step === 2, await run());
  // What the reader sets off with the handle of the last step runs on after the hand lets go, and comes to rest by itself.
  if (hand) {
    await page.evaluate(() => { const { story } = document.querySelector(".is-checked"); story.plain(true); story.seek(story.state().length); }); await pull(...hand);
    const moves = (await run()).moves; await until(() => !document.querySelector(".is-checked").story.state().moves);
    check(`${name}: the handle sets off a run that ends by itself`, moves && !(await run()).moves, [moves, (await run()).moves]);
  }
};

const tabs = (await Promise.all([task.page("p1"), task.newPage(), task.newPage(), task.newPage()])).map(tab);
// ego-browser draws only the tab in front, and a picture that waits for a frame would wait for its turn.
await Promise.all(tabs.map((t) => t.page.cdp("Emulation.setFocusEmulationEnabled", { enabled: true })));
const { SCENES: all } = tabs[0], [, share, shares] = "__ONLY__".match(/^(\d+)\/(\d+)$/) ?? [];  // 2/3 is the second third of the pictures
const only = share ? [] : "__ONLY__".split(",").filter(Boolean), unknown = only.filter((o) => !all.some((s) => s.post === o));
if (unknown.length) throw new Error(`no picture for ${unknown}`);
// A story takes minutes on a slow machine, so the stories go first and every share gets as many of them.
const posts = all.map((s, i) => i).sort((a, b) => !all[a].story - !all[b].story).filter((i, n) => share ? n % shares === share - 1 : !only.length || only.includes(all[i].post));
const took = [], mine = posts.map((i) => all[i]);
await Promise.all(tabs.map(async (t) => {
  for (let i = posts.shift(); i !== undefined; i = posts.shift()) {
    const row = t.SCENES[i], from = Date.now();
    // Less motion shows the end picture of each step at once, so every step can be read without waiting.
    await t.motion("reduce");
    if (row.story) await film(t, row);
    else {
      await still(t, row);
      // With motion a step plays. A flat picture has none.
      if (!row.flat) { await t.motion(""); await moving(t, row); }
    }
    took.push([Math.round((Date.now() - from) / 1000), [row.post, row.scene].filter(Boolean).join("-")]);
  }
  // A toy goes on drawing, and would slow the tabs that still have posts to check.
  await t.page.goto("about:blank");
}));
console.log(`seconds for each picture: ${took.sort((a, b) => b[0] - a[0]).map((x) => x.join(" ")).join(", ")}`);
const { page, mark, until, shot, open, drawn, settled, next, state } = tabs[0];

const post = "notes-federated-learning-dp", scene = "fedavg";
await open(post, scene);
await drawn();
// Back to top shows after a scroll up, and it would lie on the picture.
const shows = () => { const c = document.querySelector(".md-top"); return !c.hidden && getComputedStyle(c).visibility === "visible"; };
const chip = async (y, want) => {
  await page.evaluate((y) => scrollTo({ top: y, behavior: "instant" }), y);
  await settled();  // the page notices a scroll when it draws, and a machine without a graphics card draws late
  await page.waitForFunction(`(${shows})() === ${want}`, null, { timeout: 5000 }).catch(() => {});
  return page.evaluate(shows);
};
await chip(7000, false);
// A page that is still settling can move by itself after the scroll, so a reader's second and third pull count too.
let below = false; const saw = () => page.evaluate(() => { const c = document.querySelector(".md-top"); return [scrollY, c.hidden, getComputedStyle(c).visibility, document.querySelector(".is-checked").className, document.hidden]; });
for (const y of [6600, 6200, 5800]) below ||= await chip(y, true);
const far = await saw(), near = await chip(300, false);
check("back to top shows in the text and leaves the picture free", below && !near, [below, near, ...far]);
await open(post, scene);
await drawn();
// The arrow keys belong to the picture only while the focus is in it.
await next();
const count = async () => (await state()).marked + 1;
await page.evaluate(() => document.querySelector(".is-checked .is-on button").focus());
await page.keyboard.press("ArrowRight");
const inside = await count();
await page.evaluate(() => document.activeElement.blur());
await page.keyboard.press("ArrowRight");
const outside = await count();
check("arrow keys work inside the picture only", inside === 3 && outside === 3, `${inside}, ${outside}`);

// Soft navigation: to the list and back through the card.
const at = (path) => until((path) => location.pathname === path && !document.body.classList.contains("pb-is-navigating"), path);
await page.evaluate(() => { window.__kept = true; document.querySelector(".pb-back--end").click(); });
await at("/blog/");
await page.evaluate((post) => document.querySelector(`a.pb-post-card[href$="${post}/"]`).click(), post);
await at(`/blog/${post}/`);
await mark(scene);
await drawn();
const again = await state();
check("soft navigation draws it again", again.marked === 0 && again.drawing > 200 && await page.evaluate(() => window.__kept), again.marked);

// Without JavaScript the texts are a plain list.
await page.cdp("Emulation.setScriptExecutionDisabled", { value: true });
try {
  for (const { post, scene, steps } of mine) {
    await open(post, scene);
    const p = await page.evaluate(() => {
      const root = document.querySelector(".is-checked"), h = (e) => e.getBoundingClientRect().height;
      return { texts: [...root.querySelectorAll("li")].filter((e) => h(e) > 20).length, stage: h(root.querySelector(".scene__stage")), buttons: root.querySelectorAll("li button").length };
    });
    check(`${post}, no script: ${steps} texts, no empty drawing`, p.texts === steps && !p.stage && !p.buttons, p);
  }
  await shot("scenes-no-script");
} finally { await page.cdp("Emulation.setScriptExecutionDisabled", { value: false }); }

await page.cdp("Emulation.clearDeviceMetricsOverride", {});
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
