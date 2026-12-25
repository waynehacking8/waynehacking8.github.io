/* The opening picture of the prioritize chapter: what it costs to check 100 receipts, by people and by a model. One piece
   is a dollar. BILLS holds the three bills of the overview's yearly cost table divided by 10,000, with the pieces
   rounded. White: an audit that is needed. Gold: people's work. Grey: the model's fee. Rust: mistakes. */
import { story, track } from "/javascripts/story.js";
import { stage } from "/javascripts/toys.js";

const WHITE = "#fffdf5";
const SECONDS = [5.5, 7, 9, 9, 10.5, 8, 7.5, 8], STARTS = SECONDS.map((_, i) => SECONDS.slice(0, i).reduce((a, b) => a + b, 0)), [, FEE, WRONG, TODAY, FIRST, BETTER, PAID, EVEN] = STARTS;
const AUDITS = 10, BILLS = { today: { work: 20, wrong: 8 }, first: { work: 1, wrong: 33 }, better: { work: 0.3, wrong: 16 } }, BACK_IN = 20, SAVED = 8.13;
const LEFT = -2.1, RIGHT = 2.1, SIDE = 2.68, PITCH = 0.54, FRONT = 2.9, BACK = -3.1, COIN = 2.2, OUT = 0.4;

const VIEWS = {
  wide: [[50, LEFT, 0, -0.35, 8.6], [50, 0, 0, 0.1, 9.6], [50, 0, 0, 0.35, 11], [52, LEFT - 0.5, 0, -0.1, 12.6], [52, 0, 0, -0.1, 12.6], [52, 0, 0, -0.1, 12.6], [52, 0, 0, -0.1, 12.6], [52, 0, 0, -0.1, 12.6]],
  tall: [[54, LEFT, 0, -0.1, 7.8], [54, 0, 0, 0.1, 9.2], [54, 0, 0, 0.35, 10.4], [54, LEFT - 0.5, 0, 0, 12.4], [54, 0, 0, 0, 12.4], [54, 0, 0, 0, 12.4], [54, 0, 0, 0, 12.4], [54, 0, 0, 0, 12.4]],
};

export async function mount(root) {
  const toy = root.querySelector(".toy");
  const world = await stage(toy, () => ({ from: [0, 50], at: [LEFT, 0, 0], wide: 9 }),
    { cast: ["/assets/toys/savings.glb", "/assets/toys/routing-people.glb", "/assets/toys/rag-people.glb"], reach: 10 });
  await document.fonts.load("600 20px Mulish");
  const card = (words, w) => { const o = world.card(words, { w, d: 0.78, size: 0.42 }); o.paint({ tone: WHITE }); return o; };
  const receipts = [LEFT, RIGHT].map((x) => ({ x, card: card("a receipt", 2.5) })), kinds = [["good receipt", LEFT], ["bad receipt", RIGHT]].map(([words, x]) => ({ x, card: card(words, 3.05) }));
  const person = world.actor("accountant", [LEFT, 0, 0]), model = world.actor("judge", [RIGHT, 0, 0]), paid = world.actor("accountant", [RIGHT, 0, BACK]);
  const coins = Object.fromEntries(["audit", "labor", "model", "miss"].map((kind) => [kind, { all: [], used: 0 }]));

  const ramp = (t, from, long) => track(t, [[from, 0], [from + long, 1]]), during = (t, from, to, soft = OUT) => ramp(t, from, soft) * (1 - ramp(t, to - soft, soft));
  const size = (o, full, k, at) => { o.visible = k > 0.01; o.scale.setScalar(full * (0.7 + 0.3 * k)); if (at) o.position.set(...at); };
  /* `count` coins of one kind, five in a row, from place `base` on; the last one is still landing. */
  const lay = (kind, x, base, count, front = FRONT, way = -1) => {
    for (let i = 0; i < count; i++) {
      const k = Math.min(1, count - i), n = base + i;
      const c = coins[kind], o = c.all[c.used] ??= world.put(`coin-${kind}`, [0, 0, 0]); c.used++;
      o.visible = true; o.position.set(x + (n % 5 - 2) * PITCH, (1 - k) * 0.6, front + way * Math.floor(n / 5) * PITCH); o.scale.setScalar(COIN * (0.6 + 0.4 * k));
    }
  };

  function draw(t) {
    const tall = root.clientWidth <= 700, views = VIEWS[tall ? "tall" : "wide"];
    const [up, x, y, z, wide] = track(t, views.flatMap((v, i) => (i === 0 ? [[0, v]] : i === 1 || i === 4 ? [[STARTS[i], views[i - 1]], [STARTS[i] + 1, v]] : [[STARTS[i] + OUT, views[i - 1]], [STARTS[i] + OUT + 0.01, v]])));
    world.look({ from: [0, up], at: [x, y, z], wide: !tall && toy.clientWidth <= 700 ? wide * 1.08 : wide });

    const bills = t >= TODAY + OUT, alone = 1 - ramp(t, WRONG, OUT), here = ramp(t, TODAY + OUT, OUT);
    size(person, 2.3, bills ? here : alone * ramp(t, -1, 0.5), [LEFT, 0, bills ? BACK : -1.1]);
    size(model, 2.3, bills ? ramp(t, FIRST, OUT) : alone * ramp(t, FEE + 0.6, 0.5), [RIGHT - 0.75 * ramp(t, PAID, 0.6) * +bills, 0, bills ? BACK : -1.1]);
    size(paid, 2.3, ramp(t, PAID + 0.7, 0.5), [RIGHT + 0.75, 0, BACK]);
    const busy = [during(t, 0.6, FEE, 0.3), during(t, FEE + 1, WRONG, 0.3), 0];
    [person, model, paid].forEach((o, i) => { o.act("interact-right", busy[i]); o.act("idle", 1 - busy[i]); });
    receipts.forEach(({ x: at, card: o }, i) => { const k = ramp(t, i ? FEE + 0.8 : 0.2, 0.5) * alone; size(o, 1, k, [at, 0, 0.55]); });
    kinds.forEach(({ x: at, card: o }, i) => size(o, 1, during(t, WRONG + OUT, TODAY + OUT), [at, 0, -1.9]));

    Object.values(coins).forEach((c) => { c.used = 0; });
    const leave = 1 - ramp(t, TODAY, OUT);
    if (t > WRONG && leave > 0) { lay("miss", LEFT, 0, 2 * ramp(t, WRONG + 1.4, 0.6) * leave, -0.8, 1); lay("miss", RIGHT, 0, 30 * ramp(t, WRONG + 3.8, 2.2) * leave, -0.8, 1); }

    // Both bills start with the audits nobody can avoid; then who does the work; then the mistakes.
    const { today, first, better } = BILLS, change = ramp(t, BETTER + 0.5, 2.2);
    const count = (from, n, pace) => n * ramp(t, from, n / pace), old = { audit: count(TODAY + 1, AUDITS, 12), work: count(TODAY + 2.6, today.work, 12), wrong: count(TODAY + 5, today.wrong, 8) };
    const fresh = { audit: count(FIRST + 1, AUDITS, 12), work: ramp(t, FIRST + 2.6, 0.4) * (first.work + (better.work - first.work) * change), wrong: count(FIRST + 3.8, first.wrong, 11) + (better.wrong - first.wrong) * change };
    const people = BACK_IN * ramp(t, PAID + 1.4, 1.8) - SAVED * ramp(t, EVEN + 1.2, 2);
    lay("audit", LEFT, 0, old.audit); lay("labor", LEFT, 10, old.work); lay("miss", LEFT, 30, old.wrong);
    lay("audit", RIGHT, 0, fresh.audit); lay("model", RIGHT, 10, fresh.work); lay("miss", RIGHT, 11, fresh.wrong); lay("labor", RIGHT, 27, people);
    Object.values(coins).forEach((c) => c.all.forEach((o, i) => { o.visible = i < c.used; }));

    const say = (key, words, at, kind) => world.say(key, words, at, kind), on = (from, to) => t > from && t < to, two = (name, small) => `${name}<br><small>${small}</small>`;
    const row = (n) => FRONT - n * PITCH, sum = (b) => Math.round(b.audit + b.work + b.wrong);
    say("one", on(0.5, WRONG) ? "a person" : t > TODAY + 0.9 ? "people" : "", [LEFT, 2.15, (bills ? BACK : -1.1) - 0.4]);
    say("two", on(FEE + 1, WRONG) ? "a model" : t > FIRST + 0.6 && t < PAID ? (t > BETTER + 0.5 ? "better version" : "first version") : "", [RIGHT, 2.15, (bills ? BACK : -1.1) - 0.4]);
    say("both", t > PAID + 0.9 ? "model and people" : "", [RIGHT, 2.15, BACK - 0.4]);
    say("price1", on(1.6, WRONG) ? two("20 cents", "of work time") : "", [LEFT, 0, 1.35], "toy__below");
    say("price2", on(FEE + 2, WRONG) ? two("1 cent", "for the model") : "", [RIGHT, 0, 1.35], "toy__below");
    say("cost1", on(WRONG + 0.9, TODAY) ? two("flagged: $2", "an audit for nothing") : "", [LEFT, 0, -2.6]);
    say("cost2", on(WRONG + 4, TODAY) ? two("missed: $30", "paid out by mistake") : "", [RIGHT, 0, -2.6]);
    say("bill1", t > TODAY + 1.2 ? two(`$${sum(old)}`, "100 receipts") : "", [LEFT, 0, FRONT + 0.45], "toy__below");
    say("bill2", t > FIRST + 1.2 ? two(`$${Math.round(sum(fresh) + people)}`, "100 receipts") : "", [RIGHT, 0, FRONT + 0.45], "toy__below");
    say("audit1", t > TODAY + 1.8 ? two("audits", "$10") : "", [LEFT - SIDE, 0, row(0.5)]);
    say("work1", t > TODAY + 4 ? two("work", "$20") : "", [LEFT - SIDE, 0, row(3.5)]);
    say("wrong1", t > TODAY + 5.8 ? two("mistakes", "$8") : "", [LEFT - SIDE, 0, row(6.5)]);
    say("audit2", t > FIRST + 1.8 ? two("audits", "$10") : "", [RIGHT + SIDE, 0, row(0.5)]);
    say("wrong2", t > FIRST + 5 ? two("mistakes", `$${Math.round(fresh.wrong)}`) : "", [RIGHT + SIDE, 0, row(3.7)]);
    say("fee", t > FIRST + 3.2 ? two("fee", t > BETTER + 1.6 ? "30¢" : "$1") : "", [0.05, 0, row(2.2)]);
    say("work2", t > PAID + 2.4 ? two("work", `$${Math.round(people)}`) : "", [RIGHT + SIDE, 0, row(6.8)]);
  }
  let before = 0;
  story(root, world, SECONDS, (t) => { draw(t); const now = performance.now(), dt = Math.min(0.05, (now - before) / 1000); before = now; [person, model, paid].forEach((o) => o.live(dt)); });
}
