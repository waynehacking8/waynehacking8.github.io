// Blog index topic filter: a topic button hides the cards without that tag and writes ?tag= into the
// URL; a second press restores every card. A link with ?tag= opens already filtered.
// Run through drive.sh (it fills __BASE__ and __OUT__). Prints one JSON line: { pass, checks }.
const BASE = "__BASE__";
const OUT = "__OUT__";
const TAG = "Serving";

const task = await taskSpace("verify-site blog filter");
const page = task.page("p1");
const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const state = () => page.evaluate((tag) => {
  const cards = [...document.querySelectorAll("a.pb-post-card")];
  const shown = cards.filter((c) => !c.classList.contains("pb-hidden"));
  const btn = document.querySelector(`.pb-filters button[data-tag="${tag}"]`);
  return {
    total: cards.length, shown: shown.length,
    shownWithoutTag: shown.filter((c) => !c.getAttribute("data-tags").split(",").includes(tag)).length,
    pressed: btn && btn.getAttribute("aria-pressed"), search: location.search,
  };
}, TAG);

await page.cdp("Emulation.setDeviceMetricsOverride", { width: 1470, height: 900, deviceScaleFactor: 1, mobile: false });
await page.goto(`${BASE}/blog/?nc=${Date.now()}`, { timeout: 30000 });
await wait(1500);
const before = await state();
check("all cards shown before filtering", before.total > 0 && before.shown === before.total, `${before.shown}/${before.total}`);

await page.evaluate((tag) => document.querySelector(`.pb-filters button[data-tag="${tag}"]`).click(), TAG);
await wait(500);
const on = await state();
check(`only ${TAG} cards shown`, on.shown > 0 && on.shown < on.total && on.shownWithoutTag === 0, `${on.shown}/${on.total}`);
check("button reports pressed", on.pressed === "true", on.pressed);
check("URL records the tag", on.search.includes(`tag=${TAG}`), on.search);
await page.screenshot({ path: `${OUT}/blog-filter-on.png` });

await page.evaluate((tag) => document.querySelector(`.pb-filters button[data-tag="${tag}"]`).click(), TAG);
await wait(500);
const off = await state();
check("second press restores every card", off.shown === off.total, `${off.shown}/${off.total}`);
check("URL tag removed", !off.search.includes("tag="), off.search || "(none)");

await page.goto(`${BASE}/blog/?tag=${TAG}&nc=${Date.now()}`, { timeout: 30000 });
await wait(1500);
const link = await state();
check("?tag= link opens filtered", link.shown === on.shown && link.shownWithoutTag === 0, `${link.shown}/${link.total}`);

await page.cdp("Emulation.clearDeviceMetricsOverride", {});
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
await task.finish({ keep: [] });
