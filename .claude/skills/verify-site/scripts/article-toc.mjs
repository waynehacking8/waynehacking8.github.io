// Contents of a post: a bar at the top of the window names the section being read, fills with the
// reading progress and folds out the whole contents list. Checked on a hard load, after soft
// navigation from the blog index, and on a phone. Run through drive.sh (it fills __BASE__ and __OUT__).
// Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__";
const OUT = "__OUT__";
const POST = "/blog/inference-engines-talked-about/";
const LONGEST = "/blog/poteto-seven-layers/";

const page = task.page("p1");
const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const size = (width, height) => page.cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
const at = (path) => page.waitForFunction((path) => location.pathname === path && !document.body.classList.contains("pb-is-navigating"), path, { timeout: 20000 }).catch(() => {});
const open = async (path) => { await page.goto(`${BASE}${path}?nc=${Date.now()}`, { timeout: 90000 }); await wait(500); };

async function reading(label) {
  let before = -1;
  for (const f of [0.3, 0.6, 0.9]) {
    const s = await page.evaluate(async (f) => {
      scrollTo({ top: f * (document.documentElement.scrollHeight - innerHeight), behavior: "instant" });
      // the bar updates in the next frame, and the browser draws none while another tab covers this one
      const framed = await Promise.race([
        new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => r(true)))),
        new Promise((r) => setTimeout(r, 30000, false)),
      ]);
      await new Promise((r) => setTimeout(r, 150));
      const bar = document.querySelector(".pb-bar");
      if (!bar) return { missing: true };
      const b = bar.getBoundingClientRect(), line = b.height + 0.3 * innerHeight;
      // what a reader would call the current section: the last h2 above the reading line
      const h2 = [...document.querySelectorAll(".pb-main--post h2[id]")].filter((h) => h.getBoundingClientRect().top <= line).pop();
      const text = (e) => e ? e.firstChild.textContent.trim() : "";
      return {
        framed: framed ? "drawn" : `no frame in 30 s, ${document.visibilityState}`,
        top: Math.round(b.top), title: bar.querySelector(".pb-bar__t").textContent.trim(), want: text(h2),
        read: parseFloat(getComputedStyle(bar).getPropertyValue("--read")),
        current: bar.querySelectorAll('[aria-current="location"]').length, hash: location.hash,
      };
    }, f);
    if (s.missing) { check(`${label} bar present`, false, "no .pb-bar"); return; }
    check(`${label} the window draws at ${f}`, s.framed === "drawn", s.framed);
    check(`${label} bar stays at the top at ${f}`, s.top === 0, String(s.top));
    check(`${label} bar names the section at ${f}`, s.title && s.title.startsWith(s.want), `${s.title} / ${s.want}`);
    check(`${label} one current entry at ${f}`, s.current === 1, String(s.current));
    check(`${label} progress grows at ${f}`, s.read > before, String(s.read));
    check(`${label} URL has no #anchor at ${f}`, s.hash === "", s.hash || "(none)");
    before = s.read;
  }
}

async function contents(label, shot) {
  await page.click(".pb-bar__box > summary", { label: "open the contents" });
  await wait(400);
  const s = await page.evaluate(() => {
    const ol = document.querySelector(".pb-bar__fold"), b = ol.getBoundingClientRect();
    return { open: ol.closest("details").open, bottom: Math.round(b.bottom), right: Math.round(b.right), left: Math.round(b.left), vh: innerHeight, vw: innerWidth, hidden: ol.scrollHeight - ol.clientHeight, sideways: ol.scrollWidth - ol.clientWidth };
  });
  check(`${label} contents open inside the window`, s.open && s.bottom <= s.vh && s.left >= 0 && s.right <= s.vw && s.sideways <= 1, JSON.stringify(s));
  await page.screenshot({ path: `${OUT}/${shot}.png` });
  return s;
}

for (const height of [700, 900]) {
  await size(1470, height);
  await open(POST);
  await reading(`hard load ${height}px`);
}
const whole = await contents("desktop", "contents-desktop");
check("desktop contents need no scrollbar", whole.hidden <= 1, `${whole.hidden}px hidden`);
await page.keyboard.press("Escape");
await wait(200);
check("Escape closes the contents", await page.evaluate(() => !document.querySelector(".pb-bar__box").open), "");
await page.click(".pb-bar__box > summary", { label: "open the contents" });
await wait(300);
const jump = await page.evaluate(async () => {
  const link = document.querySelectorAll(".pb-bar__fold > ol > li > a")[2];
  link.click();
  await new Promise((r) => setTimeout(r, 900));
  const h = document.getElementById(decodeURIComponent(link.hash.slice(1))).getBoundingClientRect();
  return { top: Math.round(h.top), bar: document.querySelector(".pb-bar").offsetHeight, open: document.querySelector(".pb-bar__box").open };
});
check("a contents link lands under the bar and closes the list", !jump.open && jump.top >= jump.bar && jump.top < jump.bar + 200, JSON.stringify(jump));

await size(1470, 900);
await open(LONGEST);
await page.evaluate(() => scrollTo({ top: 2000, behavior: "instant" }));
await wait(500);
const longest = await contents("longest post", "contents-longest");
check("longest contents need no scrollbar", longest.hidden <= 1, `${longest.hidden}px hidden`);

// Soft navigation: open the post from its blog index card; pb-filter.js swaps .pb-main in place.
await size(1470, 700);
await open("/blog/");
const clicked = await page.evaluate((post) => {
  const card = document.querySelector(`a.pb-post-card[href$="${post.split("/").filter(Boolean).pop()}/"]`);
  if (!card) return false;
  window.__kept = true;
  card.click();
  return true;
}, POST);
check("blog index card for the post", clicked, POST);
await at(POST);
const soft = await page.evaluate(() => ({ path: location.pathname, busy: document.body.classList.contains("pb-is-navigating"), kept: !!window.__kept }));
check("soft navigation reached the post", soft.path.endsWith(POST) && !soft.busy && soft.kept, JSON.stringify(soft));
await reading("soft nav 700px");
await page.evaluate(() => { scrollTo({ top: 0, behavior: "instant" }); [...document.querySelectorAll("a.pb-nav-link")].find((a) => a.textContent.trim() === "About").click(); });
await at("/");
const about = await page.evaluate(() => ({ path: location.pathname, bars: document.querySelectorAll(".pb-bar").length, mountain: (document.querySelector(".pb-peak img")?.getBoundingClientRect().height || 0) > 200 }));
check("soft nav: About has its mountain and no bar", about.path === "/" && !about.bars && about.mountain, JSON.stringify(about));
for (const [name, path] of [["Experiences", "/experiences/"], ["Patches", "/patches/"], ["Blog", "/blog/"], ["About", "/"]]) {
  await page.evaluate((n) => { scrollTo({ top: 1e6, behavior: "instant" }); [...document.querySelectorAll(".pb-foot a")].find((a) => a.textContent.trim() === n).click(); }, name);
  await at(path);
  const foot = await page.evaluate(() => ({ path: location.pathname, kept: !!window.__kept, y: Math.round(scrollY), nav: document.querySelector(".pb-nav-link.active")?.textContent.trim(), feet: document.querySelectorAll(".pb-foot").length }));
  check(`footer: ${name} opens softly, from the top`, foot.path === path && foot.kept && foot.y === 0 && foot.nav === name && foot.feet === 1, JSON.stringify(foot));
}

// 1080p at 150% scaling on Windows leaves a window this short.
await size(1280, 585);
await open(POST);
await reading("short window");
await contents("short window", "contents-short");

await size(390, 844);
await open(POST);
await reading("phone");
await contents("phone", "contents-phone");

await page.cdp("Emulation.clearDeviceMetricsOverride", {});
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
