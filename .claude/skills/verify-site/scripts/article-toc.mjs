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

// The pill that goes back to the top is over the page: the bar, which is above it, must never cross it.
async function pill(label, shot) {
  const s = await page.evaluate(async () => {
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    const bar = document.querySelector(".pb-bar"), top = document.querySelector(".md-top");
    const go = async (y) => { scrollTo({ top: y, behavior: "instant" }); await wait(150); };
    const shown = () => !top.hidden && getComputedStyle(top).visibility === "visible";
    const look = () => {
      const p = top.getBoundingClientRect(), b = bar.getBoundingClientRect();
      return { shown: shown(), bar: Math.round(b.height), gap: Math.round(p.top - b.bottom) };
    };
    const stuck = bar.getBoundingClientRect().top + scrollY;
    await go(stuck + 1500);
    // up through the place where the bar lets go of the top of the window
    const crossed = [];
    for (let y = stuck + 200; y > stuck - 120; y -= 15) {
      await go(y);
      const p = top.getBoundingClientRect(), b = bar.getBoundingClientRect();
      if (shown() && b.top < p.bottom && b.bottom > p.top) crossed.push([Math.round(b.bottom), Math.round(p.top)]);
    }
    await go(stuck + 1500);
    await go(stuck + 1100);
    await wait(300);
    const one = look();
    // a browser's translation adds a line to the name of the section
    const line = document.createElement("span");
    line.style.display = "block";
    line.textContent = "\u9996\u5148\u6392\u9664\u5176\u4ed6\u53ef\u80fd\u7684\u65b9\u6848";
    // The taller bar moves the page down a line, which hides the pill until the next scroll up. That scroll may pass a
    // heading, where the bar writes the new name over the added line: add it again.
    for (let n = 0; n < 5 && !line.isConnected; n++) {
      bar.querySelector(".pb-bar__t").append(line);
      await wait(300);
      await go(scrollY - 40);
      await wait(300);
    }
    return { crossed, one, two: look() };
  });
  check(`${label} the bar never crosses the pill`, !s.crossed.length, JSON.stringify(s.crossed.slice(0, 4)));
  check(`${label} the added line makes the bar taller`, s.two.bar > s.one.bar, `${s.one.bar} to ${s.two.bar}px`);
  for (const [lines, at] of [["one line", s.one], ["two lines", s.two]]) check(`${label} the pill stands under a bar of ${lines}`, at.shown && at.gap >= 8, JSON.stringify(at));
  // ego's first screenshot after the page has moved can time out; the second one draws
  const picture = { path: `${OUT}/${shot}.png` };
  await page.screenshot(picture).catch(() => page.screenshot(picture));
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

for (const [label, width, height] of [["phone", 390, 844], ["tablet", 820, 1180], ["desktop", 1470, 830], ["wide", 1920, 1000]]) {
  await size(width, height);
  for (const path of ["/blog/fde/1-prioritize/", LONGEST]) {
    await open(path);
    await pill(`${label} ${path.split("/").filter(Boolean).pop()}`, `pill-${label}-${path.split("/").filter(Boolean).pop()}`);
  }
}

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
