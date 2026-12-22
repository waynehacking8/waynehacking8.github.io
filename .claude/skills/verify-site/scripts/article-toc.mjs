// Article table of contents: the desktop TOC stays inside the window while the sticky profile rail
// is pinned, keeps the current section's entry in view, and reading never writes #anchors into the
// URL. The profile above it is compact on posts only. Checked on a hard load and after soft navigation from the blog index; on a phone the TOC is
// the collapsible one above the post. Run through drive.sh (it fills __BASE__ and __OUT__).
// Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__";
const OUT = "__OUT__";
const POST = "/blog/inference-engines-talked-about/";

const task = await taskSpace("verify-site article toc");
const page = task.page("p1");
const checks = [];
const check = (name, ok, detail) => checks.push({ name, ok: !!ok, detail });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function scrollChecks(label) {
  for (const f of [0.3, 0.6, 0.9]) {
    const s = await page.evaluate(async (f) => {
      window.scrollTo(0, f * (document.documentElement.scrollHeight - innerHeight));
      await new Promise((r) => setTimeout(r, 600));
      const box = document.querySelector(".pb-sidebar-toc-slot .pb-article-toc--desktop");
      const side = document.querySelector(".pb-side").getBoundingClientRect();
      if (!box) return { missing: true };
      const b = box.getBoundingClientRect();
      const act = box.querySelector("a.pb-toc-active");
      const a = act && act.getBoundingClientRect();
      return {
        pinned: side.top >= 0, boxBottom: Math.round(b.bottom), vh: innerHeight,
        active: act ? act.textContent.trim().slice(0, 40) : null,
        activeInBox: a ? a.top >= b.top - 1 && a.bottom <= b.bottom + 1 : false,
        hash: location.hash,
      };
    }, f);
    if (s.missing) { check(`${label} desktop TOC present`, false, "no .pb-article-toc--desktop in the sidebar"); return; }
    if (s.pinned) check(`${label} TOC inside window at ${f}`, s.boxBottom <= s.vh + 1, `${s.boxBottom}/${s.vh}`);
    check(`${label} active entry visible at ${f}`, s.active && s.activeInBox, s.active);
    check(`${label} URL has no #anchor at ${f}`, s.hash === "", s.hash || "(none)");
  }
}

for (const height of [700, 900]) {
  await page.cdp("Emulation.setDeviceMetricsOverride", { width: 1470, height, deviceScaleFactor: 1, mobile: false });
  await page.goto(`${BASE}${POST}?nc=${Date.now()}`, { timeout: 30000 });
  await wait(1500);
  await scrollChecks(`hard load ${height}px`);
  if (height === 700) {
    await page.evaluate(() => window.scrollTo(0, 0.75 * (document.documentElement.scrollHeight - innerHeight)));
    await wait(700);
    await page.screenshot({ path: `${OUT}/toc-desktop-700.png` });
  }
}

// Soft navigation: open the post from its blog index card; pb-filter.js swaps .pb-main in place.
await page.cdp("Emulation.setDeviceMetricsOverride", { width: 1470, height: 700, deviceScaleFactor: 1, mobile: false });
await page.goto(`${BASE}/blog/?nc=${Date.now()}`, { timeout: 30000 });
await wait(1500);
const clicked = await page.evaluate((post) => {
  const card = document.querySelector(`a.pb-post-card[href$="${post.split("/").filter(Boolean).pop()}/"]`);
  if (!card) return false;
  card.click();
  return true;
}, POST);
check("blog index card for the post", clicked, POST);
await wait(2500);
const soft = await page.evaluate(() => ({
  path: location.pathname,
  navigating: document.body.classList.contains("pb-is-navigating"),
  current: document.querySelectorAll('.pb-sidebar-toc-slot [aria-current="location"]').length,
}));
check("soft navigation reached the post", soft.path.endsWith("/inference-engines-talked-about/") && !soft.navigating, soft.path);
check("soft navigation: one current TOC entry", soft.current === 1, String(soft.current));
await scrollChecks("soft nav 700px");

// The profile is compact on posts only; soft navigation keeps the sidebar, so the class must follow.
const compactOnPost = await page.evaluate(() => document.querySelector(".pb-side").classList.contains("pb-side--compact"));
check("soft nav: profile compact on the post", compactOnPost, String(compactOnPost));
await page.evaluate(() => [...document.querySelectorAll("a.pb-nav-link")].find((a) => a.textContent.trim() === "About").click());
await wait(2500);
const about = await page.evaluate(() => ({ path: location.pathname, compact: document.querySelector(".pb-side").classList.contains("pb-side--compact") }));
check("soft nav: profile full size again on About", about.path === "/" && !about.compact, JSON.stringify(about));

// Phone: the desktop TOC is hidden and the collapsible TOC sits above the post.
await page.cdp("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
await page.goto(`${BASE}${POST}?nc=${Date.now()}`, { timeout: 30000 });
await wait(1500);
const phone = await page.evaluate(() => {
  const vis = (el) => !!el && el.getBoundingClientRect().height > 0 && getComputedStyle(el).display !== "none";
  return {
    mobile: vis(document.querySelector(".pb-main .pb-article-toc--mobile")),
    desktop: vis(document.querySelector(".pb-sidebar-toc-slot .pb-article-toc--desktop")),
  };
});
check("phone: collapsible TOC shown", phone.mobile, JSON.stringify(phone));
check("phone: desktop TOC hidden", !phone.desktop, JSON.stringify(phone));
await page.screenshot({ path: `${OUT}/toc-phone.png` });

await page.cdp("Emulation.clearDeviceMetricsOverride", {});
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
await task.finish({ keep: [] });
