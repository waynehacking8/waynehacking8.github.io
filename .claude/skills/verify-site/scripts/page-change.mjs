// Every picture arrives whichever page the reader comes from: a click on a link, back and forward swap the content without a reload.
// WebKit asks for a picture the moment it enters the page, Chromium a little later, so only WebKit shows an address that is still the old page's.
// Run through drive.sh (it fills __BASE__). Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__";
const page = task.page("p1");
const checks = [];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
for (const [w, h] of [[1470, 830], [390, 664]]) {
  await page.cdp("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: w < 600 });
  await page.goto(`${BASE}/blog/?nc=${Date.now()}`, { timeout: 90000 });
  await page.evaluate(() => { document.documentElement.dataset.kept = "1"; });
  const trail = [];
  for (const [step, to] of [["click", "/"], ["click", "/experiences/"], ["click", "/patches/"], ["click", "/"], ["click", "/blog/"], ["back", "/"], ["back", "/patches/"], ["forward", "/"]]) {
    await page.evaluate(({ step, to }) => {
      if (step !== "click") history[step]();
      else [...document.querySelectorAll("a[href]")].find((a) => a.pathname === to && a.origin === location.origin && a.checkVisibility()).click();
    }, { step, to });
    await wait(200);
    for (let i = 0; i < 60 && await page.evaluate((to) => location.pathname !== to || document.body.classList.contains("pb-is-navigating"), to); i++) await wait(100);
    trail.push({ step, to, ...await page.evaluate(async () => {
      const images = [...document.querySelectorAll(".pb-main img")];
      images.forEach((img) => { img.loading = "eager"; });
      for (let i = 0; i < 80 && images.some((img) => !img.complete); i++) await new Promise((r) => setTimeout(r, 100));
      return { at: location.pathname, soft: document.documentElement.dataset.kept === "1", images: images.length,
        broken: images.filter((img) => !img.naturalWidth).map((img) => img.currentSrc || img.src) };
    }) });
  }
  checks.push({ name: `${w}px every picture arrives after each page change`, ok: trail.every((s) => s.at === s.to && s.soft && s.images && !s.broken.length), detail: JSON.stringify(trail) });
}
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
