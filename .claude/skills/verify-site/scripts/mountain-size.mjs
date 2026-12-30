// The mountain is as large on About as on the other pages and its summit is not cut off, in every window a computer has.
// Run through drive.sh (it fills __BASE__). Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__";
const page = task.page("p1");
const checks = [];
// 1280x585 is a Windows laptop at 150% scaling, 1536x730 one at 125%; then the Mac, a full HD, a 1440p and a 4K screen.
for (const [width, height] of [[1024, 700], [1280, 585], [1536, 730], [1470, 830], [1920, 945], [2560, 1305], [3840, 2025]]) {
  await page.cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
  const seen = {};
  for (const path of ["/", "/experiences/", "/patches/", "/blog/", "/404.html"]) {
    await page.goto(`${BASE}${path}?nc=${Date.now()}`, { timeout: 90000 });
    seen[path] = await page.evaluate(async () => {
      await window.pbStyles;
      const drawings = [...document.querySelectorAll(":is(.pb-peak, .pb-night, .pb-open) > picture > img")];
      await Promise.all(drawings.map((img) => { img.loading = "eager"; return img.decode(); }));
      return drawings.map((img) => {
        const box = img.getBoundingClientRect(), scene = img.closest(".pb-peak, .pb-night, .pb-open").getBoundingClientRect();
        return { width: Math.round(box.width), above: Math.round(box.top - scene.top),
          cut: getComputedStyle(img).objectFit === "cover" ? Math.max(0, Math.round(box.width * img.naturalHeight / img.naturalWidth - box.height)) : 0 };
      });
    });
  }
  const all = Object.values(seen).flat(), widths = all.map((m) => m.width);
  checks.push({ name: `${width}x${height}: one size on every page`, ok: all.length === 6 && Math.max(...widths) - Math.min(...widths) <= 1, detail: JSON.stringify(seen) });
  checks.push({ name: `${width}x${height}: no summit cut off`, ok: all.every((m) => m.above >= 0 && !m.cut), detail: JSON.stringify(seen) });
}
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
