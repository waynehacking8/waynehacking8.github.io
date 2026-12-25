// Every figure drawn into a page (hooks/figures.py), at the page width and on a phone: no text leaves the
// drawing, meets other text or a dot, or has a line through it, the reader sees exactly one of the two drawings,
// and the figure sits on the page without a panel behind it.
const BASE = "__BASE__";
const page = task.page("p1");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const checks = [];
const check = (name, ok, saw) => checks.push({ name, ok: Boolean(ok), ...(ok ? {} : { saw }) });

const xml = await (await fetch(`${BASE}/sitemap.xml`)).text();
const paths = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => new URL(m[1]).pathname).filter((p) => /^\/blog\/./.test(p));
const withFigures = [];
for (const p of paths) if ((await (await fetch(BASE + p)).text()).includes('class="pb-fig ')) withFigures.push(p);
check("posts with drawn figures", withFigures.length > 0, withFigures);

for (const width of [1470, 390]) {
  await page.cdp("Emulation.setDeviceMetricsOverride", { width, height: 900, deviceScaleFactor: 1, mobile: width < 600 });
  for (const path of withFigures) {
    await page.goto(BASE + path, { timeout: 90000 });
    await page.evaluate(() => document.fonts.ready.then(() => 1));
    await wait(300);
    const saw = await page.evaluate(() => {
      const bad = [];
      for (const figure of document.querySelectorAll("figure:has(.pb-fig)")) {
        const shown = [...figure.querySelectorAll(".pb-fig")].filter((s) => s.getBoundingClientRect().width > 0);
        const name = (figure.querySelector("figcaption")?.textContent || "").slice(0, 12);
        const box = getComputedStyle(figure);
        if (box.backgroundColor !== "rgba(0, 0, 0, 0)" || box.borderTopWidth !== "0px") bad.push(`${name}: sits on a panel, not on the page`);
        if (shown.length !== 1) { bad.push(`${name}: ${shown.length} drawings shown`); continue; }
        const svg = shown[0], view = svg.viewBox.baseVal;
        const texts = [...svg.querySelectorAll("text")].map((t) => {
          const b = t.getBBox(), cut = b.height * 0.2;
          return { s: t.textContent, x1: b.x, x2: b.x + b.width, y1: b.y + cut, y2: b.y + b.height - cut };
        }).filter((t) => t.s);
        const inside = (t, x, y, m = 0) => x > t.x1 - m && x < t.x2 + m && y > t.y1 - m && y < t.y2 + m;
        texts.forEach((t, i) => {
          // An italic f hangs a little out of its line.
          if (t.x1 < -2.5 || t.x2 > view.width + 2.5 || t.y1 < 0 || t.y2 > view.height) bad.push(`${name}: "${t.s}" leaves the drawing`);
          for (const u of texts.slice(i + 1)) if (t.x1 < u.x2 - 1 && u.x1 < t.x2 - 1 && t.y1 < u.y2 - 1 && u.y1 < t.y2 - 1) bad.push(`${name}: "${t.s}" on "${u.s}"`);
          for (const c of svg.querySelectorAll("circle:not(.fig-run)")) {
            const cx = +c.getAttribute("cx"), cy = +c.getAttribute("cy"), r = +c.getAttribute("r");
            const dx = Math.max(t.x1 - cx, 0, cx - t.x2), dy = Math.max(t.y1 - cy, 0, cy - t.y2);
            if (Math.hypot(dx, dy) < r) { bad.push(`${name}: "${t.s}" on a dot`); break; }
          }
        });
        for (const l of svg.querySelectorAll('path[fill="none"]')) {
          if (+(l.getAttribute("stroke-width") || 1) > 3 || l.hasAttribute("transform")) continue;
          const n = l.getTotalLength();
          const hit = new Set();
          for (let at = 0; at <= n; at += 2) { const p = l.getPointAtLength(at); for (const t of texts) if (inside(t, p.x, p.y)) hit.add(t.s); }
          for (const s of hit) bad.push(`${name}: a line through "${s}"`);
        }
      }
      return bad;
    });
    check(`${width}px ${path}`, saw.length === 0, saw);
  }
}
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
