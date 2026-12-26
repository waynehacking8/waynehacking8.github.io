// The style rules a page carries (hooks/styles.py) draw it as the full stylesheets do, so nothing moves when those take over.
// Run through drive.sh (it fills __BASE__). Prints one JSON line: { pass, checks: [{ name, ok, detail }] }.
const BASE = "__BASE__";
const SIZES = [[390, 844], [1440, 900]];
const page = task.page("p1");
const checks = [];
const map = await (await fetch(`${BASE}/sitemap.xml`)).text();
const paths = [...map.matchAll(/<loc>([^<]+)/g)].map((m) => new URL(m[1]).pathname);
for (const path of paths) {
  const wrong = [];
  for (const [width, height] of SIZES) {
    await page.cdp("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 600 });
    if (width === SIZES[0][0]) await page.goto(BASE + path, { timeout: 60000 });
    wrong.push(...(await page.evaluate(async () => {
      const drawn = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const frame = async () => { await drawn(); await document.fonts.ready; await drawn(); };  // a sheet switched on by hand asks for its fonts anew
      const links = [...document.querySelectorAll("link[data-late]")];
      if (!links.length) return ["the page carries no rules of its own"];
      await window.pbStyles;
      const text = await (await fetch(location.href, { cache: "reload" })).text();
      const first = document.createElement("style"), calm = document.createElement("style");
      first.textContent = new DOMParser().parseFromString(text, "text/html").getElementById("pb-first").textContent;
      // What the drawing scripts add (a canvas, its notes, .is-hot on a number) waits for the full styles, so it is no part of the first view.
      calm.textContent = "*, *::before, *::after { animation: none !important; transition: none !important } canvas, .toy__notes, .pb-turn { display: none !important }";
      document.head.append(calm);
      document.querySelectorAll("svg").forEach((svg) => svg.pauseAnimations?.());
      const all = [...document.querySelectorAll("body, body *")].filter((e) => !e.closest("mjx-container, .is-hot"));
      const LOOK = ["display", "position", "color", "backgroundColor", "backgroundImage", "maskImage", "font", "letterSpacing", "opacity", "transform", "border", "boxShadow", "content"];
      // A drawing that runs marks and unmarks words between two looks.
      const hot = new Set(), mark = () => document.querySelectorAll(".is-hot, .is-hot *").forEach((e) => hot.add(e));
      const see = () => mark() || all.map((e) => {
        const box = e.getBoundingClientRect();
        const looks = [null, "::before", "::after"].map((part) => {
          const style = getComputedStyle(e, part);
          return part && style.content === "none" ? "" : LOOK.map((name) => `${name}: ${style[name]}`).join("; ");
        });
        return e.checkVisibility() ? [...looks, `box: ${[box.x, box.y, box.width, box.height].map(Math.round)}`] : [];
      });
      await frame();
      const full = see();
      links[0].before(first);
      links.forEach((link) => { link.disabled = true; });
      await frame();
      const early = see();
      links.forEach((link) => { link.disabled = false; });
      first.remove();
      await frame();
      const again = see();
      calm.remove();
      return all.flatMap((e, i) => {
        if (hot.has(e)) return [];
        if (full[i].join() !== again[i].join() || full[i].join() === early[i].join()) return [];
        const a = full[i].join("; ").split("; "), b = early[i].join("; ").split("; "), at = a.findIndex((s, k) => s !== b[k]);
        return [`${innerWidth} px, ${e.localName}.${e.getAttribute("class") || ""}: ${a[at]} against ${b[at]}`];
      });
    })));
  }
  checks.push({ name: `${path} looks the same before and after the full styles`, ok: !wrong.length, detail: `${wrong.length} parts differ. ${wrong.slice(0, 5).join(" | ")}` });
}
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks }));
