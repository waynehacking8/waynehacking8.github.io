// Readability audit for every page in the site's sitemap, at desktop and phone width.
// Run through check.sh or drive.sh (it fills __BASE__).
// Prints one JSON line: { pass, checks: [{ name, ok, detail }], accepted: { kind: count } }.
const BASE = "__BASE__";
const WIDTHS = [1470, 390];
// Findings that were looked at and stay. Everything else fails.
const ACCEPTED = {
  wallOfText: () => true,
  imageShrunk: () => true,
  codeScrolls: (path) => path.includes("pp-intro"),
  lineTooLong: (path, sample) => /CJK chars/.test(sample),
};
const sitemap = await (await fetch(`${BASE}/sitemap.xml?nc=${Date.now()}`)).text();
const paths = [...sitemap.matchAll(/<loc>https?:\/\/[^/]+(\/[^<]*)<\/loc>/g)].map((m) => m[1]);

const checks = [], accepted = {};
checks.push({ name: "the sitemap lists the pages", ok: paths.length > 10, detail: paths.length });
// Most of a visit is waiting for the page to settle, so two tabs for each width share the list.
const audit = async (page, width, left) => {
  await page.cdp("Emulation.setFocusEmulationEnabled", { enabled: true });  // or only the tab in front draws, and the contents bar stays empty
  await page.cdp("Emulation.setDeviceMetricsOverride", {
    width, height: 900, deviceScaleFactor: 1, mobile: width < 600,
  });
  for (let path; (path = left.shift());) {
    await page.goto(`${BASE}${path}?nc=${Date.now()}`, { timeout: 90000 });
    await new Promise((r) => setTimeout(r, 1500));
    const issues = await page.evaluate(async () => {
      const out = {};
      const add = (k, v) => { (out[k] ||= []).push(v); };
      const root = document.querySelector(".md-content") || document.body;
      const visible = (el) => {
        const r = el.getBoundingClientRect();
        const s = getComputedStyle(el);
        return r.width > 0 && r.height > 0 && s.visibility !== "hidden" && s.display !== "none";
      };
      const inCodeBlock = (el) => !!el.closest("pre, .highlight, svg, .mermaid");
      const snip = (t) => t.replace(/\s+/g, " ").trim().slice(0, 70);
      // Rendered line count of an element's text, from the line boxes of its text.
      const linesOf = (el) => {
        const range = document.createRange();
        range.selectNodeContents(el);
        const tops = [...range.getClientRects()].filter((x) => x.width > 1 && x.height > 4).map((x) => Math.round(x.bottom));
        return new Set(tops).size;
      };

      // 1. English words split across two lines (Concurrenc|y).
      // 2. Leaked Markdown syntax in rendered prose.
      const leak = /(\]\(https?:|\]\(\.{0,2}\/|\*\*\S|\S\*\*|(^|\s)__\w|```|\[\[|\]\]|!\[|^#{1,6}\s|^\s*[-*+]\s+\S.*\n\s*[-*+]\s|\|\s*-{3,})/;
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      for (let n; (n = walker.nextNode());) {
        const el = n.parentElement;
        if (!el || inCodeBlock(el) || !visible(el) || el.closest(".pb-sr")) continue;
        if (!el.closest("code") && leak.test(n.data)) add("leakedMarkdown", snip(n.data));
        const re = /[A-Za-z0-9][A-Za-z0-9_']*[A-Za-z0-9]/g;
        for (let m; (m = re.exec(n.data));) {
          const range = document.createRange();
          range.setStart(n, m.index);
          range.setEnd(n, m.index + m[0].length);
          const tops = new Set([...range.getClientRects()].filter((x) => x.width > 0).map((x) => Math.round(x.top)));
          if (tops.size > 1) {
            // A long identifier in inline code may wrap in prose on a phone; a word may not.
            const code = !!el.closest("code");
            if (!code || m[0].length < 20 || el.closest("td, th")) add(code ? "brokenCodeWord" : "brokenWord", m[0]);
          }
        }
      }

      // 3. Text smaller than 12px. 4. Contrast under 4.5:1 (WCAG AA body text).
      const lum = (c) => {
        const v = c.match(/[\d.]+/g).slice(0, 3).map(Number).map((x) => {
          x /= 255; return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
        });
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
      };
      const alpha = (c) => { const p = c.match(/[\d.]+/g); return p.length > 3 ? Number(p[3]) : 1; };
      const bgOf = (el) => {
        for (let e = el; e; e = e.parentElement) {
          const b = getComputedStyle(e).backgroundColor;
          if (alpha(b) > 0.5) return b;
        }
        return "rgb(255,255,255)";
      };
      const seen = new Set();
      for (const el of root.querySelectorAll("p, li, td, th, a, span, code, b, strong, em, h1, h2, h3, h4, h5, figcaption, summary, .admonition-title")) {
        if (inCodeBlock(el) || !visible(el)) continue;
        const own = [...el.childNodes].some((c) => c.nodeType === 3 && c.data.trim());
        if (!own) continue;
        const s = getComputedStyle(el);
        const fs = parseFloat(s.fontSize);
        if (fs > 0 && fs < 12) add("smallText", `${fs}px ${snip(el.textContent)}`);
        if (alpha(s.color) > 0.5) {
          const a = lum(s.color), b = lum(bgOf(el));
          const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
          const key = `${s.color}|${bgOf(el)}`;
          if (ratio < 4.5 && !seen.has(key)) { seen.add(key); add("lowContrast", `${ratio.toFixed(2)} ${snip(el.textContent)}`); }
        }
      }

      // 5. Line too long to read, 6. line-height too tight, 7. wall of text.
      for (const el of root.querySelectorAll("article p, article li")) {
        // The paragraphs in a list item are measured themselves, and a closed step of a picture hides its own.
        if (el.closest("td, th, nav, .pb-post-card") || (el.tagName === "LI" && el.querySelector("p")) || el.querySelector("img, pre, table") || !visible(el)) continue;
        const s = getComputedStyle(el);
        const fs = parseFloat(s.fontSize);
        const lh = parseFloat(s.lineHeight) || fs * 1.2;
        const text = el.textContent.trim();
        if (!text) continue;
        const lines = linesOf(el);
        if (lines < 2) continue;
        // Display text (24 px and up, or in the font of the headings) needs less.
        if (lh / fs < (fs >= 24 || s.fontFamily.includes("Marcellus") ? 1.2 : 1.4) && Number(s.fontWeight) < 600) add("tightLineHeight", `${(lh / fs).toFixed(2)} ${snip(text)}`);
        const latin = (text.match(/[\x20-\x7e]/g) || []).length / text.length > 0.8;
        const perLine = text.length / lines;
        if (latin && perLine > 95) add("lineTooLong", `${Math.round(perLine)} chars/line ${snip(text)}`);
        if (!latin && perLine > 50) add("lineTooLong", `${Math.round(perLine)} CJK chars/line ${snip(text)}`);
        if (el.tagName === "P" && lines > 14) add("wallOfText", `${lines} lines ${snip(text)}`);
      }

      // 8. Table cells so narrow that text stacks a few characters per line.
      // 9. Content spilling out of a cell. 10. Table needs sideways scrolling.
      for (const td of root.querySelectorAll("td, th")) {
        // On a phone a data-pb-stack table hides its header row (each cell carries its label).
        if (!visible(td) || (td.closest("thead") && td.closest("table[data-pb-stack]") && window.innerWidth <= 640)) continue;
        const fs = parseFloat(getComputedStyle(td).fontSize);
        const inner = td.clientWidth - parseFloat(getComputedStyle(td).paddingLeft) - parseFloat(getComputedStyle(td).paddingRight);
        if (inner / fs < 5 && td.textContent.trim().length > 12) add("narrowCell", `${(inner / fs).toFixed(1)}em ${snip(td.textContent)}`);
        if (td.scrollWidth > td.clientWidth + 2) add("cellOverflow", snip(td.textContent));
      }
      for (const t of root.querySelectorAll("table")) {
        const wrap = t.closest(".md-typeset__scrollwrap") || t.parentElement;
        if (t.getBoundingClientRect().width > wrap.getBoundingClientRect().width + 2) add("tableScrolls", snip(t.querySelector("th, td")?.textContent || ""));
      }

      // 11. Code block needs sideways scrolling (expected on a phone; flagged on desktop).
      if (window.innerWidth > 900) {
        for (const pre of root.querySelectorAll("pre > code")) {
          if (pre.scrollWidth > pre.clientWidth + 2) {
            const longest = Math.max(...pre.textContent.split("\n").map((l) => l.length));
            add("codeScrolls", `${longest} cols ${snip(pre.textContent)}`);
          }
        }
      }

      // 12. Broken image (lazy images are fetched, not trusted to have loaded),
      // 13. text-bearing figure shrunk so far its text cannot be read in place.
      const asked = [];  // all at once: one after the other, a long post on a busy computer takes over 15 s
      for (const img of root.querySelectorAll("img")) {
        const src = img.currentSrc || img.src;
        if (!img.complete || img.naturalWidth === 0) {
          const copy = new Image();  // another host answers no HEAD from a script
          if (new URL(src).origin !== location.origin) copy.src = src;
          asked.push((copy.src ? copy.decode().then(() => true) : fetch(src, { method: "HEAD" }).then((r) => r.ok)).catch(() => false).then((ok) => { if (!ok) add("brokenImage", img.getAttribute("src")); }));
          continue;
        }
        if (!visible(img) || img.closest(".pb-post-card, .md-sidebar, header") || /\.svg(\?|$)/.test(src)) continue;
        const shown = img.getBoundingClientRect().width;
        const full = +img.getAttribute("width") || img.naturalWidth;  // with a srcset, naturalWidth is the width it is shown at
        if (full > 300 && shown / full < 0.3) add("imageShrunk", `${Math.round(shown)}/${full}px ${img.getAttribute("src")}`);
      }
      await Promise.all(asked);
      // 12b. Cover stretched past its own pixels, on the screens people have: 2x on a desktop, 3x on a phone.
      // 12c. The copy the browser took is too small for this screen: the sizes in hooks/pictures.py are wrong.
      for (const img of root.querySelectorAll("img[srcset]")) {
        if (!visible(img) || !img.complete || !img.naturalWidth) continue;
        const copy = new Image(); copy.src = img.currentSrc;
        await copy.decode().catch(() => {});
        const box = img.getBoundingClientRect(), fit = getComputedStyle(img).objectFit === "contain" ? Math.min : Math.max;
        const stretch = fit(box.width / copy.naturalWidth, box.height / copy.naturalHeight) * devicePixelRatio;
        if (stretch > 1.05 && copy.naturalWidth < +img.getAttribute("width")) add("copyTooSmall", `${stretch.toFixed(2)}x of ${img.currentSrc}`);
      }
      for (const img of document.querySelectorAll('img[src*="/assets/blog/"]')) {
        if (!img.closest("a") || img.closest("figure") || !visible(img) || /\.svg(\?|$)/.test(img.src)) continue;
        const real = new Image();
        real.src = img.srcset ? img.src : img.currentSrc || img.src;
        await real.decode().catch(() => {});
        if (!real.naturalWidth) continue;  // reported as brokenImage
        const box = img.getBoundingClientRect(), fit = getComputedStyle(img).objectFit === "contain" ? Math.min : Math.max;
        const stretch = fit(box.width / real.naturalWidth, box.height / real.naturalHeight) * (window.innerWidth > 900 ? 2 : 3);
        if (stretch > 1.25) add("coverBlurry", `${stretch.toFixed(2)}x of ${real.naturalWidth}px ${img.getAttribute("src")}`);
      }

      // 14. Heading level skipped.
      let last = 1;
      for (const h of root.querySelectorAll("article h1, article h2, article h3, article h4, article h5")) {
        const lvl = Number(h.tagName[1]);
        if (lvl > last + 1) add("headingSkip", `h${last}->h${lvl} ${snip(h.textContent)}`);
        last = lvl;
      }

      // 16. Table cell content not vertically centred against its row.
      for (const td of root.querySelectorAll("td")) {
        if (visible(td) && getComputedStyle(td).display === "table-cell" && getComputedStyle(td).verticalAlign !== "middle") { add("cellNotCentred", snip(td.textContent)); break; }
      }
      return out;
    });
    // 17. The contents bar of a post leaves the top of the window, or names no section, while the page scrolls.
    // 18. A section anchor lands in the URL while reading (navigation.tracking).
    // 19. The unfolded contents run below the window, or need their own scrollbar on a desktop.
    const toc = await page.evaluate(async () => {
      const bar = document.querySelector(".pb-bar");
      if (!bar) return {};
      const out = {};
      const add = (k, v) => { (out[k] ||= []).push(v); };
      for (const f of [0.3, 0.6, 0.9]) {
        window.scrollTo({ top: f * (document.documentElement.scrollHeight - innerHeight), behavior: "instant" });
        await new Promise((r) => setTimeout(r, 200));
        const top = bar.getBoundingClientRect().top;
        const passed = bar.previousElementSibling.getBoundingClientRect().bottom < 0;
        if (passed && Math.abs(top) > 1) add("barNotAtTop", `${Math.round(top)} at ${f}`);
        if (passed && bar.scrollWidth > innerWidth + 1) add("barTooWide", `${bar.scrollWidth}>${innerWidth}`);
        if (location.hash) add("hashTracking", location.hash);
      }
      const box = bar.querySelector("details"), list = box.querySelector(".pb-bar__fold");
      // A busy computer draws the bar late, so wait for it instead of a fixed time.
      const nameless = () => !bar.querySelector(".pb-bar__n").textContent && bar.querySelector(".pb-bar__t").textContent === "Contents";
      for (let i = 0; i < 100 && nameless(); i++) await new Promise((r) => setTimeout(r, 100));
      if (nameless()) add("barNamesNothing", "at 0.9");
      box.open = true;
      const b = list.getBoundingClientRect();
      if (b.bottom > innerHeight + 1) add("tocBelowWindow", `${Math.round(b.bottom)}>${innerHeight}`);
      if (list.scrollWidth > list.clientWidth + 1) add("tocSideways", `${list.scrollWidth}>${list.clientWidth}`);
      if (innerWidth > 1000 && list.scrollHeight > list.clientHeight + 1) add("tocScrolls", `${list.scrollHeight - list.clientHeight}px`);
      box.open = false;
      window.scrollTo({ top: 0, behavior: "instant" });
      return out;
    });
    for (const [k, v] of Object.entries(toc)) (issues[k] ||= []).push(...v);
    for (const [kind, samples] of Object.entries(issues)) {
      const wrong = samples.filter((sample) => !ACCEPTED[kind]?.(path, sample));
      accepted[kind] = (accepted[kind] || 0) + samples.length - wrong.length;
      if (wrong.length) checks.push({ name: `${width}px ${path} ${kind}`, ok: false, detail: wrong });
    }
  }
  await page.cdp("Emulation.clearDeviceMetricsOverride", {});
};
const lists = WIDTHS.flatMap((width) => { const left = [...paths]; return [[width, left], [width, left]]; });
await Promise.all(lists.map(async ([width, left], i) => audit(i ? await task.newPage() : task.page("p1"), width, left)));
console.log(JSON.stringify({ pass: checks.every((c) => c.ok), checks, accepted }));
