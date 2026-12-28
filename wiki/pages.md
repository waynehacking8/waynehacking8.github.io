---
covers:
  - overrides/main.html
  - overrides/404.html
  - overrides/partials/pb-nav.html
  - overrides/partials/footer.html
  - overrides/partials/integrations/analytics/google.html
  - docs/index.md
  - docs/experiences.md
  - docs/gb10-personal-agent-privacy.md
  - docs/stylesheets/extra.css
  - docs/javascripts/pb-filter.js
  - docs/javascripts/mathjax.js
  - docs/assets/fonts/*
  - docs/assets/logos/*
  - docs/assets/profile.jpg
  - hooks/pictures.py
  - hooks/styles.py
  - tools/fonts/*
checks:
  - .claude/skills/verify-site/scripts/readers.mjs
  - .claude/skills/verify-site/scripts/readability.mjs
  - .claude/skills/verify-site/scripts/page-change.mjs
  - tests/test_css_units.py
  - tests/test_load_event.py
  - tests/test_observers.py
  - tests/test_pictures.py
  - tests/test_styles.py
  - .claude/skills/verify-site/scripts/speed.mjs
  - .claude/skills/verify-site/scripts/first-styles.mjs
---

# What every page shares

Name and nav on top, one large title with no text under it, one picture (Yushan, a side per page, [peaks](peaks.md);
on a post a [scene](scenes.md)), `.pb-split` sections with the heading left, a dark footer. A post has "All posts" above
its title, a bar with its [contents](article-toc.md) and a 33rem text column that figures and tables step out of.
`pb-filter.js` holds the behaviour: soft navigation, the bar, the blog filter, phone tables, starting the scenes.

A link inside the site swaps `.pb-main` without a reload. The router sets the address before it puts the new content in,
because WebKit asks for a picture the moment it enters the page and resolves a relative `src` or `srcset` against the
address of that moment. `page-change.mjs` clicks through the pages at both widths and wants every picture to arrive.

## Fast

`check.sh speed` opens the pages as a phone on a slow line with an empty cache and clicks a link, and holds each to a limit.

- A click draws a page that is there already: the router fetches the pages behind the links on screen, one at a time, and
  a link that is pointed at or touched at once, with its opening picture. Not on a 2G line or with data saving on.
  Speculation rules would do the same in Chrome only: WebKit switched its prefetch off in April 2026 (bug 312221).
- A post names one full-size picture. `hooks/pictures.py` makes the WebP copies, and `sizes` there says how wide each place
  shows a picture: a change of a card or column width in extra.css changes it too. The enlarged view opens the full file.
- A page carries the style rules it needs (`hooks/styles.py`), so its first view waits for no stylesheet; the full ones load
  after the page and take over at once. A drawing script waits for them (`drawer` in pb-filter.js). `check.sh first-styles`
  holds that every page looks the same before and after.
- The fonts are our own files (Mulish and Marcellus, the Latin part of Google Fonts' files, SIL OFL: `tools/fonts/OFL-mulish.txt`,
  `tools/fonts/OFL-marcellus.txt`), and nothing on the way to the first paint comes from another host.
- No search plugin: its index was 300 KB on every page and the site has no search box.
- What comes after the page waits for `window.pbStyles`, never for the `load` event (`hooks/styles.py`,
  `tests/test_load_event.py`).
- Google's analytics script loads after the page (`overrides/partials/integrations/analytics/google.html`).
- The two maps of the mountain load after the page, since its drawing is there already.

## Every kind of reader

`check.sh readers` opens every page of the sitemap and the 404 page as a computer, a phone, a phone with less motion and
a computer without JavaScript. It knows no feature by name, so a new page or feature is covered the day it is added.
It fails on a script error, a file that did not load or that a script asked for in vain, a missing title or nav, content cut off at the right edge, a formula
wider than its column, a scene that did not start and a button too small for a finger.

`.md-container` clips, so content that is too wide is cut off and the page never scrolls sideways: a check on
`documentElement.scrollWidth` sees nothing.

## Readable

`check.sh readability` visits every page at both widths: split words, leaked Markdown, text under 12 px, contrast under
4.5:1, skipped heading levels, table cells, shrunk images, blurred covers, the contents bar. Findings that were looked at
and stay are in `ACCEPTED` in the script. A new kind of defect becomes a check there. After a change, also look at each table, figure and box at phone width.

- The first screen of a post holds title, summary, picture and its buttons at 1470x830 and 1024x700: from 1024px on, title and
  summary stand beside each other in the columns of the picture.
- Phone tables: `labelTables` in pb-filter.js puts the column header into each cell and marks tables that are heavy with
  text, too wide or squeeze a cell under 5em `data-pb-stack`; under 40em those show one card per row, headed by its first cell.
  The copy is plain text, so headers are written in words (`test_post_tables`).
- Windows has 17px scrollbars and short windows: 1280x585 is a laptop at 150% scaling.

## The look

- Marcellus for titles and the name, Mulish for text, title digits from "PB Digits" (those of Marcellus read as letters).
  Rejected: Source Serif, EB Garamond.
- Paper #faf1dc, never white, under pictures too (`tools/figs/paper.py`). The link colour is the only accent.
- Type size, white space and 1px rules carry the hierarchy. Cards, card grids, side bars, pills, coloured tags, glass,
  hover lift and "X · Y" titles read as an AI template: none of them. No date under a post title.
- Rejected, never redo: a one-page home, a preview of the PR wall, a large text statement, server room pictures, a
  before and after animation of patches.
- After a CSS change run `~/.claude/skills/impeccable/scripts/impeccable detect --json docs/stylesheets/extra.css`. Its one
  known hit is `.pb-group`.

## The Chinese name

邱偉誠 is set in Bakudai Bold (SIL OFL, `tools/fonts/OFL.txt`; <https://github.com/max32002/bakudaifont>, `tw/Bakudai-Bold.ttf`),
cut down to the three glyphs and inlined in extra.css as "PB Name CJK", so no request can drop it. Another character needs
a new cut and a new `unicode-range`:

```sh
python -m fontTools.subset Bakudai-Bold.ttf --text='邱偉誠' --flavor=woff2 --layout-features='' --no-hinting \
  --desubroutinize --output-file=tools/fonts/name-cjk.woff2
```

Look at the glyphs when swapping the face: some fonts lack 偉 and 誠, and some draw the Simplified forms at those code
points.

## Formulas

MathJax 4 loads from jsDelivr, only on pages with a formula, with an SRI hash in overrides/main.html. A new version needs
the hash of the file in the npm tarball. `docs/javascripts/mathjax.js` sets the letters (Fira Math, beside Mulish; words in a
formula take the font of the text) and breaks a formula that is wider than its column into lines. `readers.mjs` fails on a
formula that still does not fit, on a phone too. A relation that a sentence with numbers can say is written as the sentence.
