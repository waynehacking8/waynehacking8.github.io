---
covers:
  - docs/javascripts/pb-filter.js
  - overrides/main.html
  - docs/stylesheets/extra.css
checks:
  - .claude/skills/verify-site/scripts/article-toc.mjs
---

# Contents of a post

A post has no sidebar. A bar under its title stays at the top of the window while the reader scrolls.
It names the section on screen, its bottom rule fills with the reading progress, and a click folds
out the whole contents list. Reading never writes `#section` anchors into the URL.

## Sub-features

- `bar-follow` names the current h2 with its number; its entry has `a.pb-toc-active` and `aria-current="location"`.
- `bar-progress` runs `--read` from 0 to 1 between the top of the text and its end.
- `bar-contents` shows every heading at once; a link, a click outside or Escape closes it.
- `bar-no-hash` leaves the URL without `#anchor` while reading (`navigation.tracking` is off).
- `bar-pill` keeps "Back to top" whole: it stands below the bar at the bar's real height (`--pb-bar-height`), also when a
  browser's translation adds a line, and shows only while the bar is at the top of the window.
- `bar-soft-nav` works after a soft navigation from the blog index, and leaves no bar on other pages.

## How to get to it (user POV)

- Open a post directly, for example `/blog/inference-engines-talked-about/`, and scroll.
- Open the blog index `/blog/` and choose a post card; pb-filter.js swaps the page in place.
- Open a post on a phone.

## Checking it

Run `check.sh article-toc`. It reads the post at
1470x700, 1470x900, 390x844 and 1280x585 (a Windows laptop at 150% scaling), opens the contents of that post and of the longest one
(poteto-seven-layers), follows a contents link and goes through the blog index. At 390, 820, 1470 and 1920 px it scrolls
up past the bar and measures the pill against it, with one line and with two in the bar.
`article-toc.json` has `"pass": true`; look at `contents-desktop.png`, `contents-longest.png` and
`contents-phone.png`.

## Gotchas

- The list has two columns inside `.pb-bar__fold`, and only that box scrolls. A max-height on the columns
  themselves makes them run sideways in a short window; the `sideways` check covers it.
- A stuck bar reports the scroll position as its own `offsetTop`. Measure from the element above it,
  or the progress stays at 0; the `progress grows` checks failed on that bug.
- A title that starts with a digit keeps its own number, so the bar shows none beside it.
