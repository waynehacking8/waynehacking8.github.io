# Readability across all pages

Every page in the sitemap reads well at desktop and phone width: no word split across lines, no leaked
Markdown, no tiny or low-contrast text, no sideways scroll, tables that fit, and on posts a table of
contents that stays in the window without writing anchors into the URL.

## Sub-features

- `read-text` checks split words, leaked Markdown, text under 12 px and contrast under 4.5:1.
- `read-layout` checks sideways scrolling, skipped heading levels, table cells and shrunk images.
- `read-covers` checks `coverBlurry`: no cover on a card is stretched past its own pixels on a 2x desktop or a 3x phone.
- `read-toc` checks `tocBelowWindow`, `tocActiveHidden` and `hashTracking` on posts.

## How to get to it (user POV)

- Open any page of the site at 1470 px or 390 px wide and read it.

## Driving it with ego-browser

Run `check.sh readability`. It visits every sitemap page twice and takes about a minute. Findings that were looked at and
stay are in `ACCEPTED` in the script; every other one is fixed.
