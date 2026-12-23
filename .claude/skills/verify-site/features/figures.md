# Drawn figures

Our own figures (`tools/figs/`, SVG) stand in the page itself. `hooks/figures.py` replaces each
`<img src=".../fig_x.svg">` with two drawings, a wide one and one drawn for a phone, and the CSS shows
the one that fits the window.

## Sub-features

- `figure-one` shows exactly one of the two drawings at any width.
- `figure-text` keeps every word inside the drawing, off other words, off dots and clear of lines.
- `figure-label` gives a screen reader the post's alt text as `aria-label`.
- `figure-motion` runs small dots along the main path, and holds still under `prefers-reduced-motion`.

## How to get to it (user POV)

- Open `/blog/fde/0-foundations/`, `/blog/agent-harness-boundaries/` or `/blog/agentic-kv-cache-on-ssd/`
  and scroll to a figure.
- Open the same post on a phone.

## Driving it with ego-browser

Run `drive.sh BASE scripts/figures.mjs verification/runs/DATE-figures`. It finds every post that has a
drawn figure through the sitemap and measures each figure at 1470 and 390 px. `figures.json` has
`"pass": true`; a failed check names the figure and the words. It measures boxes, not looks: after a
change to a drawing, look at screenshots of it at both widths.

## Gotchas

- The check measures the page's own typeface, so an SVG opened alone in a viewer looks different.
- `tests/test_figures.py` fails when a drawing and its script differ: rerun the script, never edit the SVG.
