---
covers:
  - overrides/partials/climb.html
  - docs/javascripts/climb.js
  - docs/assets/climb/*
  - tools/figs/climb/*
checks:
  - .claude/skills/verify-site/scripts/climb.mjs
---

# The climb that opens the FDE textbook

`/blog/forward-deployed-engineering/` (front matter `hero: climb`) opens with a drawn mountain that
fills the first screen. Scrolling walks the route past six flags, one per chapter, and ends on the
whole map. `overrides/partials/climb.html` holds the content, `docs/javascripts/climb.js` the scene,
`tools/figs/climb/bake.mjs` makes the height map, the shading and the route. The hiker is "Adventurer" by Quaternius
(CC0, <https://poly.pizza/m/5EGWBMpuXq>): `walker.py` renders his poses in Blender and `walker_sheet.py` joins them into
`docs/assets/climb/walker.webp`. The head of each script has its command.

## Sub-features

- `climb-scroll` shows one line of text per chapter, tied to the scroll position.
- `climb-controls` are auto-play and pause (mouse, Enter and Space), skip to the text, and seven step buttons.
- `climb-flags` open their chapter from the whole map.
- `climb-plain` shows a still and a list of chapter links with less motion, without JavaScript or without WebGL2.

## Checking it

Run `check.sh climb`. `climb.json` has `"pass": true`.
Look at `climb-less-motion.png` and `climb-no-script.png`, and at captures of the scene itself at
1470 and 390 px: the script checks states and boxes, not looks.

## Gotchas

- Walker and flags have `opacity: 0` in the CSS until the first drawn frame places them; without it they
  flash at the top left on load.
- A line that is off keeps its last inline opacity; only `.is-on` says whether it shows.
- After a change to the scene, capture the whole map again for `docs/assets/climb/still.webp`
  (window 1200x876) and `still.phone.webp` (390x700, rows 62 to 402), at 2x or 3x, with the page parts and browser extensions hidden, and match its paper to the page (#faf1dc).
