# Turning drawings of Yushan

The pencil drawing at the top of Home, Experiences, Patches, Blog and 404, and the night one on Home,
sway slowly from side to side, and a sideways drag (mouse or finger) turns them all the way round.
`docs/javascripts/peaks.js` draws the real ground in WebGL 2 over the `<img>`, from
`yushan-terrain.webp` and `yushan-slope.webp` (`tools/figs/yushan/terrain.py`).

Run `drive.sh BASE scripts/peaks.mjs verification/runs/DATE-peaks`. `peaks.json` has `"pass": true`.

- Look at the screenshots, `turn-*.png` too: whole ridges, no smears, no holes, no white specks.
- A click opens nothing, links and titles stay above the drawing, a finger moving up or down scrolls the page.
- Reduced motion: a slower sway, never none (Wayne wants it to move on every phone); no fade, no glide after a drag. Forced colours or no WebGL 2: only the `<img>`.
- Back in the tab, every drawing is made anew at the same angle. A device that cannot keep up gets a smaller picture.
- `launch.sh` serves a copy of the build: start it again after every edit, or the old script is what gets checked.
- The check runs in Chromium. After a change here, open the site on a real iPhone as well, and once
  more after the phone was locked: Safari takes the graphics memory away then.
- Bump `?v=` of peaks.js in pb-filter.js, and of pb-filter.js in mkdocs.yml, with every change.
- `/?peaks` prints the state of the loop over the drawing. On a phone that misbehaves, read it there before changing code.
