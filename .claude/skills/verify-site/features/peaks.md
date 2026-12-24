# Turning drawings of Yushan

The pencil drawing at the top of Home, Experiences, Patches, Blog and 404, and the night one on Home, turn
like a turntable, and a sideways drag (mouse or finger) turns them too. `docs/javascripts/peaks.js` draws the
real ground in WebGL 2 over the `<img>`, from `yushan-terrain.webp` and `yushan-slope.webp`
(`tools/figs/yushan/terrain.py`).

Each check in `scripts/peaks.mjs` names the standard it holds and where peaks.js sets it. To change a behaviour, find out
what the reference does, then change the check and the setting together.

## Reading the state

- In a script: `(await import(<the peaks.js address the page loaded>)).states()` lists every drawing: state
  (`turning`, `resting`, `held`, `paused`, `away`, `lost`), angle, speed, frames drawn, times restored, width.
- On a phone, which has no console: open `/?peaks`, the same states stand over the drawing. When a phone
  misbehaves, read them before changing code.

## By eye

- Look at the screenshots, `turn-*.png` too: whole ridges, no smears, no holes, no white specks, the button on plain ground.
- A click opens nothing, links and titles stay above the drawing, a finger moving up or down scrolls the page.
- Forced colours or no WebGL 2: only the `<img>`, no button.
- The check runs in Chromium. After a change here, open the site on a real iPhone as well, and once
  more after the phone was locked: Safari takes the graphics memory away then.
