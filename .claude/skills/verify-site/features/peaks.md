# Turning drawings of Yushan

The pencil drawing at the top of Home, Experiences, Patches, Blog and 404, and the night one on Home, turn
like a turntable, and a sideways drag (mouse or finger) turns them too. `docs/javascripts/peaks.js` draws the
real ground in WebGL 2 over the `<img>`, from `yushan-terrain.webp` and `yushan-slope.webp`
(`tools/figs/yushan/terrain.py`).

Run `drive.sh BASE scripts/peaks.mjs verification/runs/DATE-peaks`. `peaks.json` has `"pass": true`.

## The standard behind each behaviour

Change a behaviour here first: find what the reference does, then change the setting and its check together.

| Behaviour | Reference | Setting in peaks.js | Check in peaks.mjs |
|---|---|---|---|
| Turns one way at a steady 5.6 degrees a second | [model-viewer](https://github.com/google/model-viewer/blob/master/packages/model-viewer/src/features/staging.ts) `DEFAULT_ROTATION_SPEED` | `TURNTABLE` | turns at the standard speed |
| Rests 3 s after a drag, then goes on | model-viewer `AUTO_ROTATE_DELAY_DEFAULT` | `REST` | rests 3 s after a drag, then goes on |
| A button stops and starts it | [WCAG 2.2.2](https://www.w3.org/WAI/WCAG22/Understanding/pause-stop-hide.html) | `button()` | the button stops it, starts it again, is 44 px |
| Still with reduced motion until the reader presses play; follows the setting at once | [web.dev](https://web.dev/articles/prefers-reduced-motion) | `playing()` | stands still, starts when the setting goes off, stops when it goes on |
| Lost graphics memory: `preventDefault`, then rebuild in the same canvas | [three.js](https://github.com/mrdoob/three.js/blob/dev/src/renderers/WebGLRenderer.js), [MapLibre](https://github.com/maplibre/maplibre-gl-js/blob/main/src/ui/map.ts) | `webglcontextlost`, `webglcontextrestored` | goes on in the same canvas |
| A smaller picture on a device that cannot keep up | model-viewer `SCALE_STEPS` | `SIZES`, `pacer()` | four phones on a clock of our own |

One thing goes beyond the references: when the browser never gives the memory back, a new canvas takes over after
`RESCUE` ms, because Safari has had [releases that did not](https://bugs.webkit.org/show_bug.cgi?id=262628).

## Reading the state

- In a script: `(await import(<the peaks.js address the page loaded>)).states()` lists every drawing: state
  (`turning`, `resting`, `held`, `paused`, `away`, `lost`), angle, speed, frames drawn, times restored, width.
- On a phone, which has no console: open `/?peaks`, the same states stand over the drawing. When a phone
  misbehaves, read them before changing code.

## By eye

- Look at the screenshots, `turn-*.png` too: whole ridges, no smears, no holes, no white specks, the button on plain ground.
- A click opens nothing, links and titles stay above the drawing, a finger moving up or down scrolls the page.
- Forced colours or no WebGL 2: only the `<img>`, no button.
- `launch.sh` serves a copy of the build: start it again after every edit, or the old script is what gets checked.
- The check runs in Chromium. After a change here, open the site on a real iPhone as well, and once
  more after the phone was locked: Safari takes the graphics memory away then.
