---
covers:
  - overrides/partials/peak.html
  - docs/javascripts/peaks.js
  - docs/assets/home/*
  - tools/figs/yushan/*
checks:
  - .claude/skills/verify-site/scripts/peaks.mjs
  - .claude/skills/verify-site/scripts/mountain-size.mjs
---

# Turning drawings of Yushan

The pencil drawing at the top of Home, Experiences, Patches, Blog and 404, and the night one on Home, turn
like a turntable, and a sideways drag (mouse or finger) turns them too. `docs/javascripts/peaks.js` draws the
real ground in WebGL 2 over the `<img>`, from `yushan-terrain.webp` and `yushan-slope.webp`
(`tools/figs/yushan/terrain.py`).

Each check in `scripts/peaks.mjs` names the standard it holds and where peaks.js sets it. To change a behaviour, find out
what the reference does, then change the check and the setting together.

One rule in extra.css sets the size for every page: 84% of the window, 62rem at most. `check.sh mountain-size` holds it from
1024 to 3840 px. A drawing that fills the window grows without end on a wide screen, and its summit is cut off.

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

## Making the drawings

`yushan/` makes the pictures of `docs/assets/home/`: Yushan from six sides, drawn from public elevation data. The shape of the mountain is measured; the fine gullies are simulated by `erode.py`. Needs `bpy`, `scipy` and `pillow` (Python 3.11 or newer), about a minute a render, one at a time. In an empty working directory:

```bash
Y=REPO/tools/figs/yushan
python $Y/dem.py && python $Y/erode.py
python $Y/terrain.py                                                   # the ground that docs/javascripts/peaks.js turns
python $Y/render.py southwest.png 225 7.5 3500 2000 16 1.35 64 -.2 0   # 225 is the side the viewer stands on, in degrees
python $Y/draw.py southwest.png southwest-drawn.png                    # add "night" for the dark band (north)
python $Y/export.py
```

Sides: west 270, north 0 (drawn twice: `north` with "night", `north-day` without), southwest 225, northeast 45, northwest 315. A page names its side in the front matter (`peak:`, `peak_from:`), and `overrides/partials/peak.html` places it.
