---
covers:
  - docs/assets/toys/*
  - docs/javascripts/toys.js
  - tools/figs/toys/*
  - tools/figs/toys/src/*
checks:
  - .claude/skills/verify-site/scripts/scenes.mjs
---

# The stage and the models of the opening pictures

An opening picture is a small 3D stage. The models come from professional kits, Blender gives them soft edges and the
site's colors, and Three.js lights and draws them. A scene places the parts and moves them; it draws no shape itself.

| Kit | Where | License |
|---|---|---|
| Factory Kit | <https://kenney.nl/assets/factory-kit> | CC0 |
| Mini Characters | <https://kenney.nl/assets/mini-characters> | CC0 |
| City Kit Suburban | <https://kenney.nl/assets/city-kit-suburban> | CC0 |
| City Kit Roads | <https://kenney.nl/assets/city-kit-roads> | CC0 |

CC0 asks for no credit. The caption of each picture names Kenney all the same.

## The parts

- `tools/figs/toys/casts` has one line for each GLB: its name, its color strip, its kit, and its parts with recolored faces and kept movements.
- `strip.py` writes the site's colors as the strip the kits read, `cast.py` joins the parts of one line in Blender.
- `src/stage.js` is the engine: camera, light, shadows, and what is under the finger. It is built into `docs/javascripts/toys.js`.
- `build.sh WORK [NAME ...]` runs all of it. Never edit `toys.js` or a GLB by hand.

WORK is a folder outside the repo:

1. `three/`: a copy of `package.json` from `tools/figs/toys/`, then `npm install` there.
2. `bake/v`: a Python environment with `bpy` and `pillow`.
3. `kits/factory` and `kits/people`: the GLB files of the two kits with their `Textures` folder.

## Making a new one

1. Pick the parts in the kits and add a line to `casts`; build that name.
2. Write `scene-NAME.js` on `stage()`, with the full path of every GLB in `cast`, so a search finds what uses it.
3. Look at every step enlarged, at rest and in motion, at 1470 and 390 px: edges, shadows, joints, faces.

## Gotchas

- A label names a part in one to three words, `world.label(words, at)`. It stands still in clear space over the part, or under it,
  and never follows it or changes: numbers go into the `dl` below the canvas, which never changes its height. All labels share
  one style (`.toy__labels`, `--pb-label` in `extra.css`), the names on the climb too. The scenes check holds place, style and clear ground.
- Words in and beside a picture take their font, size and color from `extra.css`: Marcellus for titles and big numbers, Mulish
  for the rest. The scenes check fails on any other font.
- `NAME-middle` tiles of a belt get no bevel where they meet, or a joint shows.
- Faces look towards the reader: a block in a hand must not hide one.
- A dragged part moves by as much as the finger does. Setting it to the finger makes it jump.
- A device that cannot keep up gets fewer pixels, then a coarser contact shadow; the scene itself never changes.
- Run one Blender render at a time on this Mac.
