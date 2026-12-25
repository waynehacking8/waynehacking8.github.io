---
covers:
  - docs/assets/toys/*
  - docs/javascripts/toys.js
  - tools/figs/toys/*
  - tools/figs/toys/src/*
checks:
  - tests/test_pace.py
  - .claude/skills/verify-site/scripts/scenes.mjs
---

# The stage and the models of the opening pictures

An opening picture is a small 3D stage. The models come from professional kits, Blender gives them soft edges and the
site's colors, and Three.js lights and draws them. Where no kit has the object, a Python file models it in Blender. A scene
places the parts and moves them; it draws no shape itself.

| Kit | Where | License |
|---|---|---|
| Factory Kit | <https://kenney.nl/assets/factory-kit> | CC0 |
| Mini Characters | <https://kenney.nl/assets/mini-characters> | CC0 |
| Car Kit | <https://kenney.nl/assets/car-kit> | CC0 |
| Train Kit | <https://kenney.nl/assets/train-kit> | CC0 |
| City Kit Suburban | <https://kenney.nl/assets/city-kit-suburban> | CC0 |
| City Kit Roads | <https://kenney.nl/assets/city-kit-roads> | CC0 |
| Furniture Kit | <https://kenney.nl/assets/furniture-kit> | CC0 |
| Minigolf Kit | <https://kenney.nl/assets/minigolf-kit> | CC0 |
| Castle Kit | <https://kenney.nl/assets/castle-kit> | CC0 |

CC0 asks for no credit. The caption of each picture names Kenney all the same.

## The parts

- `tools/figs/toys/casts` has one line for each GLB: its name, its color strip, its kit, and its parts with recolored faces and kept movements.
- `strip.py` writes the site's colors as the strip the kits read, `cast.py` joins the parts of one line in Blender.
- `shapes.py` is for own models: turned, carved and bent parts with soft edges, saved as one GLB with one small colour texture.
  A set of own models is one file on it, such as `railway.py` for `railway.glb`, `stand.py` for `stand.glb`, `kitchen.py` for `kitchen.glb` or `printshop.py` for `printshop.glb`. In Blender z is up, on the stage y is.
- `whale.py` draws `whale.png`, the picture of the card stand in `scene-cuda.js`: one pixel is one seat.
- `src/stage.js` is the engine: camera, light, shadows, labels, and what is under the finger. It is built into `docs/javascripts/toys.js`.
- `world.many` draws only a part that is one mesh: a part that is a group gives an empty picture and no error.
- `build.sh WORK [NAME ...]` runs all of it. Never edit `toys.js` or a GLB by hand.

WORK is a folder outside the repo:

1. `three/`: a copy of `package.json` from `tools/figs/toys/`, then `npm install` there.
2. `bake/v`: a Python environment with `bpy` and `pillow`.
3. `kits/factory`, `kits/people`, `kits/train`, `kits/suburb`, `kits/cars`, `kits/streets`, `kits/minigolf` and `kits/castle`: the
   GLB files of each kit with its `Textures` folder.
4. `kits/furniture`: the Furniture Kit has no color strip, so put its GLB files in `kits/furniture-raw` and run
   `tools/figs/toys/furniture.py`, which says how, to write them here with one.

## Making a new one

1. Pick the parts in the kits and add a line to `casts`, or model them in `NAME.py` on `shapes.py`; build that name.
2. Write `scene-NAME.js` on `stage()`, with the full path of every GLB in `cast`, so a search finds what uses it.
3. Look at every step enlarged, at rest and in motion, at 1470 and 390 px: edges, shadows, joints, faces, labels.

## Gotchas

- `world.card(words, { w, who, size })` is a flat part with words on it (`size` 0.33 is read on a phone in a wide view), `paint()` colours it, and it throws when the words do not fit.
- `world.look({ from, at, wide })` moves the camera. Without it the camera stays at the `view` given to `stage`.
- `stage(…, { sun, on, reach })` is for a world higher or deeper than a table: where the light stands, the point it looks at, and how
  far around that point shadows fall. `outdoors` gives a sky, haze and no paper floor; its ground is a part of the scene, and its
  `div` has the class `toy--outdoors`.
- `world.say(key, words, at, kind)` names a part, in the pattern of the KV cache picture: a name of one to three words, in lower
  case, in clear space over the part, `<small>` with its number under the name, `toy__late` or `toy__hot` (rust) for what goes wrong, and the
  handle's own value under the handle. Only that one moves, with the finger. A result goes into the `dl` below the canvas.
- All labels, the names on the climb too, share `--pb-label` and `--pb-label-small` in `extra.css`. A scene sets no font, size
  or color of its own. The scenes check holds the style, the fonts and clear ground under every label.
- `NAME-middle` tiles of a belt get no bevel where they meet, or a joint shows.
- Faces look towards the reader: a block in a hand must not hide one.
- A dragged part moves by as much as the finger does. Setting it to the finger makes it jump.
- One animated character to a GLB: two in one file clash over the names of their bones, and their movements break.
- A device that cannot keep up gets fewer pixels, then coarser shadows, and gets them back after a calm while (`src/pace.js`, `tests/test_pace.py`); the scene itself never changes. A scene draws under
  500,000 triangles (checked): a part that is there a thousand times takes `~SHARE` in `casts`.
- Run one Blender render at a time on this Mac.
