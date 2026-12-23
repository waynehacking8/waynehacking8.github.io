# Moving drawings of Yushan

The pencil drawing at the top of Home, Experiences, Patches, Blog and 404, and the night one on Home,
sway slowly from side to side; near ridges shift more than far ones. The pointer and the scroll
position add to it. `docs/javascripts/peaks.js` draws it in WebGL over the `<img>`, from
`yushan-SIDE.depth.webp` and `yushan-SIDE.behind.webp` (`tools/figs/yushan/export.py`).

Run `drive.sh BASE scripts/peaks.mjs verification/runs/DATE-peaks`. `peaks.json` has `"pass": true`.

- Look at the screenshots: a ridge edge has one clean outline, no teeth, no white specks.
- A click on a drawing does nothing: it is scenery, so the enlarge box of article figures stays shut.
- Reduced motion, forced colours or no WebGL: only the `<img>`.
- Bump `?v=` of peaks.js in pb-filter.js, and of pb-filter.js in mkdocs.yml, with every change.
