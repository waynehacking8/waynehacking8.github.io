# Blog figures

Our own figures are SVGs in one style, on the site's paper: words beside dots and rings, thin lines, no boxes. Each script draws the figures of one folder and lists them in `FIGURES`:

| Script | Figures of |
| --- | --- |
| `fde.py` | `blog/fde/` |
| `agent_runtime.py` | `blog/agent-harness-boundaries.md` |
| `agentic_kv.py` | `blog/agentic-kv-cache-on-ssd.md` |
| `mflashkv.py` | `blog/mflashkv-ssd-sparse-kv.md` |
| `vault_posts.py` | the posts copied from vault notes |

Run a script (`python3 tools/figs/fde.py`, stdlib only) and it writes `fig_x.svg` (920 units wide) and `fig_x.phone.svg` (350 units, drawn again for the narrow column) into `docs/assets/blog/`. `paperfig.py` holds the style: colours, type sizes, the kinds of node, bands, arrows, the running dots.

A node's mark says who acts: a rust dot is a model, a brown dot is code, a hollow ring is something outside the system, a hollow rust ring is what is kept or decides. A red dashed line is untrusted input, a rollback or something lost.

To add or change a figure:

1. Edit the draw function and run the script. `f.phone` tells which of the two drawings is asked for.
2. Name it in the post as `<img src="/assets/blog/FOLDER/fig_x.svg" alt="what it shows">` inside a `<figure>`. `hooks/figures.py` puts both drawings into the page and the CSS shows the one that fits.
3. Build, then run the figures check of `.claude/skills/verify-site/features/figures.md` and look at both widths. `tests/test_figures.py` fails when a drawing is not what its script draws.

A figure that a vault note embeds (`fig_*`) and each mermaid chart of a note get their drawing from `vault_posts.py`; the note keeps its own PNG or chart.

## The mountain drawings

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

## Pictures from elsewhere

`crop_paper_figs.py` writes the paper figures under `docs/assets/blog/mflashkv/` (Figures 1, 2, 5, 6, 7, 8, 9, 10, 11, 12 and 13 of the MFlashKV paper, captions cropped off); run `tools/paper.py` afterwards to tint them. Rerunning it rewrites the older crops with byte differences from the PyMuPDF version; restore those with `git checkout` if their content did not change. `repo-readme.png` is a light-theme screenshot of the top of the MiniMax-AI/MFlashKV README: ego-browser, `Emulation.setEmulatedMedia` prefers-color-scheme light, a plain `Page.captureScreenshot` of the viewport, then a crop to the README article box scaled by screenshot width over `innerWidth`. A CDP `clip` came out misplaced on this browser, so crop afterwards instead.

The other images in `docs/assets/blog/agentic-kv/` are figures from the vLLM blog (Skip the DRAM Tier, vLLM x AgentX) and the DeepInfer repo, each credited in its caption.

## Draw.io figures of the vault notes

`engine_memory_map.py`, `engine_family_tree.py` and `poteto_flows.py` take an OUT_DIR and write the PNGs that the vault notes show, through `drawio.py` (needs draw.io desktop at `~/Applications/draw.io.app`). No post uses them.
