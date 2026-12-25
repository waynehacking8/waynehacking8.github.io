---
covers:
  - hooks/figures.py
  - tools/figs/*.py
  - docs/assets/blog/**
checks:
  - .claude/skills/verify-site/scripts/figures.mjs
  - tests/test_figures.py
  - tests/test_assets.py
---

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

## Checking it

Run `check.sh figures`. It finds every post that has a
drawn figure through the sitemap and measures each figure at 1470 and 390 px. `figures.json` has
`"pass": true`; a failed check names the figure and the words. It measures boxes, not looks: after a
change to a drawing, look at screenshots of it at both widths.

## Gotchas

- The check measures the page's own typeface, so an SVG opened alone in a viewer looks different.
- `tests/test_figures.py` fails when a drawing and its script differ: rerun the script, never edit the SVG.

## Making one

Our own figures are SVGs in one style, on the site's paper: words beside dots and rings, thin lines, no boxes. Each script draws the figures of one folder and lists them in `FIGURES`:

| Script | Figures of |
| --- | --- |
| `fde.py` | `blog/fde/` |
| `agent_runtime.py` | `blog/agent-harness-boundaries.md` |
| `agentic_kv.py` | `blog/agentic-kv-cache-on-ssd.md` |
| `mflashkv.py` | `blog/mflashkv-ssd-sparse-kv.md` |
| `vault_posts.py` | the posts copied from vault notes |
| `cuda.py` | `blog/pp-intro.md`, `blog/notes-cuda-tensor-core-gemm.md` |
| `trtllm.py` | `blog/notes-trtllm-triton-serving.md` |
| `vllm_b12x.py` | `blog/vllm-b12x-fc2-input-scale.md` |

Run a script (`python3 tools/figs/fde.py`, stdlib only) and it writes `fig_x.svg` (920 units wide) and `fig_x.phone.svg` (350 units, drawn again for the narrow column) into `docs/assets/blog/`. `paperfig.py` holds the style: colours, type sizes, the kinds of node, bands, arrows, the running dots.

A node's mark says who acts: a rust dot is a model, a brown dot is code, a hollow ring is something outside the system, a hollow rust ring is what is kept or decides. A red dashed line is untrusted input, a rollback or something lost.

To add or change a figure:

1. Edit the draw function and run the script. `f.phone` tells which of the two drawings is asked for.
2. Name it in the post as `<img src="/assets/blog/FOLDER/fig_x.svg" alt="what it shows">` inside a `<figure>`. `hooks/figures.py` puts both drawings into the page and the CSS shows the one that fits.
3. Build, then run `check.sh figures` and look at both widths. `tests/test_figures.py` fails when a drawing is not what its script draws.

A figure that a vault note embeds (`fig_*`) gets its drawing from `vault_posts.py`; the note keeps its own file.

## Pictures from elsewhere

`crop_paper_figs.py` writes the paper figures under `docs/assets/blog/mflashkv/` (Figures 1, 2, 5, 6, 7, 8, 9, 10, 11, 12 and 13 of the MFlashKV paper, captions cropped off); run `tools/figs/paper.py` afterwards to tint them. Rerunning it rewrites the older crops with byte differences from the PyMuPDF version; restore those with `git checkout` if their content did not change.

The other images in `docs/assets/blog/agentic-kv/` are figures from the vLLM blog (Skip the DRAM Tier, vLLM x AgentX) and the DeepInfer repo, each credited in its caption.
