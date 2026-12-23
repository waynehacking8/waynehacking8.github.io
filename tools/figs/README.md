# Blog figures

`mflashkv_window.py` writes `docs/assets/blog/mflashkv-window.svg` (stdlib only). The PNG used as the post hero and card image is a 1200x630 browser screenshot of that SVG (ego-browser, `Emulation.setDeviceMetricsOverride` 1200x630, then `page.screenshot`). Block widths are schematic.

`crop_paper_figs.py` writes the paper figures under `docs/assets/blog/mflashkv/` (Figures 1, 2, 5, 6, 7, 8, 9, 10, 11, 12 and 13 of the MFlashKV paper, captions cropped off); run `tools/paper.py` afterwards to tint them. Rerunning it rewrites the older crops with byte differences from the PyMuPDF version; restore those with `git checkout` if their content did not change. `repo-readme.png` is a light-theme screenshot of the top of the MiniMax-AI/MFlashKV README: ego-browser, `Emulation.setEmulatedMedia` prefers-color-scheme light, a plain `Page.captureScreenshot` of the viewport, then a crop to the README article box scaled by screenshot width over `innerWidth`. A CDP `clip` came out misplaced on this browser, so crop afterwards instead.

`mflashkv_diagrams.py` writes the seven `fig_*.svg` diagrams for the MFlashKV post (OS analogy table, three timings, storage tiers, Softmax Pool weighting, 16 tokens per SSD page, and the CPU and GPU NVMe read paths as two portrait figures that stay legible at phone width), English labels, the flat figure palette, stdlib only. `render_svgs.py` turns any SVG into a 2x PNG with headless Chrome through Playwright: `python tools/figs/render_svgs.py docs/assets/blog/mflashkv/fig_*.svg`.

The hook blocks script-launched Chromium on the Mac, so render there with `render_svgs_ego.mjs` instead, through ego-browser against a local server of the built site. It writes 2x PNGs next to the SVGs (`Page.captureScreenshot` with clip scale 2):

```
sed -e 's#__BASE__#http://127.0.0.1:8765#' -e "s#__REPO__#$PWD#" -e 's#__FILES__#fig_tiers,fig_softmax_pool#' tools/figs/render_svgs_ego.mjs | ego-browser nodejs
```

`engine_memory_map.py OUT_DIR` writes `fig_engine_memory_map.drawio` and `.png` for the inference engine lessons post: where MoE experts and KV live (GPU, host RAM, SSD) and the two ways to serve a missing expert. It uses `drawio.py`, a copy of the textbook-diagrams skill's writer, and needs draw.io desktop at `~/Applications/draw.io.app`. The PNG goes to the vault note's attachments folder; `refresh_vault_posts.sh` copies it into the post.

`engine_family_tree.py OUT_DIR` writes `fig_engine_family_tree.drawio` and `.png` for the post on the inference engines people are talking about: Strata and the five engines built from its code. Run it with a Python that has the draw.io CLI set up (see `drawio.py`), then copy the PNG into the vault note's `attachments/` folder and rerun `tools/refresh_vault_posts.sh VAULT`.

`agentic_kv_stack.py OUT_DIR`, `agentic_kv_timeline.py OUT_DIR` and `agentic_kv_concepts.py OUT_DIR` write the self-drawn figures of `blog/agentic-kv-cache-on-ssd.md` (English only, draw.io through `drawio.py`): the seven-layer stack (hero and card image), the busy versus idle load timeline, and four concept figures (prefix block hashes, hybrid resume points, segment cleaning, touch). Run them with OUT_DIR `docs/assets/blog/agentic-kv`, then delete the `.drawio` files they leave there. The post's other images in that folder are copies of figures from the vLLM blog (Skip the DRAM Tier, vLLM x AgentX) and the DeepInfer repo, each credited in its caption.

`agent_runtime.py` writes the eight figures of `blog/agent-harness-boundaries.md` straight to `docs/assets/blog/agent-runtime/*.png` (draw.io through `flat.py`; the `.drawio` files stay in a temporary folder). The `<img>` width and height in the post are the PNG sizes, so update them when a figure changes shape.

`poteto_flows.py OUT_DIR` writes the three flow figures of the poteto seven layers post (skill routing, the judged panel, the loop) as `fig_flow_{router,panel,loop}.png`.
