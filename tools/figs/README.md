# Blog figures

`mflashkv_window.py` writes `docs/assets/blog/mflashkv-window.svg` (stdlib only). The PNG used as the post hero and card image is a 1200x630 browser screenshot of that SVG (ego-browser, `Emulation.setDeviceMetricsOverride` 1200x630, then `page.screenshot`). Block widths are schematic.

`crop_paper_figs.py` writes the paper figures under `docs/assets/blog/mflashkv/` (Figures 1, 2, 5, 6, 7, 8, 9, 10, 11, 12 and 13 of the MFlashKV paper, captions cropped off). Rerunning it rewrites the older crops with byte differences from the PyMuPDF version; restore those with `git checkout` if their content did not change. `repo-readme.png` is a light-theme screenshot of the top of the MiniMax-AI/MFlashKV README: ego-browser, `Emulation.setEmulatedMedia` prefers-color-scheme light, a plain `Page.captureScreenshot` of the viewport, then a crop to the README article box scaled by screenshot width over `innerWidth`. A CDP `clip` came out misplaced on this browser, so crop afterwards instead.

`mflashkv_diagrams.py` writes the four `fig_*.svg` diagrams in the MFlashKV post (kitchen analogy, OS analogy table, whole-session vs per-step offload, three timings), English labels with Chinese sublabels, site palette, stdlib only. `render_svgs.py` turns any SVG into a 2x PNG with headless Chrome through Playwright: `python tools/figs/render_svgs.py docs/assets/blog/mflashkv/fig_*.svg`.
