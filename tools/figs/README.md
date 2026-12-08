# Blog figures

`mflashkv_window.py` writes `docs/assets/blog/mflashkv-window.svg` (stdlib only). The PNG used as the post hero and card image is a 1200x630 browser screenshot of that SVG (ego-browser, `Emulation.setDeviceMetricsOverride` 1200x630, then `page.screenshot`). Block widths are schematic.

`crop_paper_figs.py` writes the four paper figures under `docs/assets/blog/mflashkv/` (Figures 6, 8, 12 and 13 of the MFlashKV paper, captions cropped off). `repo-readme.png` is a light-theme screenshot of the top of the MiniMax-AI/MFlashKV README: ego-browser, `Emulation.setEmulatedMedia` prefers-color-scheme light, a plain `Page.captureScreenshot` of the viewport, then a crop to the README article box scaled by screenshot width over `innerWidth`. A CDP `clip` came out misplaced on this browser, so crop afterwards instead.

`poteto_layers.py` and `harness_frame.py` write `docs/assets/blog/poteto-seven-layers.svg` and `docs/assets/blog/agent-harness-frame.svg`, the heroes of the two agent posts of 2026-12-08. Render the PNGs the same way (1200x630 ego-browser screenshot of the SVG served over a local `python3 -m http.server`).
