"""Render SVG figures to PNG at 2x with headless Chrome (Playwright).

Usage: python tools/figs/render_svgs.py docs/assets/blog/mflashkv/fig_*.svg
Writes each PNG next to its SVG. Needs `pip install playwright` and a local Chrome.
"""
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    for name in sys.argv[1:]:
        svg = Path(name).resolve()
        w, h = map(int, re.search(r'width="(\d+)" height="(\d+)"', svg.read_text(encoding="utf-8")).groups())
        page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=2)
        page.goto(svg.as_uri())
        page.screenshot(path=str(svg.with_suffix(".png")))
        page.close()
        print(svg.with_suffix(".png").name, 2 * w, 2 * h)
    browser.close()
