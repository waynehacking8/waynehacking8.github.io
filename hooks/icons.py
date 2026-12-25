"""Makes every icon of the site from the one picture docs/assets/icon.png (512 pixels): the tab icon, /favicon.ico,
the iPhone's /apple-touch-icon.png, Android's sizes and the web manifest.

Phones, bookmarks and search engines ask for the two files at the root without reading a page. Each address in a page
carries the hash of the picture, so a new picture is a new address everywhere.
"""
import hashlib
import json
from pathlib import Path

from PIL import Image

SOURCE = Path(__file__).resolve().parent.parent / "docs/assets/icon.png"
PNG = {"apple-touch-icon.png": 180, "assets/icon-192.png": 192, "assets/icon-48.png": 48}
PAPER = "#faf1dc"


def on_config(config, **kwargs):
    config.extra["icon_v"] = v = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:10]
    # 48 pixels: Safari keeps the icon it has stored for a page over a new one of the same size, and takes a smaller one.
    # From the root: soft navigation changes the path and keeps the head, so a relative address would break.
    config.theme["favicon"] = f"/assets/icon-48.png?v={v}"
    return config


def on_post_build(config, **kwargs):
    site, v = Path(config["site_dir"]), config["extra"]["icon_v"]
    icon = Image.open(SOURCE).convert("RGB")
    if icon.size != (512, 512):
        raise ValueError(f"{SOURCE} is {icon.size}, it must be 512 by 512")
    (site / "assets").mkdir(exist_ok=True)
    for name, size in PNG.items():
        icon.resize((size, size), Image.LANCZOS).save(site / name, optimize=True)
    icon.save(site / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)])
    manifest = {
        "name": config["site_name"], "short_name": "Wayne Chiu", "start_url": "/", "display": "browser",
        "background_color": PAPER, "theme_color": PAPER,
        "icons": [{"src": f"/assets/{name}?v={v}", "type": "image/png", "sizes": f"{size}x{size}"}
                  for name, size in (("icon-192.png", 192), ("icon.png", 512))],
    }
    (site / "site.webmanifest").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
