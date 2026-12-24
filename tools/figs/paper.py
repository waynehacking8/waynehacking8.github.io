#!/usr/bin/env python3
"""Tint white-background blog images with the site's paper colour (--pb-page in extra.css).

For figures and screenshots we did not draw: white becomes paper, darker marks stay readable. A
tinted image no longer counts as white, so a second run changes nothing. Figures
of our own are drawn on paper by their scripts in tools/figs/. Needs Pillow (not a CI dependency):
.venv/bin/pip install pillow
"""
import pathlib

from PIL import Image, ImageChops

PAPER = (0xFA, 0xF1, 0xDC)
BLOG = pathlib.Path(__file__).resolve().parents[2] / "docs/assets/blog"


def is_white(im):
    """True when a large share of the pixels is near white: the background, framed or not."""
    small = im.convert("RGB").resize((200, 200), Image.NEAREST)
    px = small.tobytes()
    return sum(min(px[i:i + 3]) >= 236 for i in range(0, len(px), 3)) > 0.4 * 200 * 200


def main():
    for path in sorted(BLOG.rglob("*")):
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            continue
        im = Image.open(path).convert("RGBA")
        if not is_white(im):
            continue
        out = ImageChops.multiply(im.convert("RGB"), Image.new("RGB", im.size, PAPER))
        if im.getextrema()[3][0] < 255:
            out.putalpha(im.getchannel("A"))
        opts = {} if path.suffix.lower() == ".png" else {"quality": 92}
        out.save(path, optimize=True, **opts)
        print(path.relative_to(BLOG))


if __name__ == "__main__":
    main()
