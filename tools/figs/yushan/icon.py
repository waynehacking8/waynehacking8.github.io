"""icon.py: the tab icon and the phone icon, cut from the north face on the dark band. Run from the repo root (needs Pillow)."""
from PIL import Image, ImageFilter, ImageOps

im = Image.open("docs/assets/home/yushan-north.webp").convert("L").crop((975, 140, 1595, 760))
im = im.filter(ImageFilter.GaussianBlur(2))
# lift the shaded side off the sky, or it is lost at 16 pixels
im = ImageOps.colorize(im.point([round(255 * min(1, max(0, v - 32) / 132) ** .6) for v in range(256)]), (42, 30, 18), (250, 241, 220))
for name, size in (("favicon", 192), ("apple-touch", 180)):
    im.resize((size, size), Image.LANCZOS).save(f"docs/assets/{name}-yushan.png", optimize=True)
