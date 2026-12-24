"""icon.py: the tab icon and the phone icons, cut from the north face on the dark band. Run from the repo root (needs Pillow).

Phones, bookmarks and search engines also ask for /favicon.ico and /apple-touch-icon.png without reading the page, so
those two stand at the root of the site; docs/site.webmanifest names the sizes Android takes.
"""
from PIL import Image, ImageFilter, ImageOps

im = Image.open("docs/assets/home/yushan-north.webp").convert("L").crop((975, 140, 1595, 760))
im = im.filter(ImageFilter.GaussianBlur(2))
# lift the shaded side off the sky, or it is lost at 16 pixels
im = ImageOps.colorize(im.point([round(255 * min(1, max(0, v - 32) / 132) ** .6) for v in range(256)]), (42, 30, 18), (250, 241, 220))
for path, size in (("assets/favicon-yushan.png", 192), ("assets/icon-yushan-512.png", 512), ("apple-touch-icon.png", 180)):
    im.resize((size, size), Image.LANCZOS).save(f"docs/{path}", optimize=True)
im.save("docs/favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)])
