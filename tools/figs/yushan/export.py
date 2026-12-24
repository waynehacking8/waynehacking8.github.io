"""export.py: the drawings in this folder's working directory, cut for the site into docs/assets/home."""
import pathlib

import numpy as np
from PIL import Image

OUT = pathlib.Path(__file__).resolve().parents[3] / "docs/assets/home"
PAPER = np.array([250, 241, 220.])


def cloud(im):
    a = np.asarray(im, float)
    y, x = np.linspace(0, 1, 1080)[:, None], np.linspace(0, 1, 2000)[None]
    t = np.clip((y + .05 * np.sin(x * 9) + .025 * np.sin(x * 23 + 1) - .36) / .26, 0, 1)
    t = (t * t * (3 - 2 * t))[..., None]
    return Image.fromarray((a * (1 - t) + PAPER * t).round().astype("u1"))


for name in ("west", "north", "southwest", "northeast", "northwest", "north-day"):
    src = pathlib.Path(name + "-drawn.png")
    if not src.exists():
        continue
    im = Image.open(src).convert("RGB")
    if name == "northwest":  # the 404 page: its foot in cloud
        im = cloud(im)
    home = name in ("west", "north")  # whole on the home page, without the empty sky on the others
    im.crop((0, 0, 2000, 1080) if home else (0, 150, 2000, 1050)).save(OUT / f"yushan-{name}.webp", quality=86 if home else 82, method=6)
    im.crop((700, 150, 1800, 1080)).resize((880, 744), Image.LANCZOS).save(OUT / f"yushan-{name}.phone.webp", quality=82, method=6)
