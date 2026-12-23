"""export.py: the drawings in this folder's working directory, cut for the site into docs/assets/home,
with the two maps docs/javascripts/peaks.js moves them by: how near each point is, from the distance
pass (SIDE-z.png), and what lies behind the edge of each ridge."""
import pathlib

import numpy as np
from scipy import ndimage as nd
from PIL import Image

OUT = pathlib.Path(__file__).resolve().parents[3] / "docs/assets/home"
PAPER = np.array([250, 241, 220.])


def cloud(im):
    a = np.asarray(im, float)
    y, x = np.linspace(0, 1, 1080)[:, None], np.linspace(0, 1, 2000)[None]
    t = np.clip((y + .05 * np.sin(x * 9) + .025 * np.sin(x * 23 + 1) - .36) / .26, 0, 1)
    t = (t * t * (3 - 2 * t))[..., None]
    return Image.fromarray((a * (1 - t) + PAPER * t).round().astype("u1"))


def nearness(name):
    a = np.asarray(Image.open(name + "-z.png"), float)
    rock = a[..., 3] > 200
    z = a[..., 0][tuple(nd.distance_transform_edt(~rock, return_indices=True)[1])]  # sky moves with the ridge below it
    z = nd.minimum_filter(nd.median_filter(z, 5), 7)  # the outline of a ridge belongs to the ridge
    edge = nd.maximum_filter(z, 9) - nd.minimum_filter(z, 9) > 4  # smooth the slopes, keep the ridges sharp
    n = 1 / np.where(edge, z, nd.gaussian_filter(z, 2.5))
    lo, hi = np.percentile(n[rock], [.5, 99.5])
    return np.clip((n - lo) / (hi - lo), 0, 1)


def behind(im, n):
    """The far side carried on under the near one: its shading, with the pencil strokes of the place."""
    im, n = np.asarray(im.resize((1400, 756), Image.BOX), float), nd.zoom(n, .7, order=0)
    strokes = im / nd.gaussian_filter(im, (4, 4, 0))
    outline = nd.maximum_filter(n, 5) - nd.minimum_filter(n, 5) > .05
    keep = 1 - np.clip(nd.gaussian_filter(nd.binary_dilation(outline, iterations=5).astype(float), 1.5) * 1.3, 0, 1)
    strokes = 1 + (strokes - 1) * keep[..., None]
    out, reach = im.copy(), np.zeros(n.shape)
    for near in np.arange(1, 0, -1 / 24):
        here = (n <= near) & (n > near - 1 / 24)
        far = (n < near - .08).astype(float)
        for sigma in (5, 14):  # the closest far point counts most, a wider look fills what it leaves
            w = nd.gaussian_filter(far, sigma, truncate=3)
            use = here & (w > .004) & (reach == 0)
            for c in range(3):
                out[..., c][use] = (nd.gaussian_filter(far * im[..., c], sigma, truncate=3)[use] / w[use]) * strokes[..., c][use]
            reach[use] = 1
    return Image.fromarray(out.clip(0, 255).round().astype("u1"))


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
    n = nearness(name.removesuffix("-day"))
    behind(im, n).save(OUT / f"yushan-{name}.behind.webp", quality=80, method=6)
    if name != "north-day":  # the same view as "north"
        Image.fromarray((n * 255).round().astype("u1")).resize((1400, 756), Image.BOX).convert("RGB").save(OUT / f"yushan-{name}.depth.webp", quality=92, method=6)
