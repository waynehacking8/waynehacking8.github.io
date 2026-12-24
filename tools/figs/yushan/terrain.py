"""terrain.py: eroded.npz as the ground docs/javascripts/peaks.js draws, 16.8 km a side, the summit in the
middle, north up. A round piece, so that the horizon stays the same from every side.
yushan-terrain.webp: 721 x 721 heights above the lowest point in half metres, red * 256 + green.
yushan-slope.webp: the slope to the east, and below it the slope to the south, finer than the heights;
the grey value g stands for (g / 127.5 - 1) * 2.5."""
import pathlib

import numpy as np
from scipy import ndimage as nd
from PIL import Image

OUT = pathlib.Path(__file__).resolve().parents[3] / "docs/assets/home"
SIDE = 16800

d = np.load("eroded.npz")
m, low = float(d["m"]), d["h"].min()


def ground(n, soft):
    at = ((np.arange(n) + .5) / n * 721 / 720 - .5 * 721 / 720) * SIDE  # texel centres, as the shader reads them
    h = nd.map_coordinates(nd.gaussian_filter(d["h"], SIDE / n / m * soft), np.meshgrid(at / m + d["py"], at / m + d["px"], indexing="ij"), order=1, mode="nearest")
    return np.where(np.hypot(at[:, None], at[None]) > SIDE / 2, low, h), at[1] - at[0]


h, _ = ground(721, 1.1)  # softer than the slopes: a sharp ridge across the triangles of the grid has teeth
v = np.round((h - low) * 2).astype(int)
Image.fromarray(np.dstack([v >> 8, v & 255, v * 0]).astype("u1")).save(OUT / "yushan-terrain.webp", lossless=True, quality=100, method=6)
print("summit", h[360, 360], "lowest", low)
h, step = ground(1024, .35)
south, east = np.gradient(h, step)
s = np.vstack([east, south]) * 1.35
Image.fromarray(((np.clip(s / 2.5, -1, 1) + 1) * 127.5).round().astype("u1")).save(OUT / "yushan-slope.webp", quality=40, method=6)
for f in OUT.glob("yushan-[ts][el]*.webp"):
    print(f.name, f.stat().st_size)
