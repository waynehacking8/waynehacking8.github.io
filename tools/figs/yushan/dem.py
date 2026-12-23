"""Elevation around the main peak of Yushan from the public Terrain Tiles on AWS, into dem.npz."""
import math, io, urllib.request, numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
Z, LAT, LON = 13, 23.4700, 120.9573
n = 2 ** Z; fx = (LON + 180) / 360 * n; fy = (1 - math.asinh(math.tan(math.radians(LAT))) / math.pi) / 2 * n
R = 3; x0, y0 = int(fx) - R, int(fy) - R; K = 2 * R + 1
def get(t):
    for k in range(5):
        try: return get1(t)
        except OSError: import time; time.sleep(1 + k)
    raise SystemExit("tile failed")
def get1(t):
    i, j = t
    u = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{x0+i}/{y0+j}.png"
    a = np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(u, timeout=20).read())).convert("RGB"), float)
    return t, a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
H = np.zeros((K * 256, K * 256))
with ThreadPoolExecutor(4) as ex:
    for (i, j), a in ex.map(get, [(i, j) for i in range(K) for j in range(K)]): H[j*256:j*256+256, i*256:i*256+256] = a
px, py = (fx - x0) * 256, (fy - y0) * 256; m = 40075016.7 * math.cos(math.radians(LAT)) / n / 256
w = H[int(py)-20:int(py)+20, int(px)-20:int(px)+20]; a = np.unravel_index(w.argmax(), w.shape)
print("m/px", m, "top", w.max(), "size km", K * 256 * m / 1000, "min", H.min()); np.savez("dem.npz", h=H, px=int(px) - 20 + a[1], py=int(py) - 20 + a[0], m=m)
