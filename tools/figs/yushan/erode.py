"""Rain erosion on the real terrain: sharp ridges and gullies below the 30 m of the source data."""
import numpy as np, time
from scipy import ndimage as nd
d = np.load("dem.npz"); h, px, py, m = d["h"], int(d["px"]), int(d["py"]), float(d["m"]); R = int(8500 / m)
h = h[max(py-R,0):py+R, max(px-R,0):px+R]; px, py = min(px, R), min(py, R)
rng = np.random.default_rng(1); t0 = time.time()
def rain(h, cell, n, rounds, steps, ke):
    H, W = h.shape; h = h / cell; f = h.ravel().copy()
    for _ in range(rounds):
        x, y = rng.uniform(1, W-3, n), rng.uniform(1, H-3, n); dx = np.zeros(n); dy = np.zeros(n); v = np.ones(n); w = np.ones(n); s = np.zeros(n)
        for _ in range(steps):
            i, j = x.astype(int), y.astype(int); a, b = x-i, y-j; k = j*W+i
            c = (k, k+1, k+W, k+W+1); q = ((1-a)*(1-b), a*(1-b), (1-a)*b, a*b); z = [f[e] for e in c]; h0 = sum(p*o for p, o in zip(z, q))
            gx = (z[1]-z[0])*(1-b)+(z[3]-z[2])*b; gy = (z[2]-z[0])*(1-a)+(z[3]-z[1])*a
            dx = dx*.12-gx*.88; dy = dy*.12-gy*.88; l = np.hypot(dx, dy)+1e-9; dx /= l; dy /= l
            x = np.clip(x+dx, 1, W-3); y = np.clip(y+dy, 1, H-3); i, j = x.astype(int), y.astype(int); a, b = x-i, y-j; k = j*W+i
            h1 = f[k]*(1-a)*(1-b)+f[k+1]*a*(1-b)+f[k+W]*(1-a)*b+f[k+W+1]*a*b; dh = h1-h0
            cap = np.maximum(-dh, .01)*v*w*5
            dep = np.where(dh > 0, np.minimum(dh, s), np.where(s > cap, (s-cap)*.25, -np.minimum((cap-s)*ke, np.maximum(-dh, 0)*.5)))
            dep = np.clip(dep, -.06, .06); s -= dep; f += np.bincount(np.concatenate(c), np.concatenate([dep*o for o in q]), H*W)
            v = np.sqrt(np.maximum(v*v-dh*2, .05)).clip(0, 4); w *= .985
    return f.reshape(H, W) * cell
h = h + nd.gaussian_filter(rng.normal(size=h.shape), 1.5) * 12
h = rain(h, m, 60000, 9, 55, .3); print("coarse", time.time()-t0)
h = nd.zoom(h, 2, order=3); m /= 2; px *= 2; py *= 2
h = h + nd.gaussian_filter(rng.normal(size=h.shape), 1.2) * 4
h = rain(h, m, 120000, 7, 45, .3); h = nd.gaussian_filter(h, .6); print("fine", time.time()-t0)
w = h[py-40:py+40, px-40:px+40]; a = np.unravel_index(w.argmax(), w.shape); print(h.shape, w.max())
np.savez("eroded.npz", h=h, px=px-40+a[1], py=py-40+a[0], m=m)
