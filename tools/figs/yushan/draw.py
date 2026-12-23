"""draw.py RENDER.png OUT.png [night]: soft graphite on paper, or light on the dark band"""
import sys, os, bpy, numpy as np
from scipy import ndimage as nd
from PIL import Image
src, out = sys.argv[1:3]; night = sys.argv[3:] == ["night"]; b = src[:-4]
def rd(f):
    i = bpy.data.images.load(os.path.abspath(f)); i.colorspace_settings.name = "Non-Color"; w, h = i.size
    p = np.empty(w * h * 4, "f4"); i.pixels.foreach_get(p); return p.reshape(h, w, 4)[::-1].astype(float)
A = rd(src); Z = rd(b + "-z.png")[..., 0]; a = A[..., 3]; g = A[..., :3].mean(-1); H, W = a.shape; s = W / 2000; ok = a > .9
rng = np.random.default_rng(3)
grain = nd.gaussian_filter(rng.normal(size=(H, W)), .7); grain /= grain.std()
k = nd.gaussian_filter(rng.normal(size=(2 * W, 2 * W)), (.7 * s, 9 * s)); k = nd.rotate(k, 52, reshape=False, order=1)[W - H // 2:W - H // 2 + H, W // 2:W // 2 + W]; k /= k.std()
lo, hi = np.percentile(g[ok], [2, 93]); tone = np.clip((hi - g) / (hi - lo), 0, 1) ** 1.1
crease = np.clip((nd.gaussian_filter(g, 5 * s) - g) / (hi - lo), 0, 1); tone = np.clip(tone * .88 + crease * .9, 0, 1)
fog = np.clip((Z - Z[ok].min()) / .52, 0, 1) ** 1.2
ink = ((1 - tone) ** 1.7 * .8 if night else tone) * (1 + .11 * grain + .20 * k) + .03 * np.clip(k, 0, 2)
ink *= .86 * (1 - .82 * fog)
z = np.where(a > .5, Z, 1.2); j = nd.maximum_filter(z, 3) - nd.minimum_filter(z, 3); e = nd.gaussian_filter(np.clip((j - .008) / .04, 0, 1) * (a > .3), .7 * s)
ink = np.clip(np.maximum(ink, e * .7 * (1 - .75 * fog)), 0, .92) * a
sm = lambda v, p, q: (lambda t: t * t * (3 - 2 * t))(np.clip((v - p) / (q - p), 0, 1))
wob = nd.gaussian_filter(rng.normal(size=(H, W)), 60 * s); wob = wob / wob.std() * .03
Y, X = np.mgrid[:H, :W]; X = X / W + wob; Y = Y / H + wob
ink *= sm(X - .25 * (Y - .5), .37, .66) * (1 - sm(Y, .70, .97)) * (1 - .7 * sm(X, .88, 1.03))
paper, lead = (np.array([42, 30, 18.]), np.array([226, 208, 172.])) if night else (np.array([250, 241, 220.]), np.array([48, 37, 27.]))
Image.fromarray((paper * (1 - ink[..., None]) + lead * ink[..., None]).round().astype("u1")).save(out)
