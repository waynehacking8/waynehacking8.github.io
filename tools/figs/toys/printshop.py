"""The print shop of the software factory post: python printshop.py OUT.glb. Everything faces the reader and stands on y = 0."""
import math
import sys

from shapes import Part, rounded, save

UP = math.pi / 2  # tilts a carved outline upright, its top side to the reader
INK, CLOTH, SEAM = "#2f4a5c", "#fdf7e8", "#e6dac0"
WALL, BOARD, WOOD, DARK, STEEL = "#7f9a94", "#6d8882", "#c98f58", "#8f5d35", "#c3c1b4"
GREEN, RUST, SKIN, SLEEVE = "#6f9a4c", "#c4532e", "#d29a70", "#e3b04b"
LINES = (7.2, 5.55, 3.9)


def mountain(part, wide, at, high=0.02, color=INK, snow=CLOTH, turn=0.0, back=False):
    """Two peaks on a flat ground line, `wide` across, its middle at `at` (x, y towards the back, z). turn leans it."""
    x0, y0, z0 = at; c, s = math.cos(turn), math.sin(turn)
    def lay(points, deep, tone, lift=0.0):
        pts = [((x * c - y * s) * wide, (x * s + y * c) * wide) for x, y in points]
        part.carved(pts, deep, tone, at=(x0, y0 + lift * (1 if back else -1) + (deep if back else 0), z0), tilt=UP, soft=0)
    lay([(-0.5, -0.24), (0.5, -0.24), (0.27, 0.12), (0.14, -0.04), (-0.1, 0.36)], high, color)
    lay([(-0.1, 0.36), (-0.185, 0.23), (-0.13, 0.17), (-0.09, 0.225), (-0.04, 0.16), (0.0, 0.2)], 0.012, snow, high)
    lay([(-0.5, -0.34), (0.5, -0.34), (0.5, -0.28), (-0.5, -0.28)], high, color)
    return part


def shirt(name, lean=None, off=0.0):
    """Hangs from its shoulders: the top is at 0."""
    half = [(0.15, 0.0), (0.27, -0.015), (0.575, -0.2), (0.46, -0.43), (0.335, -0.36), (0.345, -1.2)]
    neck = [(-0.12, -0.05), (-0.06, -0.085), (0, -0.1), (0.06, -0.085), (0.12, -0.05)]
    s = Part(name).carved(neck + half + [(-x, y) for x, y in reversed(half)], 0.05, CLOTH, at=(0, 0.025, 0), tilt=UP, soft=0.018)
    s.slab(0.66, 0.025, 0.006, SEAM, corner=0.01, at=(0, -0.024, -1.13), tilt=UP, soft=0)
    if lean is not None: mountain(s, 0.52, (off, -0.024, -0.6), 0.012, turn=lean)
    return s


def room():
    r = Part("room").slab(30, 0.2, 13, WALL, corner=0.02, at=(0, 0.75, -0.45), soft=0)
    for k in range(34): r.slab(0.8, 0.05, 2.3, BOARD, corner=0.02, at=(-14 + 0.86 * k, 0.63, -0.45), soft=0.015)
    r.slab(30, 0.14, 0.12, "#e8ddc0", corner=0.02, at=(0, 0.6, 1.85), soft=0.03)
    r.slab(30, 1.5, 0.14, WOOD, corner=0.03, at=(0, -0.05, -0.14), soft=0.03).slab(30, 1.36, 0.31, DARK, corner=0.02, at=(0, -0.02, -0.45), soft=0)
    for z in LINES:
        r.rod([(-15, 0.12, z + 0.03, 0.018), (15, 0.12, z + 0.03, 0.018)], "#f3ead5", sides=8)
    return r


def peg(name, color): return Part(name).slab(0.075, 0.09, 0.24, color, corner=0.02, at=(0, 0, -0.08), soft=0.015)


def bed():
    """The half of the press that holds the shirt: hinge at x = 0, the shirt's middle at x = 1.2."""
    b = Part("bed").carved(rounded(2.3, 2.4, 0.12), 0.12, WOOD, at=(1.25, 0.14, 1.3), tilt=UP, soft=0.03)
    b.carved(rounded(2.0, 2.1, 0.08), 0.03, "#e4c08d", at=(1.25, 0.02, 1.3), tilt=UP, soft=0.01)
    for x in (0.4, 2.1): b.slab(0.3, 0.7, 0.14, DARK, corner=0.04, at=(x, 0, 0), soft=0.03)
    return b.rod([(0, -0.03, 0.02, 0.07), (0, -0.03, 2.62, 0.07)], STEEL).ball(0.1, STEEL, at=(0, -0.03, 2.64))


def leaf():
    """The half with the stamp, closed over the bed: the stamp's side looks to the back."""
    f = Part("leaf").carved(rounded(2.2, 2.4, 0.12), 0.12, "#a9553a", at=(1.3, -0.16, 1.3), tilt=UP, soft=0.03)
    f.carved(rounded(1.9, 2.1, 0.08), 0.03, "#ead9b8", at=(1.3, -0.12, 1.3), tilt=UP, soft=0.008)
    return f.rod([(2.38, -0.22, 1.0, 0.05), (2.62, -0.22, 1.06, 0.07), (2.62, -0.22, 1.54, 0.07), (2.38, -0.22, 1.6, 0.05)], STEEL)


def stamp():
    s = Part("stamp").turned([(0, 0), (0.62, 0), (0.62, 0.05), (0, 0.05)], "#d8b98a", tilt=-UP)
    return mountain(s, 0.9, (0, 0.05, 0), 0.05, snow="#d8b98a", back=True)


def motor():
    m = Part("motor").carved(rounded(1.1, 0.8, 0.16), 0.55, SLEEVE, at=(0, 0.3, 0.42), tilt=UP, soft=0.07)
    for k in range(4): m.slab(0.07, 0.04, 0.44, "#b98527", corner=0.02, at=(-0.36 + 0.13 * k, -0.26, 0.2), soft=0.01)
    m.turned([(0, 0), (0.2, 0), (0.2, 0.06), (0, 0.06)], STEEL, at=(0.3, -0.24, 0.42), tilt=UP)
    return m.rod([(0.55, 0, 0.42, 0.06), (0.9, 0, 0.42, 0.06)], STEEL)


def bolt(): return Part("bolt").carved([(0.05, 0.3), (-0.17, -0.04), (-0.02, -0.04), (-0.07, -0.3), (0.17, 0.07), (0.02, 0.07)], 0.04, "#fff4c8", tilt=UP, soft=0.008)


def frame():
    """A gauge as big as the shirt on the press: only an upright mountain fits between its lines. Middle of the print at the origin."""
    g = Part("frame")
    for w, h, x, z in ((2.0, 0.14, 0, 0.98), (2.0, 0.14, 0, -1.14), (0.14, 2.26, -0.95, -0.08), (0.14, 2.26, 0.95, -0.08)): g.carved(rounded(w, h, 0.05), 0.14, DARK, at=(x, 0, z), tilt=UP, soft=0.03)
    k, points = 0.98, [(-0.5, -0.38), (0.5, -0.38), (0.5, -0.22), (0.27, 0.14), (0.14, -0.02), (-0.1, 0.38), (-0.5, -0.22)]
    ring = [(x * k, -0.07, y * k, 0.022) for x, y in points]
    for a, b in zip(ring, ring[1:] + ring[:1]): g.rod([a, b], SLEEVE, sides=10); g.ball(0.022, SLEEVE, at=a[:3], fine=2)
    for x, z, to in ((-0.49, -0.37, -0.9), (0.49, -0.37, 0.9)): g.rod([(x, -0.07, z, 0.014), (to, -0.07, z, 0.014)], SLEEVE, sides=8)
    return g.slab(0.3, 0.3, 0.12, DARK, corner=0.04, at=(0, -0.07, 1.04), soft=0.02)


def lamp(name, color): return Part(name).turned([(0, 0), (0.15, 0), (0.17, 0.1), (0.13, 0.24), (0, 0.3)], color, sides=32)


def hand():
    """A pointing hand with a rolled sleeve. The finger's tip is at the origin and points up and left."""
    h, lean = Part("hand"), math.radians(28)
    def put(w, l, x, y, color, thick=0.2, turn=0.0, corner=None, front=0.0, soft=0.07):
        way = lambda px, py, a: (px * math.cos(a) - py * math.sin(a), px * math.sin(a) + py * math.cos(a))
        ring = [way(px + x, py + y, lean) for px, py in (way(*p, turn) for p in rounded(w, l, corner or w / 2))]
        h.carved(ring, thick, color, at=(0, -front, 0), tilt=UP, soft=soft)
    put(0.2, 0.86, 0, -0.42, SKIN); put(0.66, 0.74, 0.2, -1.02, SKIN, 0.24, corner=0.2)
    for k in range(3): put(0.2, 0.36, 0.2 + 0.165 * k, -0.76 - 0.05 * k, SKIN, 0.2, front=0.08)
    put(0.2, 0.56, -0.2, -0.98, SKIN, 0.2, turn=0.55, front=0.05)
    put(0.56, 0.3, 0.2, -1.42, SKIN, 0.24, corner=0.1); put(0.8, 0.3, 0.2, -1.62, "#f6ecd2", 0.36, corner=0.1, front=0.05); put(0.7, 4.5, 0.2, -3.9, SLEEVE, 0.32, corner=0.1, front=0.02)
    return h


def basket():
    b = Part("basket").turned([(0, 0), (0.62, 0), (0.78, 0.8), (0.82, 0.82), (0.82, 0.92), (0.74, 0.92), (0.6, 0.1), (0, 0.1)], "#d9b277")
    for k in range(3): b.turned([(0.655 + 0.045 * k, 0.18 + 0.2 * k), (0.69 + 0.045 * k, 0.22 + 0.2 * k), (0.68 + 0.045 * k, 0.26 + 0.2 * k)], "#b98a4e")
    return b


def dummy():
    """A tailor's dummy that a shirt fits on; its shoulders are at 2.05."""
    d = Part("dummy").turned([(0, 0), (0.5, 0), (0.5, 0.05), (0.12, 0.12), (0.06, 0.2), (0.06, 0.6), (0, 0.6)], DARK)
    d.turned([(0, 0.5), (0.4, 0.52), (0.5, 0.75), (0.4, 1.2), (0.5, 1.65), (0.46, 1.9), (0.2, 2.06), (0.15, 2.12), (0.15, 2.32), (0, 2.34)], "#e9cfa4", scale=(1, 0.42, 1))
    return d.ball(0.12, DARK, at=(0, 0, 2.4))


def jar(name, color):
    return Part(name).turned([(0, 0), (0.24, 0), (0.26, 0.04), (0.26, 0.46), (0.22, 0.52), (0.22, 0.56), (0, 0.56)], color).turned([(0.27, 0.12), (0.275, 0.13), (0.275, 0.36), (0.27, 0.37)], CLOTH).turned([(0, 0.56), (0.25, 0.56), (0.25, 0.64), (0, 0.65)], STEEL)


save([room(), bed(), leaf(), stamp(), motor(), bolt(), frame(), lamp("lamp-off", "#b9b2a0"), lamp("lamp-go", "#8cc152"), lamp("lamp-stop", "#e0532f"), hand(), basket(), dummy(), jar("jar-ink", INK), jar("jar-red", RUST),
      shirt("shirt"), shirt("shirt-good", 0.0), shirt("shirt-left", 0.62, -0.03), shirt("shirt-right", -0.55, 0.05), peg("peg", "#c99a5e"), peg("peg-good", GREEN), peg("peg-bad", RUST)], sys.argv[1])
