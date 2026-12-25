"""The kitchen of the post on one engineer with many agents: python kitchen.py OUT.glb"""
import math
import sys

from shapes import Part, arc, save

IRON, INK, STEEL, ENAMEL, EDGE = "#3a3531", "#2b2723", "#b9b9ae", "#5d7c80", "#4b686c"
WOOD, DARK, CREAM = "#cf9d63", "#a87343", "#fbf4e2"
GREEN, RUST, GLOVE = "#8d9a68", "#b5512f", "#7fa04e"
PITCH, ROW = 2.25, 2.3  # burner to burner


def stove(name, columns, rows):
    wide, deep = columns * PITCH + 0.5, rows * ROW + 0.95
    s = Part(name).slab(wide, deep, 0.34, ENAMEL, corner=0.35, at=(0, -0.25, 0), soft=0.07)
    for i in range(columns * rows):
        x, y = (i % columns - (columns - 1) / 2) * PITCH, ((rows - 1) / 2 - i // columns) * ROW
        s.turned([(0, 0.33), (1.04, 0.33), (1.04, 0.36), (1.0, 0.375), (0.96, 0.36), (0.9, 0.35), (0, 0.35)], EDGE, at=(x, y, 0))
        s.turned([(0.3, 0.35), (0.3, 0.42), (0.26, 0.45), (0, 0.45)], INK, at=(x, y, 0), sides=32)
        for k in range(4):
            a = k * math.pi / 2 + math.pi / 4; s.slab(0.42, 0.075, 0.1, INK, corner=0.03, at=(x + 0.55 * math.cos(a), y + 0.55 * math.sin(a), 0.36), turn=a, soft=0.02)
        kx, ky = (i - (columns * rows - 1) / 2) * PITCH * columns / (columns * rows), -rows * ROW / 2 - 0.36
        s.turned([(0.17, 0.33), (0.17, 0.46), (0.14, 0.5), (0, 0.5)], CREAM, at=(kx, ky, 0), sides=28)
        s.slab(0.05, 0.17, 0.02, IRON, corner=0.01, at=(kx, ky + 0.06, 0.495), soft=0)
    return s


def flame():
    f = Part("flame")
    for k in range(18):
        a = 2 * math.pi * k / 18
        f.turned([(0, 0), (0.05, 0.02), (0.062, 0.07), (0.045, 0.14), (0.018, 0.2), (0, 0.24)], "#5fa3c4" if k % 2 else "#8cc4d8", at=(0.66 * math.cos(a), 0.66 * math.sin(a), 0), turn=a, roll=1.0, sides=8)
    return f


def pan():
    return (Part("pan").turned([(0, 0), (0.52, 0), (0.58, 0.02), (0.69, 0.2), (0.7, 0.225), (0.675, 0.225), (0.65, 0.2), (0.55, 0.05), (0.5, 0.035), (0, 0.035)], IRON)
            .carved([(0.62, -0.075), (0.95, -0.06), (1.25, -0.085), (1.34, -0.05), (1.36, 0), (1.34, 0.05), (1.25, 0.085), (0.95, 0.06), (0.62, 0.075)], 0.06, IRON, at=(0, 0, 0.15), turn=math.radians(40), soft=0.02))


def egg():
    e = Part("dish-0").turned([(0, 0), (0.42, 0), (0.44, 0.02), (0.4, 0.045), (0.2, 0.055), (0, 0.055)], "#fffaf0", wave=lambda a, r: r * (1 + 0.1 * math.sin(3 * a) + 0.06 * math.cos(5 * a + 1)))
    return e.ball(0.15, "#eeae35", at=(0.04, 0.03, 0.055), scale=(1, 1, 0.6))


def pancakes():
    p = Part("dish-1")
    for k in range(2): p.turned([(0, 0), (0.42, 0), (0.45, 0.03), (0.45, 0.05), (0.41, 0.08), (0.36, 0.085), (0, 0.085)], "#d99a4a" if k else "#e9c887", at=(0.02 * k, 0.015 * k, 0.085 * k))
    return p.slab(0.17, 0.17, 0.06, "#fbe8a4", corner=0.03, at=(0, 0, 0.17), turn=0.4, soft=0.02)


def soup():
    s = Part("dish-2").turned([(0, 0), (0.55, 0), (0.6, 0.1), (0, 0.1)], "#e8b765")
    for x, y, a in ((-0.25, 0.18, 0.2), (0.22, 0.24, 1), (0.28, -0.16, 2), (-0.14, -0.27, 0.6), (0.0, 0.02, 1.4)): s.turned([(0, 0), (0.115, 0), (0.12, 0.02), (0.11, 0.045), (0, 0.05)], "#e78a3c", at=(x, y, 0.085), turn=a, sides=20)
    for x, y, a in ((-0.38, -0.08, 0.5), (0.08, -0.42, 2), (0.0, 0.38, 1.1)): s.slab(0.16, 0.07, 0.05, "#f8efd8", corner=0.03, at=(x, y, 0.085), turn=a, soft=0.015)
    return s


def mushrooms():
    m = Part("dish-3")
    for x, y, a, k in ((-0.24, 0.14, 0.3, 1), (0.18, 0.24, 1.4, 0.9), (0.26, -0.14, 2.6, 1), (-0.08, -0.26, 4, 1.05), (-0.35, -0.2, 5, 0.75), (0.02, 0.0, 0.9, 0.85)):
        half = [(0.17 * math.cos(t), 0.12 * math.sin(t) + 0.02) for t in (math.pi * i / 12 for i in range(13))]
        m.carved([(p[0] * k, p[1] * k) for p in half + [(-0.05, 0), (-0.055, -0.13), (0.055, -0.13), (0.05, 0)]], 0.06, "#f3e2c2", at=(x, y, 0), turn=a, soft=0.018)
        m.carved([(p[0] * k * 1.06, p[1] * k * 1.1) for p in half] + [(-0.13 * k, 0.03 * k), (0, 0.095 * k), (0.13 * k, 0.03 * k)], 0.068, "#a9764a", at=(x, y, 0), turn=a, soft=0.012)
    return m


def spoon(name, handle, bowl, reach=6):
    """Stands with its bowl at the origin, and the handle leans to the front and right."""
    s = Part(name).turned([(0, -0.03), (0.13, 0.0), (0.2, 0.06), (0.215, 0.1), (0.195, 0.1), (0.12, 0.045), (0, 0.02)], bowl, scale=(1, 1.3, 1), turn=-0.5, tilt=0.35, sides=36)
    return s.rod([(0.07, -0.18, 0.1, 0.05), (0.2, -0.46, 0.3, 0.042), (0.5, -1.1, 0.75, 0.05), (0.78, -1.7, 1.17, 0.066), (0.84, -1.83, 1.26, 0.06), (0.87, -1.89, 1.3, 0.03)][:reach], handle)


def plate(name, rim):
    return (Part(name).turned([(0, 0), (0.3, 0), (0.34, 0.02), (0.52, 0.07), (0.54, 0.085), (0.52, 0.095), (0.44, 0.075)], rim)
            .turned([(0.44, 0.075), (0.36, 0.045), (0.32, 0.038), (0, 0.038)], "#dbe5e0"))


def counter():
    """The worktop from edge to edge, its top at 0, with a low tiled wall and a shelf for the plates at the back."""
    c = Part("counter").slab(26, 8.7, 0.12, "#d6a970", corner=0.05, at=(0, 0.95, -0.12), soft=0.03).slab(26, 8.4, 0.5, "#8d9a68", corner=0.02, at=(0, 1.0, -0.62), soft=0)
    for k in range(13): c.slab(1.86, 0.05, 0.34, "#9dab76", corner=0.02, at=(-12 + 2 * k, -3.22, -0.55), soft=0.02).slab(0.5, 0.06, 0.05, CREAM, corner=0.02, at=(-12 + 2 * k, -3.28, -0.34), soft=0.01)
    for k in range(6): c.slab(25.9, 0.02, 0.006, "#c1935b", corner=0.005, at=(0, -2.75 + 1.5 * k, 0), soft=0)
    c.slab(26, 0.2, 0.52, "#dccfae", corner=0.02, at=(0, 5.32, 0), soft=0)
    for k in range(30): c.slab(0.82, 0.06, 0.46, "#f3ead5" if k % 4 else "#a9bcb4", corner=0.02, at=(-12.6 + 0.87 * k, 5.21, 0.03), soft=0.02)
    return c.slab(26, 0.28, 0.07, "#b98450", corner=0.03, at=(0, 5.28, 0.52), soft=0.02)


def shelf():
    """Two steps for seven plates each."""
    s = Part("shelf").slab(9.3, 1.1, 0.12, "#a9713f", corner=0.08, at=(0, 0, 0.24), soft=0.03).slab(9.3, 1.1, 0.12, "#a9713f", corner=0.08, at=(0, 1.08, 0.64), soft=0.03)
    for x in (-4.3, 0, 4.3): s.slab(0.16, 0.9, 0.24, "#8a5a31", corner=0.04, at=(x, 0, 0), soft=0.02).slab(0.16, 0.9, 0.64, "#8a5a31", corner=0.04, at=(x, 1.08, 0), soft=0.02)
    return s


def hand():
    """The cook's spoon with an oven glove round its handle, drawn flat because the camera looks down on it."""
    h, lean = spoon("spoon", WOOD, WOOD, reach=3), math.radians(25)
    def glove(points, thick, color, x, y, z, soft):
        c, s = math.cos(lean), math.sin(lean); h.carved(points, thick, color, at=(0.62 + x * c - y * s, -1.34 + x * s + y * c, z), turn=lean, soft=soft)
    oval = lambda wide, long, power, turn=0: [(x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn)) for x, y in ((wide * math.copysign(abs(math.cos(t)) ** power, math.cos(t)), long * math.copysign(abs(math.sin(t)) ** power, math.sin(t))) for t in (2 * math.pi * (i + 0.5) / 48 for i in range(48)))]
    glove(oval(0.36, 0.52, 0.75), 0.34, GLOVE, 0, 0, 0.6, 0.12); glove(oval(0.135, 0.33, 0.9, 0.6), 0.26, GLOVE, -0.36, 0.02, 0.64, 0.1)
    glove(oval(0.4, 0.15, 0.4), 0.4, CREAM, 0, -0.56, 0.57, 0.07)
    return h


def herbs():
    h = Part("herbs").turned([(0, 0), (0.34, 0), (0.44, 0.62), (0.5, 0.64), (0.5, 0.76), (0.42, 0.76), (0.4, 0.68), (0, 0.68)], RUST).turned([(0.4, 0.69), (0, 0.72)], "#5a4030")
    for k in range(26):
        a, r = k * 2.4, 0.09 * math.sqrt(k); h.ball(0.15, ("#6f8a4a", "#86a05a", "#5f7a40")[k % 3], at=(r * math.cos(a), r * math.sin(a), 1.12 - 0.55 * r + 0.05 * (k % 3)))
    return h


def mill():
    return Part("mill").turned([(0, 0), (0.24, 0), (0.25, 0.1), (0.16, 0.34), (0.2, 0.62), (0.22, 0.7), (0.15, 0.76), (0.2, 0.9), (0.17, 1.04), (0.06, 1.08), (0.07, 1.16), (0, 1.2)], "#7a4a2a")


def probe():
    """A thermometer that stands in the pan."""
    p = Part("probe").rod([(0, 0, 0, 0.02), (0.05, 0.12, 0.42, 0.024)], STEEL)
    p.turned([(0, 0), (0.27, 0), (0.29, 0.02), (0.29, 0.07), (0.26, 0.09), (0.25, 0.08)], STEEL, at=(0.05, 0.12, 0.42)).turned([(0.25, 0.08), (0, 0.08)], CREAM, at=(0.05, 0.12, 0.42))
    p.carved(arc(0.14, 0.21, 20, 80), 0.012, GREEN, at=(0.05, 0.12, 0.498), soft=0).slab(0.2, 0.03, 0.02, INK, corner=0.01, at=(0.05 + 0.075, 0.12 + 0.085, 0.503), turn=math.radians(50), soft=0)
    return p


def tick(name, color): return Part(name).slab(0.085, 0.24, 0.035, color, corner=0.025, soft=0.008)


save([stove("stove", 4, 2), flame(), pan(), egg(), pancakes(), soup(), mushrooms(), hand(), spoon("ladle", STEEL, STEEL), plate("plate", "#c6d5d1"), counter(), shelf(), herbs(), mill(), probe(),
      tick("tick", "#7e9b9e"), tick("tick-cook", "#ecc067"), tick("tick-you", "#cfe3a6"), tick("tick-wait", "#d8603a")], sys.argv[1])
