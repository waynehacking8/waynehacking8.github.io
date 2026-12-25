"""The stadium of the CUDA post: python stand.py OUT.glb

A seat is 0.2 wide, a row rises 0.2 over 0.28, and a section has 8 rows of 32. The reader is at -y.
"""
import math
import sys

from shapes import Part, save
import bmesh

NAVY, BLUE, PALE, CREAM, GOLD, BLANK = "#24465f", "#5b8ca3", "#bcd6d6", "#fbf0d6", "#f2b13c", "#fffaf0"
STONE, LIGHT, STEP, DARK = "#a99368", "#c9b48a", "#a8916a", "#4d4033"
RUST, GREEN, BOX, INSIDE, STORE = "#bf5230", "#2f9462", "#b98550", "#6d4a2a", "#dfe3d8"
SEAT, RISE, DEEP, ROWS, WIDE = 0.2, 0.2, 0.28, 8, 6.4
SIDE = dict(turn=math.pi / 2, tilt=math.pi / 2)  # an outline of (depth, height) runs along x


def block(p, w, d, h, color, at, soft=0.02): return p.carved([(-w / 2, 0), (w / 2, 0), (w / 2, d), (-w / 2, d)], h, color, at=at, soft=soft)


def person(name, shirt, skin, hair):
    """One of thousands: few triangles, for the card hides most of it."""
    p = Part(name).carved([(-0.08, 0), (0.08, 0), (0.058, 0.175), (-0.058, 0.175)], 0.09, shirt, at=(0, 0.045, 0), tilt=math.pi / 2, soft=0)
    head = bmesh.new(); bmesh.ops.create_icosphere(head, subdivisions=1, radius=0.05)
    return p._add(head, lambda f: hair if f.calc_center_median().z + f.calc_center_median().y > 0.012 else skin, (0, 0, 0.215), 0, 0, 0, (1, 1, 1.1))


def card(name, face):
    """Its picture looks at the reader, its blank side away, and it turns about its middle."""
    b = bmesh.new(); bmesh.ops.create_cube(b, size=1); b.normal_update()
    return Part(name)._add(b, lambda f: face if f.normal.y < -0.5 else BLANK, (0, 0, 0), 0, 0, 0, (0.188, 0.012, 0.206))


def terrace():
    """Eight steps, and in front of them a walk behind a wall."""
    steps = [(ROWS * DEEP - 0.14, -0.3)]
    for r in reversed(range(ROWS)): steps += [((r + 1) * DEEP - 0.14, r * RISE), (r * DEEP - 0.14, r * RISE)]
    p = Part("terrace").carved(steps + [(-0.14, -0.3)], WIDE, STEP, at=(-WIDE / 2, 0, 0), soft=0.01, **SIDE)
    block(p, WIDE + 0.6, 0.72, 0.75, STONE, (0, -0.8, -0.95))
    block(p, WIDE + 0.6, 0.1, 1.0, LIGHT, (0, -0.86, -0.95))
    return block(p, WIDE + 0.6, 0.14, 0.09, NAVY, (0, -0.88, 0.02), 0.03)


def aisle():
    steps = [(ROWS * DEEP - 0.14, -0.3)]
    for r in reversed(range(ROWS * 2)): steps += [((r + 1) * DEEP / 2 - 0.14, (r - 0.5) * RISE / 2), (r * DEEP / 2 - 0.14, (r - 0.5) * RISE / 2)]
    return Part("aisle").carved(steps + [(-0.14, -0.3)], 0.6, LIGHT, at=(-0.3, 0, 0), soft=0.008, **SIDE)


def rim(): return block(block(Part("rim"), WIDE + 0.6, 0.25, 1.6, LIGHT, (0, 0, -1.2)), WIDE + 0.6, 0.31, 0.12, NAVY, (0, -0.03, 0.38), 0.03)


def pennant(name, color):
    wave = [(0.03 + 0.07 * i, 0.06 * math.sin(i * 0.8) * i / 10) for i in range(11)]
    p = Part(name).rod([(0, 0, 0, 0.028), (0, 0, 1.25, 0.022)], DARK, sides=8)
    cloth = bmesh.new(); ends = [[cloth.verts.new((x, y + side, 1.2 - k * 0.5 + (0.25 * i / 10) * (1 if k else -1))) for k in (0, 1) for side in (0, 0.012)] for i, (x, y) in enumerate(wave)]
    for a, b in zip(ends, ends[1:]):
        for q in ((0, 1), (1, 3), (3, 2), (2, 0)): cloth.faces.new((a[q[0]], a[q[1]], b[q[1]], b[q[0]]))
    cloth.faces.new(ends[-1][:2] + ends[-1][:1:-1]); bmesh.ops.recalc_face_normals(cloth, faces=cloth.faces)
    return p._add(cloth, lambda f: color, (0, 0, 0), 0, 0, 0, (1, 1, 1))


def megaphone():
    """On three legs, it calls along +y and up."""
    p, way = Part("megaphone"), dict(at=(0, 0, 1.75), tilt=math.radians(-68))
    p.turned([(0, -0.75), (0.2, -0.75), (0.26, -0.71), (0.26, -0.55), (0.2, -0.5)], NAVY, **way).turned([(0.2, -0.5), (0.24, -0.46), (0.27, 0.1)], GOLD, **way)
    p.turned([(0.27, 0.1), (0.36, 0.5), (0.52, 0.9), (0.78, 1.25)], CREAM, **way).turned([(0.78, 1.25), (0.86, 1.3), (0.88, 1.36), (0.82, 1.38), (0.74, 1.28)], GOLD, **way)
    p.turned([(0.74, 1.28), (0.48, 0.9), (0.2, 0.4), (0, 0.3)], DARK, **way)
    for a in (90, 210, 330): c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); p.rod([(c * 0.75, s * 0.75, 0, 0.05), (c * 0.08, s * 0.08, 1.55, 0.04)], DARK, sides=12)
    return p


def box():
    """Eight cards stand in it side by side; the front is low, so that they show."""
    p = block(Part("box"), 1.66, 0.3, 0.03, INSIDE, (0, -0.15, 0), 0)
    for y, h in ((0.12, 0.25), (-0.15, 0.13)): block(p, 1.66, 0.03, h, BOX, (0, y, 0), 0)
    for x in (-0.815, 0.815): block(p, 0.03, 0.24, 0.25, BOX, (x, -0.12, 0), 0)
    return p


def lid():
    """Its hinge is at the back."""
    p = block(Part("lid"), 1.68, 0.32, 0.03, BOX, (0, -0.32, 0), 0)
    block(p, 1.68, 0.02, 0.14, BOX, (0, -0.32, -0.13), 0)
    return block(p, 0.3, 0.325, 0.006, CREAM, (0, -0.323, 0.03), 0)


def way():
    """One length of the belt from the store to the stand; it runs along x."""
    p = block(Part("way"), 1, 0.4, 0.1, DARK, (0, -0.2, 0.12), 0)
    for y in (-0.25, 0.2): block(p, 1, 0.05, 0.2, NAVY, (0, y, 0.06), 0)
    for y in (-0.22, 0.16): block(p, 0.08, 0.06, 0.12, NAVY, (0, y, 0), 0)
    return p


def store():
    """The faraway store: six columns of five shelves behind an open front, under a long roof."""
    p, w, d = Part("store"), 11.0, 1.0
    block(p, w, 0.12, 3.75, LIGHT, (0, d, 0)); block(p, w, d, 0.2, STONE, (0, 0, 0))
    for i in range(7): block(p, 0.1, d, 3.6, STORE, ((i - 3) * 1.8, 0, 0.1))
    for i in range(1, 5): block(p, w - 0.2, d - 0.1, 0.06, STORE, (0, 0.02, 0.14 + i * 0.68))
    p.carved([(-0.35, 0), (d + 0.35, 0), (d / 2 + 0.05, 0.85), (d / 2 - 0.05, 0.85)], w + 0.6, NAVY, at=(-w / 2 - 0.3, 0, 3.7), soft=0.03, **SIDE)
    return block(p, w + 0.62, 0.08, 0.1, GOLD, (0, -0.4, 3.66))


def shelf():
    """The small shelf of a section, on its front wall: a board on two feet for eight cards."""
    p = block(Part("shelf"), 1.86, 0.3, 0.06, GOLD, (0, -0.15, 0.08))
    block(p, 1.86, 0.04, 0.3, GOLD, (0, 0.13, 0.08))
    for x in (-0.91, 0.91): block(p, 0.05, 0.3, 0.32, GOLD, (x, -0.15, 0.02))
    return p


def ready(): return block(Part("ready"), WIDE, 0.17, 0.1, GREEN, (0, -0.085, 0), 0.03)


def bar():
    """What the reader pulls: a rail along the front of the boxes, with a knob to hold."""
    p = Part("bar").rod([(-3.45, 0, 0.16, 0.05), (3.45, 0, 0.16, 0.05)], GOLD, sides=10)
    for x in (-3.45, 3.45): p.ball(0.1, GOLD, at=(x, 0, 0.16), fine=2)
    p.turned([(0, 0.02), (0.42, 0.02), (0.46, 0.08), (0.46, 0.2), (0.4, 0.28), (0, 0.3)], GOLD, sides=32)
    for way in (1, -1): p.carved([(-0.17, way * 0.07), (0.17, way * 0.07), (0, way * 0.3)], 0.03, NAVY, at=(0, 0, 0.29), soft=0)
    return p


save([person("fan-a", "#8a6d57", "#e6b48c", "#3d2a1e"), person("fan-b", "#b8a37c", "#a5704f", "#2e211a"), person("fan-c", "#6f8791", "#e6b48c", "#7a4a2f"), person("fan-d", "#d3b98f", "#d39a72", "#4d3526"),
      card("card-navy", NAVY), card("card-blue", BLUE), card("card-pale", PALE), card("card-cream", CREAM), card("card-gold", GOLD), card("card-rust", RUST),
      terrace(), aisle(), rim(), pennant("pennant-gold", GOLD), pennant("pennant-blue", BLUE), megaphone(),
      box(), lid(), way(), store(), shelf(), ready(), bar()], sys.argv[1])
