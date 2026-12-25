"""The land, the line and the depot of the MFlashKV post: python railway.py OUT.glb

The line runs along x, y goes away from the reader and z is up. The stations stand every PITCH. A second track lies on the
reader's side of the first, and docs/javascripts/scene-mflashkv.js has the same measures.
"""
import math
import random
import sys

from shapes import Part, save  # first: it brings bmesh
import bmesh

PITCH, NEAR = 8, -3.9  # from station to station, and where the second track lies
DEPOT, DOOR = (30, 42, 4.4), 6.5  # where the depot stands, and how high over its floor the ropes leave it
HOOK = (-1.45, 4.45)  # where a rope ends over the near side of a track: y and height
WHEAT, STUBBLE, GRASS, MEADOW, EARTH = ("#e3bd6c", "#dcb360"), ("#ecd59c", "#e6cc8e"), ("#a9ae72", "#a2a86b"), ("#b9b87c", "#b3b276"), ("#c79f6c", "#bf9662")
WOOD, DARK, CREAM, STONE, BALLAST, STEEL, INK = "#8a6243", "#5b4330", "#fbf4e2", "#d9c9a6", "#bca988", "#8d8a80", "#3d3024"
BOXES = ("#d9a55c", "#e3b872", "#cf9450", "#ecca8e", "#d9a55c", "#c98d4b")

step = lambda a, b, v: (lambda k: k * k * (3 - 2 * k))(min(1, max(0, (v - a) / (b - a))))


def height(x, y):
    if y < 0: return -1.1 * step(5.8, 8.4, -y) + 0.12 * math.sin(x * 0.5 + y) * step(6.5, 9, -y)
    roll = 0.9 * math.sin(x * 0.13 + 0.6) + 0.6 * math.sin(x * 0.21 - y * 0.12) + 0.35 * math.sin(x * 0.37 + y * 0.3)
    far = 6 + 2.6 * math.sin(x * 0.07 + 1) + 1.6 * math.sin(x * 0.16 + 2.2)
    z = roll * step(6, 20, y) + 2.6 * step(8, 34, y) + far * step(38, 74, y) + (far + 5 * math.sin(x * 0.045)) * step(78, 120, y)
    hill = math.exp(-(((x - DEPOT[0]) / 11) ** 2 + ((y - DEPOT[1]) / 9) ** 2) * 0.8)
    return z * (1 - hill) + DEPOT[2] * hill


def land():
    rows = [-22, -19, -16, -13, -11, -9.6, -8.6, -7.8, -7, -6.4, -5.8, -3.8]
    rows += [1.9, 3, 4, 5, 6] + [6 + 0.95 * i for i in range(1, 34)] + [38 + 2 * i for i in range(1, 14)] + [66 + 4 * i for i in range(1, 16)]
    wide, first = 1.0, -70
    bm, grid = bmesh.new(), []
    for y in rows:
        off = step(5, 14, y)
        grid.append([bm.verts.new((x := first + i * wide + off * (2.2 * math.sin(y * 0.16) + 0.25 * y), y + off * 1.1 * math.sin(x * 0.17), height(x, y))) for i in range(201)])
    pick, tone = random.Random(4), {}
    for j in range(len(rows) - 1):
        for i in range(200):
            f = bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i])); y = rows[j]
            if -5.8 <= y < 1.9: tone[f] = BALLAST
            elif y < 5: tone[f] = MEADOW[0] if y > -7.8 else GRASS[0]
            elif y < 62:
                band = j // 6; field = (band, (i + 5 * band) // (9 + band % 3 * 3)); kind = random.Random(str(field)).choice((WHEAT, WHEAT, STUBBLE, GRASS, MEADOW, EARTH, GRASS)); tone[f] = kind[(i if hash(field) % 2 else j) % 2]
            else: tone[f] = GRASS[0] if (i // 14 + j) % 3 else MEADOW[0]
    bm.faces.index_update(); colors = {f.index: c for f, c in tone.items()}
    return Part("land")._add(bm, lambda f: colors[f.index], (0, 0, 0), 0, 0, 0, (1, 1, 1))


def beam(w, d):
    """The outline of a part that stands there many times: four corners, where a slab has 28."""
    return [(w / 2, d / 2), (-w / 2, d / 2), (-w / 2, -d / 2), (w / 2, -d / 2)]


def rails():
    """One PITCH of the line."""
    p = Part("rails")
    for k in range(16): p.carved(beam(0.24, 1.25), 0.09, WOOD, at=((k + 0.5) * 0.5 - PITCH / 2, 0, 0), soft=0)
    for y in (-0.38, 0.38): p.carved(beam(PITCH, 0.09), 0.1, STEEL, at=(0, y, 0.08), soft=0)
    return p


def platform():
    p = Part("platform").slab(5.6, 2.7, 0.34, STONE, corner=0.12, at=(0, 2.45, 0), soft=0.03).slab(5.6, 0.16, 0.03, CREAM, corner=0.02, at=(0, 1.25, 0.335), soft=0)
    for x in (-2.55, 2.55): p.rod([(x, 1.5, 0.3, 0.05), (x, 1.5, 1.5, 0.05)], DARK).ball(0.15, "#f7e3ae", at=(x, 1.5, 1.6), fine=2)
    return p


def mast():
    """It stands behind the line, carries the end of the rope over it, and has room for the name of the station at its left."""
    p, top = Part("mast"), HOOK[1] + 0.12
    p.slab(0.5, 0.5, 0.5, STONE, corner=0.05, at=(0, 1.4, 0)).slab(0.2, 0.2, 6.1, WOOD, corner=0.03, at=(0, 1.4, 0.1), soft=0.02)
    p.slab(0.17, 3.15, 0.17, WOOD, corner=0.03, at=(0, -0.1, top), soft=0.02).rod([(0, 1.4, 3.4, 0.055), (0, 0.45, top + 0.05, 0.055)], WOOD).rod([(0, 1.4, 6, 0.025), (0, -1.3, top + 0.15, 0.025)], INK)
    for z in (HOOK[1] + 0.02, HOOK[1] + 1.34): p.rod([(0, 1.4, z, 0.04), (-4.25, 1.4, z, 0.04)], INK)
    return pulley(p, HOOK[0])


def pulley(p, y):
    return p.turned([(0, -0.05), (0.2, -0.05), (0.2, -0.02), (0.13, 0), (0.2, 0.02), (0.2, 0.05), (0, 0.05)], INK, at=(0, y, HOOK[1]), tilt=math.pi / 2, turn=math.pi / 2, sides=28)


def gantry():
    """What makes the arm of a mast reach over the second track."""
    p, top = Part("gantry"), HOOK[1] + 0.12
    p.slab(0.17, 4, 0.17, WOOD, corner=0.03, at=(0, NEAR + 0.3, top), soft=0.02).rod([(0, 1.4, 6.1, 0.025), (0, NEAR - 1.3, top + 0.15, 0.025)], INK)
    return pulley(p, NEAR + HOOK[0])


def rope(name, s, y):
    """From the depot to station s, over the track at y."""
    a, b, points = (DEPOT[0] + (s - 3) * 1.1, DEPOT[1] - 3, DEPOT[2] + DOOR), (s * PITCH, y + HOOK[0], HOOK[1]), []
    for i in range(41): k = i / 40; points.append((*(a[j] + (b[j] - a[j]) * k - (4 * SAG * k * (1 - k) if j == 2 else 0) for j in range(3)), 0.035 + 0.05 * (1 - k)))
    return Part(name).rod(points, DARK, sides=6)


SAG = 1.5


def box(p, w, d, h, at, tone, turn=0, soft=0.03):
    p.slab(w, d, h, tone, corner=0.03, at=at, turn=turn, soft=soft)
    if soft: p.slab(w * 0.16, d + 0.015, h + 0.008, CREAM, corner=0.01, at=(at[0], at[1], at[2] - 0.002), turn=turn, soft=0)


def parcel(name, boxes, strap=True):
    """A few pieces, tied together. It hangs from the origin."""
    p = Part(name)
    if strap:
        p.slab(1.06, 0.58, 0.06, DARK, corner=0.05, at=(0, 0, -1.16), soft=0.015)
        for x in (-0.5, 0.5):
            for y in (-0.26, 0.26): p.rod([(x, y, -1.13, 0.018), (x * 0.62, y, -0.42, 0.018), (0, 0, -0.04, 0.018)], DARK, sides=8)
        p.turned([(0, -0.05), (0.07, -0.05), (0.07, 0.03), (0, 0.03)], INK, sides=16)
    for k in boxes: box(p, 0.5, 0.49, 0.36, PLACES[k], PIECE[k])
    return p


PLACES, PIECE = [(-0.255, 0, -1.1), (0.255, 0, -1.1), (0.0, 0, -0.74), (0, 0, -1.1)], ("#eeb04a", "#f4bf62", "#f0b754", "#f0b754")


def piece(name, tone):
    """One of them by itself, on its foot."""
    p = Part(name); box(p, 0.5, 0.49, 0.36, (0, 0, 0), tone); return p


def wrong():
    """A piece nobody asked for: rust, with a cross."""
    p = Part("wrong").slab(0.5, 0.49, 0.36, "#b5512f", corner=0.03)
    for turn in (-0.62, 0.62): p.slab(0.5, 0.02, 0.08, CREAM, corner=0.01, at=(0, -0.25, 0.14), roll=turn, soft=0)
    return p


def wagon():
    """An open one: the parcels go in from above."""
    p = Part("wagon").slab(2.5, 1.14, 0.14, INK, corner=0.04, at=(0, 0, 0.42)).slab(2.44, 1.16, 0.08, "#dfba8b", corner=0.03, at=(0, 0, 0.55), soft=0.015)
    for y in (-0.56, 0.56): p.slab(2.5, 0.08, 0.4, "#2f6672", corner=0.03, at=(0, y, 0.6), soft=0.02).slab(2.52, 0.1, 0.07, "#e0ac4a", corner=0.02, at=(0, y, 0.98), soft=0.015)
    for x in (-1.21, 1.21): p.slab(0.08, 1.2, 0.4, "#2f6672", corner=0.03, at=(x, 0, 0.6), soft=0.02).slab(0.34, 0.12, 0.1, INK, corner=0.03, at=(x * 1.12, 0, 0.44), soft=0.02)
    for x in (-0.78, 0.78):
        p.slab(0.9, 0.9, 0.12, "#54483c", corner=0.05, at=(x, 0, 0.3))
        for k in (-0.3, 0.3):
            for y in (-0.42, 0.42): p.turned([(0, -0.05), (0.22, -0.05), (0.24, 0), (0.22, 0.05), (0.12, 0.05), (0.1, 0.03), (0, 0.03)], "#d9cfb8", at=(x + k, y, 0.22), tilt=math.pi / 2, sides=20)
    return p


def store():
    """A small rack beside the line, full to the roof."""
    p, pick = Part("store").slab(3.5, 1.5, 0.3, STONE, corner=0.08).slab(3.3, 0.12, 3.9, "#6b4d36", corner=0.02, at=(0, 0.45, 0.3), soft=0), random.Random(2)
    for x in (-1.6, 0, 1.6): p.slab(0.14, 1.1, 3.95, WOOD, corner=0.02, at=(x, 0, 0.3), soft=0)
    for r in range(5):
        p.slab(3.3, 1.1, 0.09, WOOD, corner=0.02, at=(0, 0, 0.3 + r * 0.78), soft=0)
        for x in (-1.24, -0.8, -0.36, 0.36, 0.8, 1.24): p.slab(0.4, 0.7, 0.44 + 0.16 * pick.random(), pick.choice(BOXES), corner=0.02, at=(x, -0.12, 0.39 + r * 0.78), soft=0)
    return p.carved([(-1.05, 0), (0, 0.6), (1.05, 0), (1.05, 0.14), (0, 0.75), (-1.05, 0.14)], 3.9, "#5f6f6c", at=(-1.95, 0, 4.2), turn=math.pi / 2, tilt=math.pi / 2, soft=0.02)


def lantern():
    """Where the train looks ahead to."""
    p = Part("lantern").ball(0.25, "#ffd052").turned([(0.0, 0.34), (0.2, 0.26), (0.24, 0.16), (0.0, 0.16)], INK, sides=24).turned([(0, -0.3), (0.16, -0.27), (0.2, -0.17), (0, -0.17)], INK, sides=24)
    for a in (0, math.pi): p.rod([(0.2 * math.cos(a), 0.2 * math.sin(a), -0.2, 0.02), (0.28 * math.cos(a), 0.28 * math.sin(a), 0, 0.02), (0.2 * math.cos(a), 0.2 * math.sin(a), 0.2, 0.02)], INK, sides=8)
    return p


def arrows():
    """They stand at both sides of the lantern when the reader may move it."""
    p = Part("arrows")
    for k in (-1, 1): p.carved([(0.46 * k, -0.24), (0.86 * k, 0), (0.46 * k, 0.24)], 0.1, INK, at=(0, 0.05, 0), tilt=math.pi / 2, soft=0.025)
    return p


def hoist():
    """The end of a rope: a line with a hook, down from the origin."""
    return Part("hoist").rod([(0, 0, 0, 0.022), (0, 0, -1, 0.022)], DARK, sides=8).rod([(0, 0, -1, 0.035), (0.06, 0, -1.05, 0.035), (0.05, 0, -1.13, 0.035), (-0.03, 0, -1.15, 0.03), (-0.08, 0, -1.09, 0.02)], INK, sides=8)


def depot():
    """Racks full of pieces under one roof."""
    p, pick, wide, high = Part("depot"), random.Random(7), 16, 6
    p.slab(wide + 2.4, 7.4, 3.2, STONE, corner=0.2, at=(0, 0, -3), soft=0.05).slab(wide + 0.6, 0.3, high + 0.4, "#6b4d36", corner=0.02, at=(0, -1.7, 0.2), soft=0)
    for k in range(9): p.slab(0.16, 1.1, high + 0.5, WOOD, corner=0.02, at=((k - 4) * 2.02, -2.2, 0.2), soft=0)
    for k in range(7): p.slab(wide + 0.4, 1.1, 0.1, WOOD, corner=0.02, at=(0, -2.2, 0.2 + k), soft=0)
    for r in range(6):
        for c in range(24):
            if pick.random() < 0.05: continue
            x = (c // 3 - 3.5) * 2.02 + (c % 3 - 1) * 0.61
            p.slab(0.54, 0.8, 0.5 + 0.28 * pick.random(), pick.choice(BOXES), corner=0.02, at=(x, -2.25, 0.3 + r), soft=0)
    p.slab(wide + 0.6, 4.6, high + 0.4, "#c9ae84", corner=0.05, at=(0, 0.75, 0.2), soft=0)
    p.carved([(-3.9, 0), (0, 1.9), (3.9, 0), (3.9, 0.28), (0, 2.22), (-3.9, 0.28)], wide + 2, "#5f6f6c", at=(-wide / 2 - 1, 0, high + 0.55), turn=math.pi / 2, tilt=math.pi / 2, soft=0.03)
    return p.carved([(-3.3, 0), (0, 1.62), (3.3, 0)], wide + 0.6, "#c9ae84", at=(-wide / 2 - 0.3, 0, high + 0.55), turn=math.pi / 2, tilt=math.pi / 2, soft=0)


def crane():
    """The arm of the wagon, one long, from the origin away along y."""
    return Part("crane").rod([(0, 0, 0, 0.07), (0, -1, 0, 0.05)], "#d9992f").ball(0.1, INK, fine=2)


def puff():
    p = Part("puff")
    for x, y, z, r in ((0, 0, 0, 0.3), (0.24, 0.05, 0.06, 0.22), (-0.24, 0, 0.02, 0.21), (0.05, -0.12, 0.2, 0.22)): p.ball(r, "#fffaf0", at=(x, y, z), fine=2)
    return p


def tuft():
    """Ripe grass at the reader's side of the line."""
    p, pick = Part("tuft"), random.Random(3)
    for k in range(7):
        a, lean, high = pick.random() * 6.3, 0.1 + 0.3 * pick.random(), 0.45 + 0.5 * pick.random(); x, y = 0.16 * math.cos(a), 0.16 * math.sin(a)
        p.rod([(x, y, -0.1, 0.02), (x * (1 + lean), y * (1 + lean), high * 0.6, 0.016), (x * (1 + 4 * lean), y * (1 + 4 * lean), high, 0.012)], pick.choice(("#a9a45c", "#c2b465", "#d3b25c")), sides=3)
        p.ball(0.05, pick.choice(("#e0b860", "#ecca82", "#fbf4e2")), at=(x * (1 + 4 * lean), y * (1 + 4 * lean), high), scale=(1, 1, 2), fine=1)
    return p


def fence():
    """One PITCH of a low fence along the meadow."""
    p = Part("fence")
    for k in range(4): p.carved(beam(0.13, 0.13), 0.95, "#a98a63", at=((k - 1.5) * 2, 0, -0.15), soft=0.02)
    for z in (0.35, 0.62): p.carved(beam(PITCH, 0.06), 0.1, "#b99a70", at=(0, 0.02, z), soft=0)
    return p


def cloud():
    p = Part("cloud")
    for x, z, r in ((-2.6, 0, 0.8), (-1.5, 0.35, 1.2), (0, 0.6, 1.6), (1.6, 0.3, 1.25), (2.8, 0, 0.85)): p.ball(r, "#fffaf0", at=(x, 0, z), scale=(1.25, 0.7, 0.62), fine=3)
    return p


if __name__ == "__main__":
    ropes = [rope(f"rope-{s}", s, 0) for s in range(1, 7)] + [rope(f"rope-{s}-near", s, NEAR) for s in range(2, 7)]
    save([land(), rails(), platform(), mast(), gantry(), *ropes, tuft(), fence(), depot(), store(), wagon(), crane(), hoist(), lantern(), arrows(), puff(), cloud(),
          parcel("parcel", (0, 1, 2)), parcel("two", (0, 1)), parcel("one", (3,)), piece("piece", PIECE[1]), piece("lit", "#ffd23c"), wrong(), Part("spark").ball(0.4, "#ffc62e", fine=2)], sys.argv[1])
