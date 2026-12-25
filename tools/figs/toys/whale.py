"""The picture the stadium of the CUDA post shows, one pixel a seat: python whale.py OUT.png

It is drawn large and then read at the place of every seat, so the aisles and walks cut it and do not stretch it.
"""
import math
import sys

from PIL import Image, ImageDraw

COLORS = {"navy": "#24465f", "blue": "#5b8ca3", "pale": "#bcd6d6", "cream": "#fbf0d6", "gold": "#f2b13c"}
COLUMNS, ROWS, SIDE = 96, 48, 32  # the three sections in the middle, and one more at each side
SEAT, ROW, AISLE, WALK = 0.2, 0.232, 0.6, 0.35
WIDE, HIGH, K = 36.0, 16.0, 60  # the drawing, in the stand's units, and its pixels for one

big = Image.new("RGB", (int(WIDE * K), int(HIGH * K)), COLORS["gold"]); pen = ImageDraw.Draw(big)
at = lambda x, y: ((x + WIDE / 2) * K, (HIGH - y) * K)  # x from the middle, y up from the lowest row


def shape(points, color): pen.polygon([at(*p) for p in points], fill=COLORS[color])
def disc(x, y, r, color, tall=1.0): (a, b), (c, d) = at(x - r, y + r * tall), at(x + r, y - r * tall); pen.ellipse((a, b, c, d), fill=COLORS[color])


def curve(knots, steps=24):
    """A smooth closed line through the knots."""
    out, n = [], len(knots)
    for i in range(n):
        a, b, c, d = (knots[(i + j) % n] for j in (-1, 0, 1, 2))
        for s in range(steps):
            t = s / steps; out.append(tuple(0.5 * (2 * b[k] + (c[k] - a[k]) * t + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t * t + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t ** 3) for k in (0, 1)))
    return out


def sea(level, high, long, shift, color): shape([(-WIDE / 2, -1)] + [(x / 10, level + high * math.sin((x / 10 + shift) * 2 * math.pi / long)) for x in range(int(-WIDE * 5), int(WIDE * 5) + 1)] + [(WIDE / 2, -1)], color)


DX, DY = -2.4, -2.0  # where the whale lies: what it blows out stands in one section, and its belly reaches the lowest tier
whale = lambda knots, color: shape(curve([(x + DX, y + DY) for x, y in knots]), color)
sea(1.6, 0.3, 5.4, 0.6, "pale")
# The whale: its body, its tail, its belly, an eye and a fin.
whale([(-6.9, 5.6), (-6.4, 8.0), (-4.0, 9.7), (-0.8, 9.6), (2.0, 8.0), (4.1, 7.2), (5.6, 8.4), (6.2, 9.8), (6.9, 9.4), (6.6, 7.0), (5.0, 4.6), (1.6, 2.4), (-3.0, 1.9), (-6.0, 3.2)], "navy")
whale([(6.2, 9.2), (4.9, 10.2), (3.9, 11.9), (5.3, 12.1), (6.5, 11.0), (7.9, 11.8), (9.3, 11.3), (8.2, 9.8), (6.9, 9.0)], "navy")
whale([(-6.75, 5.0), (-4.6, 5.3), (-1.8, 4.6), (0.6, 3.0), (1.4, 2.0), (-3.0, 1.2), (-6.4, 2.6)], "cream")
disc(-4.9 + DX, 7.15 + DY, 0.5, "cream")
whale([(-1.6, 5.4), (0.4, 5.0), (1.5, 3.2), (1.2, 2.6), (-0.6, 3.4)], "blue")
# What it blows out.
for way in (-1, 1): whale([(-3.3 + way * x, y) for x, y in [(0.1, 9.7), (0.35, 11.2), (1.1, 12.0), (1.85, 11.5), (2.05, 10.6), (1.45, 11.1), (0.95, 11.05), (0.6, 9.75)]], "pale")
sea(0.05, 0.42, 4.6, 0.5, "blue")

out = Image.new("RGB", (COLUMNS + 2 * SIDE, ROWS)); names = {tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)): c for c in COLORS.values()}
for c in range(out.width):
    section, seat = divmod(c - SIDE, 32); x = (section - 1) * (32 * SEAT + AISLE) + (seat - 15.5) * SEAT
    for r in range(ROWS):
        tier, row = divmod(r, 8); y = tier * (8 * ROW + WALK) + (row + 0.5) * ROW; (a, b), (d, e) = at(x - SEAT / 2, y + ROW / 2), at(x + SEAT / 2, y - ROW / 2)
        out.putpixel((c, ROWS - 1 - r), max(big.crop((int(a), int(b), int(d), int(e))).getcolors(4096))[1])
assert {p for _, p in out.getcolors()} <= set(names); out.save(sys.argv[1], optimize=True)
if len(sys.argv) > 2: big.save(sys.argv[2])
