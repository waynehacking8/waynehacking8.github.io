"""Draws the blog's own figures as SVG: soft bands, small dots, hairlines and a dot that runs the route.

The look follows the "Two feedback loops" figure of anthropic.com/institute/scaling-agents in this site's
paper colours. A thing is a dot with its name beside it, a fixed path or a boundary is a wide soft band, a
step is a hairline with a small chevron half way. No boxes, no dashed frames.

A figure is a function draw(f) that is called twice: for the page width (920 units) and, with f.phone true,
for a phone column (350 units), so its text is never scaled down. save() writes NAME.svg and NAME.phone.svg;
hooks/figures.py puts both into the page where a post has <img src="NAME.svg">.
"""
import html
import math
import pathlib

ASSETS = pathlib.Path(__file__).resolve().parents[2] / "docs/assets/blog"
PAPER, INK, MUTED, RUST = "#faf1dc", "#3a2c1c", "#6b5840", "#b14a30"
SAND, CLAY, LINE, PALE = "#e8d6aa", "#f0ccb4", "#e3d1aa", "#f2e5c4"
TONE = {"sand": SAND, "clay": CLAY, "pale": PALE, "rust": RUST, "ink": MUTED, "line": LINE}
# what a dot stands for: fill, ring
DOT = {"model": (RUST, None), "code": (MUTED, None), "out": (PAPER, MUTED), "key": (PAPER, RUST)}
NAME, NOTE, TITLE = 17, 14.5, 20
R = 8.5


def esc(s):
    return html.escape(str(s), quote=False)


def width(s, size=NOTE):
    """Width of a text in Mulish, near enough to set the next thing beside it."""
    return size * math.fsum(0.3 if c in "iljtfr.,:;'| ()" else 0.84 if c in "mwMW" else 0.66 if c.isupper() else 0.53 for c in s)


def lines(notes):
    return [n for n in ([notes] if isinstance(notes, str) else notes) if n]


def num(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


class Fig:
    def __init__(self, w, phone):
        self.w, self.h, self.phone = w, 0, phone
        self.at, self.layers = {}, {k: [] for k in ("band", "line", "run", "dot", "text")}

    # ---------- text ----------
    def text(self, x, y, s, size=NOTE, color=MUTED, bold=False, anchor="start", italic=False):
        """`s` may be a list of lines."""
        rows = 1 if isinstance(s, str) else len(s)
        self.h = max(self.h, y + (rows - 1) * size * 1.28 + 8)
        for i, line in enumerate([s] if isinstance(s, str) else s):
            extra = (' font-weight="600"' if bold else "") + (' font-style="italic"' if italic else "")
            extra += f' text-anchor="{anchor}"' if anchor != "start" else ""
            self.layers["text"].append(f'<text x="{num(x)}" y="{num(y + i * size * 1.28)}" font-size="{num(size)}" fill="{color}"{extra}>{esc(line)}</text>')

    def title(self, s, phone=None):
        self.text(0, 20, phone or s if self.phone else s, TITLE - self.phone, INK, True)

    def head(self, x, y, name, notes=()):
        """Heading of a row or a part."""
        self.text(x, y, name, NAME + 1, INK, True)
        self.text(x, y + 22, list(notes))

    def key(self, items, x=0, y=50):
        """One line that says what the dots and bands stand for: [(role or tone, text)]."""
        for role, s in items:
            wide = 22 + width(s) + 22
            if x and x + wide - 22 > self.w - 8:
                x, y = 0, y + 22
            if role in DOT:
                self.mark(x + 7, y - 5, role, 5.5)
            elif role in ("dash", "risk"):
                self.layers["line"].append(f'<path d="M{num(x)} {num(y - 5)}h16" {self.stroke(True, *((RUST, 1.6) if role == "risk" else (INK, 1)))}/>')
            else:
                self.layers["band"].append(f'<rect x="{num(x)}" y="{num(y - 11)}" width="15" height="12" rx="3" fill="{TONE[role]}"/>')
            self.text(x + 22, y, s)
            x += wide

    def rule(self, y, x1=0, x2=None):
        self.layers["band"].append(f'<path d="M{num(x1)} {num(y)}H{num(self.w if x2 is None else x2)}" stroke="{LINE}"/>')

    # ---------- dots ----------
    def mark(self, x, y, role, r=R):
        fill, ring = DOT[role]
        halo = f'<circle cx="{num(x)}" cy="{num(y)}" r="{num(r + 3)}" fill="{PAPER}"/>' if r == R else ""
        size = r if ring is None else r - 1
        self.layers["dot"].append(f'{halo}<circle cx="{num(x)}" cy="{num(y)}" r="{num(size)}" fill="{fill}"' + (f' stroke="{ring}" stroke-width="2"/>' if ring else "/>"))

    def node(self, key, x, y, role, name="", notes=(), side="below", gap=None):
        """A dot with its name and notes. side: below, above, right, left."""
        self.at[key] = (x, y)
        self.mark(x, y, role)
        self.label(x, y, name, notes, side, gap)

    def label(self, x, y, name, notes=(), side="below", gap=None):
        notes = lines(notes)
        if side in ("below", "above"):
            top = y + (gap or 34) if side == "below" else y - (gap or 24) - len(notes) * NOTE * 1.28
            anchor = "middle"
        else:
            gap = gap or 22
            x, anchor = (x + gap, "start") if side == "right" else (x - gap, "end")
            top = y + 5.5 - len(notes) * NOTE * 0.64
        self.text(x, top, name, NAME, INK, True, anchor)
        self.text(x, top + 19.5, notes, anchor=anchor)

    def put(self, nodes, *places):
        """Places nodes {key: (role, name, notes)}: (key, x, y, side) for each."""
        for key, x, y, side in places:
            role, name, notes = nodes[key]
            self.node(key, x, y, role, name, notes, side)

    def lanes(self, nodes, order, edges, y=104, tx=None, bands=(), extra=None):
        """Phone layout, one node a row: order [(key, lane)], edges [(a, b, options)], bands [(tone, a, b)].

        A line leaves its row sideways and runs down the lane of the lower node, so it never meets a text.
        `extra` {key: notes} replaces notes where the wide drawing says it on a line. Returns the last y."""
        tx = tx or 24 + 40 * max(lane for _, lane in order) + 32
        for key, lane in order:
            role, name, notes = nodes[key]
            notes = lines((extra or {}).get(key, notes))
            x = 24 + 40 * lane
            self.at[key] = (x, y)
            self.mark(x, y, role)
            self.label(tx - 22, y - 3 + (len(notes) - 1) * NOTE * 0.64 if notes else y, name, notes, "right")
            y += 46 + 18.5 * max(1, len(notes))

        def route(a, b):
            (ax, ay), (bx, by) = self.at[a], self.at[b]
            return [a, b] if ax == bx else [a, (bx, ay), b] if bx > ax else [a, (ax, by), b]
        for tone, *keys in bands:
            for a, b in zip(keys, keys[1:]):
                self.band(route(a, b), tone, r=20)
        for a, b, *opt in edges:
            self.line(*route(a, b), r=16, **(opt[0] if opt else {}))
        return y

    # ---------- lines ----------
    def pts(self, route):
        return [self.at.get(p, p) for p in route]

    def d(self, pts, r=22, closed=False, trim=(0, 0)):
        """Path data of a polyline with rounded corners."""
        pts = [tuple(p) for p in pts]
        self.h = max(self.h, *(p[1] + 16 for p in pts))

        def toward(a, b, dist):
            n = math.dist(a, b) or 1
            return a[0] + (b[0] - a[0]) * dist / n, a[1] + (b[1] - a[1]) * dist / n
        if trim[0]:
            pts[0] = toward(pts[0], pts[1], trim[0])
        if trim[1]:
            pts[-1] = toward(pts[-1], pts[-2], trim[1])
        n, out = len(pts), []
        corners = range(n) if closed else range(1, n - 1)
        if not closed:
            out.append(f"M{num(pts[0][0])} {num(pts[0][1])}")
        for i in corners:
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if not cross:
                out.append(f"{'L' if out else 'M'}{num(b[0])} {num(b[1])}")
                continue
            q = min(r, math.dist(a, b) / 2, math.dist(b, c) / 2)
            s, e = toward(b, a, q), toward(b, c, q)
            out.append(f"{'L' if out else 'M'}{num(s[0])} {num(s[1])}A{num(q)} {num(q)} 0 0 {int(cross > 0)} {num(e[0])} {num(e[1])}")
        out.append("Z" if closed else f"L{num(pts[-1][0])} {num(pts[-1][1])}")
        return "".join(out)

    def stroke(self, dash=False, color=INK, width=1):
        return f'fill="none" stroke="{color}" stroke-width="{num(width)}"' + (' stroke-dasharray="4 4"' if dash else "")

    def band(self, route, tone="sand", w=30, r=40, closed=False, cap="round"):
        d = self.d(self.pts(route), r, closed)
        self.layers["band"].append(f'<path d="{d}" fill="none" stroke="{TONE[tone]}" stroke-width="{num(w)}" stroke-linecap="{cap}"/>')

    def area(self, x, y, w, h, tone="pale", r=15):
        self.h = max(self.h, y + h)
        self.layers["band"].append(f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="{num(r)}" fill="{TONE[tone]}"/>')

    def bar(self, x1, x2, y, tone="sand", h=22, s="", color=None, r=4, size=NOTE):
        """A flat piece of a time line or a chart, with text inside it."""
        self.area(x1, y - h / 2, x2 - x1, h, tone, r)
        if s:
            self.text((x1 + x2) / 2, y + size * 0.34, s, size, color or (PAPER if tone in ("rust", "ink") else INK), anchor="middle")

    def chevron(self, a, b, t=0.5, color=INK):
        x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        turn = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        self.layers["line"].append(f'<path d="M-3 -5L3 0L-3 5" transform="translate({num(x)} {num(y)}) rotate({num(turn)})" fill="none" stroke="{color}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>')

    def line(self, *route, s="", at=None, t=0.5, dash=False, r=22, off=None, anchor=None, color=INK, arrow=True, closed=False, trim=True):
        """A step. `at` picks the leg that carries chevron and label (default: the longest one),
        `off` moves the label from the chevron (default: above a level leg, right of an upright one)."""
        pts = self.pts(route)
        ends = tuple(R + 5 if trim and p in self.at else 0 for p in (route[0], route[-1]))
        self.layers["line"].append(f'<path d="{self.d(pts, r, closed, (0, 0) if closed else ends)}" {self.stroke(dash, color, 1.6 if color == RUST else 1)}/>')
        legs = list(zip(pts, pts[1:] + (pts[:1] if closed else [])))
        a, b = legs[at] if at is not None else max(legs, key=lambda leg: math.dist(*leg))
        if arrow:
            self.chevron(a, b, t, color)
        if s:
            level = abs(b[0] - a[0]) >= abs(b[1] - a[1])
            dx, dy = off or ((0, -12) if level else (12, 5))
            x, y = a[0] + (b[0] - a[0]) * t + dx, a[1] + (b[1] - a[1]) * t + dy
            self.text(x, y, s, color=INK if color == INK else color, anchor=anchor or ("middle" if level and not dx else "start" if dx >= 0 else "end"))

    def run(self, *route, dur=6, n=1, r=22, closed=False, color=INK, size=5):
        """A dot that travels the route again and again (hidden when the reader asked for less motion)."""
        d = self.d(self.pts(route), r, closed)
        for i in range(n):
            self.layers["run"].append(f'<circle class="fig-run" r="{num(size)}" fill="{color}"><animateMotion dur="{num(dur)}s" begin="{num(-i * dur / n)}s" repeatCount="indefinite" path="{d}"/></circle>')

    def svg(self):
        body = "".join("".join(self.layers[k]) for k in ("band", "line", "run", "dot", "text"))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {num(self.w)} {num(self.h)}" width="{num(self.w)}" height="{num(self.h)}" '
                f'font-family="\'Mulish\', \'Avenir Next\', sans-serif">{body}</svg>\n')


def save(name, draw):
    """Writes name.svg and name.phone.svg (name: folder/file); the height follows what is drawn."""
    out = ASSETS / f"{name}.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    for path, f in ((out, Fig(920, False)), (out.with_suffix(".phone.svg"), Fig(350, True))):
        draw(f)
        path.write_text(f.svg(), encoding="utf-8")
