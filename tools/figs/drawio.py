"""Tiny writer for draw.io (diagrams.net) files with hand-placed geometry, exported to PNG by the draw.io CLI.

Notation follows the C4 model review checklist (c4model.com/diagrams/checklist): every element has a name,
a [technology] and a one-line job; every arrow is one-way and labelled with its intent; every diagram has a legend.
save() prints what breaks these rules (problems()). Test: scripts/tests/test_drawio.py
"""
import base64
import html
import pathlib
import re
import subprocess
import sys
import urllib.request

DRAWIO = pathlib.Path.home() / "Applications/draw.io.app/Contents/MacOS/draw.io"
CACHE = pathlib.Path.home() / ".cache/drawio-icons"

PAPER, INK, BODY, MUTED = "#faf1dc", "#3a2c1c", "#4a3a28", "#6b5840"
BLUE, TINT, ZONE, LINE, RED, GRID = "#8f4512", "#f6dcc6", "#f5e8c9", "#d9a07a", "#B14A30", "#e3d1aa"
PLANNED = "#a0703c"  # not built yet: dashed, still readable on a projector (3:1 on white)
ARROW, AMBER = "#8a7454", "#A87B12"
# The look follows the figures in Anthropic's "Building effective agents": pastel fills with a matching
# hairline, names in the role colour, thin grey arrows with open heads, no frames around legends.
# box kind: fill, border, name colour, corner radius
KINDS = {"svc": ("#f2e2bd", "#d0b375", "#7a3a0c", 8), "model": ("#ebe7c3", "#b9b370", "#565417", 8),
         "ext": ("#f6dcc6", "#d9a07a", "#8f4512", 24), "opt": ("#faf1dc", PLANNED, "#7a3a0c", 8),
         "risk": ("#f8dfa0", "#c8962e", "#6e4a00", 8), "zone": (ZONE, GRID, MUTED, 14)}
# edge kind: colour, dashed, width
EDGES = {"flow": (ARROW, 0, 1.6), "opt": (PLANNED, 1, 1.6), "risk": (AMBER, 1, 1.6), "hot": (RED, 0, 4)}
FONT = "Open Sans,Noto Sans TC"  # match the host document's fonts; override per project
# Type sizes in canvas px. Each figure's canvas is sized from its slide box at about 0.73 pt per px
# (canvas W = slide box width in pt / 0.73; 848 px for an 8.6 in box), so SMALL lands at about 10 pt on the slide, never under the 9 pt floor.
NAME, JOB, SMALL, ZONE_PX = 17, 15, 14, 16
MAX_BOXES = 15
EXPORT_W = 2000  # PNG width; Google Slides keeps images up to about 2048 px wide and resamples anything wider


def icon_uri(name, color=BLUE):
    """Material Design Icon as a data URI (cached, so exports do not need the network)."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{name}-{color[1:]}.svg"
    if not f.exists():
        url = f"https://api.iconify.design/mdi/{name}.svg?color=%23{color[1:]}&width=48&height=48"
        f.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=20).read())
    return "data:image/svg+xml," + base64.b64encode(f.read_bytes()).decode()


class Diagram:
    def __init__(self, w, h):
        self.w, self.h, self.cells, self.n = w, h, [], 2

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def _vertex(self, value, style, x, y, w, h):
        i = self._id()
        self.cells.append(
            f'<mxCell id="{i}" value="{html.escape(value)}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return i

    def _shape(self, kind):
        fill, stroke, _, radius = KINDS[kind]
        return (f"rounded=1;absoluteArcSize=1;arcSize={radius * 2};html=1;whiteSpace=wrap;fillColor={fill};"
                f"strokeColor={stroke};strokeWidth=1.2;dashed={int(kind in ('opt', 'zone'))};")

    def zone(self, x, y, w, h, title):
        style = (self._shape("zone") + f"verticalAlign=top;align=left;spacingLeft=14;spacingTop=6;"
                 f"fontFamily={FONT};fontSize={ZONE_PX - 1};fontColor={MUTED};")
        return self._vertex(f'<span style="font-weight:600">{html.escape(title)}</span>', style, x, y, w, h)

    def card(self, x, y, w, h, name, job="", kind="svc", tech="", zh="", ic=None, small_job=False):
        """A box: name, then optional technology, one-line job and Chinese gloss."""
        parts = [f'<span style="font-weight:600">{html.escape(name)}</span>']
        for value, size, color in ((tech, SMALL - 1, MUTED), (job, SMALL if small_job else JOB, BODY), (zh, 13, MUTED)):
            if value:
                parts.append(f'<font style="font-size:{size}px" color="{color}">{html.escape(value)}</font>')
        style = (self._shape(kind) + f"fontFamily={FONT};fontSize={NAME};fontColor={KINDS[kind][2]};align=center;"
                 f"verticalAlign=middle;spacingLeft={36 if ic else 4};spacingRight=4;")
        i = self._vertex("<br>".join(parts), style, x, y, w, h)
        if ic:
            self._vertex("", f"shape=image;html=1;image={icon_uri(ic, KINDS[kind][2])};", x + 9, y + h / 2 - 12, 24, 24)
        return i

    def box(self, x, y, w, h, name, tech="", job="", kind="svc", ic=None, small_job=False, center=False):
        """kind: svc (we run it), model (on vLLM), ext (outside the box), opt (option, not built), risk.
        Text is always centred; `center` is accepted for older scripts."""
        return self.card(x, y, w, h, name, job, kind, tech=tech, ic=ic, small_job=small_job)

    def text(self, x, y, w, h, value, size=SMALL, color=MUTED, bold=False, align="left"):
        st = (f"text;html=1;whiteSpace=wrap;fontFamily={FONT};fontSize={size};fontColor={color};align={align};"
              f"verticalAlign=middle;")
        return self._vertex(f'<span style="font-weight:600">{value}</span>' if bold else value, st, x, y, w, h)

    def edge(self, a, b, label="", ex=None, ey=None, nx=None, ny=None, kind="flow", points=(), lx=0, ly=0):
        """kind: flow (solid), opt (dashed), risk (amber dashed), hot (thick red, the bottleneck)."""
        color, dash, width = EDGES[kind]
        st = (f"edgeStyle=orthogonalEdgeStyle;rounded=1;arcSize=18;html=1;endArrow=open;endFill=0;endSize=8;"
              f"strokeColor={color};strokeWidth={width};fontStyle=0;dashed={dash};fontFamily={FONT};fontSize={SMALL};"
              f"fontColor={RED if kind == 'hot' else BODY};labelBackgroundColor={PAPER};")
        for k, v in (("exitX", ex), ("exitY", ey), ("entryX", nx), ("entryY", ny)):
            if v is not None:
                st += f"{k}={v};"
        pts = "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in points)
        arr = '<Array as="points">' + pts + "</Array>" if pts else ""
        geo = f'<mxGeometry relative="1" as="geometry">{arr}'
        geo += f'<mxPoint x="{lx}" y="{ly}" as="offset"/></mxGeometry>'
        self.cells.append(f'<mxCell id="{self._id()}" value="{html.escape(label)}" style="{st}" edge="1" parent="1" '
                          f'source="{a}" target="{b}">{geo}</mxCell>')

    def legend(self, x, y, items, title="", w=210):
        """items: (kind, text); kind is a box kind, 'zone', or 'arrow' / 'arrow-opt' / 'arrow-risk' / 'arrow-hot'."""
        if title:
            self.text(x + 10, y + 4, w - 20, 20, title, color=INK, bold=True)
        for k, (kind, t) in enumerate(items):
            self.legend_item(x + 10, y + 28 + 24 * k, kind, t, w=w - 52)

    def legend_item(self, x, y, kind, t, w=190):
        """One legend entry, for a horizontal legend row. Same kinds as legend()."""
        if kind.startswith("arrow"):
            c, d, wide = EDGES["flow" if kind == "arrow" else kind.removeprefix("arrow-")]
            self.cells.append(
                f'<mxCell id="{self._id()}" value="" style="html=1;endArrow=open;endFill=0;endSize=8;strokeColor={c};strokeWidth={wide};dashed={d};" edge="1" parent="1">'
                f'<mxGeometry relative="1" as="geometry"><mxPoint x="{x}" y="{y + 8}" as="sourcePoint"/>'
                f'<mxPoint x="{x + 28}" y="{y + 8}" as="targetPoint"/></mxGeometry></mxCell>')
        else:
            fill, stroke, _, _ = KINDS[kind]
            self._vertex("", f"rounded=1;absoluteArcSize=1;arcSize=8;html=1;fillColor={fill};strokeColor={stroke};"
                             f"strokeWidth=1.2;dashed={int(kind in ('opt', 'zone'))};", x, y, 28, 16)
        self.text(x + 36, y - 2, w, 20, t, color=MUTED)

    def _parts(self):
        """(vertices, edges) read back from the cells, so what a subclass writes itself is checked too."""
        vertices, edges = {}, []
        for cell in self.cells:
            at = dict(re.findall(r'(\w+)="([^"]*)"', cell.split("<mxGeometry")[0]))
            style = dict(kv.split("=", 1) for kv in at["style"].split(";") if "=" in kv)
            value = html.unescape(at["value"])
            part = {"style": style, "raw": value, "is_text": at["style"].startswith("text;"),
                    "lines": [html.unescape(re.sub(r"<[^>]+>", "", v)) for v in re.split(r"<br\s*/?>", value)],
                    "look": (style.get("fillColor"), style.get("strokeColor"), style.get("dashed", "0"))}
            geo = re.search(r'<mxGeometry x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)"', cell)
            if geo:
                part.update(zip("xywh", map(float, geo.groups())))
                vertices[at["id"]] = part
            else:
                offset = re.search(r'<mxPoint x="([^"]+)" y="([^"]+)" as="offset"', cell)
                part.update(a=at.get("source"), b=at.get("target"), bent="<Array" in cell,
                            lx=float(offset[1]) if offset else 0, ly=float(offset[2]) if offset else 0)
                edges.append(part)
        return vertices, edges

    def problems(self):
        """What a program can see of the house style, one line each. An empty list is not yet a good figure: look at it."""
        vertices, edges = self._parts()
        arrows = [e for e in edges if e["a"]]
        ends = {i for e in arrows for i in (e["a"], e["b"])}
        inside = lambda v, u: u["x"] <= v["x"] and u["y"] <= v["y"] and v["x"] + v["w"] <= u["x"] + u["w"] and v["y"] + v["h"] <= u["y"] + u["h"]
        framed = [v for v in vertices.values() if v["raw"] and v["style"].get("rounded") == "1"]
        groups = [u for u in framed if any(v is not u and inside(v, u) for v in framed)]  # a zone or a panel: its title explains it
        boxes = [v for i, v in vertices.items() if (i in ends or any(v is f for f in framed)) and not any(v is g for g in groups)]
        swatches = [v for v in vertices.values() if not v["raw"] and v["w"] <= 40 and v["h"] <= 24 and v["style"].get("rounded") == "1"]
        shown = {v["look"] for v in swatches} | {e["look"][1:] for e in edges if not e["a"]}
        name = lambda v: v["lines"][0][:24]
        out = []
        if not any(v["is_text"] and "font-weight:600" in v["raw"] and v["y"] < 40 for v in vertices.values()):
            out.append("no title")
        if len(boxes) > MAX_BOXES:
            out.append(f"{len(boxes)} boxes: more than {MAX_BOXES}, split the figure")
        missing = {name(v): v["look"] for v in boxes if v["look"] not in shown}
        for look in dict.fromkeys(missing.values()):
            out.append(f"the legend does not explain the look of: {', '.join(n for n, k in missing.items() if k == look)}")
        for look in dict.fromkeys(e["look"][1:] for e in arrows if e["look"][1:] not in shown):
            out.append(f"the legend does not explain the {'dashed ' if look[1] == '1' else ''}{look[0]} arrow")
        canvas = {"x": 0, "y": 0, "w": self.w, "h": self.h}
        beyond = [name(v) for v in boxes + groups if not inside(v, canvas)]
        if beyond:
            out.append(f"outside the canvas, so all text shrinks: {', '.join(beyond)}")
        for i, v in enumerate(boxes):
            for u in boxes[i + 1:]:
                if v["x"] < u["x"] + u["w"] and u["x"] < v["x"] + v["w"] and v["y"] < u["y"] + u["h"] and u["y"] < v["y"] + v["h"]:
                    out.append(f"boxes overlap: {name(v)} / {name(u)}")
        for e in arrows:
            v, u = vertices[e["a"]], vertices[e["b"]]
            between, label = f"{name(v)} to {name(u)}", "".join(e["lines"]).strip()
            if not label and not all(re.match(r"\d+\.", name(w)) for w in (v, u)):  # numbered steps carry the order themselves
                out.append(f"arrow without a label: {between}")
            if e["bent"]:
                continue
            at = {k: float(e["style"][k]) for k in ("exitX", "exitY", "entryX", "entryY") if k in e["style"]}
            for along, across, size, other in (("x", "y", "w", "h"), ("y", "x", "h", "w")):
                gap = max(u[along] - v[along] - v[size], v[along] - u[along] - u[size])
                if gap <= 0:
                    continue
                if len(at) == 4:
                    axis = across.upper()
                    step = abs(v[across] + v[other] * at["exit" + axis] - u[across] - u[other] * at["entry" + axis])
                    if 0.5 < step < 12:
                        out.append(f"elbow of {step:.0f} px in the arrow {between}")
                    if step >= 12:
                        break
                wide = max(sum(SMALL if ord(c) > 0x2E80 else SMALL * 0.52 for c in t) for t in e["lines"])
                high = 1.25 * SMALL * len(e["lines"])
                need, off, clear = (wide, e["ly"], high / 2) if along == "x" else (high, e["lx"], wide / 2)
                if label and need > gap - 24 and abs(off) < clear:
                    out.append(f"the label covers the arrow {between}: more room, fewer words or an {'ly' if along == 'x' else 'lx'} offset")
                break
        return out

    def save(self, path):
        xml = (f'<mxfile><diagram name="d"><mxGraphModel dx="{self.w}" dy="{self.h}" grid="1" gridSize="10" page="0" '
               f'background="{PAPER}"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
               + "".join(self.cells) + "</root></mxGraphModel></diagram></mxfile>")
        path = pathlib.Path(path)
        for problem in self.problems():
            print(f"{path.name}: {problem}", file=sys.stderr)
        path.write_text(xml)
        png = path.with_suffix(".png")
        subprocess.run([str(DRAWIO), "-x", "-f", "png", "--width", str(EXPORT_W), "-b", "6", "-o", str(png), str(path)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return png
