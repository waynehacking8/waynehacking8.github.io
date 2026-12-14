"""Tiny writer for draw.io (diagrams.net) files with hand-placed geometry, exported to PNG by the draw.io CLI.

Notation follows the C4 model review checklist (c4model.com/diagrams/checklist): every element has a name,
a [technology] and a one-line job; every arrow is one-way and labelled with its intent; every diagram has a legend.
"""
import base64
import html
import pathlib
import subprocess
import urllib.request

DRAWIO = pathlib.Path.home() / "Applications/draw.io.app/Contents/MacOS/draw.io"
CACHE = pathlib.Path.home() / ".cache/drawio-icons"

PAPER, INK, BODY, MUTED = "#FFFFFF", "#242424", "#424242", "#616161"  # Microsoft Fluent 2 light tokens
BLUE, TINT, ZONE, LINE, RED = "#0F6CBD", "#EBF3FC", "#FAFAFA", "#B4D6FA", "#BC2F32"
FONT = "Open Sans,Noto Sans TC"  # match the host document's fonts; override per project
# Type sizes in canvas px. Each figure's canvas is sized from its slide box at about 0.73 pt per px
# (canvas W = slide box width in pt / 0.73; 848 px for an 8.6 in box), so SMALL lands at about 10 pt on the slide, never under the 9 pt floor.
NAME, JOB, SMALL, ZONE_PX = 17, 15, 14, 16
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

    def zone(self, x, y, w, h, title):
        st = (f"rounded=1;arcSize=3;absoluteArcSize=1;html=1;whiteSpace=wrap;fillColor={ZONE};strokeColor={LINE};"
              f"dashed=1;dashPattern=6 4;strokeWidth=1.5;verticalAlign=top;align=left;spacingLeft=12;spacingTop=6;"
              f"fontFamily={FONT};fontSize={ZONE_PX};fontColor={BLUE};")
        return self._vertex(f'<span style="font-weight:600">{html.escape(title)}</span>', st, x, y, w, h)

    def box(self, x, y, w, h, name, tech="", job="", kind="svc", ic=None, small_job=False, center=False):
        """kind: svc (we run it), model (on vLLM), ext (outside the box), opt (option, not built), risk."""
        fill, stroke, dash, color = {
            "svc": ("#FFFFFF", BLUE, 0, INK), "model": (TINT, BLUE, 0, INK), "ext": ("#FFFFFF", MUTED, 0, INK),
            "opt": ("#FFFFFF", LINE, 1, INK), "risk": ("#FFFFFF", RED, 0, RED)}[kind]
        parts = [f'<span style="font-weight:600">{html.escape(name)}</span>']
        if tech:
            parts.append(f'<font style="font-size:{SMALL}px" color="{MUTED}">[{html.escape(tech)}]</font>')
        if job:
            parts.append(f'<font style="font-size:{SMALL if small_job else JOB}px">{html.escape(job)}</font>')
        st = (f"rounded=1;arcSize=6;absoluteArcSize=1;html=1;whiteSpace=wrap;fillColor={fill};strokeColor={stroke};"
              f"strokeWidth=1.5;dashed={dash};fontFamily={FONT};fontSize={NAME};fontColor={color};align={'center' if center else 'left'};"
              f"verticalAlign=middle;spacingLeft={36 if ic else 8};spacingRight=4;")
        i = self._vertex("<br>".join(parts), st, x, y, w, h)
        if ic:
            self._vertex("", f"shape=image;html=1;image={icon_uri(ic, RED if kind == 'risk' else BLUE)};", x + 7, y + h / 2 - 12, 24, 24)
        return i

    def text(self, x, y, w, h, value, size=SMALL, color=MUTED, bold=False, align="left"):
        st = (f"text;html=1;whiteSpace=wrap;fontFamily={FONT};fontSize={size};fontColor={color};align={align};"
              f"verticalAlign=middle;")
        return self._vertex(f'<span style="font-weight:600">{value}</span>' if bold else value, st, x, y, w, h)

    def edge(self, a, b, label="", ex=None, ey=None, nx=None, ny=None, kind="flow", points=(), lx=0, ly=0):
        """kind: flow (solid), opt (dashed), risk (red dashed)."""
        color, dash = {"flow": (BODY, 0), "opt": (LINE, 1), "risk": (RED, 1), "hot": (RED, 0)}[kind]
        st = (f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;endSize=7;strokeColor={color};"
              f"strokeWidth={4 if kind == 'hot' else 1.5};fontStyle=0;dashed={dash};fontFamily={FONT};fontSize={SMALL};fontColor={RED if kind == 'hot' else BODY};labelBackgroundColor={PAPER};")
        for k, v in (("exitX", ex), ("exitY", ey), ("entryX", nx), ("entryY", ny)):
            if v is not None:
                st += f"{k}={v};"
        pts = "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in points)
        arr = '<Array as="points">' + pts + "</Array>" if pts else ""
        geo = f'<mxGeometry relative="1" as="geometry">{arr}'
        geo += f'<mxPoint x="{lx}" y="{ly}" as="offset"/></mxGeometry>'
        self.cells.append(f'<mxCell id="{self._id()}" value="{html.escape(label)}" style="{st}" edge="1" parent="1" '
                          f'source="{a}" target="{b}">{geo}</mxCell>')

    def legend(self, x, y, items, title="Legend", w=210):
        """items: (kind, text); kind is a box kind or 'arrow' / 'arrow-opt' / 'arrow-risk'."""
        h = 28 + 24 * len(items)
        self._vertex("", f"rounded=1;arcSize=6;absoluteArcSize=1;html=1;fillColor=#FFFFFF;strokeColor={GRID};strokeWidth=1;", x, y, w, h)
        self.text(x + 10, y + 4, w - 20, 20, title, color=INK, bold=True)
        for k, (kind, t) in enumerate(items):
            yy = y + 28 + 24 * k
            if kind.startswith("arrow"):
                c, d = {"arrow": (BODY, 0), "arrow-opt": (LINE, 1), "arrow-risk": (RED, 1), "arrow-hot": (RED, 0)}[kind]
                self.cells.append(
                    f'<mxCell id="{self._id()}" value="" style="html=1;endArrow=block;endFill=1;endSize=6;strokeColor={c};strokeWidth=1.5;dashed={d};" edge="1" parent="1">'
                    f'<mxGeometry relative="1" as="geometry"><mxPoint x="{x + 10}" y="{yy + 8}" as="sourcePoint"/>'
                    f'<mxPoint x="{x + 38}" y="{yy + 8}" as="targetPoint"/></mxGeometry></mxCell>')
            else:
                fill, stroke, dash = {"svc": ("#FFFFFF", BLUE, 0), "model": (TINT, BLUE, 0), "ext": ("#FFFFFF", MUTED, 0),
                                      "opt": ("#FFFFFF", LINE, 1), "risk": ("#FFFFFF", RED, 0), "zone": (ZONE, LINE, 1)}[kind]
                self._vertex("", f"rounded=1;arcSize=3;absoluteArcSize=1;html=1;fillColor={fill};strokeColor={stroke};strokeWidth=1.5;dashed={dash};", x + 10, yy, 28, 16)
            self.text(x + 46, yy - 2, w - 52, 20, t, color=BODY)

    def legend_item(self, x, y, kind, t, w=190):
        """One legend entry on a horizontal legend row."""
        if kind.startswith("arrow"):
            self.cells.append(
                f'<mxCell id="{self._id()}" value="" style="html=1;endArrow=block;endFill=1;endSize=6;strokeColor={BODY};strokeWidth=1.5;" edge="1" parent="1">'
                f'<mxGeometry relative="1" as="geometry"><mxPoint x="{x}" y="{y + 8}" as="sourcePoint"/>'
                f'<mxPoint x="{x + 28}" y="{y + 8}" as="targetPoint"/></mxGeometry></mxCell>')
        else:
            fill, stroke, dash = {"svc": ("#FFFFFF", BLUE, 0), "model": (TINT, BLUE, 0), "ext": ("#FFFFFF", MUTED, 0),
                                  "opt": ("#FFFFFF", LINE, 1), "risk": ("#FFFFFF", RED, 0)}[kind]
            self._vertex("", f"rounded=1;arcSize=3;absoluteArcSize=1;html=1;fillColor={fill};strokeColor={stroke};strokeWidth=1.5;dashed={dash};", x, y, 28, 16)
        self.text(x + 36, y - 2, w, 20, t, color=BODY)

    def save(self, path):
        xml = (f'<mxfile><diagram name="d"><mxGraphModel dx="{self.w}" dy="{self.h}" grid="1" gridSize="10" page="0" '
               f'background="{PAPER}"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
               + "".join(self.cells) + "</root></mxGraphModel></diagram></mxfile>")
        path = pathlib.Path(path)
        path.write_text(xml)
        png = path.with_suffix(".png")
        subprocess.run([str(DRAWIO), "-x", "-f", "png", "--width", str(EXPORT_W), "-b", "6", "-o", str(png), str(path)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return png


GRID = "#E2E2DC"
