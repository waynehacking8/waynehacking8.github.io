"""Figures of the FDE post "1. Prioritize". Writes PNGs into docs/assets/blog/fde/ (draw.io CLI needed)."""
import pathlib

from drawio import Diagram, BLUE, FONT, INK, MUTED, RED, TINT

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs/assets/blog/fde"


def box(d, x, y, name, job, kind="svc", w=220, h=100):
    fill, stroke = {"svc": ("#FFFFFF", BLUE), "model": (TINT, BLUE), "ext": ("#FFFFFF", MUTED),
                    "risk": ("#FFFFFF", RED)}[kind]
    label = (f'<b>{name}</b><br><font style="font-size:15px">{job}</font>')
    style = (f"rounded=1;arcSize=6;absoluteArcSize=1;html=1;whiteSpace=wrap;fillColor={fill};strokeColor={stroke};"
             f"strokeWidth=1.5;fontFamily={FONT};fontSize=17;fontColor={INK};align=center;verticalAlign=middle;")
    return d._vertex(label, style, x, y, w, h)


def routes():
    d = Diagram(1160, 560)
    d.text(30, 12, 1000, 34, "Step 01: two checkpoints, four routes", size=20, color=INK, bold=True)
    u = box(d, 30, 230, "Use case", "one item of the backlog", "ext", w=190)
    a = box(d, 300, 230, "Agent-shaped?", "technical and commercial", "model", w=210)
    r1 = box(d, 600, 100, "Ready to build?", "5 items, each with a date", "model", w=210)
    r2 = box(d, 600, 360, "Ready to build?", "same 5 items", "model", w=210)
    b = box(d, 900, 60, "Build", "staff a team, step 02", w=230, h=80)
    de = box(d, 900, 165, "Delay", "list what must change", w=230, h=80)
    rd = box(d, 900, 320, "Redirect", "code, ML or a product", w=230, h=80)
    bl = box(d, 900, 425, "Backlog", "revisit later", w=230, h=80)
    d.edge(u, a, ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(a, r1, "yes", ex=0.5, ey=0, nx=0, ny=0.5, points=[(405, 150)])
    d.edge(a, r2, "no", ex=0.5, ey=1, nx=0, ny=0.5, points=[(405, 410)])
    d.edge(r1, b, "yes", ex=1, ey=0.5, nx=0, ny=0.5, points=[(855, 150), (855, 100)])
    d.edge(r1, de, "not yet", ex=1, ey=0.5, nx=0, ny=0.5, points=[(855, 150), (855, 205)])
    d.edge(r2, rd, "yes", ex=1, ey=0.5, nx=0, ny=0.5, points=[(855, 410), (855, 360)])
    d.edge(r2, bl, "not yet", ex=1, ey=0.5, nx=0, ny=0.5, points=[(855, 410), (855, 465)])
    d.legend(30, 390, [("ext", "Input"), ("model", "Checkpoint"), ("svc", "Route"), ("arrow", "Answer")], w=220)
    d.save(str(OUT / "prioritize-routes.drawio")).parent.joinpath("prioritize-routes.drawio").unlink()


def steps():
    d = Diagram(1180, 520)
    d.text(30, 12, 1000, 34, "Receipt audit, judged step by step", size=20, color=INK, bold=True)
    w, y = 200, 110
    a = box(d, 30, y, "Upload", "staff photo", "ext", w=170)
    b = box(d, 270, y, "Extract fields", "photo to fields", "model", w=w)
    c = box(d, 540, y, "Travel related?", "needs interpretation", "model", w=w)
    e = box(d, 540, 260, "Three checks", "over $50, math, X mark", w=w)
    f = box(d, 810, y, "needs_audit", "OR of four flags", w=170)
    g = box(d, 1040, y, "Accounting", "audit, $2 each", "ext", w=120)
    d.edge(a, b, "image", ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(b, c, "fields", ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(b, e, "fields", ex=0.5, ey=1, nx=0, ny=0.5, points=[(370, 310)])
    d.edge(c, f, "flag", ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(e, f, "flags", ex=1, ey=0.5, nx=0.5, ny=1, points=[(895, 310)])
    d.edge(f, g, "yes", ex=1, ey=0.5, nx=0, ny=0.5)
    d.legend(30, 410, [("svc", "Code"), ("model", "Model call"), ("ext", "People"), ("arrow", "Data")], w=220)
    d.save(str(OUT / "prioritize-steps.drawio")).parent.joinpath("prioritize-steps.drawio").unlink()


routes()
steps()
