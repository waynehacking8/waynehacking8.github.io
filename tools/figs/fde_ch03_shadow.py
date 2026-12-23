"""Figure of FDE textbook chapter 3: production shadow mode. Needs the draw.io CLI (see drawio.py)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from drawio import Diagram, BLUE, FONT, INK, MUTED, RED, TINT  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs/assets/blog/fde"


def box(d, x, y, name, job, kind="svc", w=230):
    fill, stroke = {"svc": ("#FFFFFF", BLUE), "model": (TINT, BLUE), "ext": ("#FFFFFF", MUTED),
                    "risk": ("#FFFFFF", RED)}[kind]
    label = (f'<b>{name}</b><br><font style="font-size:15px">{job}</font>')
    style = (f"rounded=1;arcSize=6;absoluteArcSize=1;html=1;whiteSpace=wrap;fillColor={fill};strokeColor={stroke};"
             f"strokeWidth=1.5;fontFamily={FONT};fontSize=17;fontColor={INK};align=center;verticalAlign=middle;")
    return d._vertex(label, style, x, y, w, 80)


d = Diagram(1180, 580)
d.text(30, 12, 900, 34, "Production shadow mode: the agent sees live cases and changes nothing", size=20, color=INK, bold=True)
a = box(d, 40, 90, "Live receipts", "the same input for both", "ext")
p = box(d, 450, 90, "Current process", "accounting staff decide", "ext")
pay = box(d, 880, 90, "Systems of record", "audit queue, payments", "ext")
g = box(d, 450, 250, "Agent", "read-only identity", "model")
log = box(d, 880, 250, "Shadow log", "decision, cost, latency")
q = box(d, 880, 440, "Review sample", "any flag, plus 2% of the rest")
s = box(d, 450, 440, "SME grading", "blind to who decided", "risk")
e = box(d, 40, 440, "Next eval set", "new cases, new version")
d.edge(a, p, "1. case", ex=1, ey=0.5, nx=0, ny=0.5)
d.edge(a, g, "1. same case", ex=0.5, ey=1, nx=0, ny=0.5, points=[(155, 290)])
d.edge(p, pay, "2. acts", ex=1, ey=0.5, nx=0, ny=0.5)
d.edge(g, log, "2. record only", ex=1, ey=0.5, nx=0, ny=0.5)
d.edge(log, q, "3. join both decisions", ex=0.5, ey=1, nx=0.5, ny=0)
d.edge(q, s, "4. review", ex=0, ey=0.5, nx=1, ny=0.5)
d.edge(s, e, "5. errors", ex=0, ey=0.5, nx=1, ny=0.5)
for i, (kind, label) in enumerate([("ext", "Outside the agent"), ("model", "Model"), ("svc", "We run it"),
                                   ("risk", "Human judgment"), ("arrow", "Data")]):
    d.legend_item(40 + 200 * i, 540, kind, label, w=150)
d.save(str(OUT / "fig_fde_ch03_shadow.drawio"))
