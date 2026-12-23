"""Figures of the FDE go-live page (docs/blog/fde/4-go-live.md). Needs the draw.io app."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from drawio import Diagram, BLUE, FONT, INK, MUTED, RED, TINT  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs/assets/blog/fde"


def box(d, x, y, name, tech, job, kind="svc", w=220, h=96):
    fill, stroke = {"svc": ("#FFFFFF", BLUE), "model": (TINT, BLUE), "ext": ("#FFFFFF", MUTED),
                    "risk": ("#FFFFFF", RED)}[kind]
    label = (f'<b>{name}</b><br><font style="font-size:14px" color="{MUTED}">[{tech}]</font><br>'
             f'<font style="font-size:15px">{job}</font>')
    style = (f"rounded=1;arcSize=6;absoluteArcSize=1;html=1;whiteSpace=wrap;fillColor={fill};strokeColor={stroke};"
             f"strokeWidth=1.5;fontFamily={FONT};fontSize=17;fontColor={INK};align=center;verticalAlign=middle;")
    return d._vertex(label, style, x, y, w, h)


def gate():
    d = Diagram(1040, 620)
    d.text(30, 12, 800, 34, "Go-live gate: what goes in and what comes out", size=20, color=INK, bold=True)
    a = box(d, 40, 70, "Locked criteria", "from Phase 2", "bar agreed in writing", "ext")
    b = box(d, 340, 70, "Evidence", "from Phase 3", "evals, shadow run", "ext")
    c = box(d, 640, 70, "Sign-offs", "approvers", "bound to one release", "ext")
    g = box(d, 340, 250, "Gate", "script", "check every line", "svc")
    o = box(d, 640, 250, "Decision owner", "one person", "records the call", "svc")
    go = box(d, 40, 440, "GO", "all PASS", "release with rollback", "svc")
    hold = box(d, 340, 440, "HOLD", "any OPEN", "close gaps, re-run", "svc")
    no = box(d, 640, 440, "NO-GO", "any FAIL", "back to build", "risk")
    d.edge(a, g, "1. bar", ex=0.5, ey=1, nx=0, ny=0.5, points=[(150, 298)], lx=-0.2)
    d.edge(b, g, "2. numbers", ex=0.5, ey=1, nx=0.5, ny=0)
    d.edge(c, g, "3. names", ex=0.5, ey=1, nx=0.8, ny=0, points=[(750, 216), (516, 216)])
    d.edge(g, o, "4. verdict", ex=1, ey=0.5, nx=0, ny=0.5, ly=-16)
    d.edge(g, go, "5. all PASS", ex=0.2, ey=1, nx=0.5, ny=0, points=[(384, 400), (150, 400)])
    d.edge(g, hold, "5. any OPEN", ex=0.5, ey=1, nx=0.5, ny=0)
    d.edge(g, no, "5. any FAIL", ex=0.8, ey=1, nx=0.5, ny=0, kind="risk", points=[(516, 400), (750, 400)])
    d.legend(890, 250, [("svc", "Gate step"), ("ext", "Input"), ("risk", "Stop"), ("arrow", "Order"),
                        ("arrow-risk", "Blocked")], w=130)
    d.save(str(OUT / "fig_fde_ch04_gate.drawio"))


def trust():
    d = Diagram(1040, 600)
    d.text(30, 12, 900, 34, "Receipt audit: where untrusted content enters", size=20, color=INK, bold=True)
    d.zone(270, 60, 500, 360, "AI system")
    s = box(d, 10, 100, "Submitter", "employee", "writes on the paper", "risk", w=200)
    x = box(d, 310, 100, "Extraction", "vision model", "image to fields", "model", w=180)
    j = box(d, 570, 100, "Travel check", "language model", "travel or not", "model", w=180)
    k = box(d, 570, 280, "Audit decision", "code", "3 rules OR not travel", "svc", w=180)
    r = box(d, 820, 280, "Accountant", "person", "audits flagged ones", "ext", w=200)
    pay = box(d, 820, 450, "Payment system", "existing", "no write path from AI", "ext", w=200)
    d.edge(s, x, "1. image", ex=1, ey=0.5, nx=0, ny=0.5, kind="risk", ly=-16)
    d.edge(x, j, "2. text", ex=1, ey=0.5, nx=0, ny=0.5, kind="risk", ly=-16)
    d.edge(j, k, "3. travel?", ex=0.5, ey=1, nx=0.5, ny=0)
    d.edge(k, r, "4. flag", ex=1, ey=0.5, nx=0, ny=0.5, ly=-16)
    d.edge(r, pay, "5. result", ex=0.5, ey=1, nx=0.5, ny=0)
    d.legend(30, 300, [("risk", "Untrusted source"), ("model", "Model"), ("svc", "Code"), ("ext", "Outside"),
                       ("zone", "Boundary"), ("arrow", "Trusted flow"), ("arrow-risk", "Untrusted text")], w=200)
    d.save(str(OUT / "fig_fde_ch04_trust.drawio"))


gate()
trust()
