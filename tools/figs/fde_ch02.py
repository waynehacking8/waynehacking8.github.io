"""Figures of docs/blog/fde/2-discover-design.md (FDE chapter 2). Needs the draw.io app."""
import pathlib

from drawio import Diagram, BLUE, FONT, INK, MUTED, RED, TINT  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs/assets/blog/fde"


def box(d, x, y, name, tech, job, kind="svc", w=200, h=100):
    fill, stroke = {"svc": ("#FFFFFF", BLUE), "model": (TINT, BLUE), "ext": ("#FFFFFF", MUTED),
                    "risk": ("#FFFFFF", RED)}[kind]
    label = (f'<b>{name}</b><br><font style="font-size:14px" color="{MUTED}">[{tech}]</font><br>'
             f'<font style="font-size:15px">{job}</font>')
    style = (f"rounded=1;arcSize=6;absoluteArcSize=1;html=1;whiteSpace=wrap;fillColor={fill};strokeColor={stroke};"
             f"strokeWidth=1.5;fontFamily={FONT};fontSize=17;fontColor={INK};align=center;verticalAlign=middle;")
    return d._vertex(label, style, x, y, w, h)


def workflow():
    d = Diagram(1180, 620)
    d.text(20, 10, 900, 34, "Receipt audit: current state and target state", size=20, color=INK, bold=True)
    d.zone(10, 55, 1160, 165, "Current state")
    a = box(d, 30, 95, "Upload photo", "staff", "receipt image", "ext", w=180)
    b = box(d, 340, 95, "Manual review", "accounting team", "read every receipt", "ext", w=220)
    c = box(d, 690, 95, "Audit", "accounting team", "check the flagged ones", "ext", w=200)
    d.edge(a, b, "all receipts", ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(b, c, "flagged", ex=1, ey=0.5, nx=0, ny=0.5)
    d.zone(10, 240, 1160, 365, "Target state (design of this chapter)")
    e = box(d, 30, 285, "Upload photo", "staff", "unchanged", "ext", w=180)
    f = box(d, 270, 285, "Extract fields", "vision model", "photo to fields", "model", w=190)
    g = box(d, 525, 285, "Policy rules", "code", "amount, math, X mark", w=190)
    h = box(d, 780, 285, "Travel check", "language model", "travel related or not", "model", w=190)
    i = box(d, 270, 460, "QA queue", "person", "any step fails or unsure", "ext", w=190)
    j = box(d, 525, 460, "Audit queue", "accounting team", "audit flagged receipts", "ext", w=190)
    k = box(d, 890, 460, "Auto approve", "code", "sampled for QA", w=190)
    d.edge(e, f, "1. image", ex=1, ey=0.5, nx=0, ny=0.5, ly=-14)
    d.edge(f, g, "2. fields", ex=1, ey=0.5, nx=0, ny=0.5, ly=-14)
    d.edge(g, h, "3. no hit", ex=1, ey=0.5, nx=0, ny=0.5, ly=-14)
    d.edge(f, i, "unsure", ex=0.5, ey=1, nx=0.5, ny=0, kind="opt")
    d.edge(g, j, "4. rule hit", ex=0.5, ey=1, nx=0.5, ny=0)
    d.edge(h, j, "5. not travel", ex=0.2, ey=1, nx=1, ny=0.5, points=[(818, 510)])
    d.edge(h, k, "6. travel", ex=0.8, ey=1, nx=0.221, ny=0)
    d.edge(k, i, "sampled", ex=0.5, ey=1, nx=0.5, ny=1, kind="opt", points=[(990, 596), (365, 596)])
    d.legend(30, 420, [("svc", "We run it"), ("model", "Model"), ("ext", "People"), ("zone", "Workflow"),
                        ("arrow", "Receipt"), ("arrow-opt", "Exception")], w=170)
    d.save(str(OUT / "fde_ch02_workflow.drawio"))


def platform():
    d = Diagram(1180, 640)
    d.text(20, 10, 900, 34, "Receipt audit: platform and permission boundary", size=20, color=INK, bold=True)
    d.zone(285, 60, 605, 205, "Agent runtime (sandbox, no open internet)")
    img = box(d, 20, 120, "Receipt image", "untrusted input", "may carry injected text", "risk", w=200)
    orch = box(d, 310, 120, "Orchestrator", "code", "fixed order, policy rules")
    mdl = box(d, 655, 120, "Model calls", "LLM API, no tools", "return typed fields only", "model", w=210)
    px = box(d, 310, 360, "Proxy", "code", "adds credentials, logs")
    m1 = box(d, 930, 280, "Expense MCP", "MCP server", "read claim, write decision", w=220)
    m2 = box(d, 930, 460, "Queue MCP", "MCP server", "enqueue QA or audit", w=220)
    sys1 = box(d, 655, 360, "Token service", "identity provider", "short-lived, per server", "ext", w=210)
    d.edge(img, orch, "1. image", ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(orch, mdl, "2. prompt, schema", ex=1, ey=0.5, nx=0, ny=0.5, ly=-14)
    d.edge(orch, px, "3. tool call", ex=0.5, ey=1, nx=0.5, ny=0)
    d.edge(px, sys1, "4. get token", ex=1, ey=0.5, nx=0, ny=0.5, ly=-14)
    d.edge(px, m1, "5. call", ex=0.8, ey=0, nx=0, ny=0.5, points=[(470, 290), (910, 290), (910, 330)])
    d.edge(px, m2, "6. call", ex=0.5, ey=1, nx=0, ny=0.5, points=[(410, 510)])
    d.legend(20, 280, [("svc", "We run it"), ("model", "Model"), ("ext", "Outside"), ("risk", "Risk"),
                       ("zone", "Boundary"), ("arrow", "Call")], w=200)
    d.save(str(OUT / "fde_ch02_platform.drawio"))


if __name__ == "__main__":
    workflow()
    platform()
