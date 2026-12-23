"""Figures of docs/blog/fde/0-foundations.md. Needs draw.io desktop (see drawio.py).

Run: python tools/figs/fde_foundations.py  (writes PNGs to docs/assets/blog/fde/)
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from drawio import Diagram, BLUE, FONT, INK, MUTED, RED, TINT  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs/assets/blog/fde"


def box(d, x, y, name, tech, job, kind="svc", w=200, h=108):
    fill, stroke = {"svc": ("#FFFFFF", BLUE), "model": (TINT, BLUE), "ext": ("#FFFFFF", MUTED),
                    "risk": ("#FFFFFF", RED)}[kind]
    label = (f'<b>{name}</b><br><font style="font-size:14px" color="{MUTED}">[{tech}]</font><br>'
             f'<font style="font-size:15px">{job}</font>')
    style = (f"rounded=1;arcSize=6;absoluteArcSize=1;html=1;whiteSpace=wrap;fillColor={fill};strokeColor={stroke};"
             f"strokeWidth=1.5;fontFamily={FONT};fontSize=17;fontColor={INK};align=center;verticalAlign=middle;")
    return d._vertex(label, style, x, y, w, h)


def modes():
    d = Diagram(1140, 720)
    d.text(30, 12, 1000, 34, "Who decides the next step: single call, workflow, agent", size=20, color=INK, bold=True)

    d.zone(20, 60, 1100, 156, "Single call")
    a = box(d, 40, 98, "Receipt text", "input", "one request", "ext")
    b = box(d, 470, 98, "Classify", "LLM call", "one answer", "model")
    c = box(d, 900, 98, "Label", "output", "travel or not", "ext")
    d.edge(a, b, "1. prompt", ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(b, c, "2. answer", ex=1, ey=0.5, nx=0, ny=0.5)

    d.zone(20, 232, 1100, 156, "Workflow: the path is written in code")
    e = box(d, 40, 270, "Extract", "LLM call", "photo to fields", "model", w=176)
    f = box(d, 337, 270, "Check amounts", "code", "sum, USD 50 cap", "svc", w=176)
    g = box(d, 634, 270, "Judge policy", "LLM call", "travel related?", "model", w=176)
    h = box(d, 931, 270, "Audit flag", "output", "any rule violated", "ext", w=169)
    for s, t, label in [(e, f, "1. fields"), (f, g, "2. checks"), (g, h, "3. flag")]:
        d.edge(s, t, label, ex=1, ey=0.5, nx=0, ny=0.5)

    d.zone(20, 404, 1100, 160, "Agent: the model picks the next step in a loop")
    i = box(d, 40, 444, "Question", "input", "open ended", "ext")
    j = box(d, 470, 444, "Model", "LLM in a loop", "chooses a tool or stops", "model")
    k = box(d, 900, 444, "Tools", "code and APIs", "return real results", "svc")
    d.edge(i, j, "1. goal", ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(j, k, "2. tool call", ex=1, ey=0.28, nx=0, ny=0.28)
    d.edge(k, j, "3. result, repeat", ex=0, ey=0.75, nx=1, ny=0.75)
    d.legend(20, 580, [("model", "model decides or answers"), ("svc", "code we write"), ("ext", "input or output"), ("arrow", "data flow, numbered in order")], w=340)
    return d.save(str(OUT / "fig_fde_ch00_modes.drawio"))


def loop():
    d = Diagram(1140, 580)
    d.text(30, 12, 1000, 34, "Agent loop: the harness gates every tool call", size=20, color=INK, bold=True)
    m = box(d, 30, 70, "Model", "LLM API", "asks for a tool call", "model", w=230, h=116)
    hz = box(d, 440, 70, "Harness", "your code", "check schema and permission", "svc", w=250, h=116)
    s = box(d, 880, 70, "MCP server", "tool server", "runs the operation", "svc", w=230, h=116)
    p = box(d, 440, 300, "Approver", "person", "allow or reject a write", "ext", w=250)
    x = box(d, 880, 300, "Expense system", "system of record", "holds receipts and flags", "ext", w=230)
    d.edge(m, hz, "1. tool_use", ex=1, ey=0.28, nx=0, ny=0.28)
    d.edge(hz, s, "2. allowed call", ex=1, ey=0.28, nx=0, ny=0.28)
    d.edge(s, x, "3. read or write", ex=0.5, ey=1, nx=0.5, ny=0)
    d.edge(s, hz, "4. result", ex=0, ey=0.75, nx=1, ny=0.75)
    d.edge(hz, m, "5. tool_result", ex=0, ey=0.75, nx=1, ny=0.75)
    d.edge(hz, p, "ask", ex=0.3, ey=1, nx=0.3, ny=0)
    d.edge(p, hz, "allow / reject", ex=0.7, ey=0, nx=0.7, ny=1)
    d.legend(30, 440, [("model", "output is a request only"), ("svc", "code that enforces"), ("ext", "people and records"), ("arrow", "call path, numbered in order")], w=340)
    return d.save(str(OUT / "fig_fde_ch00_loop.drawio"))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for path in (modes(), loop()):
        path.with_suffix(".drawio").unlink()
