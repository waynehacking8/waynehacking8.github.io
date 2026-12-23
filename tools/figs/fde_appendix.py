"""Figure of the FDE appendix post. Run: python tools/figs/fde_appendix.py (needs draw.io, see drawio.py)."""
import pathlib

from drawio import Diagram, BLUE, FONT, INK, MUTED, RED, TINT

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs/assets/blog/fde"


def box(d, x, y, name, tech, job, kind="svc", w=220, h=120):
    fill, stroke = {"svc": ("#FFFFFF", BLUE), "model": (TINT, BLUE), "ext": ("#FFFFFF", MUTED),
                    "risk": ("#FFFFFF", RED)}[kind]
    label = (f'<b>{name}</b><br><font style="font-size:14px" color="{MUTED}">[{tech}]</font><br>'
             f'<font style="font-size:15px">{job}</font>')
    style = (f"rounded=1;arcSize=6;absoluteArcSize=1;html=1;whiteSpace=wrap;fillColor={fill};strokeColor={stroke};"
             f"strokeWidth=1.5;fontFamily={FONT};fontSize=17;fontColor={INK};align=center;verticalAlign=middle;")
    return d._vertex(label, style, x, y, w, h)


def right(d, a, b, label):
    d.edge(a, b, label, ex=1, ey=0.5, nx=0, ny=0.5, ly=-18)


def ladder():
    d = Diagram(1180, 360)
    d.text(30, 12, 900, 34, "From one customer's fix to a product feature", size=20, color=INK, bold=True)
    a = box(d, 20, 90, "Custom fix", "one customer", "solve it on site", "ext")
    b = box(d, 310, 90, "Written record", "problem and steps", "findable by others")
    c = box(d, 600, 90, "Playbook", "checked method", "repeat by a teammate")
    e = box(d, 920, 90, "Product feature", "owned by product", "customer self-serves", "risk", w=240)
    right(d, a, b, "1. write")
    right(d, b, c, "2. reuse")
    right(d, c, e, "3. case")
    d.legend(920, 230, [("ext", "Field work"), ("svc", "Shared asset"), ("risk", "Investment gate"), ("arrow", "Promotion")], w=240)
    d.save(str(OUT / "fig_fde_app_ladder.drawio"))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ladder()
