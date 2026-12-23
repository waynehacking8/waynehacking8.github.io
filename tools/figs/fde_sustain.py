"""Figures of the blog page FDE 5. Sustain (docs/blog/fde/5-sustain.md). Needs draw.io desktop, see drawio.py."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from drawio import Diagram, BLUE, FONT, INK, MUTED, RED, TINT  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs/assets/blog/fde"


def box(d, x, y, name, tech, job, kind="svc", w=220, h=100):
    fill, stroke = {"svc": ("#FFFFFF", BLUE), "model": (TINT, BLUE), "ext": ("#FFFFFF", MUTED),
                    "risk": ("#FFFFFF", RED)}[kind]
    label = (f'<b>{name}</b><br><font style="font-size:14px" color="{MUTED}">[{tech}]</font><br>'
             f'<font style="font-size:15px">{job}</font>')
    style = (f"rounded=1;arcSize=6;absoluteArcSize=1;html=1;whiteSpace=wrap;fillColor={fill};strokeColor={stroke};"
             f"strokeWidth=1.5;fontFamily={FONT};fontSize=17;fontColor={INK};align=center;verticalAlign=middle;")
    return d._vertex(label, style, x, y, w, h)


def right(d, a, b, label):
    d.edge(a, b, label, ex=1, ey=0.5, nx=0, ny=0.5, ly=-18)


def rollout():
    d = Diagram(1180, 560)
    d.text(30, 12, 900, 34, "Rollout: review comes down on evidence, rollback goes straight back",
           size=20, color=INK, bold=True)
    d.zone(20, 70, 1140, 190, "Stages of human review")
    a = box(d, 40, 115, "Shadow", "no effect on work", "compare with people")
    b = box(d, 340, 115, "Full review", "100% checked", "person decides")
    c = box(d, 640, 115, "Sampled review", "continuous sampling", "check a fraction")
    e = box(d, 920, 115, "Exceptions", "flags + random", "check doubtful cases")
    right(d, a, b, "1. gate")
    right(d, b, c, "2. gate")
    right(d, c, e, "3. gate")
    r = box(d, 500, 360, "Rollback trigger", "written threshold", "on-call acts, no meeting", "risk", w=260)
    d.edge(c, r, "alarm", ex=0.5, ey=1, nx=0.65, ny=0, kind="risk", lx=-45, ly=12)
    p = box(d, 180, 360, "Last good state", "version or manual", "takes all new cases", "ext")
    d.edge(r, p, "switch", ex=0, ey=0.5, nx=1, ny=0.5, kind="risk", ly=-18)
    d.legend(920, 320, [("svc", "Stage"), ("ext", "Fallback"), ("risk", "Safety rule"),
                        ("zone", "Boundary"), ("arrow", "Progress"), ("arrow-risk", "Rollback")], w=210)
    d.save(str(OUT / "fig_fde_ch05_rollout.drawio"))


def loop():
    d = Diagram(1180, 560)
    d.text(30, 12, 900, 34, "Operations loop: every live error becomes a test", size=20, color=INK, bold=True)
    a = box(d, 40, 90, "Live agent", "prompt + model", "decides on receipts", "model")
    b = box(d, 340, 90, "Sampled QA", "reviewers", "grade live output")
    c = box(d, 640, 90, "Golden dataset", "versioned files", "keeps each error")
    g = box(d, 640, 340, "Regression evals", "graders", "run on every change")
    h = box(d, 340, 340, "Staged release", "canary", "small share first", "risk")
    right(d, a, b, "1. sample")
    right(d, b, c, "2. add")
    d.edge(c, g, "3. run", ex=0.5, ey=1, nx=0.5, ny=0)
    d.edge(g, h, "4. pass", ex=0, ey=0.5, nx=1, ny=0.5, ly=-18)
    d.edge(h, a, "5. deploy", ex=0, ey=0.5, nx=0.5, ny=1, points=[(150, 400)], ly=-18)
    s = box(d, 920, 340, "Change", "model, prompt, SOP", "needs a new run", "ext", w=220)
    d.edge(s, g, "trigger", ex=0, ey=0.5, nx=1, ny=0.5, ly=-18)
    d.legend(920, 90, [("svc", "We run it"), ("model", "Model"), ("ext", "Input event"),
                       ("risk", "Guard"), ("arrow", "Flow")], w=220)
    d.save(str(OUT / "fig_fde_ch05_loop.drawio"))


if __name__ == "__main__":
    rollout()
    loop()
    for f in OUT.glob("fig_fde_ch05_*.drawio"):
        f.unlink()
