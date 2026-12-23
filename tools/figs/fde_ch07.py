"""Figures of FDE textbook chapter 7. Needs matplotlib and the draw.io CLI (see drawio.py)."""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from drawio import Diagram, INK  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs/assets/blog/fde"


def box(d, x, y, name, tech, job, kind="svc", w=220):
    return d.card(x, y, w, 100, name, job, kind, tech=tech)


def pipeline():
    d = Diagram(1180, 640)
    d.text(30, 12, 900, 34, "Receipt audit: the system and where it is measured", size=20, color=INK, bold=True)
    d.zone(250, 70, 600, 190, "AI system (what we build)")
    a = box(d, 20, 115, "Receipt photo", "image", "uploaded by staff", "ext", w=160)
    b = box(d, 280, 115, "Extraction", "vision model", "photo to fields", "model")
    c = box(d, 600, 115, "Audit decision", "language model", "four policy rules", "model")
    e = box(d, 930, 115, "Accounting team", "people", "audits flagged receipts", "ext")
    for s, t, label in [(a, b, "1. image"), (b, c, "2. fields"), (c, e, "3. flag")]:
        d.edge(s, t, label, ex=1, ey=0.5, nx=0, ny=0.5)
    f = box(d, 280, 320, "Field graders", "code and similarity", "9 fields, 3 line items")
    g = box(d, 600, 320, "Decision graders", "code and LLM judge", "5 rules, 1 reasoning")
    d.edge(b, f, "4. score", ex=0.5, ey=1, nx=0.5, ny=0)
    d.edge(c, g, "5. score", ex=0.5, ey=1, nx=0.5, ny=0)
    h = box(d, 600, 500, "Release gate", "cost model", "dollars, with interval", "risk")
    i = box(d, 280, 500, "Error analysis", "people", "first wrong step")
    d.edge(g, h, "6. FP, FN", ex=0.5, ey=1, nx=0.5, ny=0)
    d.edge(h, i, "7. blocked", ex=0, ey=0.5, nx=1, ny=0.5)
    d.legend(930, 320, [("svc", "We run it"), ("model", "Model"), ("ext", "Outside"), ("risk", "Decision"),
                        ("zone", "Boundary"), ("arrow", "Data")], w=210)
    d.save(str(OUT / "fig_fde_ch07_pipeline.drawio"))


def breakeven():
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 11,
                         **{f"{k}.facecolor": "#faf1dc" for k in ("figure", "axes", "savefig")}})
    fig, ax = plt.subplots(figsize=(9, 6.6), dpi=200)
    limit = 0.277
    xs = [0, limit / 1.9]
    ax.fill_between(xs, [limit / 1.4, 0], color="#f2e2bd")
    ax.plot(xs, [limit / 1.4, 0], color="#7a3a0c", lw=2, label="Break-even line")
    ax.add_patch(Rectangle((0.015, 0), 0.339, 0.324, fill=False, ec="#B14A30", ls="--", lw=1.5,
                           label="95% range of each rate, 20 receipts"))
    for x, y, name, color in [(0.02, 0.03, "Current process", "#3a2c1c"),
                              (1 / 12, 0.0, "gpt-4.1-mini, observed", "#B14A30"),
                              (1 / 12, 0.125, "First version", "#6b5840")]:
        ax.plot(x, y, "o", color=color, ms=8, clip_on=False, zorder=5)
        ax.annotate(name, (x, y), xytext=(8, 6), textcoords="offset points", color=color,
                    bbox={"fc": "#faf1dc", "ec": "none", "pad": 1, "alpha": 0.9})
    ax.text(0.022, 0.052, "Cheaper than today", color="#7a3a0c")
    ax.text(0.23, 0.23, "More expensive than today", color="#6b5840")
    ax.set(xlim=(0, 0.4), ylim=(0, 0.35), xlabel="False positive rate (share wrongly sent to audit)",
           ylabel="False negative rate (share of audits missed)", title="Break-even condition of the receipt audit system")
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=1, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_fde_ch07_breakeven.png")


if __name__ == "__main__":
    pipeline()
    breakeven()
