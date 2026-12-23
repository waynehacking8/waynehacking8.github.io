"""Timeline figure for blog/agentic-kv-cache-on-ssd.md: why an NVMe load costs nothing on a busy engine and
about 0.4 s on an idle one. English only.

Usage: python agentic_kv_timeline.py OUT_DIR
Writes OUT_DIR/fig_timeline.drawio and .png (draw.io desktop CLI, see drawio.py).
Numbers, from the vLLM post "Skip the DRAM Tier" (2026-11-23):
  busy: DeepSeek-V4-Pro at 64 sessions, a load took 0.80 s from DRAM and 0.85 s from NVMe and finished about 2 s
        before the request's prefill started (queue and prefill widths are schematic);
  idle: one request with a 128K-token prefix, first token 0.45 s after a DRAM hit, 0.84 s after an NVMe hit,
        7.7 s after a recompute (MoRI's guide, Kimi-K2.6 under SGLang).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from drawio import BLUE, BODY, FONT, INK, LINE, MUTED, RED, TINT, Diagram  # noqa: E402

out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

S = 100  # px per second
X0 = 215  # time zero
W, H = 1200, 640
d = Diagram(W, H)


def bar(x, y, w, h, label, fill, stroke, color=INK, dashed=0, align="center"):
    st = (f"rounded=1;arcSize=14;absoluteArcSize=1;html=1;whiteSpace=wrap;fillColor={fill};strokeColor={stroke};"
          f"strokeWidth=1.5;dashed={dashed};fontFamily={FONT};fontSize=14;fontColor={color};align={align};"
          f"verticalAlign=middle;spacingLeft=6;spacingRight=4;")
    return d._vertex(label, st, x, y, w, h)


def tick(x, y0, y1, label):
    d.cells.append(
        f'<mxCell id="{d._id()}" value="" style="html=1;endArrow=none;strokeColor={RED};strokeWidth=2;dashed=1;" edge="1" parent="1">'
        f'<mxGeometry relative="1" as="geometry"><mxPoint x="{x}" y="{y0}" as="sourcePoint"/>'
        f'<mxPoint x="{x}" y="{y1}" as="targetPoint"/></mxGeometry></mxCell>')
    d.text(x - 70, y0 - 24, 140, 20, label, size=13, color=RED, align="center")


d.text(15, 8, W - 30, 28, "Where an SSD load goes: hidden in the queue on a busy engine, visible on an idle one",
       size=19, color=INK, bold=True)

# Panel A: busy engine.
d.text(15, 50, W - 30, 24, '<span style="font-weight:600">A. Busy engine</span> (DeepSeek-V4-Pro on vLLM, 64 sessions): '
       "the request waits for a prefill slot anyway", size=16, color=INK)
ya = (110, 170)
wait = 285  # 0.85 s load plus about 2 s of slack, as reported
for y, src, load in ((ya[0], "DRAM hit", 0.80), (ya[1], "NVMe hit", 0.85)):
    d.text(15, y, 190, 40, src, size=15, color=INK, bold=True)
    bar(X0, y, wait, 40, "", "#FFFFFF", LINE, dashed=1)
    bar(X0 + 2, y + 6, load * S, 28, f"{load:.2f}\u00a0s", TINT, LINE)
    d.text(X0 + load * S + 12, y + 6, wait - load * S - 16, 28, "KV loaded, still waiting for a prefill slot", size=13, color=MUTED)
    bar(X0 + wait, y, 90, 40, "prefill the new turn", "#FAF9F5", "#D9D7CF", align="center")
tick(X0 + wait + 90, ya[0] - 2, ya[1] + 44, "first token")
d.text(X0 + wait + 110, ya[0] + 20, W - (X0 + wait + 110) - 15, 70,
       "Same first-token time for both. The load hides because the wait for a slot is longer than the load: "
       "it finished about 2 s before prefill began.", size=13, color=BODY)

# Panel B: idle engine.
yb0 = 270
d.text(15, yb0, W - 30, 24, '<span style="font-weight:600">B. Idle engine</span> (Kimi-K2.6 on SGLang, one request, '
       "128K-token prefix): no queue, so the load sits on the critical path", size=16, color=INK)
rows = (("DRAM hit", 0.45, "#FAF9F5", "#D9D7CF", "0.45 s"), ("NVMe hit", 0.84, "#FAF9F5", "#D9D7CF", "0.84 s"),
        ("Recompute", 7.7, "#FCF0ED", "#F2C6BB", "7.7 s: prefill all 128K tokens again"))
for k, (src, t, fill, stroke, lab) in enumerate(rows):
    y = yb0 + 50 + k * 60
    d.text(15, y, 190, 40, src, size=15, color=INK, bold=True)
    bar(X0, y, t * S, 40, "" if t < 2 else lab, fill, stroke)
    if t < 2:
        d.text(X0 + t * S + 10, y + 6, 200, 28, lab + " to the first token", size=14, color=BODY)

# Time axis for panel B.
ya_axis = yb0 + 50 + 3 * 60 + 6
d.cells.append(
    f'<mxCell id="{d._id()}" value="" style="html=1;endArrow=open;endFill=0;strokeColor={MUTED};strokeWidth=1;" edge="1" parent="1">'
    f'<mxGeometry relative="1" as="geometry"><mxPoint x="{X0}" y="{ya_axis}" as="sourcePoint"/>'
    f'<mxPoint x="{X0 + 8.4 * S}" y="{ya_axis}" as="targetPoint"/></mxGeometry></mxCell>')
for s in range(0, 9):
    d.text(X0 + s * S - 20, ya_axis + 4, 40, 18, f"{s} s", size=12, color=MUTED, align="center")
bar(15, H - 78, 28, 16, "", TINT, LINE)
d.text(51, H - 82, 300, 24, "a KV load (panel A)", size=14, color=BODY)
bar(330, H - 78, 28, 16, "", "#FAF9F5", "#D9D7CF")
d.text(366, H - 82, 420, 24, "the whole time to first token (panel B)", size=14, color=BODY)
d.text(15, H - 50, W - 30, 46, "Two different setups. Panel A: the loads are to scale, queue and prefill widths are "
       "schematic. Panel B: to scale, from MoRI's guide. Source: vLLM blog, Skip the DRAM Tier.",
       size=13, color=MUTED)
print(d.save(out / "fig_timeline.drawio"))
