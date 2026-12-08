"""Draw the hero figure for the poteto seven-layers post: the seven layers a
rule for a coding agent can live in, and the loops that move rules between them.

Writes docs/assets/blog/poteto-seven-layers.svg. Render the PNG with a browser
screenshot at 1200x630 (see tools/figs/README.md).
"""
from pathlib import Path

W, H = 1200, 630
BG = "#faf1dc"
INK = "#3a2c1c"
MUTED = "#6b5840"
FILL = "#eadfc3"
EDGE = "#b8a47a"
RUST = "#8f4512"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"

LAYERS = ["1  Codebase shape", "2  Static analysis", "3  Testing", "4  Formal methods",
          "5  Runtime", "6  Feedback loop", "7  Agent judgment"]
CX, TOP, BH, GAP = 590, 58, 60, 12
out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
       f'<rect width="{W}" height="{H}" fill="{BG}"/>',
       f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" orient="auto">'
       f'<path d="M0,0 L10,5 L0,10 z" fill="{RUST}"/></marker></defs>']


def text(x, y, s, size=20, color=INK, weight=400, anchor="middle"):
    out.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{color}" '
               f'font-weight="{weight}" text-anchor="{anchor}" dominant-baseline="middle">{s}</text>')


def ymid(i):
    return TOP + i * (BH + GAP) + BH / 2


for i, name in enumerate(LAYERS):
    w = 600 - i * 50
    x, y = CX - w / 2, TOP + i * (BH + GAP)
    if i < 6:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{BH}" rx="4" fill="{FILL}" stroke="{EDGE}" stroke-width="1.5"/>')
        text(CX, y + BH / 2, name, 23)
    else:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{BH}" rx="4" fill="{BG}" stroke="{RUST}" '
                   f'stroke-width="2" stroke-dasharray="8 6"/>')
        text(CX, y + BH / 2, name, 23, RUST, 600)

# left bracket: who enforces the rule
bx = 200
out.append(f'<path d="M{bx + 14},{TOP} H{bx} V{TOP + 6 * (BH + GAP) - GAP} H{bx + 14}" fill="none" stroke="{MUTED}" stroke-width="1.5"/>')
text(bx - 14, (TOP + TOP + 6 * (BH + GAP) - GAP) / 2 - 14, "Enforced by", 18, MUTED, anchor="end")
text(bx - 14, (TOP + TOP + 6 * (BH + GAP) - GAP) / 2 + 12, "code and tools", 18, MUTED, anchor="end")
text(bx - 14, ymid(6) - 12, "Works only if", 18, RUST, anchor="end")
text(bx - 14, ymid(6) + 14, "the agent reads it", 18, RUST, anchor="end")

# right: /correct moves a mistake class up
ax = 950
out.append(f'<path d="M{ax},{ymid(6)} V{ymid(0)} H{CX + 300 + 6}" fill="none" stroke="{RUST}" stroke-width="3" marker-end="url(#a)"/>')
out.append(f'<line x1="{CX + 175 + 8}" y1="{ymid(6)}" x2="{ax}" y2="{ymid(6)}" stroke="{RUST}" stroke-width="3"/>')
text(ax + 22, ymid(1) + 6, "/correct", 24, RUST, 700, "start")
text(ax + 22, ymid(1) + 38, "moves a repeated", 18, INK, anchor="start")
text(ax + 22, ymid(1) + 62, "mistake to the highest", 18, INK, anchor="start")
text(ax + 22, ymid(1) + 86, "layer that can hold it", 18, INK, anchor="start")
text(ax + 22, ymid(4) + 4, "/no-prose + evals", 24, RUST, 700, "start")
text(ax + 22, ymid(4) + 36, "delete or convert text,", 18, INK, anchor="start")
text(ax + 22, ymid(4) + 60, "keep the rest only if a", 18, INK, anchor="start")
text(ax + 22, ymid(4) + 84, "blinded eval shows it helps", 18, INK, anchor="start")

out.append("</svg>")
dst = Path(__file__).resolve().parents[2] / "docs/assets/blog/poteto-seven-layers.svg"
dst.write_text("\n".join(out), encoding="utf-8")
print(dst)
