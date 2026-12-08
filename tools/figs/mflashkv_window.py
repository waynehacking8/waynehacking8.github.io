"""Draw the MFlashKV hero figure: one decode step around an offloaded layer l,
without lookahead and with the two-layer lookahead (after Figure 8 of the paper).

Writes docs/assets/blog/mflashkv-window.svg. Render the PNG with a headless
browser screenshot at 1200x630 (see tools/figs/README.md).
Block widths are schematic, not measured.
"""
from pathlib import Path

W, H = 1200, 630
BG = "#faf1dc"
INK = "#3a2c1c"      # site ink
MUTED = "#6b5840"    # site muted ink
COMPUTE_FILL = "#eadfc3"
COMPUTE_EDGE = "#b8a47a"
# Site palette only: ink for selection, the link rust for the read.
SELECT = "#3a2c1c"   # indexer and cache planning
READ = "#8f4512"     # SSD read
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"

ATTN, MOE, IDX, RD = 108, 168, 100, 200
X0 = 196
BAR_H = 64
GAP = 2

out = []


def rect(x, y, w, h, fill, edge=None, rx=4, dash=None):
    s = f'<rect x="{x}" y="{y}" width="{w - GAP}" height="{h}" rx="{rx}" fill="{fill}"'
    if edge:
        s += f' stroke="{edge}" stroke-width="1.5"'
    if dash:
        s += f' stroke-dasharray="{dash}"'
    out.append(s + "/>")


def text(x, y, s, size=20, color=INK, weight=400, anchor="middle"):
    out.append(
        f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{color}" '
        f'font-weight="{weight}" text-anchor="{anchor}" dominant-baseline="middle">{s}</text>'
    )


def block(x, y, w, label, kind):
    if kind == "compute":
        rect(x, y, w, BAR_H, COMPUTE_FILL, COMPUTE_EDGE)
        text(x + w / 2, y + BAR_H / 2, label, 22, INK)
    else:
        rect(x, y, w, BAR_H, SELECT if kind == "select" else READ)
        text(x + w / 2, y + BAR_H / 2, label, 22, "#ffffff", 600)
    return x + w


def main_path(y, extra):
    x = X0
    for lab, w in [("Attn ℓ−2", ATTN), ("MoE ℓ−2", MOE), ("Attn ℓ−1", ATTN), ("MoE ℓ−1", MOE)]:
        x = block(x, y, w, lab, "compute")
    for lab, w, kind in extra:
        x = block(x, y, w, lab, kind)
    return block(x, y, ATTN, "Attn ℓ", "compute")


out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
out.append(f'<rect width="{W}" height="{H}" fill="{BG}"/>')

# row 1: no lookahead, selection and read sit on the main path
y1 = 120
text(30, y1 + BAR_H / 2, "No lookahead", 22, INK, 600, "start")
end1 = main_path(y1, [("Index ℓ", IDX, "select"), ("SSD read", RD, "read")])

# row 2: two-layer lookahead, selection beside MoE l-2, read beside layer l-1
y2 = 320
text(30, y2 + BAR_H / 2 - 13, "Two-layer", 22, INK, 600, "start")
text(30, y2 + BAR_H / 2 + 15, "lookahead", 22, INK, 600, "start")
end2 = main_path(y2, [])
side = y2 + BAR_H + 14
sel_w = MOE - 20
block(X0 + ATTN, side, sel_w, "Index ℓ", "select")
rd_x = X0 + ATTN + sel_w
rd_w = X0 + 2 * ATTN + 2 * MOE - rd_x
block(rd_x, side, rd_w, "SSD read", "read")
text(X0 + ATTN, side + BAR_H + 28, "indexer beside MoE ℓ−2, SSD read during layer ℓ−1", 20, MUTED, 400, "start")

# window bracket A_l over row 2
wx0, wx1 = X0 + ATTN, X0 + ATTN + MOE + ATTN + MOE
by = y2 - 26
out.append(f'<path d="M{wx0} {by + 10} V{by} H{wx1 - GAP} V{by + 10}" fill="none" stroke="{MUTED}" stroke-width="1.5"/>')
text((wx0 + wx1) / 2, by - 18, "window A<tspan baseline-shift=\"sub\" font-size=\"16\">ℓ</tspan> = MoE ℓ−2 + layer ℓ−1", 20, MUTED)

# saved time
out.append(f'<path d="M{end2 - GAP} {y2 + BAR_H / 2} H{end1 - GAP}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="5 5"/>')
text((end2 + end1) / 2, y2 + BAR_H / 2 - 20, "time saved", 20, MUTED)

# time axis
ay = 566
out.append(f'<path d="M{X0} {ay} H{end1 + 20}" stroke="{MUTED}" stroke-width="1.5"/>')
out.append(f'<path d="M{end1 + 20} {ay} l-10 -6 v12 z" fill="{MUTED}"/>')
text(X0, ay + 28, "time in one decode step (schematic)", 19, MUTED, 400, "start")

# legend
lx, ly = 30, 42
for i, (lab, fill, edge) in enumerate([("Model compute", COMPUTE_FILL, COMPUTE_EDGE),
                                       ("Indexer and cache planning", SELECT, None),
                                       ("SSD read", READ, None)]):
    x = lx + i * 330
    rect(x, ly - 12, 26, 24, fill, edge)
    text(x + 36, ly, lab, 21, INK, 400, "start")

out.append("</svg>")
dst = Path(__file__).resolve().parents[2] / "docs/assets/blog/mflashkv-window.svg"
dst.write_text("\n".join(out), encoding="utf-8")
print(dst)
