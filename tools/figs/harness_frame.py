"""Draw the hero figure for the agent harness post: the five-step frame for an
open harness design question, with a flight booking agent as the example.

Writes docs/assets/blog/agent-harness-frame.svg. Render the PNG with a browser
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

STEPS = [
    ("1", ["Task and", "done check"], ["One booking,", "within budget,", "no double charge"]),
    ("2", ["Harness", "parts"], ["Tools, context,", "sandbox, stopping,", "permissions"]),
    ("3", ["Failure", "modes"], ["Wrong tool, a retry", "that books twice,", "an injected page"]),
    ("4", ["Controls", "by layer"], ["Schema check,", "idempotency key,", "approval to pay"]),
    ("5", ["Eval and", "rollout"], ["Final DB state,", "pass^k, broken", "tools on purpose"]),
]
BW, BH, X0, GAPX, Y0 = 196, 150, 40, 36, 160
out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
       f'<rect width="{W}" height="{H}" fill="{BG}"/>',
       f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto">'
       f'<path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
       f'<marker id="r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto">'
       f'<path d="M0,0 L10,5 L0,10 z" fill="{RUST}"/></marker></defs>']


def text(x, y, s, size=20, color=INK, weight=400, anchor="middle"):
    out.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{color}" '
               f'font-weight="{weight}" text-anchor="{anchor}" dominant-baseline="middle">{s}</text>')


xs = [X0 + i * (BW + GAPX) for i in range(5)]
for i, (n, title, ex) in enumerate(STEPS):
    x = xs[i]
    out.append(f'<rect x="{x}" y="{Y0}" width="{BW}" height="{BH}" rx="4" fill="{FILL}" stroke="{EDGE}" stroke-width="1.5"/>')
    text(x + BW / 2, Y0 + 32, n, 26, RUST, 700)
    text(x + BW / 2, Y0 + 76, title[0], 24, INK, 600)
    text(x + BW / 2, Y0 + 106, title[1], 24, INK, 600)
    for k, line in enumerate(ex):
        text(x + BW / 2, Y0 + BH + 44 + k * 28, line, 19, MUTED)
    if i < 4:
        out.append(f'<line x1="{x + BW + 4}" y1="{Y0 + BH / 2}" x2="{xs[i + 1] - 4}" y2="{Y0 + BH / 2}" '
                   f'stroke="{INK}" stroke-width="2" marker-end="url(#a)"/>')

text(X0, 96, "Flight booking agent", 22, INK, 600, "start")
out.append(f'<line x1="{X0}" y1="122" x2="{W - X0}" y2="122" stroke="{EDGE}" stroke-width="1"/>')

# feedback: new failure classes from the eval go back to step 3
yb = Y0 + BH + 170
x5, x3 = xs[4] + BW / 2, xs[2] + BW / 2
out.append(f'<path d="M{x5},{Y0 + BH + 128} V{yb} H{x3} V{Y0 + BH + 132}" fill="none" stroke="{RUST}" '
           f'stroke-width="2.5" marker-end="url(#r)"/>')
text((x3 + x5) / 2, yb + 26, "Every new failure class the eval finds goes back to step 3", 20, RUST)

out.append("</svg>")
dst = Path(__file__).resolve().parents[2] / "docs/assets/blog/agent-harness-frame.svg"
dst.write_text("\n".join(out), encoding="utf-8")
print(dst)
