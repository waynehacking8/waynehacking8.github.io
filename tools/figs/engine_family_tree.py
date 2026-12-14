"""Figure for the post on the inference engines people are talking about: Strata and the five engines
built from its code.

Usage: python engine_family_tree.py OUT_DIR
Writes OUT_DIR/fig_engine_family_tree.drawio and .png (draw.io desktop CLI, see drawio.py).
Sources: Basalt README L152 (forks Strata), Basalt-Ada README L3, Adamant README L5-8, Xolotl
README L7, Halocline README L220-224 (code snapshot of Strata, Basalt and an Ada port of Basalt),
at the commits linked from the post.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from drawio import INK, Diagram  # noqa: E402

out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

d = Diagram(900, 470)
d.text(15, 8, 870, 28, "Strata and the engines built from its code", size=17, color=INK, bold=True)

W, H = 190, 90
strata = d.box(355, 52, W, H, "Strata", "NVIDIA, AMD, Intel, Apple", "desktop app for big models")
basalt = d.box(155, 182, W, H, "Basalt", "NVIDIA Blackwell", "Strata fork for RTX 50")
xolotl = d.box(605, 182, W, H, "Xolotl", "RTX 4090 + 110 GB RAM", "adds engines for huge models")
ada = d.box(10, 312, W, H, "Basalt-Ada", "RTX 40", "long context on 8-16 GB cards")
adamant = d.box(225, 312, W, H, "Adamant", "RTX 40, RTX 30 planned", "early development")
halo = d.box(440, 312, W, H, "Halocline", "RTX 4090", "measures what each shortcut costs")

d.edge(strata, basalt, "fork", ex=0.25, ey=1, nx=0.5, ny=0, points=[(402.5, 162), (250, 162)], ly=-2)
d.edge(strata, xolotl, "built from", ex=0.75, ey=1, nx=0.5, ny=0, points=[(497.5, 162), (700, 162)], ly=-2)
d.edge(basalt, ada, "fork", ex=0.25, ey=1, nx=0.5, ny=0, points=[(202.5, 292), (105, 292)], ly=-2)
d.edge(basalt, adamant, "fork", ex=(320 - 155) / W, ey=1, nx=0.5, ny=0, lx=22)
d.edge(basalt, halo, "code snapshot", ex=1, ey=0.5, nx=0.5, ny=0, points=[(535, 227)], ly=-2)

d.legend_item(20, 432, "svc", "Engine: name, GPUs, what it adds", w=300)
d.legend_item(400, 432, "arrow", "Code taken from the parent", w=240)
print(d.save(out / "fig_engine_family_tree.drawio"))
