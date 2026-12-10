"""Crop the MFlashKV paper figures used in blog/mflashkv-ssd-sparse-kv.md.

Usage: python crop_paper_figs.py <path to MFlashKV-MiniMax.pdf>
The PDF ships in the MiniMax-AI/MFlashKV repo as docs/MFlashKV-MiniMax.pdf.
Needs PyMuPDF. Crops leave out the paper's own captions; the post writes its own.
"""
import sys
from pathlib import Path

import pymupdf

# name: (page, x0, y0, x1, y1) in PDF points, paper figure number in the comment
CROPS = {
    "cost-capacity": (1, 60, 512, 538, 700),  # Figure 1
    "janus": (5, 60, 74, 538, 282),           # Figure 2
    "training-free": (9, 60, 70, 538, 254),   # Figure 5
    "lookahead": (12, 60, 76, 538, 301),      # Figure 7
    "block-layout": (15, 60, 74, 538, 263),   # Figure 9
    "pool-scopes": (16, 60, 70, 538, 311),    # Figure 10
    "warm-up": (18, 60, 70, 538, 253),        # Figure 11
    "architecture": (10, 60, 408, 538, 544),  # Figure 6
    "schedule": (13, 60, 80, 538, 199),       # Figure 8
    "io-path": (20, 60, 82, 538, 327),        # Figure 12
    "end-to-end": (22, 60, 226, 538, 387),    # Figure 13
}

pdf = pymupdf.open(sys.argv[1])
out = Path(__file__).resolve().parents[2] / "docs/assets/blog/mflashkv"
out.mkdir(parents=True, exist_ok=True)
for name, (page, x0, y0, x1, y1) in CROPS.items():
    pix = pdf[page - 1].get_pixmap(dpi=200, clip=pymupdf.Rect(x0, y0, x1, y1))
    pix.save(out / f"{name}.png")
    print(name, pix.width, pix.height)
