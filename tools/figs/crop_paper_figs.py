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
