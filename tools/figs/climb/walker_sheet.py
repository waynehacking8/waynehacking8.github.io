"""Join the poses that walker.py rendered into docs/assets/climb/walker.webp, the sheet climb.js reads (needs Pillow).

    python walker_sheet.py POSES_DIR docs/assets/climb/walker.webp
"""
import glob, sys
from PIL import Image

COLS, CELL = 7, (232, 344)  # as in walker.py and climb.js
poses = [Image.open(f).convert("RGBa").resize(CELL, Image.LANCZOS).convert("RGBA") for f in sorted(glob.glob(f"{sys.argv[1]}/?-??.png"))]
assert len(poses) == 49, len(poses)
sheet = Image.new("RGBA", (COLS * CELL[0], -(-len(poses) // COLS) * CELL[1]))
for i, pose in enumerate(poses): sheet.paste(pose, (i % COLS * CELL[0], i // COLS * CELL[1]))
sheet.save(sys.argv[2], quality=88, method=6)
