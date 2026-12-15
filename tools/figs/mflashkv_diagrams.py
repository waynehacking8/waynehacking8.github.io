"""Draw the explanatory diagrams in blog/mflashkv-ssd-sparse-kv.md.

Writes nine SVGs under docs/assets/blog/mflashkv/ (stdlib only):
  fig_kitchen.svg      the kitchen analogy: where KV can live, guess-and-fix vs listing two steps ahead
  fig_os_analogy.svg   each KV serving design next to its operating system or database counterpart
  fig_shapes.svg       whole-session reload (LMCache) vs per-step sparse fetch (MFlashKV)
  fig_timings.svg      select-then-read vs Janus vs MFlashKV on one offloaded layer
  fig_tiers.svg        HBM, host DRAM and SSD pool against the KV a serving unit keeps
  fig_softmax_pool.svg average pooling vs Softmax Pool over four index keys (illustrative weights)
  fig_page_fit.svg     one token's shared K/V vector, and 16 tokens filling one 4 KiB page
  fig_nvme_cpu.svg     the usual remote NVMe read, where a CPU works on every read (portrait, phone-legible)
  fig_nvme_gpu.svg     MFlashKV's GPU-driven read over RDMA, issue and finish kernels (portrait)
Then render each to PNG: python tools/figs/render_svgs.py docs/assets/blog/mflashkv/fig_*.svg,
or on the Mac through ego-browser with tools/figs/render_svgs_ego.mjs (see README.md).
Block widths in fig_timings are schematic, not measured.
"""
from pathlib import Path
from xml.sax.saxutils import escape

BG = "#faf1dc"
INK = "#3a2c1c"
MUTED = "#6b5840"
CARD = "#f3e7c9"
COMPUTE_FILL = "#eadfc3"
COMPUTE_EDGE = "#b8a47a"
SELECT = "#3a2c1c"
READ = "#8f4512"
STALL = "#c9b48c"
FONT = "Helvetica Neue, Helvetica, Arial, Microsoft JhengHei, PingFang TC, sans-serif"
OUT = Path(__file__).resolve().parents[2] / "docs/assets/blog/mflashkv"


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []

    def rect(self, x, y, w, h, fill, edge=None, rx=6, dash=None, sw=1.5):
        s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"'
        if edge:
            s += f' stroke="{edge}" stroke-width="{sw}"'
        if dash:
            s += f' stroke-dasharray="{dash}"'
        self.parts.append(s + "/>")

    def text(self, x, y, s, size=18, color=INK, weight=400, anchor="middle"):
        self.parts.append(
            f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}" dominant-baseline="middle">{escape(s)}</text>'
        )

    def line(self, x1, y1, x2, y2, color=INK, sw=2, arrow=False, dash=None):
        s = f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"'
        if dash:
            s += f' stroke-dasharray="{dash}"'
        if arrow:
            s += ' marker-end="url(#arrow)"'
        self.parts.append(s + "/>")

    def save(self, name):
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}">'
            '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker></defs>'
            f'<rect width="100%" height="100%" fill="{BG}"/>'
        )
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text(head + "".join(self.parts) + "</svg>\n", encoding="utf-8")
        print(name)


def kitchen():
    s = Svg(1200, 560)
    s.text(600, 34, "The kitchen version", 24, weight=700)
    cards = [
        ("Cutting board = GPU HBM", ["Within reach, fastest", "Tiny and very expensive"]),
        ("Fridge = host DRAM", ["A few steps away", "Bigger, still costly, one per kitchen"]),
        ("Warehouse = SSD pool", ["Next building, a slow trip", "Huge, cheap, shared by every kitchen"]),
    ]
    for i, (en, lines) in enumerate(cards):
        x = 40 + i * 380
        s.rect(x, 90, 360, 170, CARD, COMPUTE_EDGE)
        s.text(x + 180, 122, en, 19, weight=700)
        for j, line in enumerate(lines):
            s.text(x + 180, 178 + j * 40, line, 16)
    rows = [
        ("Guess and fix (Janus)", [
            ("Step 1: cook, guess step 2", COMPUTE_FILL, INK),
            ("Step 2: real list, some missing", COMPUTE_FILL, INK),
            ("Run again, chef waits", STALL, INK),
        ]),
        ("List two steps ahead (MFlashKV)", [
            ("Step 1: cook, write step 3's list", COMPUTE_FILL, INK),
            ("Step 2: cook while the runner fetches", COMPUTE_FILL, INK),
            ("Step 3: everything is already here", READ, "#ffffff"),
        ]),
    ]
    for r, (en, steps) in enumerate(rows):
        y = 300 + r * 130
        s.text(40, y + 4, en, 19, weight=700, anchor="start")
        for k, (sen, fill, color) in enumerate(steps):
            x = 40 + k * 380
            s.rect(x, y + 30, 340, 60, fill, COMPUTE_EDGE if fill != READ else None)
            s.text(x + 170, y + 60, sen, 17, color, 600)
            if k < 2:
                s.line(x + 342, y + 60, x + 378, y + 60, arrow=True)
    s.save("fig_kitchen.svg")


def os_analogy():
    rows = [
        ("All-HBM", "No swap: kill and restart", "Nothing to read; evicted history is recomputed"),
        ("LMCache, HiCache", "Whole-process swap in", "Whole session, known when it resumes"),
        ("HiSparse", "Demand paging backed by DRAM", "The layer's own indexer, then fetch"),
        ("Janus", "Hardware prefetcher", "Guess from an earlier layer, fix misses"),
        ("MFlashKV", "Compiler-inserted software prefetch", "Trained selection two layers early"),
        None,
        ("16-token block = 4 KiB", "B-tree node sized to a disk page", "Partial-page reads"),
        ("One exact-LRU pool per GPU", "Unified page cache, buffer pool", "Fixed per-layer quotas"),
        ("GPU rings remote doorbells", "SPDK user-space NVMe plus RDMA", "A CPU on every I/O"),
    ]
    s = Svg(1200, 560)
    cols = [(40, 340), (390, 380), (780, 380)]
    heads = [("KV serving design"), ("OS or database analogy"), ("What decides the read")]
    for (x, w), en in zip(cols, heads):
        s.text(x + 12, 40, en, 18, weight=700, anchor="start")
    y = 70
    for row in rows:
        if row is None:
            s.line(40, y + 14, 1160, y + 14, MUTED, 1.5, dash="6 6")
            s.text(52, y + 40, "Components", 16, MUTED, 700, anchor="start")
            s.text(780 + 12, y + 40, "What it removes", 16, MUTED, 700, anchor="start")
            y += 64
            continue
        mf = row[0] == "MFlashKV"
        s.rect(40, y, 1120, 44, CARD if not mf else "#f6dcc4", READ if mf else None, rx=6, sw=2)
        for k, (x, w) in enumerate(cols):
            s.text(x + 12, y + 22, row[k], 17, weight=700 if k == 0 else 400, anchor="start")
        y += 52
    s.save("fig_os_analogy.svg")


def shapes():
    s = Svg(1200, 560)
    panels = [
        (40, "Whole-session reload (LMCache, HiCache)"),
        (620, "Per-step sparse fetch (MFlashKV)"),
    ]
    for x, en in panels:
        s.rect(x, 20, 540, 520, CARD, COMPUTE_EDGE)
        s.text(x + 270, 52, en, 21, weight=700)
    # left: one long contiguous session moves as a whole
    x = 40
    s.text(x + 30, 120, "DRAM or SSD", 16, anchor="start")
    s.rect(x + 30, 160, 480, 40, READ, rx=4)
    s.text(x + 270, 180, "one session's whole KV, read in order", 16, "#ffffff", 600)
    s.line(x + 270, 206, x + 270, 262, sw=3, arrow=True)
    s.text(x + 30, 286, "GPU HBM", 16, anchor="start")
    s.rect(x + 30, 326, 480, 40, COMPUTE_FILL, COMPUTE_EDGE, rx=4)
    s.text(x + 270, 346, "the whole session must fit here", 16, INK, 600)
    for j, en in enumerate([
        "Once per turn, when the session resumes",
        "Read set known up front: all of it",
        "Fails when HBM cannot hold the session",
    ]):
        s.text(x + 30, 400 + j * 46, en, 15, anchor="start")
    # right: many small blocks, a scattered few are picked each step
    x = 620
    s.text(x + 30, 120, "Remote SSD pool, 4 KiB blocks", 16, anchor="start")
    picked = {3, 9, 14, 22, 27, 33, 38, 45}
    for i in range(48):
        bx, by = x + 30 + (i % 16) * 30, 150 + (i // 16) * 24
        s.rect(bx, by, 26, 20, READ if i in picked else COMPUTE_FILL, None if i in picked else COMPUTE_EDGE, rx=2, sw=1)
    s.line(x + 270, 228, x + 270, 262, sw=3, arrow=True)
    s.text(x + 30, 286, "GPU HBM cache", 16, anchor="start")
    for i in range(8):
        s.rect(x + 30 + i * 30, 326, 26, 40, READ, rx=2)
    s.text(x + 300, 346, "only the picked blocks", 16, INK, 600, anchor="start")
    for j, en in enumerate([
        "Every step, every layer, top 128 per query token",
        "Read set known only when that layer runs",
        "Must arrive within about one layer",
    ]):
        s.text(x + 30, 400 + j * 46, en, 15, anchor="start")
    s.save("fig_shapes.svg")


def timings():
    s = Svg(1200, 640)
    ATTN, MOE, IDX, RD = 104, 150, 92, 170
    X0, BAR = 250, 46

    def blk(x, y, w, label, kind):
        if kind == "compute":
            s.rect(x, y, w - 3, BAR, COMPUTE_FILL, COMPUTE_EDGE, rx=4)
            s.text(x + w / 2, y + BAR / 2, label, 16, INK)
        elif kind == "stall":
            s.rect(x, y, w - 3, BAR, STALL, INK, rx=4, dash="5 4")
            s.text(x + w / 2, y + BAR / 2, label, 16, INK, 600)
        else:
            s.rect(x, y, w - 3, BAR, SELECT if kind == "select" else READ, rx=4)
            s.text(x + w / 2, y + BAR / 2, label, 16, "#ffffff", 600)
        return x + w

    def lane_labels(y, en):
        s.text(40, y + 10, en, 18, weight=700, anchor="start")
        s.text(X0 - 14, y + 58, "main stream", 14, MUTED, 600, anchor="end")
        s.text(X0 - 14, y + 112, "side stream, I/O", 14, MUTED, 600, anchor="end")

    layers = [("Attn ℓ−2", ATTN), ("MoE ℓ−2", MOE), ("Attn ℓ−1", ATTN), ("MoE ℓ−1", MOE)]

    # 1. select, then read
    y = 30
    lane_labels(y, "Select, then read")
    x = X0
    for lab, w in layers:
        x = blk(x, y + 35, w, lab, "compute")
    x = blk(x, y + 35, IDX, "Idx ℓ", "select")
    blk(x, y + 89, RD, "read", "read")
    x = blk(x, y + 35, RD, "GPU waits", "stall")
    blk(x, y + 35, ATTN, "Attn ℓ", "compute")

    # 2. Janus: guess before ℓ-1, fix after the exact selection
    y = 230
    lane_labels(y, "Guess, then fix (Janus)")
    x = blk(X0, y + 35, ATTN, "Attn ℓ−2", "compute")
    x = blk(x, y + 35, MOE, "MoE ℓ−2", "compute")
    x = blk(x, y + 35, 70, "guess", "select")
    blk(x, y + 89, ATTN + MOE, "prefetch", "read")
    x = blk(x, y + 35, ATTN, "Attn ℓ−1", "compute")
    x = blk(x, y + 35, MOE, "MoE ℓ−1", "compute")
    x = blk(x, y + 35, IDX, "Idx ℓ", "select")
    blk(x, y + 89, 110, "fix", "read")
    x = blk(x, y + 35, 110, "waits", "stall")
    blk(x, y + 35, ATTN, "Attn ℓ", "compute")

    # 3. MFlashKV: select beside MoE l-2, read across layer l-1
    y = 430
    lane_labels(y, "Select two layers early (MFlashKV)")
    x = X0
    for lab, w in layers:
        x = blk(x, y + 35, w, lab, "compute")
    blk(X0 + ATTN, y + 89, 92, "Idx ℓ", "select")
    blk(X0 + ATTN + 92, y + 89, ATTN + MOE + MOE - 92, "read, hidden behind layer ℓ−1", "read")
    blk(x, y + 35, ATTN, "Attn ℓ", "compute")

    for k, (fill, edge, dash, en) in enumerate([
        (COMPUTE_FILL, COMPUTE_EDGE, None, "compute"),
        (SELECT, None, None, "select"),
        (READ, None, None, "SSD read"),
        (STALL, INK, "5 4", "GPU waits"),
    ]):
        x = 250 + k * 220
        s.rect(x, 604, 22, 18, fill, edge, rx=3, dash=dash)
        s.text(x + 32, 613, en, 15, INK, 400, anchor="start")
    s.save("fig_timings.svg")


def tiers():
    """Three storage tiers against the KV a serving unit must keep (paper Section 1 and Figure 1)."""
    s = Svg(960, 530)
    s.text(480, 40, "Where 9.4 to 21.9 TB of KV can live", 26, weight=700)
    cols = [
        ("GPU HBM", "~100 GB for KV", "$220 / GB", "Weights take most", False),
        ("Host DRAM", "4 TB per unit", "$10 to 34 / GB", "2.4 to 5.5x too small", False),
        ("SSD pool", "PB scale", "$1.25 / GB", "Fits, but ~66 µs a remote read", True),
    ]
    for i, (en, cap, price, verdict, ok) in enumerate(cols):
        x = 30 + i * 305
        s.rect(x, 90, 290, 410, "#f6dcc4" if ok else CARD, READ if ok else COMPUTE_EDGE, sw=2.5 if ok else 1.5)
        s.text(x + 145, 136, en, 26, weight=700)
        s.text(x + 145, 196, "Capacity", 18, MUTED, 600)
        s.text(x + 145, 230, cap, 22, weight=600)
        s.text(x + 145, 290, "Price", 18, MUTED, 600)
        s.text(x + 145, 326, price, 26, READ if ok else INK, 700)
        s.line(x + 30, 372, x + 260, 372, COMPUTE_EDGE, 1.5)
        s.text(x + 145, 412, verdict, 17, weight=600)
        s.text(x + 145, 460, "fits" if ok else "does not fit", 20, READ if ok else MUTED, 700)
    s.save("fig_tiers.svg")


def softmax_pool():
    """Average pooling vs Softmax Pool over four index keys. Weights are illustrative."""
    s = Svg(960, 640)
    s.text(480, 34, "Merging four index keys into one", 26, weight=700)
    toks = ["my", "cat", "is", "Miso"]
    panels = [
        (30, "Average", [0.25, 0.25, 0.25, 0.25], "Miso keeps 25%"),
        (495, "Softmax Pool", [0.04, 0.08, 0.04, 0.84], "Miso keeps 84%"),
    ]
    for x, en, ws, res in panels:
        sp = en == "Softmax Pool"
        s.rect(x, 90, 435, 495, "#f6dcc4" if sp else CARD, READ if sp else COMPUTE_EDGE, sw=2.5 if sp else 1.5)
        s.text(x + 217, 134, en, 26, weight=700)
        if sp:
            s.text(x + 217, 186, "a learned probe scores each key", 18, MUTED, 600)
        else:
            s.text(x + 217, 186, "every key gets the same weight", 18, MUTED, 600)
        for k, (t, w) in enumerate(zip(toks, ws)):
            y = 222 + k * 64
            key = t == "Miso"
            s.rect(x + 30, y, 110, 46, READ if key else COMPUTE_FILL, None if key else COMPUTE_EDGE, rx=4)
            s.text(x + 85, y + 23, t, 22, "#ffffff" if key else INK, 700 if key else 400)
            s.rect(x + 160, y + 8, 200, 30, "#ffffff", COMPUTE_EDGE, rx=3, sw=1)
            s.rect(x + 160, y + 8, max(4, 200 * w), 30, READ if key else STALL, rx=3)
            s.text(x + 400, y + 23, f"{w:.2f}", 20, INK, 600)
        s.line(x + 217, 482, x + 217, 516, sw=3, arrow=True)
        s.text(x + 217, 552, res, 22, color=READ if sp else INK, weight=700)
    s.text(480, 615, "Weights here are made up to show the idea.", 16, MUTED)
    s.save("fig_softmax_pool.svg")


def page_fit():
    """One token's shared K/V vector and 16 tokens filling one 4 KiB SSD page (paper Section 5.4)."""
    s = Svg(960, 580)
    s.text(480, 34, "16 tokens fill exactly one SSD page", 26, weight=700)
    s.text(40, 112, "One token, one layer: 256 dims in FP8 = 256 B", 20, weight=700, anchor="start")
    x0, W = 40, 880
    w64 = W * 64 / 256
    s.rect(x0, 200, w64, 56, SELECT, rx=4)
    s.text(x0 + w64 / 2, 228, "64 dims + RoPE", 19, "#ffffff", 700)
    s.rect(x0 + w64 + 3, 200, W - w64 - 3, 56, READ, rx=4)
    s.text(x0 + w64 + (W - w64) / 2, 228, "192 dims", 19, "#ffffff", 700)
    s.line(x0, 186, x0 + W, 186, INK, 2)
    s.text(x0 + W / 2, 170, "used as K: all 256 dims", 18, INK, 600)
    s.line(x0 + w64 + 3, 270, x0 + W, 270, INK, 2)
    s.text(x0 + w64 + (W - w64) / 2, 290, "used as V: the last 192", 18, INK, 600)
    s.text(40, 350, "One block: 16 tokens x 256 B = 4,096 B", 20, weight=700, anchor="start")
    for i in range(16):
        bx = 40 + i * 55
        s.rect(bx, 400, 50, 60, READ, rx=3)
        s.text(bx + 25, 430, str(i + 1), 18, "#ffffff", 600)
    s.rect(36, 394, 888, 72, "none", INK, rx=6, sw=2.5)
    s.line(480, 470, 480, 512, sw=3, arrow=True)
    s.text(480, 540, "= one 4 KiB SSD page = one read, nothing wasted", 22, color=READ, weight=700)
    s.save("fig_page_fit.svg")



def nvme_chain(name, title, boxes, steps, footer):
    """One read path as a vertical chain, narrow enough to stay legible in a phone column."""
    W, BW, BH, PAD = 440, 392, 52, 24
    gaps = [34 + 24 * len(en) for en in steps]
    H = 84 + BH * len(boxes) + sum(gaps) + 54
    s = Svg(W, H)
    s.text(W / 2, 40, title, 23, weight=700)
    y = 84
    for i, (en, hot) in enumerate(boxes):
        s.rect(PAD, y, BW, BH, READ if hot else COMPUTE_FILL, None if hot else COMPUTE_EDGE, rx=6)
        s.text(W / 2, y + BH / 2, en, 21, "#ffffff" if hot else INK, 700)
        y += BH
        if i < len(steps):
            g = gaps[i]
            s.line(62, y + 4, 62, y + g - 4, sw=2.5, arrow=True)
            s.parts.append(f'<circle cx="62" cy="{y + g / 2 - 6}" r="15" fill="{INK}"/>')
            s.text(62, y + g / 2 - 5, str(i + 1), 17, "#ffffff", 700)
            ty = y + 26
            for line in steps[i]:
                s.text(96, ty, line, 19, INK, 600, anchor="start")
                ty += 24
            y += g
    s.text(W / 2, y + 34, footer, 19, READ, 700)
    s.h = y + 54
    s.save(name)


def nvme_cpu():
    """The usual remote read: the storage node's CPU handles every command (paper Section 3)."""
    nvme_chain(
        "fig_nvme_cpu.svg",
        "Usual path: a CPU handles every read",
        [("Storage CPU", True), ("NVMe SSD", False),
         ("Host memory", False), ("GPU HBM", False)],
        [["The CPU writes the command", "and rings the doorbell"],
         ["The SSD writes the page by DMA,", "then the CPU takes the interrupt"],
         ["The CPU forwards the data", "to the GPU"]],
        "A CPU works on every 4 KiB read.",
    )


def nvme_gpu():
    """MFlashKV's remote read: the GPU drives the remote queue over RDMA (paper Section 7, Figure 12)."""
    nvme_chain(
        "fig_nvme_gpu.svg",
        "MFlashKV: the GPU drives the queue",
        [("GPU: issue kernel", True), ("SQ + doorbell", False),
         ("NVMe SSD", False), ("Staging slot", False),
         ("GPU HBM: finish kernel", True)],
        [["Writes the command and rings", "the doorbell over RDMA"],
         ["The SSD fetches the command"],
         ["The SSD writes the page"],
         ["Reads the page back", "into HBM over RDMA"]],
        "Neither CPU touches a read.",
    )


if __name__ == "__main__":
    kitchen()
    os_analogy()
    shapes()
    timings()
    tiers()
    softmax_pool()
    page_fit()
    nvme_cpu()
    nvme_gpu()
