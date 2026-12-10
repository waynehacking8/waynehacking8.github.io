"""Draw the explanatory diagrams in blog/mflashkv-ssd-sparse-kv.md.

Writes four SVGs under docs/assets/blog/mflashkv/ (stdlib only):
  fig_kitchen.svg      the kitchen analogy: where KV can live, guess-and-fix vs listing two steps ahead
  fig_os_analogy.svg   each KV serving design next to its operating system or database counterpart
  fig_shapes.svg       whole-session reload (LMCache) vs per-step sparse fetch (MFlashKV)
  fig_timings.svg      select-then-read vs Janus vs MFlashKV on one offloaded layer
Then render each to PNG: python tools/figs/render_svgs.py docs/assets/blog/mflashkv/fig_*.svg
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


def two_lines(s, x, y, en, zh, size=17, color=INK, weight=400, anchor="middle"):
    s.text(x, y, en, size, color, weight, anchor)
    s.text(x, y + size + 6, zh, size - 2, MUTED, 400, anchor)


def kitchen():
    s = Svg(1200, 700)
    two_lines(s, 600, 34, "The kitchen version", "廚房版", 24, weight=700)
    cards = [
        ("Cutting board = GPU HBM", "砧板 = 顯卡記憶體", ["Within reach, fastest", "伸手就拿到", "Tiny and very expensive", "很小，非常貴"]),
        ("Fridge = host DRAM", "冰箱 = 主記憶體", ["A few steps away", "走兩步", "Bigger, still costly, one per kitchen", "大一些，仍貴，每間廚房各一台"]),
        ("Warehouse = SSD pool", "倉庫 = SSD 池", ["Next building, a slow trip", "在隔壁大樓，跑一趟很慢", "Huge, cheap, shared by every kitchen", "很大，便宜，所有廚房共用"]),
    ]
    for i, (en, zh, lines) in enumerate(cards):
        x = 40 + i * 380
        s.rect(x, 90, 360, 210, CARD, COMPUTE_EDGE)
        two_lines(s, x + 180, 122, en, zh, 19, weight=700)
        for j in range(0, 4, 2):
            two_lines(s, x + 180, 190 + j * 30, lines[j], lines[j + 1], 16)
    rows = [
        ("Guess and fix (Janus)", "先猜，猜錯再補", [
            ("Step 1: cook, guess step 2", "第 1 步：做菜，順便猜第 2 步", COMPUTE_FILL, INK),
            ("Step 2: real list, some missing", "第 2 步：正式決定，缺了幾樣", COMPUTE_FILL, INK),
            ("Run again, chef waits", "再跑一趟，廚師站著等", STALL, INK),
        ]),
        ("List two steps ahead (MFlashKV)", "提前兩步開清單", [
            ("Step 1: cook, write step 3's list", "第 1 步：做菜，寫好第 3 步清單", COMPUTE_FILL, INK),
            ("Step 2: cook while the runner fetches", "第 2 步：照常做菜，搬運員去倉庫", COMPUTE_FILL, INK),
            ("Step 3: everything is already here", "第 3 步：食材已經到了", READ, "#ffffff"),
        ]),
    ]
    for r, (en, zh, steps) in enumerate(rows):
        y = 350 + r * 170
        two_lines(s, 40, y + 4, en, zh, 19, weight=700, anchor="start")
        for k, (sen, szh, fill, color) in enumerate(steps):
            x = 40 + k * 380
            s.rect(x, y + 44, 340, 90, fill, COMPUTE_EDGE if fill != READ else None)
            s.text(x + 170, y + 78, sen, 17, color, 600)
            s.text(x + 170, y + 104, szh, 15, color if fill == READ else MUTED)
            if k < 2:
                s.line(x + 342, y + 89, x + 378, y + 89, arrow=True)
    s.save("fig_kitchen.svg")


def os_analogy():
    rows = [
        ("All-HBM", "全放顯卡", "No swap: kill and restart", "不開 swap，放不下就重跑", "Nothing to read; evicted history is recomputed", "不用讀；被踢掉的要重算"),
        ("LMCache, HiCache", "整段搬回", "Whole-process swap in", "整個行程換入", "Whole session, known when it resumes", "整段都要，事前就知道"),
        ("HiSparse", "稀疏 KV 放主記憶體", "Demand paging backed by DRAM", "需求分頁，後備在 DRAM", "The layer's own indexer, then fetch", "算到該層才選、才拿"),
        ("Janus", "模型不動，用猜的", "Hardware prefetcher", "硬體預取器", "Guess from an earlier layer, fix misses", "前一層先猜，猜漏補讀"),
        ("MFlashKV", "模型和儲存一起設計", "Compiler-inserted software prefetch", "編譯器插入的軟體預取", "Trained selection two layers early", "訓練過的提前兩層選擇"),
        None,
        ("16-token block = 4 KiB", "一個 block 剛好一頁", "B-tree node sized to a disk page", "B-tree 節點等於一頁", "Partial-page reads", "讀半頁浪費頻寬"),
        ("One exact-LRU pool per GPU", "整張 GPU 共用一個池", "Unified page cache, buffer pool", "統一 page cache、buffer pool", "Fixed per-layer quotas", "每層固定配額"),
        ("GPU rings remote doorbells", "GPU 直接按遠端門鈴", "SPDK user-space NVMe plus RDMA", "SPDK 使用者空間 NVMe 加 RDMA", "A CPU on every I/O", "每筆 I/O 都經 CPU"),
    ]
    s = Svg(1200, 760)
    cols = [(40, 340), (390, 380), (780, 380)]
    heads = [("KV serving design", "KV 服務的做法"), ("OS or database analogy", "作業系統或資料庫的類比"), ("What decides the read", "誰決定讀什麼")]
    for (x, w), (en, zh) in zip(cols, heads):
        two_lines(s, x + 12, 34, en, zh, 18, weight=700, anchor="start")
    y = 80
    for row in rows:
        if row is None:
            s.line(40, y + 14, 1160, y + 14, MUTED, 1.5, dash="6 6")
            s.text(52, y + 40, "Components", 16, MUTED, 700, anchor="start")
            s.text(780 + 12, y + 40, "What it removes  ·  它拿掉了什麼", 16, MUTED, 700, anchor="start")
            y += 64
            continue
        mf = row[0] == "MFlashKV"
        s.rect(40, y, 1120, 62, CARD if not mf else "#f6dcc4", READ if mf else None, rx=6, sw=2)
        for k, (x, w) in enumerate(cols):
            two_lines(s, x + 12, y + 20, row[2 * k], row[2 * k + 1], 17, weight=700 if k == 0 else 400, anchor="start")
        y += 70
    s.save("fig_os_analogy.svg")


def shapes():
    s = Svg(1200, 560)
    panels = [
        (40, "Whole-session reload", "整段搬回（LMCache、HiCache）"),
        (620, "Per-step sparse fetch", "每步挑一點（MFlashKV）"),
    ]
    for x, en, zh in panels:
        s.rect(x, 20, 540, 520, CARD, COMPUTE_EDGE)
        two_lines(s, x + 270, 52, en, zh, 21, weight=700)
    # left: one long contiguous session moves as a whole
    x = 40
    two_lines(s, x + 30, 120, "DRAM or SSD", "主記憶體或硬碟", 16, anchor="start")
    s.rect(x + 30, 160, 480, 40, READ, rx=4)
    s.text(x + 270, 180, "one session's whole KV, read in order", 16, "#ffffff", 600)
    s.line(x + 270, 206, x + 270, 262, sw=3, arrow=True)
    two_lines(s, x + 30, 286, "GPU HBM", "顯卡記憶體", 16, anchor="start")
    s.rect(x + 30, 326, 480, 40, COMPUTE_FILL, COMPUTE_EDGE, rx=4)
    s.text(x + 270, 346, "the whole session must fit here", 16, INK, 600)
    for j, (en, zh) in enumerate([
        ("Once per turn, when the session resumes", "每輪一次，在 session 回來時"),
        ("Read set known up front: all of it", "事前就知道要讀什麼：全部"),
        ("Fails when HBM cannot hold the session", "顯卡放不下整段時就失效"),
    ]):
        two_lines(s, x + 30, 400 + j * 46, en, zh, 15, anchor="start")
    # right: many small blocks, a scattered few are picked each step
    x = 620
    two_lines(s, x + 30, 120, "Remote SSD pool, 4 KiB blocks", "遠端 SSD 池，每塊 4 KiB", 16, anchor="start")
    picked = {3, 9, 14, 22, 27, 33, 38, 45}
    for i in range(48):
        bx, by = x + 30 + (i % 16) * 30, 150 + (i // 16) * 24
        s.rect(bx, by, 26, 20, READ if i in picked else COMPUTE_FILL, None if i in picked else COMPUTE_EDGE, rx=2, sw=1)
    s.line(x + 270, 228, x + 270, 262, sw=3, arrow=True)
    two_lines(s, x + 30, 286, "GPU HBM cache", "顯卡上的快取", 16, anchor="start")
    for i in range(8):
        s.rect(x + 30 + i * 30, 326, 26, 40, READ, rx=2)
    s.text(x + 300, 346, "only the picked blocks", 16, INK, 600, anchor="start")
    for j, (en, zh) in enumerate([
        ("Every step, every layer, top 128 per query token", "每一步、每一層，每個 query token 選 128 塊"),
        ("Read set known only when that layer runs", "算到那一層才知道要讀哪些"),
        ("Must arrive within about one layer", "大約一層的時間內就要送到"),
    ]):
        two_lines(s, x + 30, 400 + j * 46, en, zh, 15, anchor="start")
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

    def lane_labels(y, en, zh):
        two_lines(s, 40, y + 10, en, zh, 18, weight=700, anchor="start")
        s.text(X0 - 14, y + 58, "main stream", 14, MUTED, 600, anchor="end")
        s.text(X0 - 14, y + 112, "side stream, I/O", 14, MUTED, 600, anchor="end")

    layers = [("Attn ℓ−2", ATTN), ("MoE ℓ−2", MOE), ("Attn ℓ−1", ATTN), ("MoE ℓ−1", MOE)]

    # 1. select, then read
    y = 30
    lane_labels(y, "Select, then read", "選完才讀")
    x = X0
    for lab, w in layers:
        x = blk(x, y + 35, w, lab, "compute")
    x = blk(x, y + 35, IDX, "Idx ℓ", "select")
    blk(x, y + 89, RD, "read", "read")
    x = blk(x, y + 35, RD, "GPU waits", "stall")
    blk(x, y + 35, ATTN, "Attn ℓ", "compute")

    # 2. Janus: guess before ℓ-1, fix after the exact selection
    y = 230
    lane_labels(y, "Guess, then fix", "先猜再補（Janus）")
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
    lane_labels(y, "Select two layers early", "提前兩層選（MFlashKV）")
    x = X0
    for lab, w in layers:
        x = blk(x, y + 35, w, lab, "compute")
    blk(X0 + ATTN, y + 89, 92, "Idx ℓ", "select")
    blk(X0 + ATTN + 92, y + 89, ATTN + MOE + MOE - 92, "read, hidden behind layer ℓ−1", "read")
    blk(x, y + 35, ATTN, "Attn ℓ", "compute")

    for k, (fill, edge, dash, en) in enumerate([
        (COMPUTE_FILL, COMPUTE_EDGE, None, "compute  計算"),
        (SELECT, None, None, "select  選擇"),
        (READ, None, None, "SSD read  讀取"),
        (STALL, INK, "5 4", "GPU waits  等待"),
    ]):
        x = 250 + k * 220
        s.rect(x, 604, 22, 18, fill, edge, rx=3, dash=dash)
        s.text(x + 32, 613, en, 15, INK, 400, anchor="start")
    s.save("fig_timings.svg")


if __name__ == "__main__":
    kitchen()
    os_analogy()
    shapes()
    timings()
