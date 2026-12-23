"""Concept figures for blog/agentic-kv-cache-on-ssd.md, English only. They teach mechanisms, so block counts and
widths are schematic; measured numbers stay in the post text and its sources.

Usage: python agentic_kv_concepts.py OUT_DIR
Writes OUT_DIR/fig_prefix_blocks, fig_hybrid_resume, fig_segments, fig_touch, fig_reuse_gap, fig_chain_loop and
fig_breakeven (.drawio and .png) with the
draw.io desktop CLI (see drawio.py).

Sources for the mechanisms drawn:
  fig_prefix_blocks: vLLM design doc "Automatic Prefix Caching" (block hash = parent hash, block tokens, extra hashes).
  fig_hybrid_resume: vLLM blog "Skip the DRAM Tier" (2026-11-23), lesson 3 and the DeepSeek-V4.1-Flash paragraph.
  fig_segments: same post, lesson 1 (append-only segment files; the cleaner picks files with the fewest live blocks).
  fig_touch: same post, lesson 2 (touch reports GPU prefix hits to the pool).
  fig_reuse_gap: the retention model T = C / R of the same post; gaps and T are illustrative.
  fig_chain_loop: the post's own chain; no external numbers.
  fig_breakeven: t_load = t0 + P b / B against P / v, with the assumed v, B and t0 printed in the figure.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from drawio import BLUE, BODY, FONT, INK, LINE, MUTED, RED, TINT, Diagram  # noqa: E402

GREY_FILL, GREY_LINE = "#FAF9F5", "#D9D7CF"
HIT = (TINT, LINE)
MISS = ("#FFFFFF", GREY_LINE)


def cell(d, x, y, w, h, label, fill, stroke, color=INK, size=14, dashed=0, sw=1.5, align="center"):
    st = (f"rounded=1;arcSize=16;absoluteArcSize=1;html=1;whiteSpace=wrap;fillColor={fill};strokeColor={stroke};"
          f"strokeWidth={sw};dashed={dashed};fontFamily={FONT};fontSize={size};fontColor={color};align={align};"
          f"verticalAlign=middle;spacingLeft=4;spacingRight=4;")
    return d._vertex(label, st, x, y, w, h)


def line(d, x0, y0, x1, y1, color=RED, dashed=1, width=2, arrow=False):
    end = "endArrow=open;endFill=0;endSize=8;" if arrow else "endArrow=none;"
    d.cells.append(
        f'<mxCell id="{d._id()}" value="" style="html=1;{end}strokeColor={color};strokeWidth={width};dashed={dashed};" '
        f'edge="1" parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="{x0}" y="{y0}" as="sourcePoint"/>'
        f'<mxPoint x="{x1}" y="{y1}" as="targetPoint"/></mxGeometry></mxCell>')


def two(name, sub):
    return f'<span style="font-weight:600">{name}</span><br><font style="font-size:13px" color="{MUTED}">{sub}</font>'


def swatch(d, x, y, fill, stroke, text, w=260, dashed=0):
    cell(d, x, y, 28, 16, "", fill, stroke, dashed=dashed)
    d.text(x + 36, y - 2, w, 20, text, size=14, color=BODY)


def fig_prefix_blocks(out):
    W, H = 1200, 620
    d = Diagram(W, H)
    d.text(15, 8, W - 30, 28, "Prefix caching in an agent loop: a block is named by its tokens and every token before it",
           size=19, color=INK, bold=True)
    X0, BH = 215, 58
    parts = {"sys": ("System prompt", 170), "tools": ("Tool definitions", 170), "task": ("User task", 150),
             "reply": ("Model reply, tool call", 190), "result": ("Tool result", 150), "task2": ("A different task", 150),
             "summary": ("Summary of turns 1 and 2", 230), "next": ("New request", 150)}
    rows = (
        ("Turn 1", [("sys", "k1 = H(none, tokens)", MISS), ("tools", "k2 = H(k1, tokens)", MISS),
                    ("task", "k3 = H(k2, tokens)", MISS)], "3 blocks computed"),
        ("Turn 2, same session", [("sys", "k1: found", HIT), ("tools", "k2: found", HIT), ("task", "k3: found", HIT),
                                  ("reply", "k4 = H(k3, tokens)", MISS), ("result", "k5 = H(k4, tokens)", MISS)],
         "3 found, 2 computed"),
        ("Another session", [("sys", "k1: found", HIT), ("tools", "k2: found", HIT),
                             ("task2", "H(k2, tokens): new", MISS)], "2 found, 1 computed"),
        ("Turn 3, history compacted", [("sys", "k1: found", HIT), ("tools", "k2: found", HIT),
                                       ("summary", "H(k2, tokens): new", MISS), ("next", "new parent: new", MISS)],
         "2 found, the rest computed"),
    )
    for r, (label, blocks, note) in enumerate(rows):
        y = 64 + r * 92
        d.text(15, y, 190, BH, label, size=15, color=INK, bold=True)
        x = X0
        for key, sub, (fill, stroke) in blocks:
            name, w = parts[key]
            cell(d, x, y, w, BH, two(name, sub), fill, stroke)
            x += w + 8
        d.text(x + 6, y, W - x - 20, BH, note, size=14, color=BODY)
    d.text(15, 436, W - 30, 100,
           "H(parent hash, tokens in the block, extra keys) names each block, and the parent hash chains in every token "
           "before it, so equal hashes mean equal prefixes. A lookup walks the chain from the first block and stops at "
           "the first unknown hash. Prefill computes only the rest. The last two rows stop at the first block that "
           "differs. Every block after it misses too, because its hash covers the changed block.", size=15, color=BODY)
    swatch(d, 215, 552, *HIT, "KV found in the cache (hit)")
    swatch(d, 545, 552, *MISS, "KV computed by prefill (miss)")
    d.text(15, 578, W - 30, 36, "Schematic: each real block holds a fixed number of tokens. The reply in turn 2 is drawn as "
           "computed, as when its KV stays on a separate decode node. Mechanism from vLLM's prefix caching design doc.",
           size=13, color=MUTED)
    return d.save(out / "fig_prefix_blocks.drawio")


def fig_hybrid_resume(out):
    W, H = 1200, 750
    d = Diagram(W, H)
    d.text(15, 8, W - 30, 28, "Hybrid models: a turn can resume only where every layer type still has its state",
           size=19, color=INK, bold=True)
    d.text(15, 36, W - 30, 22, "One hypothetical model with all three layer types. Settings A and B are two ways to run "
           "the same linear attention layers.", size=14, color=MUTED)
    X0, L = 300, 820  # token axis: turn 1's prompt runs from X0 to X0 + L
    D = X0 + 533       # where turn 2 departs from turn 1, on a block boundary (13 of 20 blocks)
    step = 150
    R = X0 + 3 * step  # the last setting-B save before D: the resume point
    # The two prompts.
    d.text(15, 72, 275, 36, "Turn 1 prompt", size=15, color=INK, bold=True)
    cell(d, X0, 72, L, 36, "tokens 0 to the end of turn 1", "#FFFFFF", GREY_LINE, color=BODY)
    d.text(15, 116, 275, 36, "Turn 2 prompt, setting B", size=15, color=INK, bold=True)
    cell(d, X0, 116, R - X0, 36, "reused", *HIT, color=BODY)
    cell(d, R, 116, D - R, 36, "recomputed", "#FCF0ED", "#F2C6BB", color=RED, size=13)
    cell(d, D, 116, X0 + L - D, 36, "edited history and new tokens", "#FFFFFF", GREY_LINE, color=BODY)
    # Layer rows.
    ys = (196, 276, 356, 436)
    labels = (two("Full attention or MLA layer", "keeps KV for every token"),
              two("Linear attention (KDA), setting A", "state saved at prompt ends (default)"),
              two("Linear attention (KDA), setting B", "state saved every 7,168 tokens"),
              two("Sliding window layer", "needs only the last window"))
    for y, lab in zip(ys, labels):
        d._vertex(lab, f"text;html=1;whiteSpace=wrap;fontFamily={FONT};fontSize=15;fontColor={INK};align=left;"
                  f"verticalAlign=middle;", 15, y, 280, 52)
    # Full attention: KV blocks all along. Blocks after the red line belong to turn 1 only.
    nb = 20
    for k in range(nb):
        x = X0 + k * L / nb + 1
        fill, stroke = (TINT, BLUE) if x < D else (GREY_FILL, GREY_LINE)
        cell(d, x, ys[0] + 10, L / nb - 3, 32, "", fill, stroke, sw=1)
    # Setting A: one save at the end of turn 1's prompt.
    line(d, X0, ys[1] + 26, X0 + L, ys[1] + 26, color=LINE, dashed=1, width=1.5)
    cell(d, X0 + L - 34, ys[1] + 9, 34, 34, "S", GREY_FILL, GREY_LINE, color=MUTED, size=14)
    d.text(X0 + 8, ys[1] - 8, 420, 20, "no saved state before the red line", size=13, color=RED)
    # Setting B: periodic saves.
    line(d, X0, ys[2] + 26, X0 + L, ys[2] + 26, color=LINE, dashed=1, width=1.5)
    for k in range(1, 6):
        x = X0 + k * step - 34
        ok = X0 + k * step <= D
        cell(d, x, ys[2] + 9, 34, 34, "S", TINT if ok else GREY_FILL, BLUE if ok else GREY_LINE,
             color=BLUE if ok else MUTED, size=14)
    cell(d, X0 + L - 34, ys[2] + 9, 34, 34, "S", GREY_FILL, GREY_LINE, color=MUTED, size=14)
    # Sliding window: the window that ends at the resume point.
    line(d, X0, ys[3] + 26, X0 + L, ys[3] + 26, color=LINE, dashed=1, width=1.5)
    cell(d, R - 70, ys[3] + 9, 70, 34, "window", TINT, BLUE, color=BLUE, size=13)
    # Resume line (setting B) and divergence line.
    line(d, R, 112, R, ys[3] + 60, color=BLUE, dashed=1, width=2)
    d.text(R - 258, ys[3] + 56, 250, 22, "resume here (setting B)", size=14, color=BLUE, align="right")
    line(d, D, 108, D, ys[3] + 60, color=RED, dashed=1, width=2)
    d.text(D + 8, ys[3] + 56, 250, 22, "turn 2 departs here", size=14, color=RED)
    yr = 540
    res = (
        ("Resume point:", "the last position before the red line where every layer type has its state."),
        ("Setting A:", "no linear attention state exists before the red line, so turn 2 recomputes from an earlier "
                       "prompt end, or from the start."),
        ("Setting B:", "turn 2 reuses everything up to the blue line and recomputes the shared tokens between the blue "
                       "and red lines. On Kimi-K3 this raised throughput 33%, paid for in extra writes."),
        ("Sliding window:", "needs the window that ends at the resume point. Bounded replay recomputes it from the last "
                            "128 tokens instead of saving it, as an approximation (DeepSeek-V4.1-Flash)."),
    )
    for k, (a, b) in enumerate(res):
        d.text(15, yr + k * 42, W - 30, 40, f'<span style="font-weight:600">{a}</span> {b}', size=14, color=BODY)
    d.text(15, H - 34, W - 30, 30, "S = saved linear attention state. Grey marks state that turn 2 cannot use. Kimi-K3 "
           "mixes KDA and MLA layers. The window comes from DeepSeek-V4.1-Flash. Schematic positions. Sources: vLLM blog "
           "Skip the DRAM Tier, DeepInfer deployment Q&amp;A.", size=13, color=MUTED)
    return d.save(out / "fig_hybrid_resume.drawio")


def fig_segments(out):
    W, H = 1200, 420
    d = Diagram(W, H)
    d.text(15, 8, W - 30, 28, "Freeing space in an append-only pool: the file is the unit, so file size sets what else is lost",
           size=19, color=INK, bold=True)
    seq = "LSLSSSSSSLSSLLSL"  # arrival order; L = live (a later turn may reuse it), S = stale
    CW, CH, GAP = 28, 40, 4

    def blocks(x, y, s, lost=False):
        for k, c in enumerate(s):
            if c == "L":
                cell(d, x + k * (CW + GAP), y, CW, CH, "", RED if False else TINT, RED if lost else BLUE,
                     sw=2.5 if lost else 1.5)
            else:
                cell(d, x + k * (CW + GAP), y, CW, CH, "", GREY_FILL, GREY_LINE, sw=1)

    # Left: one big file.
    d.text(15, 56, 560, 26, '<span style="font-weight:600">A. One large file</span> (default: 4 GiB)', size=16, color=INK)
    fx = 30
    cell(d, fx - 8, 96, 16 * (CW + GAP) + 12, CH + 16, "", "#FFFFFF", MUTED, dashed=1)
    blocks(fx, 104, seq, lost=True)
    d.text(15, 186, 560, 70, "To get any space back, the cleaner deletes the whole file and evicts all 6 live blocks in "
           "it: KV that later turns would have hit.", size=15, color=BODY)
    # Right: the same blocks in four small files.
    d.text(605, 56, 580, 26, '<span style="font-weight:600">B. The same blocks in small files</span> (256 MiB)', size=16,
           color=INK)
    x = 615
    for f in range(4):
        part = seq[f * 4:(f + 1) * 4]
        live = part.count("L")
        picked = live == 0
        cell(d, x - 6, 96, 4 * (CW + GAP) + 8, CH + 16, "", TINT if picked else "#FFFFFF", BLUE if picked else MUTED,
             dashed=0 if picked else 1, sw=2 if picked else 1.5)
        blocks(x, 104, part)
        d.text(x - 6, 160, 4 * (CW + GAP) + 8, 20, f"{live} live", size=14, color=BLUE if picked else MUTED, align="center")
        x += 4 * (CW + GAP) + 16
    d.text(605, 190, 580, 70, "The cleaner picks the file with the fewest live blocks (and least recent use). Here it "
           "frees a quarter of the space and loses nothing.", size=15, color=BODY)
    # Legend and notes.
    swatch(d, 30, 268, TINT, BLUE, "live block: a later turn may reuse it")
    swatch(d, 360, 268, GREY_FILL, GREY_LINE, "stale block")
    cell(d, 590, 268, 28, 16, "", TINT, RED, sw=2.5)
    d.text(626, 266, 300, 20, "live block evicted with its file", size=14, color=BODY)
    d.text(15, 300, W - 30, 70,
           "Blocks land in arrival order, so live and stale KV interleave in every file. Smaller files let the cleaner "
           "reclaim space with less collateral loss. They cost more open files. Measured on Kimi-K3 at 70 sessions: "
           "4 GiB to 256 MiB files raised the hit rate from 94.45% to 95.65% and throughput by 15.6%.",
           size=15, color=BODY)
    d.text(15, H - 30, W - 30, 22, "Schematic block counts. Mechanism and numbers: vLLM blog, Skip the DRAM Tier, lesson 1.",
           size=13, color=MUTED)
    return d.save(out / "fig_segments.drawio")


def fig_touch(out):
    W, H = 1200, 600
    d = Diagram(W, H)
    d.text(15, 8, W - 30, 28, "Two cache levels, one blind spot: the pool never sees the hits GPU memory serves",
           size=19, color=INK, bold=True)
    cols = [215 + k * 196 for k in range(5)]
    CW, CH = 180, 62
    heads = ("1. Turn 1", "2. Turns 2 to 5", "3. Pool needs room", "4. GPU needs room", "5. Next turn")
    for x, t in zip(cols, heads):
        d.text(x, 44, CW, 22, t, size=14, color=MUTED, align="center", bold=True)

    def strip(y0, title, pool_steps, touch):
        d.text(15, y0, 190, 24, title, size=16, color=INK, bold=True)
        lanes = (y0 + 30, y0 + 30 + CH + 40)
        d.text(15, lanes[0], 190, CH, "GPU prefix cache", size=15, color=BODY)
        d.text(15, lanes[1], 190, CH, "KV pool", size=15, color=BODY)
        gpu = (("computes block X", "svc"), ("hits on X, served here", "svc"), ("", None),
               ("evicts X", "risk"), (None, None))
        ids = {}
        for k, (x, (t, kind)) in enumerate(zip(cols, gpu)):
            if t:
                fill, stroke, color = {"svc": (TINT, LINE, INK), "risk": ("#FCF0ED", "#F2C6BB", RED)}[kind]
                ids[("g", k)] = cell(d, x, lanes[0], CW, CH, t, fill, stroke, color=color, size=15)
        for k, (x, (t, kind)) in enumerate(zip(cols, pool_steps)):
            if t:
                fill, stroke, color = {"svc": (TINT, LINE, INK), "risk": ("#FCF0ED", "#F2C6BB", RED),
                                       "dim": ("#FFFFFF", GREY_LINE, MUTED)}[kind]
                ids[("p", k)] = cell(d, x, lanes[1], CW, CH, t, fill, stroke, color=color, size=15)
        d.edge(ids[("g", 0)], ids[("p", 0)], "copy", ex=0.5, ey=1, nx=0.5, ny=0, lx=0, ly=0)
        if touch:
            d.edge(ids[("g", 1)], ids[("p", 1)], "touch", ex=0.5, ey=1, nx=0.5, ny=0)
        return ids

    strip(74, "Without touch", (("stores a copy", "svc"), ("sees no reads, so X looks cold", "dim"),
                                ("evicts X first", "risk"), (None, None), ("miss: recompute X", "risk")), False)
    strip(330, "With touch", (("stores a copy", "svc"), ("marks X recently used", "svc"),
                              ("keeps X, evicts colder KV", "svc"), (None, None), ("hit: load X", "svc")), True)
    d.text(15, H - 44, W - 30, 40, "Touch: vLLM's connector reports each GPU prefix hit to the pool. Measured on Kimi-K3 "
           "at 70 sessions: +2.1% and +3.9% throughput in two tests, TTFT p99 from 70 to 77 s down to 35 to 43 s. "
           "Source: vLLM blog, Skip the DRAM Tier, lesson 2.", size=13, color=MUTED)
    return d.save(out / "fig_touch.drawio")


def fig_reuse_gap(out):
    W, H = 1200, 690
    d = Diagram(W, H)
    d.text(15, 8, W - 30, 28, "Retention and reuse gaps: a block survives about T = C / R after its last use",
           size=19, color=INK, bold=True)
    # Panel A: the pool as a conveyor in LRU order.
    d.text(15, 50, W - 30, 24, '<span style="font-weight:600">A. A full LRU pool as a conveyor</span> '
           "(capacity C, write rate R)", size=16, color=INK)
    X0, X1, Y = 215, 1100, 96
    cell(d, X0, Y, X1 - X0, 56, "", "#FFFFFF", MUTED, dashed=1)
    n = 24
    for k in range(n):
        x = X0 + 8 + k * (X1 - X0 - 16) / n
        fill, stroke = (TINT, BLUE) if k not in (5, 13, 19) else ("#FFFFFF", BLUE)
        cell(d, x, Y + 10, (X1 - X0 - 16) / n - 4, 36, "", fill, stroke, sw=1)
    d.text(15, Y, 195, 56, "Newest<br>(enters at rate R)", size=14, color=BODY, align="right")
    d.text(X1 + 8, Y, W - X1 - 20, 56, "Oldest<br>(evicted)", size=14, color=BODY)
    line(d, X0 + 20, Y + 76, X1 - 20, Y + 76, color=BODY, dashed=0, width=1.5, arrow=True)
    d.text(X0, Y + 82, X1 - X0, 44, "A block that nobody uses again moves from the newest end to the oldest end while C bytes "
           "of new KV arrive: about C / R. A hit puts it back at the newest end.", size=14, color=BODY, align="center")
    # Panel B: two sessions on a time line.
    yb = 250
    d.text(15, yb, W - 30, 24, '<span style="font-weight:600">B. Three sessions on a time line</span> '
           "(retention T = 10 minutes, for illustration)", size=16, color=INK)
    TX0, PX = 215, 14.5  # x of minute 0, px per minute
    T = 10

    def session(y, name, turns):
        d.text(15, y, 190, 40, name, size=15, color=INK, bold=True)
        line(d, TX0, y + 20, TX0 + 60 * PX, y + 20, color=GREY_LINE, dashed=0, width=1)
        for k, t in enumerate(turns):
            x = TX0 + t * PX
            # The band after each turn: the time its KV stays in the pool.
            cell(d, x, y + 8, min(T, 60 - t) * PX, 24, "", TINT, LINE, sw=1)
            if k:
                gap = t - turns[k - 1]
                hit = gap <= T
                lab = f"{gap} min: {'hit' if hit else 'miss'}"
                d.text(TX0 + turns[k - 1] * PX, y - 22, gap * PX, 20, lab, size=13,
                       color=BLUE if hit else RED, align="center")
        for t in turns:
            cell(d, TX0 + t * PX - 5, y + 2, 10, 36, "", BLUE, BLUE, sw=1)

    session(yb + 60, "Session 1", [0, 8, 16])
    session(yb + 140, "Session 2", [3, 41])
    session(yb + 220, "Session 3", [22, 30, 55])
    ax = yb + 280
    line(d, TX0, ax, TX0 + 61 * PX, ax, color=MUTED, dashed=0, width=1, arrow=True)
    for m in range(0, 61, 10):
        d.text(TX0 + m * PX - 30, ax + 4, 60, 18, f"{m} min", size=12, color=MUTED, align="center")
    cell(d, TX0, ax + 34, 10, 22, "", BLUE, BLUE, sw=1)
    d.text(TX0 + 18, ax + 34, 220, 22, "a turn (one call to the model)", size=14, color=BODY)
    cell(d, TX0 + 300, ax + 37, 40, 16, "", TINT, LINE, sw=1)
    d.text(TX0 + 348, ax + 34, 400, 22, "its KV is still in the pool (T after the turn)", size=14, color=BODY)
    d.text(15, ax + 72, W - 30, 70, "A turn hits if it starts inside the band of the turn before it. So a pool with "
           "retention T misses exactly the reuses whose gap is longer than T, and its extra miss rate is the share of "
           "reused tokens in that tail: the miss curve.", size=15, color=BODY)
    d.text(15, H - 26, W - 30, 22, "Schematic: real pools hold blocks of many sessions, and gaps come from recorded traces.",
           size=13, color=MUTED)
    return d.save(out / "fig_reuse_gap.drawio")


def fig_chain_loop(out):
    W, H = 1200, 600
    d = Diagram(W, H)
    d.text(15, 8, W - 30, 28, "The chain behind every layer, drawn as a loop", size=19, color=INK, bold=True)
    BW, BH = 240, 86
    th = d.box(330, 56, BW, 70, "Throughput", "per GPU", "rises with h")
    h = d.box(330, 200, BW, BH, "Hit rate h", "share of prompt tokens", "from GPU memory or the pool")
    n = d.box(820, 200, BW, BH, "Prefill work n", "tokens computed per hour", "the misses, N (1 - h)")
    r = d.box(820, 420, BW, BH, "Write rate R", "KV bytes stored per hour", "about n × b, plus saved state")
    t = d.box(330, 420, BW, BH, "Retention T", "time a block survives", "about C / R")
    app = d.box(20, 200, 260, BH, "Application, routing, engine", "which KV is kept, and where", "", kind="ext")
    cap = d.box(20, 420, 260, BH, "Hardware, KV store", "capacity C", "price, cleaning", kind="ext")
    mod = d.box(1100, 420, 90, BH, "Model", "b", "", kind="ext", center=True)
    d.edge(h, th, "", ex=0.5, ey=0, nx=0.5, ny=1)
    d.edge(h, n, "misses", ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(n, r, "× b", ex=0.5, ey=1, nx=0.5, ny=0)
    d.edge(r, t, "C / R", ex=0, ey=0.5, nx=1, ny=0.5)
    d.edge(t, h, "miss curve m(T)", ex=0.5, ey=0, nx=0.5, ny=1)
    d.edge(app, h, "", ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(cap, t, "", ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(mod, r, "", ex=0, ey=0.5, nx=1, ny=0.5)
    d.text(596, 300, 210, 110, "Under load the loop feeds itself: fewer hits, more writes, shorter retention. "
           "Misses also lengthen the queue, which stretches the reuse gaps.", size=14, color=RED, align="center")
    d.legend_item(20, 548, "svc", "A quantity in the chain", w=240)
    d.legend_item(290, 548, "ext", "A layer that sets an input", w=260)
    d.legend_item(590, 548, "arrow", "Feeds into", w=150)
    d.text(760, 540, 430, 36, "N: prompt tokens per hour. b: KV bytes per token. C: pool capacity.", size=13, color=MUTED)
    return d.save(out / "fig_chain_loop.drawio")


def fig_breakeven(out):
    """Load time against recompute time as the prefix grows. Illustration with assumed numbers, stated in the figure."""
    W, H = 1200, 700
    d = Diagram(W, H)
    d.text(15, 8, W - 30, 28, "When loading beats recomputing: the slopes decide", size=19, color=INK, bold=True)
    d.text(15, 36, W - 30, 22, "Illustration with assumed numbers: prefill at 16,600 tokens/s, a 5 GB/s load path, "
           "0.2 s fixed cost per load.", size=14, color=MUTED)
    PX0, PY0, PW, PH = 130, 560, 800, 450  # plot origin (bottom left) and size
    PMAX, TMAX = 32_000, 2.5
    v, B, t0 = 16_600, 5e9, 0.2

    def xy(p, t):
        return PX0 + p / PMAX * PW, PY0 - t / TMAX * PH

    line(d, PX0, PY0, PX0 + PW + 20, PY0, color=MUTED, dashed=0, width=1, arrow=True)
    line(d, PX0, PY0, PX0, PY0 - PH - 20, color=MUTED, dashed=0, width=1, arrow=True)
    for k in range(0, 33, 8):
        x, _ = xy(k * 1000, 0)
        d.text(x - 40, PY0 + 6, 80, 18, f"{k}K", size=13, color=MUTED, align="center")
    for k in range(0, 6):
        s_ = k * 0.5
        _, y = xy(0, s_)
        d.text(PX0 - 70, y - 9, 60, 18, f"{s_:g} s", size=13, color=MUTED, align="right")
    d.text(PX0, PY0 + 30, PW, 20, "Prefix length P (tokens)", size=14, color=BODY, align="center")
    d.text(15, PY0 - PH - 30, 200, 20, "Time", size=14, color=BODY)
    series = (
        ("Recompute: P / v", None, RED, 0, None),
        ("Load, 14 KB per token (Kimi-K3, FP8)", 13_824, BLUE, 0, (10, 4)),
        ("Load, 160 KiB per token (dense 70B, FP8)", 163_840, BLUE, 1, (12, 6)),
        ("Load, 320 KiB per token (dense 70B, BF16)", 327_680, MUTED, 1, None),
    )
    for k, (name, b, color, dashed, off) in enumerate(series):
        slope = (1 / v) if b is None else b / B
        start = 0 if b is None else t0
        p_end = min(PMAX, (TMAX - start) / slope)
        x0, y0 = xy(0, start)
        x1, y1 = xy(p_end, start + p_end * slope)
        line(d, x0, y0, x1, y1, color=color, dashed=dashed, width=2.5)
        d.text(PX0 + PW + 40, 90 + k * 62, W - PX0 - PW - 50, 54, name, size=14, color=color)
        line(d, PX0 + PW + 12, 100 + k * 62, PX0 + PW + 34, 100 + k * 62, color=color, dashed=dashed, width=2.5)
        if off:
            p_star = t0 / (1 / v - b / B)
            xs, ys = xy(p_star, t0 + p_star * b / B)
            cell(d, xs - 6, ys - 6, 12, 12, "", color, color, sw=1)
            d.text(xs + off[0], ys + off[1], 230, 20, f"break-even near {p_star / 1000:.1f}K tokens", size=13, color=color)
    d.text(15, PY0 + 60, W - 30, 70, "Loading wins at long prefixes only if b / B is below 1 / v, that is, if the path moves "
           "a token's KV faster than prefill computes it. The BF16 line never crosses. Real prefill slows per token on long "
           "prompts, which helps loading, and each model prefills at its own speed.", size=14, color=BODY)
    return d.save(out / "fig_breakeven.drawio")


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig_prefix_blocks, fig_hybrid_resume, fig_segments, fig_touch, fig_reuse_gap, fig_chain_loop,
              fig_breakeven):
        print(f(out))
