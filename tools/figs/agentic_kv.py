"""The figures of the post "Agentic KV cache on SSD" (docs/assets/blog/agentic-kv/). Run it to redraw them."""
from paperfig import INK, NAME, NOTE, RUST, save, width


def wrap(s, w, size=NOTE):
    """`s` broken into lines no wider than w."""
    rows = [""]
    for word in s.split():
        if rows[-1] and width(f"{rows[-1]} {word}", size) > w:
            rows.append("")
        rows[-1] = f"{rows[-1]} {word}".strip()
    return rows


STACK = [
    ("Application and API", "Who knows what will be reused?", "which KV gets retention",
     [("Stable prefixes", "append-only context"), ("Priced retention", "Anthropic, OpenAI, Gemini"),
      ("Retention hints", "vLLM retention leases")]),
    ("Routing", "Does the turn land where its KV is?", "local hit rate",
     [("Session affinity", "llm-d, vLLM AgentX"), ("Shared KV pool", "Mooncake, 3FS, HiCache L3")]),
    ("Inference engine", "Can the load hide, and is the state whole?", "load time, hit rate",
     [("Asynchronous load", "vLLM KV connector API"), ("Layer-wise load", "DeepInfer"),
      ("State checkpoints", "hybrid KV cache manager"), ("Bounded replay", "DeepSeek-V4.1-Flash")]),
    ("KV store", "Which KV survives, at what write cost?", "capacity, write rate, hit rate",
     [("Write buffer", "UMBP"), ("Log segments", "append-only files"), ("Touch", "hit reports to the pool"),
      ("Write admission", "drop superseded state")]),
    ("Model", "How many bytes does a token cost?", "bytes per token, so write rate",
     [("Compressed KV", "MLA"), ("Fixed-size state", "KDA, linear attention"),
      ("Short windows", "sliding window attention"), ("FP8 KV cache", "8-bit K and V")]),
    ("Data path", "Is loading faster than recomputing?", "load time",
     [("Direct I/O", "io_uring"), ("GPUDirect", "GDS, GPUDirect RDMA"), ("RDMA transfer", "Mooncake, NIXL, MoRI-IO"),
      ("Admit by length", "py-kvcache")]),
    ("Hardware", "What does an hour of retention cost?", "the price of capacity and writes",
     [("Host DRAM", "about $42 per GB"), ("Local NVMe", "about $666 per TB"), ("Flash tier", "NVIDIA CMX")]),
]


def stack(f):
    f.title("Agent KV on SSD, layer by layer")
    f.key([("code", "layer of the stack"), ("sand", "a request runs down it")])
    y, step = (100, 118) if f.phone else (108, 116)
    f.band([(15, y), (15, y + step * (len(STACK) - 1))], "sand")
    for row, (name, question, moves, techniques) in enumerate(STACK):
        f.mark(15, y, "code")
        f.text(46, y + 6, name, NAME, INK, True)
        if f.phone:
            f.text(46, y + 26, question)
            names = [t if not i or t[1].isupper() else t[0].lower() + t[1:] for i, (t, _) in enumerate(techniques)]
            used = wrap(", ".join(names), 300)
            f.text(46, y + 46, used, color=INK)
            f.text(46, y + 46 + 18.6 * len(used), wrap("Moves " + moves, 300), color=RUST)
        else:
            rows = wrap(question, 190)
            f.text(46, y + 26, rows)
            f.text(46, y + 26 + 18.6 * len(rows), wrap("Moves " + moves, 190), color=RUST)
            for k, (technique, example) in enumerate(techniques):
                x = (250, 412, 600, 776)[k]
                f.text(x, y + 6, technique, color=INK, bold=True)
                f.text(x, y + 26, example, 13.5)
            if row:
                f.rule(y - 26, 250)
        y += step
    note = "Prices: list prices of 2026-11-13, from Skip the DRAM Tier."
    if not f.phone:
        f.text(250, y - 20, note, 13.5, italic=True)


TURNS = [
    ("Turn 1", "3 computed", ["sys", "tools", "task"], 0),
    ("Turn 2, same session", "3 found, 2 computed", ["sys", "tools", "task", "reply", "result"], 3),
    ("Another session", "2 found, 1 computed", ["sys", "tools", "task2"], 2),
    ("Turn 3, history compacted", "2 found, the rest computed", ["sys", "tools", "summary", "next"], 2),
]
BLOCK = {"sys": ("System prompt", "name 1", 118), "tools": ("Tool definitions", "name 2, from 1", 124), "task": ("User task", "name 3, from 2", 112),
         "reply": ("Reply, tool call", "name 4, from 3", 124), "result": ("Tool result", "name 5, from 4", 112),
         "task2": ("A different task", "new name, from 2", 124), "summary": ("Summary of turns 1 and 2", "new name, from 2", 188),
         "next": ("New request", "new name", 118)}


def prefix_blocks(f):
    f.title("A block is named by every token before it", "A block's name covers its past")
    f.key([("sand", "found in the cache"), ("clay", "computed by prefill")])
    y = 92 if f.phone else 100
    for name, count, blocks, found in TURNS:
        f.text(0, y, name.replace("history ", "") if f.phone else name, NAME, INK, True)
        if f.phone:
            f.text(350, y, count.replace("the ", ""), 13.5, anchor="end")
            y += 12
        else:
            f.text(0, y + 20, count)
        x = 246
        for i, b in enumerate(blocks):
            label, key, w = BLOCK[b]
            tone = "sand" if i < found else "clay"
            if f.phone:
                f.area(0, y, 350, 26, tone, 4)
                f.text(10, y + 18, label, color=INK)
                f.text(340, y + 18, key, 13.5, anchor="end")
                y += 28
            else:
                f.bar(x, x + w, y + 1, tone, 32, label)
                f.text(x + w / 2, y + 36, key, 13.5, anchor="middle")
                x += w + 3
        y += 34 if f.phone else 86
    foot = "Each name is a hash of the name before it and the block's own tokens. A lookup walks the chain from the first block and stops at the first name it does not know."
    f.text(0, y - (6 if f.phone else 12), wrap(foot, f.w - 10), italic=True)


def reuse_gap(f):
    p = f.phone
    f.title("A block survives about capacity ÷ write rate", "It survives capacity ÷ write rate")
    f.head(0, 58, "A. A full LRU pool is a conveyor")
    x1, x2, y = (17, 333, 150) if p else (180, 740, 150)
    f.band([(x1, y), (x2, y)], "sand", 34)
    n = 9 if p else 17
    for i in range(1, n):
        f.mark(x1 + (x2 - x1) * i / n, y, "code", 5)
    f.run((x1, y), (x2, y), dur=9, n=2, color=RUST, size=6)
    mid = x1 + (x2 - x1) * 0.62
    f.line((mid, y - 18), (mid, y - 48), (x1 + 6, y - 48), (x1 + 6, y - 18), s="a hit puts it back at the newest end", r=16)
    if p:
        f.text(0, y + 38, ["Newest", "enters at the", "write rate"], color=INK)
        f.text(350, y + 38, ["Oldest", "evicted"], color=INK, anchor="end")
        f.text(175, y + 100, "capacity ÷ write rate, from end to end", anchor="middle")
    else:
        f.text(x1 - 34, y - 4, ["Newest", "enters at the", "write rate"], color=INK, anchor="end")
        f.text(x2 + 34, y - 4, ["Oldest", "evicted"], color=INK)
        f.text((x1 + x2) / 2, y + 42, "a block nobody uses again reaches the oldest end after about capacity ÷ write rate", anchor="middle")
    top = 284 if p else 252
    f.head(0, top, "B. Three sessions, 10 minutes of retention")
    f.key([("model", "a turn"), ("sand", "its KV is still in the pool")], y=top + 28)
    x0, px = (13, 5.4) if p else (110, 13)
    y = top + 88
    for name, turns in (("Session 1", [0, 8, 16]), ("Session 2", [3, 41]), ("Session 3", [22, 30, 55])):
        if p:
            f.text(0, y - 38, name, color=INK, bold=True)
        else:
            f.text(0, y + 5, name, color=INK, bold=True)
        f.line((x0, y), (x0 + 60 * px, y), arrow=False)
        for a in turns:
            f.bar(x0 + a * px, x0 + min(a + 10, 60) * px, y, "sand", 26, r=0)
        for a, b in zip(turns, turns[1:]):
            hit, middle = b - a <= 10, x0 + (a + b) / 2 * px
            word, tone = ("hit", INK) if hit else ("miss", RUST)
            if p:
                f.text(middle, y - 18, word, color=tone, anchor="middle")
                f.text(middle, y + 30, f"{b - a} min", 13.5, anchor="middle")
            else:
                f.text(middle, y - 20, f"{b - a} min: {word}", color=tone, anchor="middle")
        for a in turns:
            f.mark(x0 + a * px, y, "model")
        y += 100 if p else 68
    y -= 58 if p else 34
    for m in range(0, 61, 20 if p else 10):
        f.text(x0 + m * px, y + 8, f"{m} min", 13.5, anchor="start" if p and not m else "end" if p and m == 60 else "middle")


def timeline(f):
    p = f.phone
    f.title("Where an SSD load goes")
    f.key([("sand", "KV load"), ("clay", "prefill"), ("key", "first token")])
    f.head(0, 92, "A. Busy engine", ["the request waits for a prefill slot anyway"])
    x0, s, y = (0, 72, 172) if p else (110, 95, 146)
    for name, load in (("DRAM hit", 0.80), ("NVMe hit", 0.85)):
        f.text(0, y - 22 if p else y + 5, name, color=INK, bold=True)
        f.bar(x0, x0 + load * s, y, "sand", 26, f"{load:.2f} s")
        a, b = x0 + load * s, x0 + 2.85 * s
        f.line((a + 6, y), (b - 6, y), dash=True, arrow=False)
        f.text((a + b) / 2, y - 8, "waits for a slot" if p else "loaded, waits for a slot", anchor="middle")
        f.bar(b, b + 0.9 * s, y, "clay", 26, "prefill")
        f.mark(b + 0.9 * s + 16, y, "key")
        y += 66 if p else 42
    if p:
        f.text(0, y - 24, ["Same first token for both: the load is over", "about 2 s before prefill begins."])
    else:
        f.text(x0 + 3.75 * s + 50, y - 72, ["Same first token for both:", "the load is over about 2 s", "before prefill begins."])
    y += 34 if p else 12
    f.head(0, y, "B. Idle engine", ["no queue, so the load delays the first token"])
    y += 66 if p else 54
    s = 41 if p else 95
    top = y - 14
    for name, t in (("DRAM hit", 0.45), ("NVMe hit", 0.84), ("Recompute", 7.7)):
        f.text(0, y - 22 if p else y + 5, name, color=INK, bold=True)
        long = t > 2
        f.bar(x0, x0 + t * s, y, "clay" if long else "sand", 26, ("prefill all 128K tokens again" if p else "7.7 s: prefill all 128K tokens again") if long else "")
        f.mark(x0 + t * s + 16, y, "key")
        if p and long:
            f.text(350, y - 22, "7.7 s", color=INK, anchor="end")
        elif not long:
            f.text(x0 + t * s + 34, y + 5, f"{t} s", color=INK)
        y += 60 if p else 40
    y -= 22 if p else 12
    for t in range(0, 9, 2):
        if x0 + t * s < f.w - 12:
            f.text(x0 + t * s, y + 8, f"{t} s", 13.5, anchor="start" if p and not t else "middle")
    foot = "A: DeepSeek-V4-Pro on vLLM, 64 sessions; the queue and prefill widths are schematic. B: Kimi-K2.6 on SGLang, one request, a 128K-token prefix, to scale."
    f.text(0, y + 40, wrap(foot, f.w - 10), italic=True)


def hybrid_resume(f):
    p = f.phone
    f.title("Resume where every layer has its state", "Where every layer has its state")
    f.key([("sand", "turn 2 can use it"), ("clay", "computed again"), ("pale", "of no use to turn 2")])
    x0, long = (0, 350) if p else (262, 640)
    end, depart, resume = x0 + long, x0 + long * 0.65, x0 + long * 3 * 0.183
    rows = [("Turn 1 prompt", ""), ("Turn 2 prompt", "with setting B"), ("Full attention or MLA", "KV for every token"),
            ("KDA, setting A", "saved at prompt ends"), ("KDA, setting B", "saved every 7,168 tokens"),
            ("Sliding window", "needs only the last window")]
    first = 128 if p else 116
    step, y, at = (70 if p else 56), first, []
    for name, note in rows:
        if p:
            f.text(0, y - 24, name, NOTE + 1, INK, True)
            f.text(350, y - 24, note, 13.5, anchor="end")
        else:
            f.label(0, y, name, note, "right", 1)
        at.append(y)
        y += step
    f.bar(x0, end, at[0], "pale", 28, "tokens 0 to the end of turn 1")
    f.bar(x0, resume - 1, at[1], "sand", 28, "reused")
    f.bar(resume + 1, depart - 1, at[1], "clay", 28)
    f.bar(depart + 1, end, at[1], "pale", 28, "new tokens" if p else "edited history, new tokens")
    for k in range(20):
        a = x0 + long * k / 20
        f.bar(a + 1, a + long / 20 - 1, at[2], "sand" if a < depart - 1 else "pale", 28, r=2)
    for row, saves in ((3, []), (4, [0.183 * k for k in range(1, 6)])):
        f.line((x0, at[row]), (end - 9, at[row]), arrow=False)
        for t in saves + [1]:
            x = min(x0 + long * t, end - 9)
            f.mark(x, at[row], "code" if x < depart else "out")
    start = resume - (62 if p else 80)
    f.line((x0, at[5]), (start, at[5]), arrow=False)
    f.line((resume, at[5]), (end - 9, at[5]), arrow=False)
    f.bar(start, resume, at[5], "sand", 28, "window")
    low = at[5] + 26
    # on a phone the names stand above the rows, so the two lines are drawn row by row between them
    for top, bottom in [(y - 18, y + 18) for y in at[1:5]] + [(at[5] - 18, low)] if p else [(at[1] - 14, low)]:
        f.line((resume, top), (resume, bottom), arrow=False, trim=False)
        f.line((depart, top), (depart, bottom), dash=True, color=RUST, arrow=False, trim=False)
    f.text(resume - 4, low + 16, "resume here", color=INK, anchor="end", bold=True)
    f.text(depart - (8 if p else -4), low + 16, "turn 2 departs", color=RUST, bold=True)
    foot = "Solid dot: a saved KDA state turn 2 can use. Hollow dot: one it cannot. With setting A no save lies before the point where turn 2 departs. A hypothetical model with all three layer types."
    f.text(0, low + 48, wrap(foot, f.w - 10), italic=True)


SEQ = "LSLSSSSSSLSSLLSL"  # arrival order: L live, S stale


def segments(f):
    p = f.phone
    f.title("The file is the unit that gets freed")
    f.key([("code", "live block"), ("out", "stale block"), ("clay", "file the cleaner deletes"), ("sand", "file it keeps")])
    r, pitch, y = (6.5, 20.6, 146) if p else (8, 26, 136)
    f.head(0, y - 38, "A. One large file, 4 GiB")
    f.band([(18, y), (18 + pitch * 15, y)], "clay", 34)
    for i, c in enumerate(SEQ):
        f.mark(18 + pitch * i, y, "code" if c == "L" else "out", r)
    f.text(0, y + 42, ["Frees 16 blocks and evicts", "all 6 live ones with them."])
    x, y = (17, y + 142) if p else (498, y)
    f.head(0 if p else 480, y - 38, "B. The same blocks, 256 MiB files")
    pitch, gap = (17, 37) if p else (24, 38)
    for k in range(4):
        part = SEQ[4 * k:4 * k + 4]
        live = part.count("L")
        f.band([(x, y), (x + 3 * pitch, y)], "sand" if live else "clay", 34)
        for i, c in enumerate(part):
            f.mark(x + pitch * i, y, "code" if c == "L" else "out", r)
        f.text(x + 1.5 * pitch, y + 38, f"{live} live", color=INK if live else RUST, anchor="middle")
        x += 3 * pitch + gap
    f.text(0 if p else 480, y + 62, ["Frees a quarter of the space", "and loses nothing."])


def touch(f):
    p = f.phone
    f.title("The pool never sees the hits on the GPU", "The pool never sees GPU hits")
    f.key([("sand", "X is in GPU memory"), ("clay", "X is in the KV pool"), ("risk", "X is gone")])
    steps = ["Turn 1", "Turns 2 to 5", "Pool needs room", "GPU needs room", "Next turn"]
    gpu = ["computes X", "hits, served here", "", "evicts X", ""]
    pool = {False: ["stores a copy", "sees no reads, X looks cold", "evicts X first", "", "miss: recompute X"],
            True: ["stores a copy", "marks X recently used", "keeps X, evicts colder KV", "", "hit: load X"]}
    if p:
        y = 116
        for on in (False, True):
            f.head(0, y, "With touch" if on else "Without touch")
            ys = [y + 40 + 58 * i for i in range(5)]
            g, k, tx = 22, 74, 112
            f.band([(g, ys[0]), (g, ys[3])], "sand")
            f.band([(k, ys[0]), (k, ys[4 if on else 2])], "clay")
            if not on:
                f.line((k, ys[2]), (k, ys[4]), dash=True, color=RUST, arrow=False, trim=False)
            f.line((g + 14, ys[0]), (k - 14, ys[0]))
            if on:
                f.line((g + 14, ys[1]), (k - 14, ys[1]))
            for i, step in enumerate(steps):
                text = pool[on][i] or gpu[i]
                f.text(tx, ys[i] - 3, step, 13.5)
                f.text(tx, ys[i] + 15, {0: "GPU computes X, pool copies it", 3: "GPU evicts X"}.get(i, text), color=RUST if not on and i in (2, 4) else INK)
            for i in (0, 1, 3):
                f.mark(g, ys[i], "model")
            for i in (0, 1, 2, 4):
                if on or i != 1:
                    f.mark(k, ys[i], "key" if not on and i == 4 else "code")
            y = ys[-1] + 62
        return
    xs = [190, 345, 510, 675, 835]
    for x, step in zip(xs, steps):
        f.text(x, 88, step, anchor="middle", italic=True)
    y = 128
    for on in (False, True):
        f.text(0, y - 8, "With touch" if on else "Without touch", NAME, INK, True)
        g, k = y + 30, y + 98
        f.text(0, g + 5, "GPU memory")
        f.text(0, k + 5, "KV pool")
        f.band([(xs[0], g), (xs[3], g)], "sand")
        f.band([(xs[0], k), (xs[4 if on else 2], k)], "clay")
        if not on:
            f.line((xs[2], k), (xs[4], k), dash=True, color=RUST, arrow=False, trim=False)
        f.line((xs[0], g + 13), (xs[0], k - 13), s="copy")
        if on:
            f.line((xs[1], g + 13), (xs[1], k - 13), s="touch", color=RUST)
        for i, x in enumerate(xs):
            if gpu[i]:
                f.mark(x, g, "model")
                f.text(x, g - 24, gpu[i], color=INK, anchor="middle")
            if pool[on][i]:
                if on or i != 1:
                    f.mark(x, k, "key" if not on and i == 4 else "code")
                f.text(x, k + 34, wrap(pool[on][i], 130), color=RUST if not on and i in (2, 4) else INK, anchor="middle")
        y += 196


def breakeven(f):
    """Assumed numbers: prefill 16,600 tokens/s, a 5 GB/s load path, 0.2 s fixed cost for each load."""
    p = f.phone
    v, path, fixed, top = 16_600, 5e9, 0.2, 2.5
    f.title("Load or recompute: the slopes decide")
    f.key([("model", "recompute"), ("code", "load, by KV bytes per token"), ("key", "break-even")])
    x0, x1, y0, y1 = (34, 272, 440, 110) if p else (50, 640, 440, 100)

    def at(tokens, t):
        return x0 + (x1 - x0) * tokens / 32_000, y0 - (y0 - y1) * t / top
    for k in range(6):
        y = at(0, k / 2)[1]
        f.rule(y, x0, x1)
        f.text(x0 - 8, y + 5, f"{k / 2:g} s" if not p or k % 2 == 0 else "", 13.5, anchor="end")
    for k in range(0, 33, 8):
        f.text(at(k * 1000, 0)[0], y0 + 22, f"{k}K" if k else "0", 13.5, anchor="middle")
    f.text((x0 + x1) / 2, y0 + 46, "prefix length, tokens", anchor="middle")
    names = {13_824: "14 KB: Kimi-K3, FP8", 163_840: "160 KiB: dense 70B, FP8", 327_680: "320 KiB: dense 70B, BF16"}
    for size, name in names.items():
        a, b = at(0, fixed), at(32_000, fixed + 32_000 * size / path)
        f.line(a, b, arrow=False, trim=False)
        cross = fixed / (1 / v - size / path)
        if 0 < cross < 32_000:
            x, y = at(cross, cross / v)
            f.mark(x, y, "key")
            f.text(x + 14, y + 22, f"{cross / 1000:.1f}K tokens", 13.5, INK)
        f.text(b[0] + (6 if p else 16), b[1] + 5, name.split(":")[0] if p else name, 13.5 if p else NOTE, INK)
    a, b = at(0, 0), at(32_000, 32_000 / v)
    f.line(a, b, arrow=False, trim=False, color=RUST)
    f.text(b[0] + (6 if p else 16), b[1] + 5, "recompute", 13.5 if p else NOTE, RUST, True)
    foot = "Assumed: prefill at 16,600 tokens/s, a 5 GB/s load path, 0.2 s fixed cost for each load. The 320 KiB line is steeper than recompute, so the two never cross."
    if p:
        foot = "14 KB a token: Kimi-K3 in FP8. 160 and 320 KiB: a dense 70B model in FP8 and BF16. " + foot
    f.text(0, y0 + 80, wrap(foot, f.w - 10), italic=True)


def chain_loop(f):
    f.title("The chain behind every layer is a loop", "The chain is a loop")
    f.key([("code", "quantity in the chain"), ("out", "layer that sets an input"), ("key", "what you get")][:1 if f.phone else 3])
    if f.phone:
        f.band([(30, 140), (86, 140), (86, 530), (30, 530)], "clay", 28, 28, closed=True)
        f.line((30, 140), (86, 140), (86, 530), (30, 530), r=28, closed=True, arrow=False)
        f.run((30, 140), (86, 140), (86, 530), (30, 530), r=28, closed=True, dur=9)
        f.chevron((30, 530), (30, 140))
        nodes = [("Hit rate", ["throughput rises with it", "set by app, routing, engine"], ""),
                 ("Prefill work", ["missed prompt tokens an hour"], "misses"),
                 ("Write rate", ["computed tokens ×", "bytes per token, plus saved state"], ""),
                 ("Retention", ["about capacity ÷ write rate", "hardware, KV store set capacity"], "")]
        for i, (name, notes, _) in enumerate(nodes):
            y = 185 + i * 100
            f.mark(86, y, "code")
            f.label(112, y, name, notes, "right", 8)
            if i:
                f.chevron((86, y - 100), (86, y))
        f.text(0, 588, ["Under load the loop feeds itself: fewer hits,", "more writes, shorter retention. Misses also", "lengthen the queue, which stretches the gaps."], color=RUST)
        return
    x1, x2, y1, y2 = 284, 696, 190, 410
    f.band([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], "clay", closed=True)
    f.at.update(h=(x1 + 95, y1), n=(x2 - 95, y1), r=(x2 - 95, y2), t=(x1 + 95, y2))
    loop = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    f.line(*loop, r=40, closed=True, arrow=False)
    f.run(*loop, r=40, closed=True, dur=9)
    f.chevron((x1, y1), (x2, y1))
    f.text((x1 + x2) / 2, y1 - 24, "misses", color=INK, anchor="middle")
    f.chevron((x2, y1), (x2, y2))
    f.text(x2 + 24, (y1 + y2) / 2 + 5, "× bytes per token", color=INK)
    f.chevron((x2, y2), (x1, y2))
    f.text((x1 + x2) / 2, y2 + 34, "capacity ÷ write rate", color=INK, anchor="middle")
    f.chevron((x1, y2), (x1, y1))
    f.node("h", x1 + 95, y1, "code", "Hit rate", "of prompt tokens")
    f.node("n", x2 - 95, y1, "code", "Prefill work", ["missed prompt", "tokens an hour"])
    f.node("r", x2 - 95, y2, "code", "Write rate", "KV bytes an hour", "above", 28)
    f.node("t", x1 + 95, y2, "code", "Retention", "time a block lives", "above", 28)
    f.node("up", x1 + 95, 104, "key", "Throughput", "per GPU, rises with hit rate", "right")
    f.line("h", "up")
    f.node("app", 130, y1, "out", "Application, routing, engine", ["which KV is kept,", "and where"])
    f.line("app", "h", t=0.4)
    f.node("cap", 130, y2, "out", "Hardware, KV store", ["capacity, price,", "cleaning"])
    f.line("cap", "t", t=0.4)
    f.node("mod", 866, y2, "out", "Model", "bytes per token")
    f.line("mod", "r", t=0.4)
    f.text((x1 + x2) / 2, y1 + 106, ["Under load the loop feeds itself:", "fewer hits, more writes,", "shorter retention."], color=RUST, anchor="middle")
    f.text(756, y1 - 4, ["Misses also lengthen", "the queue, which", "stretches the gaps."], color=RUST)


FIGURES = {"stack": stack, "prefix_blocks": prefix_blocks, "reuse_gap": reuse_gap, "timeline": timeline, "hybrid_resume": hybrid_resume,
           "segments": segments, "touch": touch, "breakeven": breakeven, "chain_loop": chain_loop}

if __name__ == "__main__":
    for name, draw in FIGURES.items():
        save(f"agentic-kv/fig_{name}", draw)
