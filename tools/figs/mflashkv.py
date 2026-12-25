"""The figures of the post on MFlashKV (docs/assets/blog/mflashkv/). Run it to redraw them.

The block widths of `window` and `timings` are schematic, not measured."""
import math

from paperfig import INK, NAME, NOTE, PAPER, RUST, save

ATTN, MOE, INDEX, READ = 104, 150, 92, 170
TONES = {"compute": "sand", "select": "clay", "read": "ink"}
LAYERS = [("Attention 18", ATTN, "compute"), ("MoE 18", MOE, "compute"), ("Attention 19", ATTN, "compute"), ("MoE 19", MOE, "compute")]
LAST = ("Attention 20", ATTN, "compute")


def stream(f, blocks, across, start, scale, w, x=0):
    """One lane of blocks (text, length, kind) in time order: rightwards on a page, downwards on a phone."""
    size = 13 if f.phone else NOTE
    for text, length, kind in blocks:
        if f.phone and w < 80:
            text = text.replace("Attention", "Attn")  # a narrow phone lane, spelled out in the note below
        a, b = start + x * scale, start + (x + length) * scale - 2
        x += length
        if kind == "gap":
            continue
        if kind == "wait":
            mid, half = (a + b) / 2, 13 if f.phone else 6 + len(text) * 3.7
            for p, q in ((a + 3, mid - half), (mid + half, b - 3)):
                f.line(*([(across + w / 2, p), (across + w / 2, q)] if f.phone else [(p, across), (q, across)]), dash=True, color=RUST, arrow=False)
            f.text(across + w / 2 if f.phone else mid, mid + 5 if f.phone else across + 5, text, size, RUST, anchor="middle")
        elif f.phone:
            f.area(across, a, w, b - a, TONES[kind], 4)
            f.text(across + w / 2, (a + b) / 2 + 4.5, text, size, PAPER if kind == "read" else INK, anchor="middle")
        else:
            f.bar(a, b, across, TONES[kind], w, text, size=size)
    return x


KEY = [("sand", "model compute"), ("clay", "select"), ("ink", "SSD read"), ("risk", "GPU waits")]


def window(f):
    f.title("Pick early to hide the SSD read")
    f.key(KEY[:3])
    alone = LAYERS + [("Index 20", INDEX, "select"), ("SSD read", READ, "read"), LAST]
    beside = [("", ATTN, "gap"), ("Index 20", MOE - 20, "select"), ("SSD read", 20 + ATTN + MOE, "read")]
    if f.phone:
        top, scale, w = 128, 0.44, 72
        f.text(0, 104, "No lookahead", NOTE + 1, INK, True)
        f.text(160, 104, "Two-layer lookahead", NOTE + 1, INK, True)
        end = stream(f, alone, 0, top, scale, w)
        saved = stream(f, LAYERS + [LAST], 160, top, scale, w)
        stream(f, beside, 160 + w + 3, top, scale, w)
        a, b = top + ATTN * scale, top + (2 * ATTN + 2 * MOE) * scale - 2
        f.line((312, a), (322, a), (322, b), (312, b), r=4, arrow=False)
        f.line((160 + w / 2, top + saved * scale + 4), (160 + w / 2, top + end * scale), dash=True, color=RUST, arrow=False)
        f.text(160 + w / 2 + 12, top + (saved + end) / 2 * scale + 5, "time saved", color=RUST)
        f.text(0, top + end * scale + 34, ["Time runs down, the numbers are layers. The bracket", "is the window: MoE of layer 18 plus layer 19.", "Attn is attention."], italic=True)
        return
    x0, scale, w = 150, 0.87, 40
    f.head(0, 122, "No lookahead")
    end = stream(f, alone, 118, x0, scale, w)
    f.head(0, 236, "Two-layer", [])
    f.text(0, 258, "lookahead", NAME + 1, INK, True)
    saved = stream(f, LAYERS + [LAST], 240, x0, scale, w)
    stream(f, beside, 284, x0, scale, w)
    a, b = x0 + ATTN * scale, x0 + (2 * ATTN + 2 * MOE) * scale - 2
    f.line((a, 214), (a, 202), (b, 202), (b, 214), r=4, arrow=False)
    f.text((a + b) / 2, 192, "window: MoE of layer 18 plus layer 19", color=INK, anchor="middle")
    f.line((x0 + end * scale, 240), (x0 + saved * scale + 6, 240), s="time saved", dash=True, color=RUST, arrow=False)
    f.line((x0, 334), (x0 + end * scale, 334), t=1)
    f.text(x0, 356, "time in one decode step, the numbers are layers", italic=True)


def timings(f):
    f.title("Where the wait goes in each design")
    f.key(KEY)
    index = ("Index 20", INDEX, "select")
    designs = [
        (["Select,", "then read"], "Select, then read", LAYERS + [index, ("waits" if f.phone else "GPU waits", READ, "wait"), LAST],
         [("", 2 * ATTN + 2 * MOE + INDEX, "gap"), ("read", READ, "read")]),
        (["Guess, then", "fix (Janus)"], "Guess, then fix (Janus)", LAYERS[:2] + [("guess", 70, "select")] + LAYERS[2:] + [index, ("waits", 110, "wait"), LAST],
         [("", ATTN + MOE + 70, "gap"), ("prefetch", ATTN + MOE, "read"), ("", INDEX, "gap"), ("fix", 110, "read")]),
        (["Select early", "(MFlashKV)"], "Select two layers early (MFlashKV)", LAYERS + [LAST],
         [("", ATTN, "gap"), ("Index 20", MOE - 20, "select"), ("read", 20 + ATTN + MOE, "read")])]
    if f.phone:
        for i, (short, _, main, side) in enumerate(designs):
            x = i * 121
            f.text(x, 104, short, 14, INK, True)
            stream(f, main, x, 140, 0.44, 54)
            stream(f, side, x + 55, 140, 0.44, 53)
        f.text(0, 140 + 954 * 0.44 + 32, ["Time runs down, the numbers are layers. Left lane:", "the main stream. Right lane: the side stream and I/O.", "Attn is attention."], italic=True)
        return
    y, x0, scale = 96, 128, 0.83
    for _, name, main, side in designs:
        f.head(0, y, name)
        f.text(0, y + 39, "main stream")
        f.text(0, y + 73, "side stream, I/O")
        stream(f, main, y + 34, x0, scale, 32)
        stream(f, side, y + 68, x0, scale, 32)
        y += 130
    f.line((x0, y - 22), (x0 + 940 * scale, y - 22), t=1)
    f.text(x0, y, "time, the numbers are layers", italic=True)


def tiers(f):
    """Capacity on a log axis against the KV to keep."""
    p = f.phone
    f.title("Where 9.4 to 21.9 TB of KV can live", "Where 9.4 to 21.9 TB can live")
    f.key([("clay", "KV one serving unit has to keep"), ("code", "capacity of the tier"), ("model", "the tier that fits")])
    x0, x1, top, step = (8, 342, 118, 104) if p else (230, 900, 110, 84)

    def at(tb):
        return x0 + (x1 - x0) * (math.log10(tb) + 2) / 5.3
    low = top + 3 * step - (22 if p else 8)
    rows = [("GPU HBM", "$220 per GB", 0.1, ["about 100 GB for KV,", "weights take most of it"]),
            ("Host DRAM", "$10 to 34 per GB", 4, ["4 TB a unit,", "2.4 to 5.5 times too small"]),
            ("SSD pool", "$1.25 per GB", 1000, ["PB scale, it fits, but a", "remote read takes about 66 µs"])]
    for i, (name, price, tb, note) in enumerate(rows):
        y = top + i * step + (24 if p else 12)
        if p:
            f.text(0, y - 22, name, NAME, INK, True)
            f.text(350, y - 22, price, anchor="end")
        else:
            f.text(0, y - 3, name, NAME, INK, True)
            f.text(0, y + 17, price)
        f.area(at(9.4), y - 15, at(21.9) - at(9.4), 30, "clay", 0)
        f.line((x0, y), (at(tb), y), arrow=False)
        f.mark(at(tb), y, "model" if tb == 1000 else "code")
        if tb == 1000:
            f.line((at(tb), y), (x1, y), t=1)
        if p:
            f.text(0, y + 28, " ".join(note) if tb < 1000 else "it fits, a remote read takes about 66 µs")
        else:
            left = tb > 1
            f.text(at(tb) + (-6 if left else 20), y + (26 if left else -2), note, anchor="end" if left else "start")
    for tb, s in ((0.01, "10 GB"), (0.1, "100 GB"), (1, "1 TB"), (10, "10 TB"), (100, "100 TB"), (1000, "1 PB")):
        if not p or tb in (0.01, 1, 100):
            f.text(at(tb), low + 22, s, 13.5, anchor="start" if p and tb == 0.01 else "middle")
    f.text(0, low + 22 if not p else low + 46, "capacity, log scale", 13.5, italic=True)


def softmax_pool(f):
    p = f.phone
    f.title("One key matters, an average hides it", "An average hides the one key")
    f.key([("rust", "the key that matters"), ("sand", "the other keys")])
    y, x = 96, 0
    w = 350 if p else 420
    for name, note, weights in (("Average", "every key counts the same", (0.25, 0.25, 0.25, 0.25)),
                                ("Softmax Pool", "a learned probe scores each key", (0.04, 0.08, 0.04, 0.84))):
        f.head(x, y, name, [note])
        for i, (key, v) in enumerate(zip(("my", "cat", "is", "Miso"), weights)):
            row = y + 54 + i * 34
            f.text(x, row + 5, key, color=INK, bold=key == "Miso")
            length = (w - 100) * v
            f.bar(x + 48, x + 48 + length, row, "rust" if key == "Miso" else "sand", 24)
            f.text(x + 48 + length + 8, row + 5, f"{v:.2f}", color=INK)
        x, y = (0, y + 216) if p else (500, y)


def page_fit(f):
    p = f.phone
    w = f.w
    f.title("Sixteen tokens fill one SSD page")
    f.key([("clay", "64 dimensions with RoPE"), ("sand", "192 dimensions"), ("pale", "15 more tokens")])
    f.head(0, 118 if p else 92, "One token, one layer: 256 bytes", ["256 dimensions in FP8, one byte each"])
    y = 192 if p else 172
    f.bar(0, w / 4 - 1, y, "clay", 34, "64" if p else "64 dimensions, RoPE")
    f.bar(w / 4 + 1, w, y, "sand", 34, "192 dimensions")
    for a, up, s in ((0, 34, "The key uses all 256"), (w / 4 + 1, 62, "The value uses the last 192")):
        f.line((a, y + up - 6), (a, y + up), (w, y + up), (w, y + up - 6), r=3, arrow=False)
        f.text((a + w) / 2, y + up + 18, s, color=INK, anchor="middle")
    low = y + (196 if p else 176)
    unit = w / 16
    f.head(0, low - 48, "16 tokens × 256 B = 4,096 B")
    for i in range(16):
        if i:
            f.bar(i * unit + 1, (i + 1) * unit - 1, low, "pale", 34, r=2)
    f.bar(0, unit / 4, low, "clay", 34, r=2)
    f.bar(unit / 4, unit - 1, low, "sand", 34, r=2)
    f.line((0, low + 28), (0, low + 34), (w, low + 34), (w, low + 28), r=3, arrow=False)
    f.text(w / 2, low + 54, "one 4 KiB page, one read, nothing wasted", color=INK, anchor="middle")


def nvme_cpu(f):
    f.title("A CPU works on every 4 KiB read")
    f.key([("model", "a CPU works here"), ("code", "no CPU work"), ("pale", "machine")])
    nodes = {"cpu": ("model", "Storage CPU", "sends the read command"), "ssd": ("code", "NVMe SSD", "writes the page by DMA"),
             "ram": ("model", "Host memory", "the CPU takes the interrupt"), "gpu": ("code", "GPU HBM", "has the page")}
    if f.phone:
        f.area(0, 104, 350, 236)
        f.area(0, 350, 350, 78)
        f.lanes(nodes, [("cpu", 0), ("ssd", 0), ("ram", 0)], [("cpu", "ssd"), ("ssd", "ram")], y=142,
                      extra={"cpu": ["writes the command,", "rings the doorbell"], "ram": ["the CPU takes the interrupt,", "then forwards the page"]})
        f.lanes(nodes, [("gpu", 0)], [("ram", "gpu")], y=390)
        f.run("cpu", "gpu", dur=5)
        f.text(0, 456, "Pale areas: storage machine, GPU machine.", italic=True)
        return
    f.area(0, 84, 650, 170)
    f.area(690, 84, 230, 170)
    f.text(18, 112, "Storage machine", color=INK, bold=True)
    f.text(708, 112, "GPU machine", color=INK, bold=True)
    f.put(nodes, ("cpu", 100, 172, "below"), ("ssd", 340, 172, "below"), ("ram", 550, 172, "below"), ("gpu", 806, 172, "below"))
    f.line("cpu", "ssd", s="command, doorbell")
    f.line("ssd", "ram", s="page")
    f.line("ram", "gpu", s="the CPU forwards", t=0.45)
    f.run("cpu", "gpu", dur=5)


def nvme_gpu(f):
    f.title("The GPU drives the SSD, no CPU in the read" if not f.phone else "The GPU drives the SSD itself")
    f.key([("model", "GPU kernel"), ("code", "storage hardware"), ("pale", "machine")])
    nodes = {"issue": ("model", "Issue kernel", "writes the command"), "queue": ("code", "Queue, doorbell", "the SSD's command queue"),
             "ssd": ("code", "NVMe SSD", "fetches the command"), "slot": ("code", "Staging slot", "holds the page"),
             "done": ("model", "Finish kernel", "page is in GPU HBM")}
    if f.phone:
        f.area(0, 104, 350, 76)
        f.area(0, 188, 350, 206)
        f.area(0, 402, 350, 76)
        f.lanes(nodes, [("issue", 0)], [], y=142, extra={"issue": "writes the command over RDMA"})
        f.lanes(nodes, [("queue", 0), ("ssd", 0), ("slot", 0)], [("issue", "queue"), ("queue", "ssd"), ("ssd", "slot")], y=228)
        f.lanes(nodes, [("done", 0)], [("slot", "done")], y=440, extra={"done": "reads it back into HBM over RDMA"})
        f.run("issue", "done", dur=6)
        f.text(0, 506, "Pale areas: GPU, storage machine, GPU.", italic=True)
        return
    f.area(0, 84, 920, 92)
    f.area(0, 246, 920, 122)
    f.text(18, 135, "GPU machine", color=INK, bold=True)
    f.text(18, 311, "Storage machine", color=INK, bold=True)
    f.put(nodes, ("issue", 260, 130, "right"), ("done", 730, 130, "right"), ("queue", 260, 292, "below"), ("ssd", 495, 292, "below"), ("slot", 730, 292, "below"))
    f.line("issue", "queue", s="command and doorbell, RDMA")
    f.line("queue", "ssd", s="fetch")
    f.line("ssd", "slot", s="write the page")
    f.line("slot", "done", s="read back, RDMA")
    f.run("issue", "queue", "slot", "done", dur=6)


FIGURES = {"window": window, "timings": timings, "tiers": tiers, "softmax_pool": softmax_pool, "page_fit": page_fit, "nvme_cpu": nvme_cpu, "nvme_gpu": nvme_gpu}

if __name__ == "__main__":
    for name, draw in FIGURES.items():
        save(f"mflashkv/fig_{name}", draw)
