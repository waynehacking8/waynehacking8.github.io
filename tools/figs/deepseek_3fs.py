"""The figure of the DeepSeek 3FS post. Run: python3 tools/figs/deepseek_3fs.py"""
from paperfig import RUST, save


def system(f):
    """The way of a request through the service. The band is the part the post is about."""
    f.title("3FS is the store and the way to it")
    f.key([("clay", "3FS: this post"), ("code", "the rest of the service")])
    n = {"lb": ("code", "Load balancer", ["picks a prefill server", "that has time"]),
         "prefill": ("code", "Prefill server", ["any of them can", "load any prefix"]),
         "decode": ("code", "Decode server", ["writes the answer"]),
         "store": ("model", "Store", ["300 storage servers"])}
    if f.phone:
        x, tx = 60, 104
        for key, y in (("lb", 116), ("prefill", 216), ("store", 356), ("decode", 456)):
            role, name, notes = n[key]
            f.node(key, x, y, role)
            f.label(tx - 22, y, name, notes, "right")
        f.area(x - 32, 238, 64, 142, "clay", 20)
        f.line((x - 14, 344), (x - 14, 228), t=0.5)
        f.line((x + 14, 228), (x + 14, 344), color=RUST, t=0.5)
        f.text(tx, 276, "cached blocks come back")
        f.text(tx, 298, "new blocks are written", color=RUST)
        f.line("lb", "prefill")
        f.line("prefill", (16, 216), (16, 456), "decode", at=1, r=16)
        f.run("lb", "prefill", (16, 216), (16, 456), "decode", dur=7, r=16)
        return
    f.put(n, ("lb", 130, 176, "above"), ("prefill", 460, 176, "above"), ("decode", 790, 176, "above"))
    f.node("store", 460, 346, "model")
    f.label(460, 346, "Store", ["300 storage servers"], "right", 52)
    f.area(418, 198, 84, 176, "clay", 24)
    f.line((444, 334), (444, 190), s="cached blocks come back", off=(-36, 5))
    f.line((476, 190), (476, 334), s="new blocks are written", off=(36, 5), color=RUST)
    f.line("lb", "prefill", s="request")
    f.line("prefill", "decode", s="finished cache")
    f.run("lb", "decode", dur=6)


FIGURES = {"deepseek-3fs/fig_system": system}

if __name__ == "__main__":
    for name, draw in FIGURES.items():
        save(name, draw)
