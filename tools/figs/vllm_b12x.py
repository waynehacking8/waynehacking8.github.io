"""The figure of the post on vLLM's b12x fault (docs/assets/blog/vllm-b12x/). Run it to redraw it."""
from paperfig import INK, NAME, NOTE, RUST, save, width

EVENTS = [("Quant config", "first build"), ("b12x setup", "after loading"), ("DeepGEMM", "warmup check"), ("Requests", "kernel runs")]
SCALE = "351.09"
TREES = [
    ("main", "one tensor, two names", [("a2_gscale", "_fc2_input_scale", [SCALE, "1.0", SCALE, SCALE], True)]),
    ("With the PR", "two tensors", [("a2_gscale", "", [SCALE] * 4, False), ("_fc2_input_scale", "", [None] + ["1.0"] * 3, True)]),
]


def startup(f):
    f.title("What the kernel reads after startup")
    f.key([("clay", "calibrated value"), ("sand", "1.0"), ("key", "read by the kernel")])
    left, step, h = (0, 87.5, 30) if f.phone else (230, 166, 38)
    size = 13 if f.phone else NOTE
    y = 104 if f.phone else 92
    for i, (what, when) in enumerate(EVENTS):
        x = left + step * i
        f.text(x, y, what, size, INK, True)
        f.text(x, y + 18, when, 12 if f.phone else NOTE)
    y += 58
    for tree, note, rows in TREES:
        f.rule(y - 22)
        f.text(0, y + 4, tree, NAME, INK, True)
        f.text(110 if f.phone else 0, y + 4 if f.phone else y + 24, note)
        y += 34 if f.phone else 16
        for name, other, values, read in rows:
            if f.phone:
                f.text(0, y, " = ".join(n for n in (name, other) if n), NOTE, INK)
                y += 26
            else:
                f.text(left, y, " = ".join(n for n in (name, other) if n), NOTE, INK)
                y += 32
            for i, v in enumerate(values):
                if v:
                    f.bar(left + step * i, left + step * (i + 1) - 4, y, "sand" if v == "1.0" else "clay", h, v, size=NOTE + 1)
            if read:
                words, right = f"divides by {values[-1]}", left + step * 4 - 4
                f.text(right, y + h / 2 + 20, words, NOTE, INK if values[-1] == "1.0" else RUST, True, anchor="end")
                f.mark(right - width(words) - 18, y + h / 2 + 15, "key", 5.5)
                y += 22
            y += h / 2 + 30
        y += 14


FIGURES = {"startup": startup}

if __name__ == "__main__":
    for name, draw in FIGURES.items():
        save(f"vllm-b12x/fig_{name}", draw)
