"""The figures of the CUDA guide and of the GEMM post. Run: python3 tools/figs/cuda.py"""
from paperfig import INK, NAME, save


def grid(f, x, y, rows, cols, size, tone):
    """A matrix as squares; tone(row, col) names the colour of each."""
    for r in range(rows):
        for c in range(cols):
            f.area(x + c * size, y + r * size, size - 2, size - 2, tone(r, c), 3)


def name(f, x, y, s):
    f.text(x, y, s, NAME, INK, True, "middle")


def shared_tile(f):
    """What one thread loads into the shared tiles and what it reads from them."""
    f.title("One thread loads two values and reads eight", "Loads two values, reads eight")
    f.key([("rust", "loaded by this thread"), ("clay", "loaded by others, read by this thread"), ("pale", "not used by it")])
    row, col, n = 1, 2, 4
    size = 30 if f.phone else 44
    side = n * size
    xs = (24, 196) if f.phone else (60, 330)
    y = 156 if f.phone else 124

    def tone(used):
        return lambda r, c: "rust" if (r, c) == (row, col) else "clay" if used(r, c) else "pale"
    for x, s, used in ((xs[0], "ds_A", lambda r, c: r == row), (xs[1], "ds_B", lambda r, c: c == col)):
        name(f, x + side / 2, y - 14, s)
        grid(f, x, y, n, n, size, tone(used))
    notes = ["It loads ds_A[1][2] and ds_B[1][2].", "Then it multiplies row 1 of ds_A with", "column 2 of ds_B, value by value.", "Other threads load the other six values,", "so it has to wait until they are done."]
    if f.phone:
        f.head(24, y + side + 44, "Thread ty = 1, tx = 2", notes)
    else:
        f.head(590, y + 34, "Thread ty = 1, tx = 2", notes)


def warp_tile(f):
    """The tiles that wmmaGemm multiplies for one tile of C."""
    f.title("One warp fills one tile of C, step by step", "One warp fills one tile of C")
    f.key([("rust", "tiles of this step"), ("clay", "tiles of the other steps"), ("ink", "the tile of C"), ("pale", "work of other warps")])
    steps, n, now, row, col = 4, 5, 1, 2, 3
    size = 28 if f.phone else 40
    ax = 8 if f.phone else 60
    cx = ax + steps * size + (34 if f.phone else 46)
    by = 152 if f.phone else 108
    cy = by + steps * size + (34 if f.phone else 46)
    grid(f, ax, cy, n, steps, size, lambda r, c: "pale" if r != row else "rust" if c == now else "clay")
    grid(f, cx, by, steps, n, size, lambda r, c: "pale" if c != col else "rust" if r == now else "clay")
    grid(f, cx, cy, n, n, size, lambda r, c: "ink" if (r, c) == (row, col) else "pale")
    name(f, ax + steps * size / 2, cy - 12, "A")
    name(f, cx + n * size / 2, by - 12, "B")
    name(f, cx + n * size / 2, cy - 12, "C")
    x, y = (8, cy + n * size + 40) if f.phone else (cx + n * size + 60, by + 34)
    gap = 108 if f.phone else 104
    for i, (head, notes) in enumerate((
            ("1. Load", ["Each square is a tile of 16×16 values.", "load_matrix_sync copies one tile of A", "and one of B into registers."]),
            ("2. Multiply and add", ["mma_sync multiplies the two tiles and", "adds the product to the sum for C."]),
            ("3. Next step", ["k0 grows by 16: one tile to the right in A,", "one tile down in B. After the last step the", "sum is stored in C."]))):
        f.head(x, y + i * gap, head, notes)


FIGURES = {"cuda/fig_shared_tile": shared_tile, "cuda/fig_warp_tile": warp_tile}

if __name__ == "__main__":
    for path, draw in FIGURES.items():
        save(path, draw)
