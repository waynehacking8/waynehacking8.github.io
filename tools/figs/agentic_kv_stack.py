"""Hero figure for blog/agentic-kv-cache-on-ssd.md: what each layer of the serving stack adds once agent KV
lives on SSD, top down. English only.

Usage: python agentic_kv_stack.py OUT_DIR
Writes OUT_DIR/fig_stack.drawio and .png (draw.io desktop CLI, see drawio.py).
Sources for every box are linked in the post; prices are the list prices of 2026-11-13 used by the vLLM post
"Skip the DRAM Tier" (2026-11-23).
"""
import html
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from drawio import BLUE, INK, MUTED, Diagram  # noqa: E402

out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

# (layer, the question it answers, the link of the chain it moves, [(technique, examples, one-line job)])
ROWS = [
    ("Application and API", "Who knows what will be reused?", "Moves: which KV gets T", [
        ("Stable prefixes", "append-only context", "Keep hashes valid"),
        ("Priced retention", "Anthropic, OpenAI, Gemini", "Price set by lifetime"),
        ("Retention hints", "vLLM retention leases", "Agent says what to keep")]),
    ("Routing", "Does the turn land where its KV is?", "Moves: h (local hits)", [
        ("Session affinity", "llm-d, vLLM AgentX", "Sticky until saturated"),
        ("Shared KV pool", "Mooncake, 3FS, HiCache L3", "Any replica can read it")]),
    ("Inference engine", "Can the load hide, and is the state whole?", "Moves: load time, h", [
        ("Asynchronous load", "vLLM KV connector API", "Load while queued"),
        ("Layer-wise load", "DeepInfer", "Load during forward pass"),
        ("State checkpoints", "hybrid KV cache manager", "Resume linear attention"),
        ("Bounded replay", "DeepSeek-V4.1-Flash", "Approximate a short window")]),
    ("KV store", "Which KV survives, at what write cost?", "Moves: C, R, h", [
        ("Write buffer", "UMBP", "DRAM stages, NVMe holds"),
        ("Log segments", "append-only files", "Clean whole files"),
        ("Touch", "hit reports to the pool", "Pool sees GPU hits"),
        ("Write admission", "drop superseded state", "Spend endurance wisely")]),
    ("Model", "How many bytes does a token cost?", "Moves: b, so R", [
        ("Compressed KV", "MLA", "Fewer bytes per layer"),
        ("Fixed-size state", "KDA, linear attention", "No per-token KV"),
        ("Short windows", "sliding window attention", "Bounded state per layer"),
        ("FP8 KV cache", "8-bit K and V", "Half the bytes of BF16")]),
    ("Data path", "Is loading faster than recomputing?", "Moves: load time", [
        ("Direct I/O", "io_uring", "Skip the page cache"),
        ("GPUDirect", "GDS, GPUDirect RDMA", "Fewer copies"),
        ("RDMA transfer", "Mooncake, NIXL, MoRI-IO", "KV between machines"),
        ("Admit by length", "py-kvcache", "Short prefix: recompute")]),
    ("Hardware", "What does an hour of retention cost?", "Moves: the price of C and R", [
        ("Host DRAM", "about $42 per GB", "Pays for bytes held"),
        ("Local NVMe", "about $666 per TB", "Pays for bytes written"),
        ("Flash tier", "NVIDIA CMX", "Pod-level KV storage")]),
]

LW, X0, BW, GAP, BH, RG, Y0 = 250, 275, 222, 8, 96, 12, 76
W = X0 + 4 * (BW + GAP) + 7
H = Y0 + len(ROWS) * (BH + RG) + 64

d = Diagram(W, H)
d.text(15, 8, W - 30, 28, "Agent KV on SSD, top down: what each layer of the serving stack adds", size=19, color=INK, bold=True)
d.text(15, 38, W - 30, 24, "Each row is a layer, its question, and the techniques it adds once KV must live for minutes to days.",
       size=15, color=MUTED)
y = Y0
for layer, question, moves, boxes in ROWS:
    d.text(15, y + 4, LW, 26, f'<span style="font-weight:600">{html.escape(layer)}</span>', size=17, color=INK)
    d.text(15, y + 30, LW - 10, 44, html.escape(question), size=15, color=MUTED)
    d.text(15, y + 74, LW - 10, 20, html.escape(moves), size=14, color=BLUE)
    for i, (name, tech, job) in enumerate(boxes):
        d.box(X0 + i * (BW + GAP), y, BW, BH, name, tech, job)
    y += BH + RG
d.legend_item(15, y + 14, "svc", "A technique or medium the layer adds, with [examples] in grey", w=480)
d.text(540, y + 6, W - 555, 40, "Blue line: the link of the chain the layer moves (h, T, C, R, b). Prices: list prices "
       "of 2026-11-13 from the vLLM post Skip the DRAM Tier.", size=13)
print(d.save(out / "fig_stack.drawio"))
