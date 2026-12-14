"""Figure for the post on inference engine lessons: where MoE experts and KV live on one machine,
and the two ways to serve an expert that is not on the GPU.

Usage: python engine_memory_map.py OUT_DIR
Writes OUT_DIR/fig_engine_memory_map.drawio and .png (draw.io desktop CLI, see drawio.py).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from drawio import INK, Diagram  # noqa: E402

out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

d = Diagram(900, 530)
d.text(15, 8, 870, 28, "Where experts and KV live on one machine, and two ways to serve a missing expert",
       size=17, color=INK, bold=True)

# Three tiers, fastest on the left.
d.zone(15, 48, 205, 362, "GPU memory")
d.zone(350, 48, 205, 362, "Host RAM")
d.zone(685, 48, 205, 362, "SSD")

W, H = 175, 90
X = (30, 365, 700)
Y = (88, 198, 308)

hot = d.box(X[0], Y[0], W, H, "Hot experts", "working set", "kept by a cache policy")
run = d.box(X[0], Y[1], W, H, "Attention, router", "kernels", "run for every token")
kv = d.box(X[0], Y[2], W, H, "Recent KV", "paged blocks", "read at every step")

allx = d.box(X[1], Y[0], W, H, "All experts", "pinned or mapped", "the full set")
cpu = d.box(X[1], Y[1], W, H, "CPU cores", "", "compute a missing expert in place")
old = d.box(X[1], Y[2], W, H, "Older KV", "prefix cache", "reused across turns")

cold = d.box(X[2], Y[0], W, H, "Cold experts", "streamed", "when RAM is too small")
park = d.box(X[2], Y[2], W, H, "Parked sessions", "saved KV", "resume a loop later")

d.edge(allx, hot, "A. copy weights in", kind="hot", ex=0, ey=0.5, nx=1, ny=0.5, ly=-16)
d.edge(run, cpu, "B. send activations", ex=1, ey=0.5, nx=0, ny=0.5, ly=-16)
d.edge(cold, allx, "read on a miss", ex=0, ey=0.5, nx=1, ny=0.5, ly=-16)
d.edge(kv, old, "offload", ex=1, ey=0.5, nx=0, ny=0.5, ly=-16)
d.edge(old, park, "park", ex=1, ey=0.5, nx=0, ny=0.5, ly=-16)

d.legend(15, 422, [("svc", "Data or work on that tier"), ("arrow-hot", "A: large, crosses PCIe"),
                   ("arrow", "B and others: data moved")], w=300)
d.text(350, 430, 540, 80, "Engines pick A, B or a measured mix of both. "
       "Experts and KV share the GPU memory, so each engine also decides which one gives way.",
       size=14)
print(d.save(out / "fig_engine_memory_map.drawio"))
