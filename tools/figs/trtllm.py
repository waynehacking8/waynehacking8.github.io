"""The figure of the TensorRT-LLM and vLLM post. Run: python3 tools/figs/trtllm.py"""
from paperfig import save


def system(f):
    """The way of a request, with the two compared parts on a band."""
    f.title("The comparison covers the server and the engine", "What the comparison covers")
    f.key([("sand", "compared in this post"), ("code", "same for both"), ("out", "not used here")])
    n = {"cluster": ("out", "Cluster layer", "picks a machine, such as Dynamo"),
         "client": ("code", "Load generator", ["sends a fixed number", "of requests at a time"]),
         "server": ("model", "Server", ["trtllm-serve, or", "vLLM's own server"]),
         "engine": ("model", "Engine", ["TensorRT-LLM, or vLLM:", "groups requests into batches"]),
         "gpus": ("code", "GPUs", ["two or four H100,", "joined by NVLink"])}
    if f.phone:
        f.lanes(n, [("client", 0), ("cluster", 1), ("server", 0), ("engine", 0), ("gpus", 0)],
                [("cluster", "server", {"dash": True}), ("client", "server"), ("server", "engine"), ("engine", "gpus")],
                y=124, bands=[("sand", "server", "engine")])
        f.run("client", "server", "engine", "gpus", dur=6)
        return
    f.put(n, ("client", 100, 240, "below"), ("server", 340, 240, "below"), ("engine", 580, 240, "below"), ("gpus", 820, 240, "below"), ("cluster", 340, 120, "right"))
    f.band(["server", "engine"], "sand", w=36)
    f.line("cluster", "server", dash=True)
    f.line("client", "server", s="prompts")
    f.line("server", "engine")
    f.line("engine", "gpus", s="batches")
    f.run("client", "gpus", dur=6)


FIGURES = {"trtllm/fig_system": system}

if __name__ == "__main__":
    for name, draw in FIGURES.items():
        save(name, draw)
