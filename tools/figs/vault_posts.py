"""Figures of the posts copied from vault notes: poteto-seven-layers, agent-harness-design-frame,
inference-engine-lessons, inference-engines-talked-about. Run: python3 tools/figs/vault_posts.py

tools/vault_to_post.py puts these in place of the note's own fig_*.png."""
from paperfig import INK, RUST, save


def framework(f):
    layers = [("Codebase shape", "one owner per state, old ways deleted"), ("Static analysis", "types, lints that name the fix"), ("Testing", "behavior, not implementation"),
              ("Formal methods", "TLA+ and Lean 4 for interleavings"), ("Runtime", "boundary checks, idempotent steps"), ("Feedback loop", "CI gates, evals, verification skill")]
    f.title("Four parts, seven layers, three loops", "Parts, layers and loops")
    f.key([("out", "people"), ("model", "agent"), ("code", "fails by itself"), ("key", "nothing fails when skipped")])
    you = ("out", "You", ["goal, done check, words"]); agent = ("model", "Agent in poteto-mode", ["22 playbooks, copies", "the code it has open"])
    review = ("out", "Human review", ["a repeat catch", "means a gap"]); judgment = ("key", "7  Agent judgment", "rules, skills, prompts: last resort")
    loops = [("code", "Mistake class", "seen twice"), ("model", "/correct", ["fix at the highest layer"]), ("code", "Eval playbook", "a blind test of the text"), ("model", "/no-prose", ["deletes what fails"])]
    if f.phone:
        f.head(0, 116, "You and the agent")
        y = f.lanes({"y": you, "a": agent}, [("y", 0), ("a", 0)], [("y", "a")], y=154)
        f.rule(y - 22); f.head(0, y + 14, "Seven layers for a rule")
        n = {k: ("code", f"{k}  {name}", note) for k, (name, note) in enumerate(layers, 1)}
        y = f.lanes({**n, 7: judgment, "h": review}, [(k, 0) for k in range(1, 8)] + [("h", 0)], [(7, "h")], y=y + 54, bands=[("sand", 1, 6)])
        f.rule(y - 22); f.head(0, y + 14, "Loops that move rules")
        f.lanes(dict(enumerate([loops[0], ("model", "/correct", "moves it into a layer, such as 2"), loops[2], ("model", "/no-prose", "prunes layer 7")], 10)), [(k, 0) for k in range(10, 14)], [(10, 11), (12, 13)], y=y + 54)
        return
    f.head(0, 104, "You and the agent"); f.head(300, 104, "Seven layers for a rule"); f.head(690, 104, "Loops that move rules")
    for k, (name, note) in enumerate(layers):
        f.node(k + 1, 316, 156 + 62 * k, "code", f"{k + 1}  {name}", note, "right", 30)
    f.put({"y": you, "a": agent, "h": review, 7: judgment}, ("y", 96, 200, "above"), ("a", 96, 342, "below"), ("h", 96, 556, "below"))
    f.node(7, 316, 556, *judgment, "right", 30)
    f.band([1, 6]); f.line("y", "a", s="prompt"); f.line("a", (296, 342), s="change"); f.line(7, "h", s="what is left")
    for k, (n, y) in enumerate(zip(loops, (156, 218, 494, 556))):
        f.node(f"l{k}", 706, y, *n, "right")
    f.line("l0", "l1"); f.line("l2", "l3")
    f.line("l1", (618, 218), s="encode"); f.line("l3", (618, 556), s="prune")


BOOKS = [("Investigation", "read-only question"), ("Bug fix", "defect"), ("Feature", "new behavior"), ("Refactoring", "structure only"), ("Perf issue", "measured slowness"), ("figure-it-out", "large, or no match")]


def router(f):
    n = {"p": ("out", "Your prompt", ""), "m": ("model", "poteto-mode", ["reads the", "principles"]), "t": ("model", "Match", "the task"), "v": ("key", "Verify", "and report")}
    f.title("One entry routes to a playbook")
    f.key([("out", "you"), ("model", "agent"), ("code", "playbook"), ("key", "check")])
    if f.phone:
        books = {k: ("code", *b) for k, b in enumerate(BOOKS)}
        f.lanes({**n, **books}, [("p", 0), ("m", 0), ("t", 0)] + [(k, 1) for k in books] + [("v", 0)], [("p", "m"), ("m", "t"), ("t", 0), (5, "v")], y=112, extra={"m": "reads the principles"})
        f.band([0, 5], "sand")
        return
    f.put(n, ("p", 60, 255, "below"), ("m", 215, 255, "below"), ("t", 360, 255, "below"), ("v", 860, 255, "below"))
    f.line("p", "m"); f.line("m", "t")
    for k, b in enumerate(BOOKS):
        y = 110 + 58 * k
        f.node(k, 520, y, "code", *b, "right")
        f.line("t", (440, 255), (440, y), k, at=2); f.line((700, y), (770, y), (770, 255), "v", at=0, arrow=False)
    f.chevron((770, 255), (860, 255), 0.4)
    f.run("t", (440, 255), (440, 168), 1, dur=4)


def panel(f):
    n = {"t": ("out", "One task", ""), "p": ("model", "Panel", "configured"), "a": ("model", "Candidate 1", ""), "b": ("model", "Candidate 2", ""), "c": ("model", "Candidate N", ""),
         "j": ("key", "Cross-judge", "compares"), "s": ("code", "Pick a base", ""), "g": ("code", "Graft", "the best parts"), "v": ("key", "Verify", "")}
    f.title("Several candidates, one judged result", "Several candidates, one result")
    f.key([("out", "you"), ("model", "agent"), ("code", "step"), ("key", "check")])
    if f.phone:
        f.lanes(n, [("t", 0), ("p", 0), ("a", 1), ("b", 1), ("c", 1), ("j", 0), ("s", 0), ("g", 0), ("v", 0)], [("t", "p"), ("p", "a"), ("c", "j"), ("j", "s"), ("s", "g"), ("g", "v")], y=112)
        f.band(["a", "c"], "clay")
        return
    f.put(n, ("t", 50, 190, "below"), ("p", 170, 190, "below"), ("a", 350, 110, "below"), ("b", 350, 190, "below"), ("c", 350, 270, "below"), ("j", 520, 190, "below"), ("s", 650, 190, "below"), ("g", 765, 190, "below"), ("v", 870, 190, "below"))
    for k, y in (("a", 110), ("b", 190), ("c", 270)):
        way = ["p", (250, 190), (250, y), k, (445, y), (445, 190), "j"] if y != 190 else ["p", k, "j"]
        f.line(*way[:len(way) // 2 + 1], at=-1, t=0.5 if y != 190 else 0.72); f.line(*way[len(way) // 2:], at=0, t=0.5 if y != 190 else 0.3)
        f.run(*way, dur=5)
    for a, b in ("tp", "js", "sg", "gv"):
        f.line(a, b)


def turn(f):
    n = [("key", "Check", ["the finish condition"]), ("model", "Change", ["the smallest", "justified step"]), ("key", "Verify", ["against the", "real artifact"]), ("code", "Commit or discard", ["progress stays"]), ("code", "Log", ["one decision row"])]
    f.title("One turn of the loop")
    f.key([("model", "agent"), ("key", "check"), ("code", "record")])
    if f.phone:
        ys = [130 + 68 * k for k in range(5)]
        ring = [(24, 96), (80, 96), (80, ys[-1] + 34), (24, ys[-1] + 34)]
        f.band(ring, "clay", closed=True, r=28, w=26); f.line(*ring, closed=True, r=28, arrow=False); f.chevron(ring[3], ring[0])
        for k, (role, name, notes) in enumerate(n):
            f.node(k, 80, ys[k], role, name, " ".join(notes), "right", 30)
            if k:
                f.chevron((80, ys[k - 1]), (80, ys[k]))
        f.run(*ring, closed=True, r=28, dur=9, n=2)
        return
    ring = [(140, 110), (780, 110), (780, 300), (140, 300)]
    f.band(ring, "clay", closed=True, r=95); f.line(*ring, closed=True, r=95, arrow=False)
    for k, (x, y, side) in enumerate(((140, 205, "right"), (460, 110, "below"), (780, 205, "left"), (590, 300, "above"), (330, 300, "above"))):
        f.node(k, x, y, *n[k], side, 30 if side in ("right", "left") else None)
    for a, b, t in ((0, 1, 0.3), (0, 1, 0.7), (2, 3, 0.18), (2, 3, 0.5), (2, 3, 0.8)):
        f.chevron(ring[a], ring[b], t)
    f.run(*ring, closed=True, r=95, dur=10, n=2)


def answer_frame(f):
    steps = [("out", "1  Task", ["scope, and what", "done means"], ["One booking in the", "database, in budget,", "no double charge"]),
             ("code", "2  Harness parts", ["tools, context, env,", "stop, rights"], ["Calendar, email, flight", "site, budget. Who", "may pay?"]),
             ("model", "3  Failure modes", ["what breaks,", "and how"], ["Wrong tool, bad args,", "a retry books twice,", "injected page text"]),
             ("key", "4  Controls", ["which layer", "stops each"], ["Schema check, budget", "cap, idempotency key,", "human approves payment"]),
             ("code", "5  Eval, rollout", ["measure,", "then ship"], ["End state, trajectory,", "fault injection, pass^k,", "then a canary"])]
    f.title("One frame for every harness question", "One frame for each question")
    if f.phone:
        f.text(0, 46, "Example: an agent that books flights", italic=True)
        y = 92
        for k, (role, name, a, b) in enumerate(steps):
            f.node(k, 24, y, role)
            f.text(92, y + 5, name, 17, INK, True); f.text(92, y + 25, " ".join(a)); f.text(92, y + 49, b, color=INK)
            y += 124
        f.band([0, 4]); [f.line(k, k + 1) for k in range(4)]
        f.line(4, (64, 92 + 4 * 124), (64, 92 + 2 * 124), 2, dash=True, color=RUST, r=14, at=1)
        f.text(0, y - 4, "Dashed: a new failure class goes back to 3.", color=RUST)
        return
    f.text(0, 46, "Example under each step: an agent that books flights", italic=True)
    for k, (role, name, a, b) in enumerate(steps):
        x = 80 + 190 * k
        f.node(k, x, 160, role, name, a); f.text(x, 272, b, color=INK, anchor="middle")
    f.rule(244); f.band([0, 4]); [f.line(k, k + 1) for k in range(4)]
    f.line(4, (840, 100), (460, 100), 2, s="a new failure class", dash=True, color=RUST, at=1)
    f.run(0, 4, dur=8)


def memory_map(f):
    tiers = [("GPU memory", [("key", "Hot experts", ["working set,", "a cache policy"]), ("model", "Attention, router", ["run for", "every token"]), ("code", "Recent KV", ["paged blocks,", "read at every step"])]),
             ("Host RAM", [("code", "All experts", ["pinned or mapped,", "the full set"]), ("model", "CPU cores", ["compute a missing", "expert in place"]), ("code", "Older KV", ["prefix cache,", "reused across turns"])]),
             ("SSD", [("code", "Cold experts", ["streamed when", "RAM is too small"]), None, ("code", "Parked sessions", ["saved KV, resume", "a loop later"])])]
    f.title("Where experts and KV live on one machine", "Where experts and KV live")
    f.key([("model", "computes"), ("code", "stored"), ("key", "kept by policy"), ("pale", "memory tier")])
    links = [((1, 0), (0, 0), "A: copy weights"), ((0, 1), (1, 1), "B: send activations"), ((2, 0), (1, 0), "read on a miss"), ((0, 2), (1, 2), "offload"), ((1, 2), (2, 2), "park")]
    if f.phone:
        short = {(0, 0): ["A: weights copied from RAM"], (1, 1): ["B: computes a missing expert"], (1, 0): ["read from SSD on a miss"], (1, 2): ["offloaded from the GPU"], (2, 2): ["parked, resume later"], (0, 2): ["read at every step"], (2, 0): ["streamed when RAM is short"]}
        y = 96
        for i, (tier, nodes) in enumerate(tiers):
            have = {(i, k): n for k, n in enumerate(nodes) if n}
            top = y
            f.text(336, y + 26, tier, 18, INK, True, "end")
            y = f.lanes({k: (role, name, short.get(k, [" ".join(notes)])) for k, (role, name, notes) in have.items()}, [(k, k[1]) for k in have], [], y=y + 62, tx=142)
            f.area(0, top, 350, y - top - 22)
            y += 6
        for a, b, _ in links:
            f.line(a, b, at=0)
        return
    for i, (tier, nodes) in enumerate(tiers):
        y = 140 + 165 * i
        f.area(0, y - 52, 920, 104); f.text(22, y + 6, tier, 18, INK, True)
        for k, n in enumerate(nodes):
            if n:
                f.node((i, k), 210 + 240 * k, y, *n, "right")
    for a, b, s in links:
        f.line(a, b, s=s)


def family_tree(f):
    n = {"s": ("model", "Strata", ["NVIDIA, AMD, Intel, Apple", "desktop app for big models"]), "b": ("code", "Basalt", ["NVIDIA Blackwell", "for RTX 50"]),
         "x": ("code", "Xolotl", ["RTX 4090 and 110 GB of RAM", "adds engines for huge models"]), "a": ("code", "Basalt-Ada", ["RTX 40", "long context on 8 to 16 GB cards"]),
         "d": ("code", "Adamant", ["RTX 40, with RTX 30 planned", "early development"]), "h": ("out", "Halocline", ["RTX 4090", "measures what each shortcut costs"])}
    f.title("Strata and the engines built from its code", "Engines built from Strata")
    f.key([("model", "origin"), ("code", "fork, or built from it"), ("out", "code snapshot")])
    if f.phone:
        f.lanes(n, [("s", 0), ("b", 1), ("a", 2), ("d", 2), ("h", 2), ("x", 1)], [], y=112, extra={"a": ["RTX 40", "long context, 8 to 16 GB"], "h": ["RTX 4090, measures", "the cost of shortcuts"]})
        for p, c in ("sb", "ba", "bd", "bh", "sx"):
            f.line(p, (f.at[p][0], f.at[c][1]), c, r=14, arrow=False, dash=c == "h")
        return
    f.put(n, ("s", 100, 230, "below"), ("b", 390, 190, "below"), ("x", 390, 380, "right"), ("a", 640, 110, "right"), ("d", 640, 190, "right"), ("h", 640, 270, "right"))
    f.line("s", (250, 230), (250, 190), "b", at=2, s="fork"); f.line("s", (250, 230), (250, 380), "x", at=2, s="built from")
    f.line("b", (530, 190), (530, 110), "a", at=2, s="fork"); f.line("b", "d", t=0.78, s="fork"); f.line("b", (530, 190), (530, 270), "h", at=2, s="snapshot", dash=True)


FIGURES = {"poteto-seven-layers/fig_poteto_framework": framework, "poteto-seven-layers/fig_flow_router": router, "poteto-seven-layers/fig_flow_panel": panel, "poteto-seven-layers/fig_flow_loop": turn,
           "agent-harness-design-frame/fig_harness_answer_frame": answer_frame, "inference-engine-lessons/fig_engine_memory_map": memory_map, "inference-engines-talked-about/fig_engine_family_tree": family_tree}

if __name__ == "__main__":
    for name, draw in FIGURES.items():
        save(name, draw)
