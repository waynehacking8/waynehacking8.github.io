"""Figures of docs/blog/agent-harness-boundaries.md. Run: python3 tools/figs/agent_runtime.py"""
from paperfig import INK, save

KEY = [("model", "model"), ("code", "runtime"), ("out", "outside"), ("key", "state it keeps")]


def rows(f, parts, y0, y1, step):
    """Wide layout of three runtimes: heading at the left, one route each."""
    for i, (name, notes, stops, *between) in enumerate(parts):
        y = y0 + step * i
        if i:
            f.rule(y - y1)
        f.head(0, y - 2, name, notes)
        xs = between[0] if between else [270 + (850 - 270) * k / (len(stops) - 1) for k in range(len(stops))]
        for k, (role, label, note) in enumerate(stops):
            f.node((i, k), xs[k], y, role, label, note)
        yield i, len(stops)


def columns(f, parts, y=112):
    """Phone layout of the same: one block a runtime, one stop a row."""
    for i, (name, notes, stops, *_) in enumerate(parts):
        f.head(0, y, name, [" ".join(notes)])
        nodes = {(i, k): stop for k, stop in enumerate(stops)}
        end = f.lanes(nodes, [(key, 0) for key in nodes], [], y=y + 62)
        yield i, len(stops)
        if i < len(parts) - 1:
            f.rule(end - 18)
        y = end + 18


def route(f, i, n, band, dur):
    f.band([(i, k) for k in band], "clay")
    for k in range(n - 1):
        f.line((i, k), (i, k + 1))
    f.run((i, 0), (i, n - 1), dur=dur)


def overview(f):
    parts = [("Prime Agent", ["The model writes Python", "in a persistent REPL."],
              [("model", "Model", "writes a cell"), ("code", "Files, shell", ""), ("code", "Skills, MCP", ""), ("code", "Child agents", "rlm.spawn(...)"), ("key", "Session", "and harness state")]),
             ("Hermes Agent", ["One loop behind a", "personal service."],
              [("out", "Entry", "CLI, gateway, ACP"), ("code", "Prompt builder", ""), ("code", "Provider", "resolver"), ("code", "Tool registry", "terminal, web, MCP"), ("key", "SQLite, FTS5", "memory, skills")]),
             ("OpenClaw 2.0", ["The Gateway owns", "every run."],
              [("out", "Entry", "channels, CLI, nodes"), ("code", "Routing", "of sessions"), ("code", "Agent loop", ""), ("code", "Policy", "plugins, cron"), ("key", "Workspace", "Markdown, FTS5")])]
    f.title("Three agent runtimes, three control surfaces", "Three runtimes, three surfaces")
    f.key(KEY + [("clay", "control surface")])
    for i, n in columns(f, parts, 124) if f.phone else rows(f, parts, 130, 62, 146):
        route(f, i, n, (0, 3) if i == 0 else (1, 3), 8)


def control(f):
    parts = [("Prime", ["A runtime the model", "can program."], [("model", "Python cell", "the model writes it"), ("code", "Host request", "from the running cell"), ("code", "Child session", "has its own context")]),
             ("Hermes", ["A loop of tool", "calls."], [("model", "Tool call", "the model asks"), ("code", "delegate_task", "starts a child agent"), ("code", "Summary", "goes to the parent")]),
             ("OpenClaw", ["A run that the", "Gateway owns."], [("out", "Intake", "from any channel"), ("model", "Context and model", "one attempt"), ("code", "Native tools", "under policy"), ("key", "Persist", "transcript")])]
    f.title("What one session loop is made of")
    f.key(KEY)
    for i, n in columns(f, parts) if f.phone else rows(f, parts, 130, 62, 146):
        route(f, i, n, (0, n - 1), 7)


def prime(f):
    n = {"m": ("model", "Model", "plans in Python"), "r": ("code", "Python REPL (RLM)", "keeps its variables"), "a": ("code", "Files and shell", ""), "b": ("code", "Skills and MCP", ""),
         "c": ("code", "Child agents", ["await rlm.spawn(name=...)", "results come by message or file"]), "s": ("key", "Session and harness state", "kept by the TypeScript host")}
    f.title("Prime: the model programs a persistent Python", "Prime: a persistent Python")
    f.key([("model", "model"), ("code", "runtime"), ("key", "state it keeps"), ("clay", "the loop")])
    last = ["Its isolation serves recovery. A security", "sandbox has to be added from outside."]
    if f.phone:
        y = f.lanes(n, [("m", 0), ("r", 0), ("a", 1), ("b", 1), ("c", 1), ("s", 0)], [("m", "r"), ("r", "a"), ("r", "s")], y=132, bands=[("clay", "m", "r")], extra={"c": ["await rlm.spawn(name=...)", "answers by message, file"]})
        f.line("a", "b", arrow=False); f.line("b", "c", arrow=False); f.run("m", "r", dur=4)
        f.text(0, y + 2, last)
        return
    ring = [(60, 120), (420, 120), (420, 270), (60, 270)]
    f.band(ring, "clay", closed=True, r=75); f.line(*ring, closed=True, at=0, r=75, s="writes a cell", off=(0, 32)); f.chevron(ring[2], ring[3])
    f.text(240, 250, "output", color=INK, anchor="middle"); f.run(*ring, closed=True, r=75, dur=8, n=2)
    f.put(n, ("m", 60, 195, "right"), ("r", 420, 195, "left"), ("a", 660, 110, "right"), ("b", 660, 195, "right"), ("c", 660, 280, "right"), ("s", 420, 370, "right"))
    for k, y in (("a", 110), ("b", 195), ("c", 280)):
        f.line("r", (560, 195), (560, y), k, at=2) if y != 195 else f.line("r", k, t=0.72)
    f.line((420, 270), "s", s="saved")
    f.text(0, 372, last)


def hermes(f):
    n = {"e": ("out", "Entry", ["CLI, gateway,", "ACP, API"]), "p": ("code", "Prompt builder", ""), "v": ("model", "Model call", "provider resolver"), "t": ("code", "Tool registry", ""),
         "b": ("out", "Backends", ["terminal, web,", "MCP"]), "c": ("code", "Child agent", ["delegate_task(...),", "returns a summary"]), "s": ("key", "Sessions and memory", ["SQLite with FTS5, skills,", "MEMORY.md, USER.md"])}
    f.title("Hermes: one agent loop in a personal service", "Hermes: one loop, many entries")
    f.key(KEY + [("clay", "AIAgent loop")])
    if f.phone:
        y = f.lanes(n, [("e", 0), ("p", 0), ("v", 0), ("t", 0), ("b", 1), ("c", 1), ("s", 0)], [("e", "p"), ("p", "v"), ("v", "t"), ("t", "b"), ("t", "s")], y=154, bands=[("clay", "p", "v", "t")],
                    extra={"e": "CLI, gateway, ACP, API", "b": "terminal, web, MCP"})
        f.line("b", "c", arrow=False); f.run("e", "t", dur=6)
        f.text(0, y + 2, ["The local terminal and the approval by", "patterns are settings."])
        return
    ring = [(250, 130), (590, 130), (590, 330), (250, 330)]
    f.band(ring, "clay", closed=True, r=80); f.line(*ring, closed=True, at=0, r=80, t=0.25); f.chevron(ring[0], ring[1], 0.76); f.chevron(ring[2], ring[3], 0.3)
    f.text(420, 306, "tool result", color=INK, anchor="middle"); f.run(*ring, closed=True, r=80, dur=9, n=2)
    f.put(n, ("e", 60, 240, "below"), ("p", 250, 240, "right"), ("v", 420, 130, "below"), ("t", 590, 240, "left"), ("b", 830, 175, "below"), ("c", 830, 305, "below"), ("s", 420, 440, "right"))
    f.line("e", "p", s="message"); f.line("t", (710, 240), (710, 175), "b", at=2); f.line("t", (710, 240), (710, 305), "c", at=2)
    f.line((420, 330), "s", s="saved"); f.text(0, 440, ["The local terminal and the", "approval by patterns are settings."])


def openclaw(f):
    n = {"e": ("out", "Entry", ["channels, CLI,", "nodes"]), "r": ("code", "Session routing", ""), "a": ("model", "Agent loop", ""), "p": ("code", "Policy", ""),
         "g": ("code", "Plugins", "in the same process"), "c": ("code", "Cron", "and other automation"), "w": ("key", "Workspace", ["Markdown, SQLite", "with FTS5"])}
    steps = [("out", "Intake"), ("code", "Context"), ("model", "Model"), ("code", "Native tools"), ("key", "Persist")]
    f.title("OpenClaw: the Gateway owns every run", "OpenClaw: the Gateway owns runs")
    f.key(KEY + [("pale", "Gateway")])
    last = ["Pairing and exec approval admit a device or a command.", "Neither one is authorization for each user."]
    if f.phone:
        y = f.lanes(n, [("e", 0), ("r", 0), ("a", 0), ("p", 0), ("g", 1), ("c", 1), ("w", 0)], [("e", "r"), ("r", "a"), ("a", "p"), ("p", "g"), ("p", "w")], y=154, extra={"e": "channels, CLI, nodes", "w": "Markdown, SQLite with FTS5"})
        f.line("g", "c", arrow=False); f.area(0, f.at["r"][1] - 28, 350, f.at["p"][1] - f.at["r"][1] + 56)
        f.rule(y - 18); f.head(0, y + 16, "One run")
        y = f.lanes({k: (role, s, "") for k, (role, s) in enumerate(steps)}, [(k, 0) for k in range(5)], [(k, k + 1) for k in range(4)], y=y + 52, bands=[("clay", 0, 4)])
        f.run(0, 4, dur=7)
        f.text(0, y + 4, ["Pairing and exec approval admit a device", "or a command. Neither one is authorization", "for each user."])
        return
    f.area(200, 90, 430, 120)
    f.put(n, ("e", 60, 140, "below"), ("r", 275, 140, "below"), ("a", 420, 140, "below"), ("p", 555, 140, "below"), ("g", 740, 110, "right"), ("c", 740, 190, "right"), ("w", 420, 290, "right"))
    f.line("e", "r", s="event", t=0.4); f.line("r", "a"); f.line("a", "p"); f.line((420, 210), "w")
    f.line("p", (670, 140), (670, 110), "g", at=2, r=14); f.line("c", (670, 190), (670, 140), "p", at=0, r=14)
    f.rule(350); f.head(0, 402, "One run")
    for k, (role, s) in enumerate(steps):
        f.node(k, 200 + 162 * k, 400, role, s)
    f.band([0, 4], "clay")
    for k in range(4):
        f.line(k, k + 1)
    f.run(0, 4, dur=7)
    f.text(0, 482, " ".join(last))


def state(f):
    n = {"m": ("model", "Model call", ""), "w": ("code", "Write", ""), "i": ("code", "Index", ""), "r": ("code", "Retrieve", ""),
         "a": ("key", "Prime", ["Python namespace, session artifacts,", "Continual Harness"]), "b": ("key", "Hermes", ["session database, Markdown memory,", "skills"]),
         "c": ("key", "OpenClaw", ["transcript, workspace, memory index,", "Gateway state"])}
    f.title("How state reaches the next model call", "How state reaches the next call")
    f.key([("model", "model"), ("code", "runtime"), ("key", "what is kept"), ("clay", "round trip")])
    last = ["The weights stay as they are.", "Only the context changes."]
    if f.phone:
        ring = [(24, 140), (326, 140), (326, 290), (24, 290)]
        f.band(ring, "clay", closed=True, r=75); f.line(*ring, closed=True, r=75, arrow=False)
        f.put(n, ("m", 24, 215, "right"), ("w", 175, 140, "below"), ("i", 326, 215, "left"), ("r", 175, 290, "above"))
        for a, b, t in ((0, 1, 0.37), (0, 1, 0.68), (2, 3, 0.36), (2, 3, 0.68)):
            f.chevron(ring[a], ring[b], t)
        f.run(*ring, closed=True, r=75, dur=8, n=2)
        f.head(0, 356, "What each runtime keeps")
        y = f.lanes(n, [("a", 0), ("b", 0), ("c", 0)], [], y=392)
        f.text(0, y + 2, last)
        return
    ring = [(60, 120), (400, 120), (400, 290), (60, 290)]
    f.band(ring, "clay", closed=True, r=85); f.line(*ring, closed=True, r=85, arrow=False)
    f.put(n, ("m", 60, 205, "right"), ("w", 230, 120, "below"), ("i", 400, 205, "left"), ("r", 230, 290, "above"), ("a", 600, 115, "right"), ("b", 600, 205, "right"), ("c", 600, 295, "right"))
    for a, b, t in ((0, 1, 0.33), (0, 1, 0.7), (2, 3, 0.3), (2, 3, 0.68)):
        f.chevron(ring[a], ring[b], t)
    f.run(*ring, closed=True, r=85, dur=9, n=2)
    f.line("i", (510, 205), (510, 115), "a", at=2, arrow=False); f.line("i", "b", arrow=False); f.line("i", (510, 205), (510, 295), "c", at=2, arrow=False)
    f.text(0, 362, " ".join(last))


def parallelism(f):
    f.title("Tasks run side by side, tokens do not", "Tasks run side by side")
    f.key([("model", "token"), ("code", "agent task")])
    top = 124 if f.phone else 126
    f.head(0, top, "One response", ["Each token waits for the one before."] if f.phone else ["Each token waits", "for the one before."])
    xs, y = ([24, 99, 174, 249, 324], 190) if f.phone else ([290, 430, 570, 710, 850], 126)
    for k, x in enumerate(xs):
        f.node(k, x, y, "model", f"t{k + 1}")
    f.band([0, 4], "clay")
    for k in range(4):
        f.line(k, k + 1)
    f.run(0, 4, dur=6)
    y = 258 if f.phone else 200
    f.rule(y)
    f.head(0, y + 34 if f.phone else 300, "Many tasks", ["Children work at the same time."] if f.phone else ["Children work", "at the same time."])
    x1, x2, x3, x0, ys = (48, 175, 302, 95, (365, 440, 515)) if f.phone else (290, 570, 850, 380, (240, 310, 380))
    f.node("p", x1, ys[1], "code", "Parent", "" if f.phone else "dispatches", "below"); f.node("c", x3, ys[1], "code", "Collect", "" if f.phone else "merges the results")
    for k, (name, yy) in enumerate(zip(("Child A", "Child B", "Child C"), ys)):
        f.node(name, x2, yy, "code", name)
        way = ["p", (x0, ys[1]), (x0, yy), name, (x1 + x3 - x0, yy), (x1 + x3 - x0, ys[1]), "c"] if k != 1 else ["p", name, "c"]
        f.band(way, r=24, w=22)
        f.line(*way[:len(way) // 2 + 1], r=24, at=-1, t=0.5); f.line(*way[len(way) // 2:], r=24, at=0)
        f.run(*way, r=24, dur=6)


FIGURES = {"overview": overview, "control": control, "prime": prime, "hermes": hermes, "openclaw": openclaw, "state": state, "parallelism": parallelism}

if __name__ == "__main__":
    for name, draw in FIGURES.items():
        save(f"agent-runtime/fig_{name}", draw)
