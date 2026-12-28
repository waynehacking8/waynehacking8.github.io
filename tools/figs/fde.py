"""Figures of the FDE textbook (docs/blog/fde/). Run: python3 tools/figs/fde.py"""
from paperfig import INK, NAME, NOTE, RUST, SAND, num, save


def modes(f):
    f.title("Who picks the next step")
    f.key([("model", "model"), ("code", "code"), ("out", "input or output")])
    if f.phone:
        f.head(0, 106, "Single call", ["One request, one answer."])
        f.node("a", 48, 160, "out", "Receipt", "text"); f.node("b", 175, 160, "model", "Classify", "one LLM call"); f.node("c", 302, 160, "out", "Label", "travel or not")
        f.line("a", "b"); f.line("b", "c"); f.run("a", "b", "c", dur=4)
        f.rule(238)
        f.head(0, 272, "Workflow", ["The path is written in code."])
        rows = [("model", "Extract", "photo to fields"), ("code", "Check amounts", "sum, USD 50 cap"), ("model", "Judge policy", "travel related?"), ("out", "Audit flag", "any rule violated")]
        for i, (role, name, note) in enumerate(rows):
            f.node(f"w{i}", 24, 336 + 62 * i, role, name, note, "right", 34)
        f.band(["w0", "w3"]); f.line("w0", "w1"); f.line("w1", "w2"); f.line("w2", "w3"); f.run("w0", "w3", dur=6)
        f.rule(568)
        f.head(0, 602, "Agent", ["The model picks each step until it stops."])
        ring, y = [(24, 672), (326, 672), (326, 800), (24, 800)], 736
        f.band(ring, "clay", closed=True, r=64); f.line(*ring, closed=True, at=0, r=64); f.chevron((326, 800), (24, 800))
        f.run(*ring, closed=True, dur=8, n=2, r=64)
        f.node("m", 24, y, "model", "Model", ["chooses a tool", "or stops"], "right", 30); f.node("t", 326, y, "code", "Tools", ["return", "real results"], "left", 30)
        f.text(175, 652, "tool call", color=INK, anchor="middle"); f.text(175, 830, "result", color=INK, anchor="middle")
        return
    x = 300
    f.head(0, 122, "Single call", ["One request, one answer."])
    f.node("a", x, 124, "out", "Receipt text", "one request"); f.node("b", 595, 124, "model", "Classify", "one LLM call"); f.node("c", 850, 124, "out", "Label", "travel or not")
    f.line("a", "b", s="prompt"); f.line("b", "c", s="answer"); f.run("a", "b", "c", dur=5)
    f.rule(210)
    f.head(0, 266, "Workflow", ["The path is written in code."])
    f.node("e", x, 268, "model", "Extract", "photo to fields"); f.node("g", 483, 268, "code", "Check amounts", "sum, USD 50 cap")
    f.node("h", 667, 268, "model", "Judge policy", "travel related?"); f.node("i", 850, 268, "out", "Audit flag", "any rule violated")
    f.band(["e", "i"])
    for a, b in ("eg", "gh", "hi"):
        f.line(a, b)
    f.run("e", "i", dur=7)
    f.rule(358)
    f.head(0, 462, "Agent", ["The model picks each step", "until it decides to stop."])
    ring = [(483, 392), (850, 392), (850, 536), (483, 536)]
    f.band(ring, "clay", closed=True, r=72)
    f.line(*ring, closed=True, at=0, r=72, s="tool call", off=(0, 32)); f.chevron(ring[2], ring[3]); f.text(666.5, 516, "result", color=INK, anchor="middle")
    f.node("q", x, 464, "out", "Question", "open ended"); f.node("m", 483, 464, "model", "Model", ["chooses a tool", "or stops"], "right", 30)
    f.node("t", 850, 464, "code", "Tools", ["return", "real results"], "left", 30)
    f.line("q", "m", s="goal")
    f.run(*ring, closed=True, dur=9, n=2, r=72)


def loop(f):
    f.title("The harness gates every tool call")
    f.key([("model", "asks"), ("code", "runs or refuses"), ("out", "people and records")])
    if f.phone:
        ring = [(40, 170), (200, 170), (200, 510), (40, 510)]
        f.band(ring, "clay", closed=True, r=80)
        f.line(*reversed(ring), closed=True, at=1, r=80, arrow=False)
        for a, b, t in ((0, 3, 0.29), (0, 3, 0.72), (2, 1, 0.28), (2, 1, 0.71)):
            f.chevron(ring[a], ring[b], t)
        f.run(*reversed(ring), closed=True, dur=10, n=2, r=80)
        f.band([(24, 340), (216, 340)], "sand", 36)
        f.node("m", 120, 170, "model", "Model", "LLM API", "above"); f.node("s", 120, 510, "code", "MCP server", "runs the operation")
        f.node("h", 40, 340, "code"); f.node("h2", 200, 340, "code")
        f.text(120, 346, "Harness", 17, INK, True, "middle")
        f.node("p", 308, 340, "out", "Approver", ["allows or", "rejects", "a write"]); f.line("h2", "p", s="ask")
        f.node("x", 290, 510, "out", "Expenses", "receipts, flags"); f.line("s", "x")
        for x, y, s, a in ((62, 262, "1. tool_use", "start"), (178, 292, "5. tool_result", "end"), (62, 408, "2. allowed call", "start"), (178, 438, "4. result", "end")):
            f.text(x, y, s, color=INK, anchor=a)
        f.text(222, 496, "3. read, write", color=INK)
        return
    ring = [(90, 130), (830, 130), (830, 290), (90, 290)]
    f.band(ring, "clay", closed=True, r=80)
    f.line(*ring, closed=True, at=0, r=80, t=0.27)
    f.chevron(ring[0], ring[1], 0.76); f.chevron(ring[2], ring[3], 0.24); f.chevron(ring[2], ring[3], 0.73)
    f.run(*ring, closed=True, dur=11, n=2, r=80)
    f.band([(460, 112), (460, 308)], "sand", 36)
    f.node("m", 90, 210, "model", "Model", ["asks for a tool call"], "right", 30); f.node("s", 830, 210, "code", "MCP server", ["runs the operation"], "left", 30)
    f.node("h1", 460, 130, "code"); f.node("h2", 460, 290, "code"); f.label(460, 210, "Harness", ["checks schema", "and permission"], "right", 32)
    for x, y, s in ((275, 104, "1. tool_use"), (652, 104, "2. allowed call"), (652, 328, "4. result"), (290, 328, "5. tool_result")):
        f.text(x, y, s, color=INK, anchor="middle")
    f.node("p", 460, 408, "out", "Approver", "allows or rejects a write"); f.node("x", 830, 408, "out", "Expense system", "receipts and flags")
    f.line("h2", "p", s="ask"); f.line("s", "x", s="3. read or write", off=(-12, 5), t=0.62)



KEY = [("model", "model"), ("code", "code"), ("out", "people and systems")]
RISK = {"dash": True, "color": RUST}


def routes(f):
    n = {"u": ("out", "Use case", "one item of the backlog"), "a": ("key", "Agent-shaped?", "technical, commercial"),
         "r1": ("key", "Ready to build?", ["5 items,", "each with a date"]), "r2": ("key", "Ready to build?", "same 5 items"),
         "b": ("code", "Build", "staff a team, step 02"), "d": ("code", "Delay", "list what must change"),
         "r": ("code", "Redirect", "code, ML or a product"), "l": ("code", "Backlog", "revisit later")}
    f.title("Two checkpoints, four routes")
    f.key([("key", "checkpoint"), ("code", "route"), ("sand", "way to a build")])
    if f.phone:
        f.lanes(n, [("u", 0), ("a", 0), ("r1", 1), ("b", 2), ("d", 1), ("r2", 0), ("r", 1), ("l", 0)],
                [("u", "a"), ("a", "r1"), ("r1", "b"), ("r1", "d"), ("a", "r2"), ("r2", "r"), ("r2", "l")], bands=[("sand", "u", "a", "r1", "b")],
                extra={"r1": "if yes: 5 items, each with a date", "b": "if ready: staff a team, step 02", "d": "if not: list what must change",
                       "r2": "if no: same 5 items", "r": "if ready: code, ML or a product", "l": "if not yet: revisit later"})
        return
    f.put(n, ("u", 80, 235, "below"), ("a", 300, 235, "below"), ("r1", 530, 145, "below"), ("r2", 530, 325, "below"),
          ("b", 740, 100, "right"), ("d", 740, 190, "right"), ("r", 740, 280, "right"), ("l", 740, 370, "right"))
    up, down = ["a", (410, 235), (410, 145), "r1"], ["a", (410, 235), (410, 325), "r2"]
    f.band(["u", "a"]); f.band(up, r=30); f.band(["r1", (640, 145), (640, 100), "b"], r=22)
    f.line("u", "a"); f.line(*up, at=2, s="yes", off=(0, -26)); f.line(*down, at=2, s="no")
    for a, y, b, word, dy in (("r1", 145, "b", "yes", -26), ("r1", 145, "d", "not yet", -10), ("r2", 325, "r", "yes", -10), ("r2", 325, "l", "not yet", -10)):
        f.line(a, (640, y), (640, f.at[b][1]), b, at=2, s=word, off=(0, dy))
    f.run("u", "a", (410, 235), (410, 145), "r1", (640, 145), (640, 100), "b", dur=8)


def steps(f):
    n = {"a": ("out", "Upload", "staff photo"), "b": ("model", "Extract fields", "photo to fields"), "c": ("model", "Travel related?", "needs interpretation"),
         "e": ("code", "Three checks", "over $50, math, X mark"), "f": ("code", "needs_audit", "OR of four flags"), "g": ("out", "Accounting", "audit, $2 each")}
    f.title("Receipt audit, judged step by step")
    f.key([("model", "model call"), ("code", "code"), ("out", "people")])
    if f.phone:
        f.lanes(n, [("a", 0), ("b", 0), ("c", 1), ("e", 0), ("f", 0), ("g", 0)], [("a", "b"), ("b", "c"), ("b", "e"), ("e", "f"), ("f", "g")], bands=[("sand", "a", "b", "e", "f", "g")])
        x, y = f.at["c"]; f.line("c", (x, f.at["f"][1]), "f", r=16)
        return
    f.put(n, ("a", 60, 190, "below"), ("b", 240, 190, "below"), ("c", 470, 125, "below"), ("e", 470, 255, "below"), ("f", 690, 190, "below"), ("g", 865, 190, "below"))
    ways = [["b", (345, 190), (345, y), k, (590, y), (590, 190), "f"] for k, y in (("c", 125), ("e", 255))]
    f.band(["a", "b"]); f.band(["f", "g"])
    for w in ways:
        f.band(w, r=30)
    f.line("a", "b", s="image", off=(0, -26)); f.line("f", "g", s="yes", off=(0, -26))
    for w in ways:
        f.line(*w[:4], at=2, r=30); f.line(*w[3:], at=0, r=30)
        f.run("a", *w, "g", dur=9, r=30)


def workflow(f):
    n = {"a": ("out", "Upload photo", "staff"), "b": ("out", "Manual review", "accounting reads every receipt"), "c": ("out", "Audit", "the flagged ones"),
         "e": ("out", "Upload photo", "unchanged"), "f": ("model", "Extract fields", "photo to fields"), "g": ("code", "Policy rules", "amount, math, X mark"),
         "h": ("model", "Travel check", "related or not"), "k": ("code", "Auto approve", "sampled for review"),
         "i": ("out", "Review queue", "a person checks"), "j": ("out", "Audit queue", "accounting team")}
    f.title("Receipt audit, today and after the change", "Receipt audit, now and after")
    f.key(KEY + [("dash", "exception")])
    if f.phone:
        f.head(0, 114, "Current state")
        y = f.lanes(n, [("a", 0), ("b", 0), ("c", 0)], [("a", "b"), ("b", "c")], y=146, tx=136)
        f.rule(y - 26); f.head(0, y + 10, "Target state", ["The design of this chapter."])
        f.lanes(n, [("e", 0), ("f", 0), ("i", 2), ("g", 0), ("h", 0), ("j", 1), ("k", 0)], [("e", "f"), ("f", "i", {"dash": True}), ("f", "g"), ("g", "h"), ("h", "j"), ("h", "k")],
                y=y + 66, tx=136, bands=[("sand", "e", "f", "g", "h", "k")], extra={"i": "if any step is unsure", "h": "if no rule hits", "j": "on a rule hit or no travel", "k": "if travel; sampled for review"})
        f.line("g", (64, f.at["g"][1]), "j", arrow=False, r=16)
        return
    f.head(0, 124, "Current state")
    f.put(n, ("a", 230, 120, "below"), ("b", 550, 120, "below"), ("c", 860, 120, "below"))
    f.line("a", "b", s="all receipts"); f.line("b", "c", s="flagged"); f.rule(200)
    f.head(0, 284, "Target state", ["The design of", "this chapter."])
    f.put(n, ("e", 210, 280, "above"), ("f", 385, 280, "above"), ("g", 560, 280, "above"), ("h", 712, 280, "above"), ("k", 852, 280, "above"), ("i", 385, 410, "below"), ("j", 560, 410, "below"))
    f.band(["e", "k"])
    for a, b in ("ef", "fg", "gh", "hk"):
        f.line(a, b)
    f.run("e", "k", dur=8)
    f.line("f", "i", s="any step unsure", dash=True); f.line("g", "j", s="rule hit"); f.line("h", (712, 410), "j", at=0, s="not travel", off=(-12, 5))
    f.line("k", (852, 494), (280, 494), (280, 410), "i", at=1, s="sample", dash=True, t=0.3)


def platform(f):
    n = {"i": ("out", "Receipt image", ["untrusted, may carry", "injected text"]), "o": ("code", "Orchestrator", "fixed order, policy rules"),
         "m": ("model", "Model calls", ["no tools, typed", "fields only"]), "p": ("code", "Proxy", ["adds credentials,", "writes the log"]),
         "t": ("out", "Token service", ["short-lived token", "per server"]), "e": ("code", "Expense MCP", ["read claim,", "write decision"]), "q": ("code", "Queue MCP", ["enqueue", "review or audit"])}
    f.title("Receipt audit, the permission boundary", "The permission boundary")
    f.key([("model", "model"), ("code", "code we run"), ("out", "outside"), ("pale", "agent runtime: sandbox, no open internet" if not f.phone else "sandbox, no open internet")])
    if f.phone:
        f.lanes(n, [("i", 0), ("o", 0), ("m", 1), ("p", 0), ("t", 2), ("e", 1), ("q", 0)], [("i", "o", RISK), ("o", "m"), ("o", "p"), ("p", "t"), ("p", "e"), ("p", "q")], y=132)
        top, low = f.at["o"][1], f.at["m"][1]
        f.area(0, top - 34, 350, low - top + 78)
        return
    f.area(235, 96, 440, 166)
    f.put(n, ("i", 80, 176, "below"), ("o", 340, 176, "above"), ("m", 560, 176, "below"), ("p", 340, 340, "left"), ("t", 340, 440, "left"), ("e", 620, 340, "right"), ("q", 620, 440, "right"))
    f.line("i", "o", s="image", t=0.4, **RISK); f.line("o", "m", s="prompt"); f.line("o", "p", s="tool call", t=0.72)
    f.line("p", "t", s="get token"); f.line("p", "e", s="call", t=0.7); f.line("p", (490, 340), (490, 440), "q", at=2, s="call")


def pipeline(f):
    n = {"a": ("out", "Receipt photo", "uploaded by staff"), "b": ("model", "Extraction", "photo to fields"), "c": ("model", "Audit decision", "four policy rules"),
         "e": ("out", "Accounting team", "audits flagged receipts"), "f": ("code", "Field graders", ["9 checks by code,", "3 by a model"]), "g": ("code", "Decision graders", ["5 checks by code,", "1 by a model"]),
         "h": ("key", "Release gate", ["in dollars,", "with interval"]), "i": ("out", "Error analysis", ["first", "wrong step"])}
    f.title("The system and where it is measured", "Where the system is measured")
    f.key(KEY + [("key", "decision"), ("sand", "AI system")])
    if f.phone:
        f.lanes(n, [("a", 0), ("b", 0), ("f", 1), ("c", 0), ("e", 1), ("g", 0), ("h", 0), ("i", 0)], [("a", "b"), ("b", "f"), ("b", "c"), ("c", "e"), ("c", "g"), ("g", "h"), ("h", "i")], y=132, bands=[("sand", "b", "c")],
                extra={"f": "9 checks by code, 3 by a model", "g": "5 checks by code, 1 by a model", "h": "false alarms and misses, in dollars", "i": "if blocked: first wrong step"})
        return
    f.put(n, ("a", 70, 160, "above"), ("b", 300, 160, "above"), ("c", 530, 160, "above"), ("e", 820, 160, "above"), ("f", 300, 290, "below"), ("g", 530, 290, "below"), ("h", 700, 290, "below"), ("i", 860, 290, "below"))
    f.band(["b", "c"]); f.line("a", "b", s="image"); f.line("b", "c"); f.text(415, 134, "fields", color=INK, anchor="middle"); f.line("c", "e", s="flag"); f.run("a", "e", dur=8)
    f.line("b", "f", s="score"); f.line("c", "g", s="score"); f.line("g", "h", s="FP, FN"); f.line("h", "i", s="blocked")


def shadow(f):
    n = {"a": ("out", "Live receipts", ["the same input", "for both"]), "p": ("out", "Current process", "accounting staff decide"), "s": ("out", "Systems of record", "audit queue, payments"),
         "g": ("model", "Agent", "read-only identity"), "l": ("code", "Shadow log", ["decision, cost,", "latency"]), "q": ("code", "Review sample", ["any flag, plus", "2% of the rest"]),
         "e": ("out", "SME grading", ["blind to who", "decided"]), "x": ("code", "Next eval set", ["new cases,", "new version"])}
    f.title("Shadow mode: the agent changes nothing", "Shadow mode changes nothing")
    f.key(KEY + [("sand", "acts"), ("clay", "is recorded only")])
    if f.phone:
        f.lanes(n, [("a", 0), ("p", 1), ("s", 1), ("g", 0), ("l", 0), ("q", 0), ("e", 0), ("x", 0)], [("a", "p"), ("p", "s"), ("a", "g"), ("g", "l"), ("l", "q"), ("q", "e"), ("e", "x")], y=132, bands=[("sand", "a", "p", "s"), ("clay", "a", "g", "l")],
                extra={"a": "the same input for both", "l": "decision, cost, latency", "q": "any flag, plus 2% of the rest", "e": "blind to who decided", "x": "new cases, new version"})
        return
    f.put(n, ("a", 60, 200, "below"), ("p", 320, 130, "below"), ("s", 620, 130, "below"), ("g", 270, 270, "below"), ("l", 430, 270, "below"), ("q", 590, 270, "below"), ("e", 730, 270, "below"), ("x", 865, 270, "below"))
    up, low = ["a", (170, 200), (170, 130), "p"], ["a", (170, 200), (170, 270), "g"]
    f.band(low, "clay", r=30); f.band(["g", "l"], "clay"); f.band(up, r=30); f.band(["p", "s"])
    f.line(*up, at=2, r=30); f.line(*low, at=2, r=30); f.line("p", "s", s="acts", off=(0, -26))
    for a, b in ("gl", "lq", "qe", "ex"):
        f.line(a, b)
    f.run(*up, "s", dur=8, r=30); f.run(*low, "l", dur=8, r=30)


def gate(f):
    n = {"a": ("out", "Locked criteria", "bar agreed in writing"), "b": ("out", "Evidence", "evals, shadow run"), "c": ("out", "Sign-offs", "bound to one release"),
         "g": ("code", "Gate", "checks every line"), "o": ("out", "Decision owner", "one person records the call"),
         "go": ("code", "GO", "all PASS: release with rollback"), "h": ("code", "HOLD", "any OPEN: close gaps, re-run"), "x": ("key", "NO-GO", "any FAIL: back to build")}
    f.title("What the go-live gate takes in and gives out", "The go-live gate, in and out")
    f.key([("code", "gate and result"), ("out", "people and evidence"), ("sand", "way to a release")])
    if f.phone:
        f.lanes(n, [("a", 0), ("b", 1), ("c", 2), ("g", 0), ("go", 0), ("h", 1), ("x", 2)], [("a", "g"), ("g", "go"), ("g", "h"), ("g", "x", RISK)], y=132,
                bands=[("sand", "a", "g", "go")], extra={"g": ["checks every line,", "one person records the call"]})
        for k, (x, y) in (("b", f.at["b"]), ("c", f.at["c"])):
            f.line(k, (x, f.at["g"][1] - 28), (24, f.at["g"][1] - 28), r=16, arrow=False)
        return
    for k, y in zip("abc", (110, 210, 310)):
        f.put(n, (k, 180, y, "left"))
    f.put(n, ("g", 420, 210, "above"), ("o", 420, 340, "below"), ("go", 680, 110, "right"), ("h", 680, 210, "right"), ("x", 680, 310, "right"))
    f.band(["b", "g"]); f.band(["g", (560, 210), (560, 110), "go"], r=30)
    f.line("a", (300, 110), (300, 210), "g", at=0, r=30, s="bar"); f.line("b", "g", at=0, t=0.25); f.line("c", (300, 310), (300, 210), "g", at=0, r=30, s="names")
    f.text(240, 184, "numbers", color=INK, anchor="middle"); f.line("g", "o", s="verdict")
    f.line("g", (560, 210), (560, 110), "go", at=2, r=30); f.line("g", "h", t=0.77); f.line("g", (560, 210), (560, 310), "x", at=2, r=30, **RISK)
    f.run("b", "g", (560, 210), (560, 110), "go", dur=7, r=30)


def trust(f):
    n = {"s": ("out", "Submitter", ["writes on", "the paper"]), "x": ("model", "Extraction", ["image", "to fields"]), "j": ("model", "Travel check", ["travel", "or not"]),
         "k": ("code", "Audit decision", ["3 rules OR", "not travel"]), "r": ("out", "Accountant", ["audits", "flagged ones"]), "p": ("out", "Payments", ["no write path", "from the AI"])}
    f.title("Where untrusted content enters")
    f.key(KEY + [("risk", "untrusted text"), ("pale", "AI system")])
    if f.phone:
        f.lanes(n, [(k, 0) for k in "sxjkrp"], [("s", "x", RISK), ("x", "j", RISK), ("j", "k"), ("k", "r"), ("r", "p")], y=136,
                extra={"s": "writes on the paper", "x": "image to fields", "j": "travel or not", "k": "3 rules OR not travel", "r": "audits flagged ones", "p": "no write path from the AI"})
        f.area(0, f.at["x"][1] - 30, 350, f.at["k"][1] - f.at["x"][1] + 66)
        return
    f.area(160, 96, 455, 150)
    f.put(n, *((k, x, 150, "below") for k, x in zip("sxjkrp", (60, 230, 390, 550, 720, 870))))
    for a, b, word, opt in (("s", "x", "image", RISK), ("x", "j", "text", RISK), ("j", "k", "travel?", {}), ("k", "r", "flag", {}), ("r", "p", "result", {})):
        f.line(a, b, s=word, t=0.36 if a == "s" else 0.62 if a == "k" else 0.5, **opt)
    f.run("s", "j", dur=6, color=RUST)


def rollout(f):
    n = {"a": ("code", "Shadow", ["no effect on work,", "compare with people"]), "b": ("code", "Full review", ["100% checked,", "a person decides"]), "c": ("code", "Sampled review", ["continuous,", "check a fraction"]),
         "e": ("code", "Exceptions", ["flags and random,", "doubtful cases"]), "r": ("key", "Rollback trigger", ["written threshold,", "on-call acts, no meeting"]), "p": ("out", "Last good state", ["version or manual,", "takes all new cases"])}
    f.title("Review comes down on evidence, rollback goes straight back", "Review comes down in steps")
    f.key([("code", "stage"), ("sand", "how much people check"), ("risk", "rollback")])
    if f.phone:
        f.lanes(n, [("a", 0), ("b", 0), ("c", 0), ("e", 0), ("r", 1), ("p", 1)], [("a", "b"), ("b", "c"), ("c", "e"), ("c", "r", RISK), ("r", "p", RISK)], y=132)
        for a, b, w in (("a", "b", 34), ("b", "c", 34), ("c", "e", 16)):
            f.band([a, b], w=w)
        return
    f.put(n, ("a", 90, 190, "above"), ("b", 345, 190, "above"), ("c", 600, 190, "above"), ("e", 840, 190, "above"), ("r", 600, 330, "below"), ("p", 345, 330, "below"))
    for a, b, w in (("a", "b", 36), ("b", "c", 36), ("c", "e", 16)):
        f.band([a, b], w=w); f.line(a, b); f.text((f.at[a][0] + f.at[b][0]) / 2, 230, "gate", color=INK, anchor="middle")
    f.line("c", "r", s="alarm", **RISK); f.line("r", "p", s="switch", **RISK); f.run("a", "e", dur=9)


def book(f):
    n = {"a": ("model", "1. Prioritize", "one problem, ready to build"), "b": ("model", "2. Discover and design", "watch the work first"),
         "c": ("model", "3. Build and evaluate", "evidence with its error"), "d": ("model", "4. Go live", "GO, HOLD or NO-GO"),
         "r": ("model", "5. Sustain", "run it, then hand it over"), "p": ("out", "Appendix. Product team", "keeps what recurs")}
    f.title("Five phases and the way back", "Five phases and the way back")
    f.key([("model", "at the customer"), ("out", "back to the product")])
    if f.phone:
        f.lanes(n, [(k, 1) for k in "abcdrp"], [], tx=136)
        ax, top, low = 64, f.at["a"][1], f.at["p"][1]
        ring = [(ax, top), (ax, low), (24, low), (24, top)]
        f.band(ring, "clay", r=20, closed=True, w=26); f.line(*ring, closed=True, r=20, arrow=False)
        for a, b in ("ab", "bc", "cd", "dr", "rp"):
            f.chevron(f.at[a], f.at[b])
        f.chevron((24, low), (24, top)); f.run(*ring, closed=True, r=20, dur=10, n=2)
        return
    ring = [(60, 140), (720, 140), (720, 340), (60, 340)]
    f.band(ring, "clay", closed=True, r=100); f.line(*ring, closed=True, r=100, arrow=False); f.run(*ring, closed=True, r=100, dur=12, n=2)
    f.put(n, ("a", 60, 240, "right"), ("b", 260, 140, "below"), ("c", 530, 140, "below"), ("d", 720, 240, "left"), ("r", 530, 340, "above"), ("p", 250, 340, "above"))
    for x1, x2, y in ((160, 250, 140), (280, 520, 140), (550, 640, 140), (640, 545, 340), (520, 260, 340), (240, 160, 340)):
        f.chevron((x1, y), (x2, y))
    f.text(155, 374, "next customer", color=INK, anchor="middle")


def ops(f):
    n = {"a": ("model", "Live agent", "decides on receipts"), "b": ("out", "Sampled review", "reviewers grade live output"), "c": ("code", "Golden dataset", "keeps each error"),
         "g": ("code", "Regression evals", "run on every change"), "h": ("key", "Staged release", "small share first"), "s": ("out", "Change", "of model, prompt or SOP")}
    f.title("Every live error becomes a test")
    f.key([("model", "model"), ("code", "tests"), ("out", "people"), ("key", "guard")])
    if f.phone:
        f.lanes(n, [(k, 1) for k in "abcgh"] + [("s", 2)], [], tx=136)
        ax, top, low = 64, f.at["a"][1], f.at["h"][1]
        ring = [(ax, top), (ax, low), (24, low), (24, top)]
        f.band(ring, "clay", r=20, closed=True, w=26); f.line(*ring, closed=True, r=20, arrow=False)
        for a, b in ("ab", "bc", "cg", "gh"):
            f.chevron(f.at[a], f.at[b])
        f.chevron((24, low), (24, top)); f.run(*ring, closed=True, r=20, dur=10, n=2)
        f.line("s", (104, f.at["g"][1]), "g", r=16)
        return
    ring = [(60, 140), (720, 140), (720, 340), (60, 340)]
    f.band(ring, "clay", closed=True, r=100); f.line(*ring, closed=True, r=100, arrow=False); f.run(*ring, closed=True, r=100, dur=12, n=2)
    f.put(n, ("a", 60, 240, "right"), ("b", 390, 140, "below"), ("c", 720, 240, "left"), ("g", 530, 340, "above"), ("h", 250, 340, "above"), ("s", 530, 440, "right"))
    for x1, x2, y, word, ty in ((160, 380, 140, "sample", 112), (400, 620, 140, "add", 112), (620, 545, 340, "run", 374), (520, 260, 340, "pass", 374), (240, 160, 340, "deploy", 374)):
        f.chevron((x1, y), (x2, y)); f.text((x1 + x2) / 2, ty, word, color=INK, anchor="middle")
    f.line("s", "g", s="triggers", t=0.45, off=(-12, 5))


def ladder(f):
    n = {"a": ("out", "Custom fix", ["one customer,", "solved on site"]), "b": ("code", "Written record", ["problem and steps,", "findable by others"]),
         "c": ("code", "Playbook", ["checked method,", "a teammate repeats it"]), "e": ("key", "Product feature", ["owned by product,", "customer self-serves"])}
    f.title("From one customer's fix to a product feature", "From one fix to a product feature")
    f.key([("out", "field work"), ("code", "shared asset"), ("key", "investment decision")])
    if f.phone:
        f.lanes(n, [(k, 0) for k in "abce"], [("a", "b"), ("b", "c"), ("c", "e")], y=132, bands=[("sand", "a", "b", "c", "e")])
        return
    f.put(n, ("a", 90, 235, "below"), ("b", 340, 200, "below"), ("c", 590, 165, "below"), ("e", 830, 130, "below"))
    way = ["a"]
    for a, b, word in (("a", "b", "write it down"), ("b", "c", "reuse it"), ("c", "e", "make the case")):
        (x1, y1), (x2, y2) = f.at[a], f.at[b]
        step = [a, ((x1 + x2) / 2, y1), ((x1 + x2) / 2, y2), b]
        f.band(step, r=18); f.line(*step, at=2, r=18); way += step[1:]
        f.text((x1 + x2) / 2 - 8, y2 - 26, word, color=INK, anchor="middle")
    f.run(*way, dur=8, r=18)


def breakeven(f):
    """Error rates of the receipt audit: cheaper than today only under the line 1.9 fp + 1.4 fn = 0.277."""
    f.title("Break-even of the receipt audit" if f.phone else "Break-even of the receipt audit system")
    f.key([("sand", "cheaper than today"), ("risk", "95% range of each rate, 20 receipts")])
    left, right, top, low = 40, f.w - 8, 132 if f.phone else 100, 415 if f.phone else 465
    fx, fy = lambda v: left + (right - left) * v / 0.4, lambda v: low - (low - top) * v / 0.35
    for v in range(0, 36, 10):
        f.rule(fy(v / 100), left, right); f.text(left - 8, fy(v / 100) + 5, f"{v}%", anchor="end")
    for v in range(0, 41, 10):
        f.text(fx(v / 100), low + 27, f"{v}%", anchor="end" if v == 40 else "middle")
    f.text(0, top - 16, "Audits missed (false negative rate)"); f.text(right, low + 50, "Wrongly sent to audit (false positive rate)", anchor="end")
    a, b = (fx(0), fy(0.277 / 1.4)), (fx(0.277 / 1.9), fy(0))
    f.layers["band"].append(f'<path d="M{num(fx(0))} {num(fy(0))}L{num(a[0])} {num(a[1])}L{num(b[0])} {num(b[1])}Z" fill="{SAND}"/>')
    f.line(a, b, arrow=False)
    x1, x2, y1, y2 = fx(0.015), fx(0.354), fy(0.324), fy(0)
    f.line((x1, y2), (x1, y1), (x2, y1), (x2, y2), arrow=False, r=4, dash=True, color=RUST)
    for key, x, y, role, name in (("n", 0.02, 0.03, "out", "Today"), ("v", 1 / 12, 0.125, "code", "First version"), ("m", 1 / 12, 0, "model", "gpt-4.1-mini")):
        f.at[key] = (fx(x), fy(y)); f.mark(fx(x), fy(y), role); left_of = key == "m" and not f.phone
        f.text(fx(x) + (-12 if left_of else 58 if key == "m" else 14), fy(y) - 10, name, NOTE if f.phone else NAME, INK, True, "end" if left_of else "start")
    f.text(fx(0.24), fy(0.25), ["more expensive", "than today"], anchor="middle")


FIGURES = {"foundations_modes": modes, "foundations_loop": loop, "prioritize_routes": routes, "prioritize_steps": steps, "design_workflow": workflow,
           "design_platform": platform, "build_pipeline": pipeline, "build_breakeven": breakeven, "build_shadow": shadow, "golive_gate": gate,
           "golive_trust": trust, "sustain_rollout": rollout, "book_map": book, "sustain_loop": ops, "appendix_ladder": ladder}

if __name__ == "__main__":
    for name, draw in FIGURES.items():
        save(f"fde/fig_{name}", draw)
