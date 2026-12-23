"""Figures of docs/blog/agent-harness-boundaries.md. Needs the draw.io app."""
import html
import pathlib
import shutil
import tempfile

from drawio import BODY as TEXT, FONT, INK, KINDS, MUTED, Diagram  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs/assets/blog/agent-runtime"


def save(d, name):
    """Only the PNG goes into docs/."""
    with tempfile.TemporaryDirectory() as tmp:
        shutil.move(d.save(str(pathlib.Path(tmp) / f"{name}.drawio")), OUT / f"{name}.png")


def header(d, kicker, title, subtitle):
    d.text(20, 4, d.w - 40, 18, kicker, size=13)
    d.text(20, 24, d.w - 40, 32, title, size=22, color=INK, bold=True)
    d.text(20, 60, d.w - 40, 24, subtitle, size=16)


def legend(d, x, y, items):
    """One row; each item is (kind, label, width of the slot)."""
    for kind, label, w in items:
        if kind == "part":  # the white box inside a component, drawn by panel()
            panel(d, x, y, 28, 16, "")
            d.text(x + 36, y - 2, w - 40, 20, label)
        else:
            d.legend_item(x, y, kind, label, w=w - 40)
        x += w


def panel(d, x, y, w, h, value, kind="opt", align="center", size=15, color=TEXT, font=FONT):
    """A box of plain text: a table cell, or an example next to the flow."""
    style = d._shape(kind) + (f"fontFamily={font};fontSize={size};fontColor={color};align={align};verticalAlign=middle;"
                            f"spacingLeft=14;spacingRight=8;")
    return d._vertex("<br>".join(html.escape(v).replace("  ", "&nbsp;&nbsp;") for v in value.split("\n")),
                     style, x, y, w, h)


def frame(d, x, y, w, h, title):
    """A runtime component that holds parts."""
    style = d._shape("svc") + (f"verticalAlign=top;align=center;spacingTop=6;fontFamily={FONT};fontSize=17;"
                             f"fontColor={KINDS['svc'][2]};")
    return d._vertex(f"<b>{html.escape(title)}</b>", style, x, y, w, h)


def parts(d, x, y, w, names):
    for k, name in enumerate(names):
        panel(d, x, y + 62 * k, w, 48, name, size=16, color=KINDS["svc"][2])


def both(d, a, b, **at):
    """An exchange in both directions."""
    d.edge(a, b, **at)
    d.cells[-1] = d.cells[-1].replace("html=1;", "html=1;startArrow=open;startFill=0;startSize=8;", 1)


def down(d, a, b):
    d.edge(a, b, ex=0.5, ey=1, nx=0.5, ny=0)


def right(d, a, b):
    d.edge(a, b, ex=1, ey=0.5, nx=0, ny=0.5)


def overview():
    d = Diagram(1180, 690)
    d.text(20, 8, 900, 32, "Three agent runtimes, three control surfaces", size=22, color=INK, bold=True)
    d.zone(10, 52, 350, 590, "Prime Agent")
    d.zone(375, 52, 350, 590, "Hermes Agent")
    d.zone(740, 52, 430, 590, "OpenClaw 2.0")
    columns = [
        (35, 300, d.card(85, 92, 200, 48, "model", "", "model"), "persistent Python REPL / RLM",
         ["files + shell", "skills / MCP", "rlm.spawn(...)"], "durable session / harness state", "", "child agents"),
        (400, 300, d.card(440, 92, 220, 48, "CLI / gateway / ACP", "", "ext"), "AIAgent loop",
         ["prompt builder", "provider resolver", "tool registry"], "SQLite + FTS5 / memory / skills", "",
         "terminal / web / MCP"),
        (755, 250, d.card(755, 92, 250, 48, "channels / CLI / nodes", "", "ext"), "Gateway WebSocket",
         ["session routing", "agent loop", "policy"], "workspace", "Markdown + SQLite/FTS5", ""),
    ]
    frames = []
    for x, w, top, title, names, state, job, out in columns:
        f = frame(d, x, 180, w, 240, title)
        frames.append(f)
        parts(d, x + 20, 220, w - 40, names)
        s = d.card(x, 462, w, 70, state, job, "opt")
        down(d, top, f)
        down(d, f, s)
        if out:
            down(d, s, d.card(x + 40, 574, w - 80, 48, out, "", "ext"))
    for y, name in ((230, "plugins"), (320, "cron / automation")):
        side = d.card(1045, y, 115, 64, name, "", "svc")
        level = (y + 32 - 180) / 240
        both(d, frames[2], side, ex=1, ey=level, nx=0, ny=0.5)
    panel(d, 780, 574, 200, 48, "not a security sandbox", "risk", color=KINDS["risk"][2])
    legend(d, 30, 660, [("model", "Model", 110), ("ext", "Outside the runtime", 210), ("svc", "Runtime component", 210),
                        ("part", "Part of it", 130), ("opt", "Dashed: state kept", 210), ("risk", "Caveat", 120), ("arrow", "Flow", 100)])
    save(d, "overview")


def control_surface():
    d = Diagram(1180, 610)
    header(d, "CONTROL SURFACE", "Each product serializes a different per-session loop",
           "The model does not control the same boundary in each system.")
    rows = [("Prime", ["Python cell", "host request", "child session"]),
            ("Hermes", ["tool call", "delegate_task", "summary"]),
            ("OpenClaw", ["intake", "context + model", "native tools", "persist"])]
    for k, (product, steps) in enumerate(rows):
        y = 100 + 140 * k
        d.zone(10, y, 1160, 125, product)
        w, gap = (240, 185) if len(steps) == 3 else (220, 70)  # both span 1090
        ids = [d.card(40 + (w + gap) * i, y + 42, w, 60, s, "", "svc") for i, s in enumerate(steps)]
        for a, b in zip(ids, ids[1:]):
            right(d, a, b)
    d.text(20, 532, 1140, 22, "Prime exposes a programmable runtime. Hermes exposes a tool/product loop. "
           "OpenClaw serializes the Gateway-owned run.", size=15, color=TEXT, align="center")
    legend(d, 430, 572, [("svc", "Step of the loop", 210), ("arrow", "Next step", 120)])
    save(d, "control-surface")


def prime():
    d = Diagram(1040, 620)
    header(d, "PRIME AGENT · RLM RUNTIME", "The model controls a persistent Python runtime",
           "Python is the model-facing programming surface; the TypeScript host owns lifecycle and policy.")
    m = d.card(140, 105, 200, 50, "model", "", "model")
    f = frame(d, 80, 195, 320, 240, "persistent Python REPL / RLM")
    parts(d, 100, 235, 280, ["files + shell", "skills / MCP", "child agents"])
    s = d.card(60, 480, 360, 60, "durable session / continual harness", "", "opt")
    code = panel(d, 500, 225, 370, 180, "handle = await\nrlm.spawn(\n    name='api-reviewer'\n)\n\n"
                 "results arrive by message or file", "zone", "left", font="Menlo")
    down(d, m, f)
    down(d, f, s)
    both(d, f, code, ex=1, ey=0.5, nx=0, ny=0.5)
    panel(d, 585, 486, 200, 48, "not a security sandbox", "risk", color=KINDS["risk"][2])
    legend(d, 40, 580, [("model", "Model", 100), ("svc", "Runtime component", 200), ("part", "Part of it", 130),
                        ("opt", "Dashed: state kept", 195), ("zone", "Example call", 150), ("risk", "Caveat", 100),
                        ("arrow", "Flow", 70)])
    save(d, "prime")


def hermes():
    d = Diagram(1040, 660)
    header(d, "HERMES AGENT · PERSONAL GATEWAY", "The agent loop sits inside a personal gateway",
           "One AIAgent core serves CLI, gateway, ACP, batch, and API surfaces.")
    entry = d.card(20, 188, 210, 74, "CLI / gateway / ACP / API", "", "ext")
    f = frame(d, 320, 105, 340, 240, "AIAgent loop")
    parts(d, 340, 145, 300, ["prompt builder", "provider resolver", "tool registry"])
    back = d.card(750, 188, 270, 74, "terminal / web / MCP provider backends", "", "ext")
    s = d.card(200, 405, 580, 66, "SQLite + FTS5 sessions", "MEMORY.md / USER.md · skills", "opt")
    right(d, entry, f)
    right(d, f, back)
    down(d, f, s)
    panel(d, 795, 325, 240, 150, "delegate_task(\n    task='review API'\n)\n\nsummary → parent", "zone", "left",
          font="Menlo")
    panel(d, 160, 515, 660, 48, "broad product surface; local terminal and pattern-based approval are configurable",
          "risk", color=KINDS["risk"][2])
    legend(d, 20, 610, [("ext", "Outside the loop", 180), ("svc", "Runtime component", 200), ("part", "Part of it", 130),
                        ("opt", "Dashed: state kept", 195), ("zone", "Example call", 150), ("risk", "Caveat", 100),
                        ("arrow", "Flow", 70)])
    save(d, "hermes")


def openclaw():
    d = Diagram(1180, 660)
    header(d, "OPENCLAW 2.0 · GATEWAY CONTROL PLANE", "The Gateway owns routing, sessions, and policy",
           "OpenClaw 2.0 is the tagged release v2026.8.1, not the moving main branch.")
    entry = d.card(20, 200, 230, 50, "channels / CLI / nodes", "", "ext")
    f = frame(d, 330, 105, 340, 240, "Gateway WebSocket")
    parts(d, 350, 145, 300, ["session routing", "agent loop", "policy"])
    right(d, entry, f)
    for y, name in ((145, "plugins"), (240, "cron / automation")):
        side = d.card(750, y, 160, 70, name, "", "svc")
        both(d, f, side, ex=1, ey=(y + 35 - 105) / 240, nx=0, ny=0.5)
    panel(d, 960, 105, 200, 240, "intake\n| context\n| model\n| native tools\n| persist", "zone", "left", size=17)
    s = d.card(260, 405, 480, 70, "workspace", "Markdown + SQLite/FTS5 / hybrid retrieval", "opt")
    down(d, f, s)
    panel(d, 165, 515, 850, 48,
          "native plugins run in-process; pairing and exec approvals are not per-user authorization", "risk",
          color=KINDS["risk"][2])
    legend(d, 40, 610, [("ext", "Outside the Gateway", 220), ("svc", "Runtime component", 210), ("part", "Part of it", 130),
                         ("opt", "Dashed: state kept", 210), ("zone", "Steps of a run", 170), ("risk", "Caveat", 120),
                         ("arrow", "Flow", 100)])
    save(d, "openclaw")


def state():
    d = Diagram(1180, 610)
    header(d, "STATE + MEMORY", "Persistence is the architectural differentiator",
           "All three improve external state and operating context; none automatically updates model weights.")
    columns = [("Prime Agent", ["persistent Python namespace", "continual harness / memories / skills",
                                "session artifacts"]),
               ("Hermes Agent", ["session DB / SQLite + FTS5", "MEMORY.md / USER.md", "skills + gateway state"]),
               ("OpenClaw 2.0", ["workspace Markdown", "SQLite / FTS5 / hybrid retrieval", "plugins / context engine"])]
    for k, (product, names) in enumerate(columns):
        x = 10 + 390 * k
        d.zone(x, 100, 380, 390, product)
        ids = [d.card(x + 40, 142 + 120 * i, 300, 80, n, "", "opt") for i, n in enumerate(names)]
        for a, b in zip(ids, ids[1:]):
            down(d, a, b)
    panel(d, 250, 508, 680, 44, "Durable state changes the operating context, not model weights.", "model",
          color=KINDS["model"][2], size=16)
    legend(d, 310, 575, [("opt", "Dashed: state kept", 210), ("model", "Takeaway", 140), ("arrow", "Flow", 100)])
    save(d, "state")


def security():
    d = Diagram(1180, 610)
    header(d, "SECURITY REALITY CHECK", "Execution, approval, and isolation are different controls",
           "The source code supports different lifecycle and policy boundaries; "
           "do not collapse them into a single “safe” label.")
    xs, ws = [10, 210, 533, 856], [190, 313, 313, 314]
    head = ["Control", "Prime", "Hermes", "OpenClaw 2.0"]
    for x, w, name in zip(xs, ws, head):
        d.card(x, 105, w, 50, name, "", "svc")
    rows = [("Execution", "user OS permissions\nno built-in sandbox",
             "local terminal by default\nremote/container\noptional", "sandbox off by default\nhost exec can be full"),
            ("Approval /\nadmission", "extension-level gate\nnot proven default",
             "pattern-based approval\nsender auth is separate", "pairing + exec policy\nnot per-user auth"),
            ("Child / plugin\nboundary", "context/session split\ntrusted capabilities",
             "child inherits toolsets\nin-process plugins", "trusted in-process\nplugins\nsandbox optional")]
    for k, row in enumerate(rows):
        y = 165 + 108 * k
        for i, (x, w, value) in enumerate(zip(xs, ws, row)):
            panel(d, x, y, w, 98, value, "zone" if i == 0 else "opt", size=17 if i == 0 else 16)
    panel(d, 10, 505, 1160, 54, "Lifecycle isolation ≠ OS/container sandbox ≠ identity authorization", "risk",
          color=KINDS["risk"][2], size=20)
    save(d, "security")


def parallelism():
    d = Diagram(1040, 660)
    header(d, "TASK-LEVEL CONCURRENCY", "“Parallel” means two different things here",
           "Fan-out can improve throughput; it does not make one autoregressive response token-parallel.")
    d.zone(10, 100, 1020, 165, "ONE RESPONSE")
    tokens = [d.card(80 + 190 * k, 145, 120, 60, f"t{k + 1}", "", "model") for k in range(5)]
    for a, b in zip(tokens, tokens[1:]):
        right(d, a, b)
    d.text(20, 222, d.w - 40, 24, "autoregressive decoder path · sequential", size=16, color=TEXT, align="center")
    d.zone(10, 285, 1020, 315, "MANY TASKS")
    p = d.card(60, 340, 170, 220, "parent", "", "svc")
    for k, name in enumerate(["child A", "child B", "child C"]):
        c = d.card(360, 340 + 80 * k, 170, 60, name, "", "svc")
        level = (370 + 80 * k - 340) / 220
        d.edge(p, c, ex=1, ey=level, nx=0, ny=0.5)
    d._vertex("", f"shape=curlyBracket;html=1;rounded=1;flipH=1;size=0.5;strokeWidth=1.6;strokeColor={MUTED};",
              550, 340, 30, 220)
    d.text(595, 438, 180, 24, "collect / summarize", size=16, color=TEXT)
    panel(d, 790, 415, 220, 70, "task-level fan-out ≠\ndecoder-level parallelism", "risk", color=KINDS["risk"][2])
    legend(d, 210, 625, [("model", "Token of one response", 240), ("svc", "Agent task", 150), ("risk", "Caveat", 120),
                         ("arrow", "Order / dispatch", 180)])
    save(d, "parallelism")


if __name__ == "__main__":
    for figure in (overview, control_surface, prime, hermes, openclaw, state, security, parallelism):
        figure()
