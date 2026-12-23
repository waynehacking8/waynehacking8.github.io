"""The three flow figures in blog/poteto-seven-layers.md: skill routing, the judged panel, the loop.

Usage: python poteto_flows.py OUT_DIR
Writes fig_flow_{router,panel,loop}.drawio and .png (draw.io desktop CLI, see drawio.py).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from drawio import Diagram  # noqa: E402

out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
RIGHT = dict(ex=1, ey=0.5, nx=0, ny=0.5)
DOWN = dict(ex=0.5, ey=1, nx=0.5, ny=0)


def router():
    d = Diagram(1000, 320)
    top = [d.box(70 + 240 * i, 20, 180, 60, name, kind=kind) for i, (name, kind) in enumerate(
        (("Your prompt", "ext"), ("poteto-mode", "svc"), ("Read the Principles", "svc"), ("Match the task", "risk")))]
    for a, b in zip(top, top[1:]):
        d.edge(a, b, **RIGHT)
    done = d.box(400, 240, 200, 60, "Verify and report", kind="model")
    plays = (("Investigation", "read-only question"), ("Bug fix", "defect"), ("Feature", "new behavior"),
             ("Refactoring", "structure only"), ("Perf issue", "measured slowness"), ("figure-it-out", "large, or no match"))
    for i, (name, when) in enumerate(plays):
        b = d.box(10 + 166 * i, 130, 150, 66, name, job=when, small_job=True)
        d.edge(top[-1], b, **DOWN, points=[(880, 108), (85 + 166 * i, 108)])
        d.edge(b, done, **DOWN, points=[(85 + 166 * i, 218), (500, 218)])
    d.save(out / "fig_flow_router.drawio")


def panel():
    d = Diagram(1060, 250)
    x = [10, 160, 310, 460, 610, 760, 910]
    mid = [d.box(x[i], 90, 130, 70, name, kind=kind) for i, name, kind in (
        (0, "One task", "ext"), (1, "Configured panel", "svc"), (3, "Cross-judge", "risk"), (4, "Pick a base", "svc"),
        (5, "Graft the best parts", "svc"), (6, "Verify", "model"))]
    task, conf, judge, pick, graft, check = mid
    d.edge(task, conf, **RIGHT)
    for i, name in enumerate(("Candidate 1", "Candidate 2", "Candidate N")):
        c = d.box(x[2], 10 + 80 * i, 130, 70, name)
        d.edge(conf, c, **RIGHT)
        d.edge(c, judge, **RIGHT)
    for a, b in ((judge, pick), (pick, graft), (graft, check)):
        d.edge(a, b, **RIGHT)
    d.save(out / "fig_flow_panel.drawio")


def loop():
    d = Diagram(1000, 250)
    check = d.box(10, 90, 160, 70, "Check the finish condition", kind="risk")
    change = d.box(210, 90, 160, 70, "Make the smallest justified change")
    verify = d.box(410, 90, 160, 70, "Verify against the real artifact", kind="model")
    commit = d.box(670, 40, 130, 60, "Commit")
    discard = d.box(670, 150, 130, 60, "Discard", kind="ext")
    log = d.box(850, 90, 140, 70, "Log one decision row")
    d.edge(check, change, **RIGHT)
    d.edge(change, verify, **RIGHT)
    d.edge(verify, commit, "progress", ex=1, ey=0.5, nx=0, ny=0.5, points=[(610, 125), (610, 70)])
    d.edge(verify, discard, "no progress", ex=1, ey=0.5, nx=0, ny=0.5, points=[(610, 125), (610, 180)])
    d.edge(commit, log, ex=1, ey=0.5, nx=0.5, ny=0, points=[(920, 70)])
    d.edge(discard, log, ex=1, ey=0.5, nx=0.5, ny=1, points=[(920, 180)])
    d.edge(log, check, "next turn", ex=0.75, ey=0, nx=0.5, ny=0, points=[(955, 15), (90, 15)])
    d.save(out / "fig_flow_loop.drawio")


router()
panel()
loop()
