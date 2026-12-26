"""The wiki covers the whole repo: every file has a page, every page and check is found, nothing it names is gone.
Run: python -m unittest discover -s tests
"""
import re
import subprocess
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WIKI = ROOT / "wiki"
SKILL = ".claude/skills/verify-site"
# Left out of deploy.yml on purpose, wiki/upkeep.md says why.
ELSEWHERE = {("chromium", "peaks"), ("webkit", "peaks"), ("webkit", "readability"), ("webkit", "speed")}
FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def front(path):
    found = FRONT.match(path.read_text(encoding="utf-8"))
    return yaml.safe_load(found[1]) if found else {}


def fits(path, pattern):
    """`*` stays inside one folder, so a new folder needs its own line on a page; `**` is a whole tree."""
    parts = {"**": ".*", "*": "[^/]*"}
    return bool(re.fullmatch("".join(parts.get(p) or re.escape(p) for p in re.split(r"(\*+)", pattern)), path))


def git_files():
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [f for f in out.splitlines() if (ROOT / f).is_file()]


class Wiki(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = git_files()
        cls.pages = {p.name: front(p) for p in WIKI.glob("*.md") if p.name != "README.md"}

    def test_every_file_has_a_page(self):
        covers = [g for page in self.pages.values() for g in [*page["covers"], *page["checks"]]]
        self.assertEqual([f for f in self.files if not any(fits(f, g) for g in covers)], [],
                         "no page of wiki/ covers these: add them to the page they belong to, or write one")

    def test_what_a_page_covers_is_there(self):
        gone = [f"{name}: {g}" for name, page in self.pages.items() for g in page["covers"] if not any(fits(f, g) for f in self.files)]
        self.assertEqual(gone, [], "these pages cover files that are gone")

    def test_every_check_is_on_a_page(self):
        named = {c for page in self.pages.values() for c in page["checks"]}
        checks = {f for f in self.files for g in ("tests/test_*.py", f"{SKILL}/scripts/*.mjs", f"{SKILL}/scripts/*.py") if fits(f, g)}
        self.assertEqual(named, checks, "the checks on the pages and those in the repo differ")

    def test_every_browser_check_runs_before_a_deploy(self):
        jobs = yaml.safe_load((ROOT / ".github/workflows/deploy.yml").read_text(encoding="utf-8"))["jobs"]
        runs = {(m["browser"], f) for m in jobs["check"]["strategy"]["matrix"]["include"] for f in m["features"].split()}
        there = {Path(f).stem for f in self.files if fits(f, f"{SKILL}/scripts/*.mjs")}
        want = {(b, f) for b in ("chromium", "webkit") for f in there} - ELSEWHERE | {("chromium", "outside")}
        self.assertEqual(runs, want, "the matrix in deploy.yml and the checks in the repo differ")
        for browser in {m["browser"] for m in jobs["check"]["strategy"]["matrix"]["include"]}:
            shares = [m["only"] for m in jobs["check"]["strategy"]["matrix"]["include"] if m["browser"] == browser and "only" in m]
            self.assertEqual(shares, [f"{i + 1}/{len(shares)}" for i in range(len(shares))], "a share of the pictures is never checked")

    def test_the_index_lists_every_page(self):
        listed = re.findall(r"^- \[[^\]]+\]\(([^)]+)\): \S", (WIKI / "README.md").read_text(encoding="utf-8"), re.M)
        self.assertEqual(sorted(listed), sorted(self.pages), "wiki/README.md has one line with a summary for each page")

    def test_links_and_paths_are_alive(self):
        dead = []
        for page in [*WIKI.glob("*.md"), ROOT / "CLAUDE.md", ROOT / "README.md", ROOT / "docs/HANDOFF.md", ROOT / SKILL / "SKILL.md"]:
            text = FRONT.sub("", page.read_text(encoding="utf-8"))
            for link in re.findall(r"\]\((?!https?:|/|#)([^)#]+)", text):
                if not (page.parent / link).exists():
                    dead.append(f"{page.relative_to(ROOT)}: {link}")
            for path in re.findall(r"`((?:docs|tools|hooks|tests|overrides|wiki|cv|\.claude|\.github)/[\w./*-]+)", text):
                if not any(fits(f, path) or f.startswith(path.rstrip("/") + "/") for f in self.files) and not re.search(r"[A-Z]{4}", path.rsplit("/", 1)[-1].split(".")[0]):
                    dead.append(f"{page.relative_to(ROOT)}: {path}")
        self.assertEqual(dead, [])

    def test_every_tool_is_explained(self):
        text = "\n".join(p.read_text(encoding="utf-8") for p in WIKI.glob("*.md"))
        self.assertEqual([f for f in self.files if f.startswith("tools/") and f.rsplit("/", 1)[-1] not in text], [], "no page of wiki/ names these")

    def test_every_post_has_an_opening_picture_and_its_check(self):
        posts = [p for p in (ROOT / "docs/blog").rglob("*.md") if p != ROOT / "docs/blog/index.md"]
        heroes = {p.relative_to(ROOT / "docs/blog").with_suffix("").as_posix(): front(p).get("hero") for p in posts}
        self.assertEqual([p for p, hero in heroes.items() if not hero], [], "these posts have no hero in the front matter")
        films = {Path(f).stem for f in self.files if fits(f, "docs/assets/films/*.html")}
        tries = (ROOT / SKILL / "scripts/tries.mjs").read_text(encoding="utf-8")
        tried = {hero for p, hero in heroes.items() if f'{{ post: "{p}", hero: "{hero}"' in tries}
        for script, own in (("scenes", {p for p, hero in heroes.items() if hero not in films | tried | {"climb"}}), ("film", {p for p, hero in heroes.items() if hero in films})):
            checked = set(re.findall(r'\{ post: "([^"]+)"', (ROOT / SKILL / f"scripts/{script}.mjs").read_text(encoding="utf-8")))
            self.assertEqual(own, checked, f"the list of posts in {script}.mjs and the posts differ")
        inner = {(p.relative_to(ROOT / "docs/blog").with_suffix("").as_posix(), name) for p in posts for name in re.findall(r"<!-- scene: ([\w-]+) -->", p.read_text(encoding="utf-8"))}
        rows = set(re.findall(r'\{ post: "([^"]+)", scene: "([^"]+)"', (ROOT / SKILL / "scripts/scenes.mjs").read_text(encoding="utf-8") + tries))
        self.assertEqual(inner, rows, "the pictures inside the posts and their rows in scenes.mjs and tries.mjs differ")
        partials = {Path(f).stem for f in self.files if fits(f, "overrides/partials/scenes/*.html")}
        self.assertEqual(partials, (set(heroes.values()) - {"climb"}) | {name for _, name in inner}, "the pictures in overrides/partials/scenes/ and those the posts name differ")


if __name__ == "__main__":
    unittest.main()
