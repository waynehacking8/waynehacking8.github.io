"""Every file under docs/assets is used: some tracked text file names it. An asset nothing names
is stale and gets deleted (Wayne, 2026-12-15: 「過時的就該刪掉」). fig_x.phone.svg is used when
fig_x.svg is: hooks/figures.py puts both into the page. A page names its mountain
drawing by side (`peak: north-day`), and overrides/partials/peak.html makes the two file names of it;
peaks.js adds the maps yushan-SIDE.depth.webp and yushan-SIDE.behind.webp to each drawing in use.

EXTERNAL lists files that only pages outside this repo use. Run: python -m unittest discover -s tests
"""
import os
import re
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT = (".md", ".html", ".css", ".js", ".mjs", ".yml", ".yaml", ".txt", ".py", ".sh", ".tex", ".json", ".xml", ".toml")
EXTERNAL = {
    # The is-a.dev registration PRs (is-a-dev/register #44117 and #60000) show these screenshots.
    "docs/assets/previews/portfolio-preview.png",
    "docs/assets/previews/pr-wall-preview.png",
}


class Assets(unittest.TestCase):
    def test_every_asset_is_named_somewhere(self):
        files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
        corpus = []
        for f in files:
            if f.endswith(TEXT) and f != "docs/HISTORY.md" and os.path.isfile(os.path.join(ROOT, f)):
                with open(os.path.join(ROOT, f), encoding="utf-8", errors="ignore") as fh:
                    corpus.append(fh.read())
        corpus = "\n".join(corpus)
        for side in re.findall(r'^peak: (\S+)$|set peak, peak_from = "([^"]+)"', corpus, re.M):
            corpus += "\nyushan-{0}.webp yushan-{0}.phone.webp".format("".join(side))
        for side in set(re.findall(r"yushan-([a-z]+(?:-day)?)\.webp", corpus)):
            corpus += "\nyushan-{0}.behind.webp yushan-{1}.depth.webp".format(side, side.removesuffix("-day"))
        stale = [f for f in files if f.startswith("docs/assets/") and not f.endswith(TEXT) and os.path.isfile(os.path.join(ROOT, f))
                 and f not in EXTERNAL and os.path.basename(f).replace(".phone.svg", ".svg") not in corpus]
        self.assertEqual(stale, [], "unused, delete them:\n" + "\n".join(stale))


if __name__ == "__main__":
    unittest.main()
