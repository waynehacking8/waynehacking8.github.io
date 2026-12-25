"""Every file under docs/assets is used: some tracked text file names it, and a page about the repo in wiki/
does not count. An asset nothing names is stale: delete it. fig_x.phone.svg is used when
fig_x.svg is: hooks/figures.py puts both into the page. A page names its mountain
drawing by side (`peak: north-day`), and overrides/partials/peak.html makes the two file names of it.

EXTERNAL lists files that only pages outside this repo use. A blog picture is never mostly pure black: that is
a transparent drawing whose ground was lost in a conversion, so its dark lines cannot be seen. Run: python -m unittest discover -s tests
"""
import os
import re
import subprocess
import unittest
from pathlib import Path

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT = (".md", ".html", ".css", ".js", ".mjs", ".yml", ".yaml", ".txt", ".py", ".sh", ".tex", ".json", ".xml", ".toml")
EXTERNAL = {
    # The is-a.dev registration PRs (is-a-dev/register #44117 and #60000) show these screenshots.
    "docs/assets/previews/portfolio-preview.png",
    "docs/assets/previews/pr-wall-preview.png",
}


class Assets(unittest.TestCase):
    def test_every_script_and_stylesheet_is_loaded(self):
        def files(*patterns):
            return {f.name: f.read_text(encoding="utf-8") for p in patterns for f in Path(ROOT).glob(p) if f.is_file()}
        ours = files("docs/javascripts/*", "docs/stylesheets/*")
        pages = files("mkdocs.yml", "overrides/**/*") | ours
        stale = [f for f in ours if not any(f in text for name, text in pages.items() if name != f)]
        self.assertEqual(stale, [], "no page loads these")

    def test_every_asset_is_named_somewhere(self):
        files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
        corpus = []
        for f in files:
            if f.endswith(TEXT) and not f.startswith("wiki/") and os.path.isfile(os.path.join(ROOT, f)):
                with open(os.path.join(ROOT, f), encoding="utf-8", errors="ignore") as fh:
                    corpus.append(fh.read())
        corpus = "\n".join(corpus)
        for side in re.findall(r'^peak: (\S+)$|set peak, peak_from = "([^"]+)"', corpus, re.M):
            corpus += "\nyushan-{0}.webp yushan-{0}.phone.webp".format("".join(side))
        stale = [f for f in files if f.startswith("docs/assets/") and not f.endswith(TEXT) and os.path.isfile(os.path.join(ROOT, f))
                 and f not in EXTERNAL and os.path.basename(f).replace(".phone.svg", ".svg") not in corpus]
        self.assertEqual(stale, [], "unused, delete them:\n" + "\n".join(stale))

    def test_no_blog_picture_lost_its_ground(self):
        def black(path):
            with Image.open(path) as im:
                counts = im.convert("L").resize((200, 200), Image.NEAREST).histogram()
            return counts[0] / sum(counts)
        pictures = [p for p in Path(ROOT, "docs/assets/blog").rglob("*") if p.suffix in (".png", ".webp", ".jpg")]
        self.assertEqual([str(p) for p in pictures if black(p) > 0.3], [], "put the source on the paper colour first")


if __name__ == "__main__":
    unittest.main()
