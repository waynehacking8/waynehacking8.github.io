"""The drawings in docs/assets/blog are what tools/figs draws now, and each is shown by a post.
Run: python -m unittest discover -s tests
"""
import glob
import importlib
import os
import pathlib
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "figs"))
import paperfig  # noqa: E402

ASSETS = pathlib.Path(ROOT, "docs/assets/blog")
FOLDERS = {"agent_runtime": "agent-runtime/fig_", "agentic_kv": "agentic-kv/fig_", "fde": "fde/fig_", "mflashkv": "mflashkv/fig_", "deepseek_3fs": "", "trtllm": "", "vault_posts": "", "vllm_b12x": "vllm-b12x/fig_"}
FIX = "run python3 tools/figs/NAME.py and look at the figure"


class Films(unittest.TestCase):
    def test_every_film_is_set_in_the_fonts_of_the_site(self):
        for film in pathlib.Path(ROOT, "docs/assets/films").glob("*.html"):
            self.assertIn('data-fonts="site"', film.read_text(encoding="utf-8")[:200], film.name + ": build it with `site` (wiki/film.md)")


class Figures(unittest.TestCase):
    def test_committed_drawings_are_what_the_generators_draw(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(paperfig, "ASSETS", pathlib.Path(tmp)):
            for module, prefix in FOLDERS.items():
                for name, draw in importlib.import_module(module).FIGURES.items():
                    paperfig.save(prefix + name, draw)
            drawn = {str(p.relative_to(tmp)): p.read_text(encoding="utf-8") for p in pathlib.Path(tmp).rglob("*.svg")}
        there = {str(p.relative_to(ASSETS)): p.read_text(encoding="utf-8") for p in ASSETS.glob("*/fig_*.svg")}
        self.assertEqual(sorted(drawn), sorted(there), FIX)
        self.assertEqual([f for f in drawn if drawn[f] != there[f]], [], FIX)

    def test_posts_name_drawings_that_exist_and_no_picture_of_one(self):
        named = set()
        for post in glob.glob(os.path.join(ROOT, "docs/blog/**/*.md"), recursive=True):
            with open(post, encoding="utf-8") as fh:
                named |= set(re.findall(r"/assets/blog/([^\"\s)]*/fig_[^\"\s)]*)", fh.read()))
        there = {str(p.relative_to(ASSETS)) for p in ASSETS.glob("*/fig_*.svg") if not p.name.endswith(".phone.svg")}
        self.assertEqual(sorted(named), sorted(there))


if __name__ == "__main__":
    unittest.main()
