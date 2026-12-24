"""hooks/versions.py: every link to our own scripts and stylesheets carries the hash of the file, and a change
in a script that another one imports changes both. Run: python -m unittest discover -s tests
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "hooks"))
from versions import on_post_build  # noqa: E402


class Versions(unittest.TestCase):
    def build(self, inner):
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp)
            for name, text in {
                "javascripts/inner.js": inner,
                "javascripts/outer.js": 'import("/javascripts/inner.js")',
                "stylesheets/extra.css": "a{}",
                "blog/index.html": '<link href="../stylesheets/extra.css"><script src="../javascripts/outer.js"></script>'
                                   '<i data-x="/javascripts/inner.js"></i><script src="../assets/javascripts/bundle.js"></script>',
            }.items():
                (site / name).parent.mkdir(exist_ok=True)
                (site / name).write_text(text)
            on_post_build({"site_dir": tmp})
            return (site / "blog/index.html").read_text(), (site / "javascripts/outer.js").read_text()

    def test_links_follow_the_content(self):
        (page, outer), (page2, outer2) = self.build("1"), self.build("2")
        self.assertEqual(page.count("?v="), 3)
        self.assertIn('"../assets/javascripts/bundle.js"', page)
        self.assertNotEqual(outer, outer2)
        for i in (1, 2):
            self.assertNotEqual(page.split("?v=")[i + 1][:10], page2.split("?v=")[i + 1][:10])
        self.assertEqual(page.split("?v=")[1][:10], page2.split("?v=")[1][:10])
        self.assertEqual((page, outer), self.build("1"))

    def test_no_version_by_hand(self):
        hand = [str(p.relative_to(ROOT)) for d in ("docs/javascripts", "overrides", ".") for p in (ROOT / d).glob("*.yml" if d == "." else "**/*")
                if p.is_file() and p.suffix in (".js", ".html", ".yml") and any(f"{e}?v=" in p.read_text(encoding="utf-8") for e in (".js", ".css"))]
        self.assertEqual(hand, [], "hooks/versions.py writes ?v=, take it out of " + ", ".join(hand))


if __name__ == "__main__":
    unittest.main()
