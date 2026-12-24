"""Every feature of the verify-site skill has its page and its script under one name, so check.sh runs all of them.
Run: python -m unittest discover -s tests
"""
import unittest
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent / ".claude/skills/verify-site"


class VerifySite(unittest.TestCase):
    def test_a_page_and_a_script_for_each_feature(self):
        pages = {p.stem for p in (SKILL / "features").glob("*.md")} - {"README"}
        scripts = {p.stem for p in (SKILL / "scripts").glob("*.mjs")}
        self.assertEqual(pages, scripts, "give features/NAME.md and scripts/NAME.mjs the same name")


if __name__ == "__main__":
    unittest.main()
