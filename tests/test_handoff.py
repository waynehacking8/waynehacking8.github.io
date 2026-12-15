"""docs/HANDOFF.md must fit the SessionStart hook, which injects only its first 9,500 characters.
Move finished entries to docs/HISTORY.md when this fails. Run: python -m unittest discover -s tests
"""
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIMIT = 9500


class Handoff(unittest.TestCase):
    def test_fits_the_session_start_hook(self):
        with open(os.path.join(ROOT, "docs/HANDOFF.md"), encoding="utf-8") as fh:
            size = len(fh.read())
        self.assertLess(size, LIMIT, f"docs/HANDOFF.md is {size} characters; move finished entries to docs/HISTORY.md")


if __name__ == "__main__":
    unittest.main()
