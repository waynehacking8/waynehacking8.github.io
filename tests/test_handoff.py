"""docs/HANDOFF.md must fit the SessionStart hook. The hook injects 9,500 characters, about 200 of them
its own prefix with the file path, so the file gets 9,000. It holds open work
only: what is finished leaves it, and what stays true goes to wiki/. Run: python -m unittest discover -s tests
"""
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIMIT = 9000


class Handoff(unittest.TestCase):
    def test_fits_the_session_start_hook(self):
        with open(os.path.join(ROOT, "docs/HANDOFF.md"), encoding="utf-8") as fh:
            size = len(fh.read())
        self.assertLess(size, LIMIT, f"docs/HANDOFF.md is {size} characters; take out what is finished, git keeps it")


if __name__ == "__main__":
    unittest.main()
