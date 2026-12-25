"""An IntersectionObserver may hand over several entries for one element at once, oldest first, when the page is
busy. A callback that takes only the first, `([seen]) => ...`, is left with an old state until the next scroll.
"""
import glob
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Observers(unittest.TestCase):
    def test_no_callback_takes_only_the_first_entry(self):
        files = glob.glob(os.path.join(ROOT, "docs/javascripts/*.js")) + glob.glob(os.path.join(ROOT, "tools/figs/toys/src/*.js"))
        self.assertTrue(files)
        bad = []
        for path in files:
            with open(path, encoding="utf-8") as fh:
                if re.search(r"IntersectionObserver\(\s*\(\[", fh.read()):
                    bad.append(os.path.relpath(path, ROOT))
        self.assertEqual(bad, [])
