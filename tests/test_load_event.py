"""One file that hangs, or a browser with a fault, withholds the load event. What comes after the page waits for
window.pbStyles (hooks/styles.py), which also comes without it; only that promise listens for the event itself.
"""
import glob
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WAITS = re.compile(r"""(?<![\w.])(?:window\.)?(?:addEventListener\(\s*["']load["']|onload\s*=)|readyState\s*===?\s*["']complete""")


class LoadEvent(unittest.TestCase):
    def test_nothing_waits_for_the_load_event_alone(self):
        files = glob.glob(os.path.join(ROOT, "docs/javascripts/*.js")) + glob.glob(os.path.join(ROOT, "overrides/**/*.html"), recursive=True)
        self.assertTrue(files)
        bad = []
        for path in files:
            with open(path, encoding="utf-8") as fh:
                if WAITS.search(fh.read()):
                    bad.append(os.path.relpath(path, ROOT))
        self.assertEqual(bad, [])
