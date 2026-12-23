"""Sizes in extra.css are in rem, not px, so the whole site grows with Material's root size
(20px, then 22px from 1600px and 24px from 2000px wide) instead of staying at its laptop size
on a large screen (Wayne, 2026-12-17: 「我希望整個網站不要有太多寫死的東西」).

px stays only where a whole device pixel matters: borders, outlines, shadows, filters,
transforms and underline offsets, plus pill radii (999px) and caps of 1000px or more.
To convert a px value: divide by 20 (13px is 0.65rem). Run: python -m unittest discover -s tests
"""
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSS = os.path.join(ROOT, "docs", "stylesheets", "extra.css")
PX_OK = re.compile(r"^(border(?!-radius)[a-z-]*|outline[a-z-]*|box-shadow|text-shadow|filter|"
                   r"-?webkit-backdrop-filter|backdrop-filter|transform|translate|--pb-shadow[a-z-]*|"
                   r"text-decoration[a-z-]*|text-underline-offset)$")
DECL = re.compile(r"(?<=[{;\s])(-{0,2}[a-z][a-z0-9-]*)\s*:\s*([^;{}]*?)(?=\s*(?:;|\}))")
PX = re.compile(r"(?<![\w.#-])-?(\d+(?:\.\d+)?)px\b")


class CssUnits(unittest.TestCase):
    def test_sizes_are_rem(self):
        with open(CSS, encoding="utf-8") as fh:
            src = re.sub(r"/\*.*?\*/", lambda m: " " * len(m.group(0)), fh.read(), flags=re.S)
        bad = []
        for m in DECL.finditer(src):
            prop, val = m.group(1), m.group(2)
            if PX_OK.match(prop):
                continue
            if any(float(n) < 999 for n in PX.findall(val)):
                line = src.count("\n", 0, m.start()) + 1
                bad.append(f"extra.css:{line}: {prop}: {val.strip()}")
        self.assertEqual(bad, [], "use rem (px / 20) for these:\n" + "\n".join(bad))


    def test_comments_are_closed(self):
        """A comment that lost its opening or its end silently switches off the rule after it."""
        with open(CSS, encoding="utf-8") as fh:
            src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), fh.read(), flags=re.S)
        bad = [src.count("\n", 0, m.start()) + 1 for m in re.finditer(r"/\*|\*/", src)]
        self.assertEqual(bad, [], "extra.css: half a comment on these lines")


if __name__ == "__main__":
    unittest.main()
