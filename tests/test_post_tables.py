"""Every HTML table in a post has as many header cells as <col> widths.

On 2026-12-15 the English-only step dropped the Chinese-only explanation column of two tables in
the poteto post: the <colgroup> kept three widths, the header and rows kept two, and the build
stayed green. A mismatch means a column went missing: give the column English in the vault note.
Run: python -m unittest discover -s tests
"""
import glob
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class PostTables(unittest.TestCase):
    def test_header_matches_colgroup(self):
        bad = []
        for p in sorted(glob.glob(os.path.join(ROOT, "docs/blog/*.md"))):
            with open(p, encoding="utf-8") as fh:
                text = fh.read()
            for m in re.finditer(r"<table.*?</table>", text, re.S):
                table = m.group(0)
                cols = len(re.findall(r"<col\b", table))
                head = re.search(r"<thead>.*?</thead>", table, re.S)
                ths = len(re.findall(r"<th\b", head.group(0))) if head else 0
                if cols and head and cols != ths:
                    line = text[:m.start()].count("\n") + 1
                    bad.append(f"{os.path.basename(p)}:{line} has {cols} <col> and {ths} <th>")
        self.assertEqual(bad, [], "a column went missing:\n" + "\n".join(bad))


if __name__ == "__main__":
    unittest.main()
