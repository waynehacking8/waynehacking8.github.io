"""Every table in a post has as many cells in each row as in its header, and a header in words.

A script that edits table cells can drop a column, and so can the English-only step when a column holds only
Chinese. The build stays green in both cases. A missing English column gets its text in the vault note.
Run: python -m unittest discover -s tests
"""
import glob
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = re.compile(r"\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")  # the line of dashes under the header


def posts():
    for p in sorted(glob.glob(os.path.join(ROOT, "docs/blog/**/*.md"), recursive=True)):
        with open(p, encoding="utf-8") as fh:
            yield os.path.basename(p), fh.read()


def cells(row):
    row = re.sub(r"(`+).*?\1", "code", row.strip()).removeprefix("|")
    row = re.sub(r"(?<!\\)\|$", "", row)
    return len(re.split(r"(?<!\\)\|", row))


class PostTables(unittest.TestCase):
    def test_html_header_matches_colgroup(self):
        bad = []
        for name, text in posts():
            for m in re.finditer(r"<table.*?</table>", text, re.S):
                table = m.group(0)
                cols = len(re.findall(r"<col\b", table))
                head = re.search(r"<thead>.*?</thead>", table, re.S)
                ths = len(re.findall(r"<th\b", head.group(0))) if head else 0
                if cols and head and cols != ths:
                    bad.append(f"{name}:{text[:m.start()].count(chr(10)) + 1} has {cols} <col> and {ths} <th>")
        self.assertEqual(bad, [], "a column went missing:\n" + "\n".join(bad))

    def test_headers_are_words(self):
        """On a phone the header is copied into each cell as plain text, where a formula shows its source."""
        bad = []
        for name, text in posts():
            lines = text.splitlines()
            heads = [(n, above) for n, (above, rule) in enumerate(zip(lines, lines[1:]), 1) if "|" in above and "|" in rule and RULE.match(rule)]
            heads += [(text[:m.start()].count("\n") + 1, m.group(0)) for m in re.finditer(r"<th\b.*?</th>", text, re.S)]
            bad += [f"{name}:{n} {head}" for n, head in heads if re.search(r"\\\(|\$[^$]+\$", head)]
        self.assertEqual(bad, [], "write these headers in words:\n" + "\n".join(bad))

    def test_markdown_rows_match_their_header(self):
        bad = []
        for name, text in posts():
            fence, want, above = False, 0, ""
            for n, line in enumerate(text.splitlines(), 1):
                if re.match(r"\s*(```|~~~)", line):
                    fence = not fence
                if fence or "|" not in line:
                    want = 0
                elif want:
                    if cells(line) != want:
                        bad.append(f"{name}:{n} has {cells(line)} cells, the header {want}")
                elif RULE.match(line) and "|" in above:
                    want = cells(above)
                    if cells(line) != want:
                        bad.append(f"{name}:{n} has {cells(line)} columns, the header {want}")
                above = line
        self.assertEqual(bad, [], "a cell went missing:\n" + "\n".join(bad))


if __name__ == "__main__":
    unittest.main()
