"""Check that every quotation in a blog post appears word for word in its sources.

Usage: python3 tools/posts/check_quotes.py POST.md SOURCE [SOURCE ...] [--min 20]
SOURCE is a file or a directory (all .md and .txt files under it). Quotes are the text between
straight or curly double quotes on one line, paired in order, outside the front matter, <figure>
blocks and footnote definitions. Matching ignores case, whitespace and curly versus straight
apostrophes. Prints OK or MISS per quote; exit 1 if any quote of at least --min characters is
missing. A MISS can be your own label in quotes ("no dashes"): read each one, do not just rerun.
Run it before publishing a post that quotes people; CI cannot, because the sources are local.
"""
import argparse
import glob
import os
import re
import sys

QUOTE = re.compile(r'["“”]')


def norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def quotes(text: str):
    """Yield (line number, quote) pairs, pairing quote marks left to right within each line."""
    body = text.split("\n---\n", 1)[1] if text.startswith("---\n") else text
    offset = text[: len(text) - len(body)].count("\n")
    body = re.sub(r"<figure.*?</figure>", lambda m: "\n" * m.group(0).count("\n"), body, flags=re.S)
    for n, line in enumerate(body.split("\n"), offset + 1):
        if line.startswith("[^"):
            continue
        marks = [m.start() for m in QUOTE.finditer(line)]
        for a, b in zip(marks[0::2], marks[1::2]):
            yield n, line[a + 1 : b]


def load(sources) -> str:
    parts = []
    for s in sources:
        files = [s] if os.path.isfile(s) else glob.glob(os.path.join(s, "**", "*.md"), recursive=True) + glob.glob(os.path.join(s, "**", "*.txt"), recursive=True)
        for f in files:
            with open(f, encoding="utf-8", errors="ignore") as fh:
                parts.append(fh.read())
    return norm("\n".join(parts))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("post")
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--min", type=int, default=20)
    a = ap.parse_args()
    src = load(a.sources)
    with open(a.post, encoding="utf-8") as fh:
        found = list(quotes(fh.read()))
    miss = 0
    for n, q in found:
        ok = norm(q).rstrip(".,") in src
        if not ok and len(q) >= a.min:
            miss += 1
        print(f"{'OK  ' if ok else 'MISS'} {a.post}:{n}: {q[:100]}")
    return 1 if miss else 0


if __name__ == "__main__":
    sys.exit(main())
