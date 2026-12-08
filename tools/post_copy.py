"""Copy rules for blog posts, as code (run by tests/test_post_copy.py in CI).

Rules (docs/HANDOFF.md, Traps): posts are English only (2026-11-16), no dash punctuation and no
emoji in anything published, never name the workstation GPU model (say "Blackwell workstation"),
and no material from the private CS329Z course wiki.
Usage: python3 tools/post_copy.py [file.md ...]   (default: docs/blog/*.md); exit 1 on a finding.
"""
import glob
import re
import sys

RULES = [
    ("dash punctuation", re.compile(r"[–—]")),
    ("emoji", re.compile(r"[\U0001F300-\U0001FAFF☀-➿⭐⭕]")),
    ("Chinese text (posts are English only)", re.compile(r"[㐀-䶿一-鿿　-〿！-～]")),
    ("workstation GPU model (say Blackwell workstation)", re.compile(r"sm_?12\d\b|\bsm12x\b|pro ?6000|max-q|96 ?gb", re.I)),
    ("private CS329Z wiki", re.compile(r"cs329z-learning-notes|bohr109", re.I)),
]


def findings(text: str):
    """Yield (line number, rule, matched text) for every rule broken in text."""
    for n, line in enumerate(text.splitlines(), 1):
        for name, pat in RULES:
            m = pat.search(line)
            if m:
                yield n, name, m.group(0)


def main(paths) -> int:
    bad = 0
    for p in paths or sorted(glob.glob("docs/blog/*.md")):
        with open(p, encoding="utf-8") as fh:
            for n, name, hit in findings(fh.read()):
                print(f"{p}:{n}: {name}: {hit!r}")
                bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
