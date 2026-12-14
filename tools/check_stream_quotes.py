"""Check every quoted English string in a note's stream-linked sentences against two transcripts.

Usage: python3 -I check_stream_quotes.py NOTE.md FIRST_PASS.txt SECOND_PASS.md VIDEO_ID
For each line that links to youtube.com/watch?v=VIDEO_ID, every "double quoted" English string
(straight or curly quotes, 3+ words) is normalized (case, punctuation, fillers like "uh"/"um",
repeated words) and searched in both transcripts. Square-bracketed words in a quote are treated
as editorial and skipped. Prints FIRST/SECOND hit flags per quote.
"""
import re
import sys

FILL = {"uh", "um"}


def norm(s):
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    words = [w for w in s.split() if w not in FILL]
    out = []
    for w in words:
        if not out or out[-1] != w:
            out.append(w)
    return " ".join(out)


def load_first(path):
    return norm(" ".join(re.sub(r"^\[[\d:]+\]\s*", "", ln) for ln in open(path, encoding="utf-8")))


def load_second(path):
    keep = []
    grab = False
    for ln in open(path, encoding="utf-8"):
        if ln.startswith("second pass"):
            grab = True
            continue
        if ln.startswith("## "):
            grab = False
        if grab:
            keep.append(ln)
    return norm(" ".join(keep))


QUOTE = re.compile(r"[\"“]([^\"”]{8,}?)[\"”]")


def main(note, first, second, vid):
    a, b = load_first(first), load_second(second)
    for n, line in enumerate(open(note, encoding="utf-8"), 1):
        if f"watch?v={vid}" not in line or line.startswith(">"):
            continue
        for q in QUOTE.findall(line):
            if len(q.split()) < 3 or re.search(r"[一-鿿]", q):
                continue
            k = norm(q)
            print(f"{n}: first={'Y' if k in a else 'N'} second={'Y' if k in b else 'N'} | {q[:90]}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
