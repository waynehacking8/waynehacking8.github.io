"""Split long English paragraphs of a bilingual vault note, together with their 中譯 callouts.

A paragraph is split at the sentence boundary nearest its middle when its rendered text (link URLs
dropped) is longer than LIMIT characters; the 中譯 callout after it is split at the same sentence,
which works because the callouts hold one Chinese sentence per line. A paragraph whose callout line
count does not match its sentence count is left alone and reported.

Usage: python3 -I tools/posts/split_long_paragraphs.py NOTE.md [--write] [--limit N]
Run it dry first; hand-split what it skips; then check that no text changed and rerun the quote checks.
"""
import re
import sys

LIMIT = 520
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
SKIP = ("#", "|", "!", "*Figure", "```", "- ", ">")


def rendered_len(text):
    return len(LINK.sub(r"\1", text).replace("**", "").replace("*", "").replace("`", ""))


def sentences(text):
    """Split at '. ', '? ', '! ' (with closing quotes) outside brackets, before a capital, quote or markup."""
    out, depth, start, i = [], 0, 0, 0
    while i < len(text):
        c = text[i]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth = max(0, depth - 1)
        elif c in ".?!" and depth == 0:
            j = i + 1
            while j < len(text) and text[j] in "\"'”’*":
                j += 1
            if j < len(text) and text[j] == " ":
                k = j + 1
                if k < len(text) and (text[k].isupper() or text[k] in "\"“*`"):
                    prev = text[max(0, i - 4):i + 1]
                    if not re.search(r"(e\.g|i\.e|et al|vs|cf)\.$", prev):
                        out.append(text[start:j].strip())
                        start = k
                        i = k
                        continue
        i += 1
    out.append(text[start:].strip())
    out = [s for s in out if s]
    if len(out) > 1 and re.fullmatch(r"\*\*[^*]+\*\*", out[0]):
        out[:2] = [out[0] + " " + out[1]]  # a bold lead-in label belongs to the sentence after it
    return out


def is_label(line):
    return re.fullmatch(r"\*\*[^*]+\*\*", line.strip()) is not None


def main():
    path = sys.argv[1]
    write = "--write" in sys.argv
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else LIMIT
    lines = open(path, encoding="utf-8").read().split("\n")
    out, i, done, skipped = [], 0, 0, []
    stop = next((k for k, l in enumerate(lines) if l.startswith("## Citation")), len(lines))
    while i < len(lines):
        l = lines[i]
        callout = (i + 2 < len(lines) and lines[i + 1] == "" and lines[i + 2] == "> [!note] 中譯")
        if (i < stop and l and not l.startswith(SKIP) and not re.match(r"\d+\. ", l) and callout
                and rendered_len(l) > limit):
            j = i + 3
            while j < len(lines) and lines[j].startswith(">"):
                j += 1
            zh = [x[2:] if x.startswith("> ") else x[1:] for x in lines[i + 3:j]]
            sent = sentences(l)
            label = 1 if zh and is_label(zh[0]) else 0
            if len(zh) - label != len(sent) or len(sent) < 2:
                skipped.append((i + 1, len(sent), len(zh) - label, l[:70]))
                out.append(l)
                i += 1
                continue
            total = rendered_len(l)
            best, acc = None, 0
            for k in range(1, len(sent)):
                acc = rendered_len(" ".join(sent[:k]))
                if acc >= 150 and total - acc >= 150 and (best is None or abs(acc - total / 2) < abs(best[1] - total / 2)):
                    best = (k, acc)
            if best is None:
                skipped.append((i + 1, len(sent), len(zh) - label, "no balanced split: " + l[:50]))
                out.append(l)
                i += 1
                continue
            k = best[0]
            z1, z2 = zh[:k + label], zh[k + label:]
            out += [" ".join(sent[:k]), "", "> [!note] 中譯"] + ["> " + x for x in z1]
            out += ["", " ".join(sent[k:]), "", "> [!note] 中譯"] + ["> " + x for x in z2]
            done += 1
            i = j
            continue
        out.append(l)
        i += 1
    print(f"split {done}, skipped {len(skipped)}")
    for s in skipped:
        print("  skip line", s)
    if write:
        open(path, "w", encoding="utf-8").write("\n".join(out))


if __name__ == "__main__":
    main()
