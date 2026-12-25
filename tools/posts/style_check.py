"""Check a post's prose against the site's writing rules (AGENTS.md, STE-flavored mode).

Usage: python3 tools/posts/style_check.py POST.md [--max-words 25] [--strict]

Errors (exit 1): semicolons in prose, contrast templates ("X, not Y"), stock emphasis or
conclusions, and filler verbs that AGENTS.md bans. Warnings (exit 0, or 1 with --strict):
sentences longer than --max-words, question marks outside an Exercises section,
paragraphs of more than six sentences, and formulas: one stays only where the field itself
writes it that way, any other relation is a sentence with its numbers. Quoted source words, code, math, links, figures,
tables, headings and everything from "## Citation" on are skipped.

The Chinese bans from AGENTS.md are checked too, so a vault note's 中譯 can be run through it
(python3 tools/posts/style_check.py NOTE.md). Quotations in 「...」 are skipped like English ones, and the
English length rules mean little for Chinese lines (AGENTS.md: no word-count rules for Chinese).

Read each hit before changing the text: the contrast rule also matches a plain list such as
"fixed, partially fixed, not fixed", and a long sentence is fine when a derivation needs it.
"""
import argparse
import html
import re
import sys

BANNED = [
    (r"\bdelve", "filler verb"),
    (r"\bfoster", "filler verb"),
    (r"\bleverag", "filler verb"),
    (r"\bgenuine(ly)?\b", "filler word"),
    (r"\bit'?s worth noting\b", "stock emphasis"),
    (r"\bimportantly\b", "stock emphasis"),
    (r"\bin short\b", "stock conclusion"),
    (r"\bbottom line\b", "stock conclusion"),
    (r"\bthe simplest mental model\b", "stock conclusion"),
    (r"值得注意的是|更重要的是|真正的關鍵是|真正的難點是", "stock emphasis (Chinese)"),
    (r"一句話總結|總而言之|簡單來說", "stock conclusion (Chinese)"),
    (r"問題來了", "rhetorical question template (Chinese)"),
]
CONTRAST = [
    # Lowercase "not" only: a Title Case name such as "Test Behavior, Not Implementation" is a name.
    (r",\s+(?-i:not)\s+(a|an|the|just|only|\w+ing|\w+)\b", "contrast template (X, not Y)"),
    (r"\bisn'?t about\b[^.]*\bit'?s about\b", "contrast template (not about X, about Y)"),
    (r"\bnot\s+\w+\s*[.,]\s*(it'?s|but)\s", "contrast template (not X. It's Y)"),
    (r"不是[^，。；\n]{1,30}[，,]\s*而是", "contrast template (不是X，而是Y)"),
    (r"是[^，。；\n]{1,30}[，,]\s*不是", "contrast template (是X，不是Y)"),
    (r"而不是|不等於", "contrast template (X而不是Y, X 不等於 Y)"),
]


def blank(m):
    """Replace a match with spaces, keeping newlines so line numbers stay right."""
    return re.sub(r"[^\n]", " ", m.group(0))


def prose(text):
    """Return the text with everything that is not the author's prose blanked out."""
    if text.startswith("---"):
        end = text.index("\n---", 3)
        text = re.sub(r"[^\n]", " ", text[:end + 4]) + text[end + 4:]
    cut = re.search(r"^## (Citation|References)\b", text, re.M)
    if cut:
        text = text[:cut.start()]
    for pat in (r"```.*?```", r"<figure.*?</figure>", r"<table.*?</table>", r"\$\$.*?\$\$"):
        text = re.sub(pat, blank, text, flags=re.S)
    text = re.sub(r"\\\(.*?\\\)", "X", text)
    text = re.sub(r"`[^`\n]*`", "X", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"<[^>\n]+>", "", text)
    text = html.unescape(text)
    text = re.sub(r'"([^"\n]*)"', quoted, text)
    text = re.sub(r"“([^”\n]*)”", quoted, text)
    text = re.sub(r"\u300c([^\u300d\n]*)\u300d", quoted, text)
    return text


def quoted(m):
    """A quotation is the source's words: keep only its closing punctuation."""
    return "Q" + (m.group(1)[-1] if m.group(1)[-1:] in ".!?" else "")


def paragraphs(text):
    """Yield (first line number, paragraph text, in_exercises) for prose paragraphs."""
    section = ""
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            section = ln.lstrip("#").strip()
            i += 1
            continue
        if not ln.strip() or ln.lstrip().startswith("|"):
            i += 1
            continue
        start = i
        while i < len(lines) and lines[i].strip() and not lines[i].startswith("#") and not lines[i].lstrip().startswith("|"):
            i += 1
        block = lines[start:i]
        items, cur, cur_line = [], [], start + 1
        for n, b in enumerate(block):
            s = re.sub(r'^\s*(!!!|\?\?\?)\s+\w+\s*', "", b).strip()
            if re.match(r"(\d+\.|[-*])\s", s) and cur:
                items.append((cur_line, " ".join(cur)))
                cur, cur_line = [], start + n + 1
            cur.append(re.sub(r"^(\d+\.|[-*])\s+", "", s))
        if cur:
            items.append((cur_line, " ".join(cur)))
        for line_no, para in items:
            yield line_no, para, section.lower().startswith("exercise")


ABBREV = ("e.g.", "i.e.", "et al.", "vs.", "cf.", "approx.", "Fig.", "No.")


def sentences(para):
    """Split at . ! ? followed by a space, except after a common abbreviation."""
    out, cur = [], ""
    for piece in re.split(r"(?<=[.!?])\s+", para):
        cur = f"{cur} {piece}" if cur else piece
        if not cur.endswith(ABBREV):
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return [s for s in out if s.strip()]


FORMULA = re.compile(r"\$\$.+?\$\$|\\\(.+?\\\)|\\\[.+?\\\]|`[A-Za-z]\w{0,2} = [^`\n]*[/*×·+][^`\n]*`", re.S)


def formulas(text):
    """Yield (line, formula) for math and for one-letter equations set as code; fenced code is skipped."""
    text = re.sub(r"```.*?```", blank, text, flags=re.S)
    for m in FORMULA.finditer(text):
        yield text.count("\n", 0, m.start()) + 1, m.group(0)


def check(text, max_words=25):
    """Return (errors, warnings), each a list of (line, rule, snippet)."""
    errors = []
    warnings = [(line, "formula", f[:90]) for line, f in formulas(text)]
    for line, para, in_ex in paragraphs(prose(text)):
        if ";" in para:
            errors.append((line, "semicolon", para[max(0, para.index(";") - 40):para.index(";") + 20]))
        for pat, rule in BANNED + CONTRAST:
            m = re.search(pat, para, re.I)
            if m:
                errors.append((line, rule, para[max(0, m.start() - 30):m.end() + 30]))
        if "?" in para and not in_ex:
            warnings.append((line, "question outside Exercises", para[:80]))
        sents = sentences(para)
        if len(sents) > 6:
            warnings.append((line, f"paragraph of {len(sents)} sentences", para[:60]))
        for s in sents:
            n = len(s.split())
            if n > max_words:
                warnings.append((line, f"sentence of {n} words", s[:90]))
    return errors, warnings


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("post")
    ap.add_argument("--max-words", type=int, default=25)
    ap.add_argument("--strict", action="store_true", help="fail on warnings too")
    a = ap.parse_args(argv)
    with open(a.post, encoding="utf-8") as fh:
        errors, warnings = check(fh.read(), a.max_words)
    for kind, found in (("ERROR", errors), ("WARN", warnings)):
        for line, rule, snip in found:
            print(f"{a.post}:{line}: {kind}: {rule}: {' '.join(snip.split())}")
    print(f"{len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors or (a.strict and warnings) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
