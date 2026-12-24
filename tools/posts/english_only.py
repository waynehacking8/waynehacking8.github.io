"""Drop the Chinese from a blog post and keep its English byte for byte.

Wayne, 2026-12-15: 「把中譯都拿掉」. Posts on the site are English only. The vault notes keep their
中譯. tools/posts/vault_to_post.py runs this on every post it copies from a note (always, no option),
and it ran once by hand on the MFlashKV post, which has no note.

A unit is a paragraph, a list item, a table cell segment or an admonition. A unit is Chinese when it
has at least as many CJK characters as Latin words, after links, code, math and HTML are set aside.
What is dropped:

1. Every admonition titled 中譯, whatever its body holds (tables of links included).
2. The italic subtitle line right under a heading when it holds any CJK (`*Tool、skill 和 MCP*`).
3. Chinese units: Chinese captions and Chinese answers inside question boxes.
4. Admonitions left with no body, such as a Chinese-only 閱讀說明.
5. The Chinese half of a mixed line, split at `<br>` or ` · ` ("What it measures<br>代表什麼").
6. A table column headed 中譯, or Chinese in every row, and the whole table when one column would be
   left (a glossary whose definitions were Chinese only). In an HTML table: a last column like that,
   a Chinese `<br><span>` subtitle in a cell, and the Chinese half of a mixed header ("領域 Field").

A heading whose section is left empty goes too (footnote definitions do not count as content). Image lines and raw HTML lines are always kept: a unit that holds one is judged line by line, so
a Chinese caption goes and its figure stays.

Code blocks, front matter, headings and an admonition title over an English body are left alone:
tools/posts/post_copy.py flags any Chinese still in the post, to fix by hand in the note.

  python3 tools/posts/english_only.py docs/blog/<slug>.md            # dry run: counts and what stays
  python3 tools/posts/english_only.py docs/blog/<slug>.md --write
"""
import argparse
import re
import sys

CJK = re.compile(r"[㐀-䶿一-鿿]")
LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'’-]+")
TRANSLATION = {"中譯"}
ITALIC_LINE = re.compile(r"^\s*\*[^*].*\*\s*$")
ADMONITION = re.compile(r'^(\s*)(!!!|\?\?\?\+?)\s+(\w[\w-]*)(?:\s+"(.*)")?\s*$')
LIST_ITEM = re.compile(r"^\s*(\d+\.|[-*+])\s")
SEGMENT = re.compile(r"(<br\s*/?>|\s+·\s+)")


def visible(text):
    """The words a reader sees: drop link targets, code, math, HTML tags and image lines."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)(\{[^}]*\})?", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"\\\(.*?\\\)|\$[^$]+\$", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"https?://\S+", " ", text)


def is_chinese(text):
    v = visible(text)
    cjk = len(CJK.findall(v))
    return cjk > 0 and cjk >= len(LATIN_WORD.findall(v))


def indent_of(line):
    return len(line) - len(line.lstrip(" "))


BR_TAIL = re.compile(r"<br\s*/?>([^<|]*?)(\s*)(?=<|\||$)")


def drop_br_chinese(line):
    """Remove '<br>' plus the Chinese text after it, up to the next tag or table bar."""
    return BR_TAIL.sub(lambda m: m.group(2) if is_chinese(m.group(1)) else m.group(0), line)


def strip_segments(line):
    """Drop the Chinese segments of a line split at <br> or ' · ', if an English one remains."""
    line = drop_br_chinese(line)
    parts = SEGMENT.split(line)
    texts, seps = parts[0::2], parts[1::2]
    keep = [k for k, t in enumerate(texts) if not is_chinese(t)]
    if not keep or len(keep) == len(texts):
        return line
    out = texts[keep[0]]
    for k in keep[1:]:
        out += seps[k - 1] + texts[k]
    return out


def table(rows):
    """Markdown table: drop a column headed 中譯 or Chinese in every row, strip mixed cells."""
    rows = [drop_br_chinese(r) for r in rows]
    cells = [r.strip().strip("|").split("|") for r in rows]
    sep = [all(re.fullmatch(r"\s*:?-+:?\s*", c) for c in r) for r in cells]
    width = max(len(r) for r in cells)
    drop = set()
    for c in range(width):
        if c < len(cells[0]) and cells[0][c].strip() in TRANSLATION:
            drop.add(c)
            continue
        vals = [r[c] for r, s in zip(cells, sep) if not s and c < len(r) and r[c].strip()]
        if vals and all(is_chinese(v) for v in vals):
            drop.add(c)
    if not drop:
        return rows
    if width - len(drop) < 2:
        return []
    lead = rows[0][:indent_of(rows[0])]
    return [lead + "|" + "|".join(x for c, x in enumerate(r) if c not in drop) + "|" for r in cells]


CELL = re.compile(r"<t([hd])\b[^>]*>(.*?)</t\1>")
# The subtitle may hold inline tags such as <code>, but never another span.
BR_SPAN = re.compile(r"<br\s*/?>\s*<span\b[^>]*>((?:(?!</?span\b).)*?)</span>")
CJK_RUN = re.compile(r"\s*[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]+\s*")


def html_table(rows):
    """HTML table: drop Chinese subtitles in cells, the Chinese half of a mixed header, and a last
    column that is headed 中譯 or Chinese in every row (rowspan cells sit first, so the last cell
    of each row is always the last column)."""
    rows = [BR_SPAN.sub(lambda m: "" if is_chinese(m.group(1)) else m.group(0), drop_br_chinese(r))
            for r in rows]
    rows = [re.sub(r"(<th\b[^>]*>)(.*?)(</th>)",
                   lambda m: m.group(1) + (CJK_RUN.sub(" ", m.group(2)).strip()
                                           if LATIN_WORD.search(visible(m.group(2))) else m.group(2))
                   + m.group(3), r) for r in rows]
    last = [list(CELL.finditer(r))[-1] for r in rows if CELL.search(r)]
    head = [c for c in last if c.group(1) == "h"]
    body = [c for c in last if c.group(1) == "d"]
    if not (head and head[0].group(2).strip() in TRANSLATION) and not (
            body and all(is_chinese(c.group(2)) for c in body)):
        return rows
    out = []
    for r in rows:
        cells = list(CELL.finditer(r))
        out.append(r[:cells[-1].start()] + r[cells[-1].end():] if cells else r)
    return out


def plain_line(line):
    """Image lines and raw HTML lines carry no prose of their own."""
    s = line.strip()
    return s.startswith("![") or (s.startswith("<") and not s.startswith("<br"))


def tidy(lines):
    """Collapse runs of blank lines outside code fences and trim blank lines at both ends."""
    out, fence = [], False
    for line in lines:
        if line.strip().startswith("```"):
            fence = not fence
        if not fence and not line.strip() and (not out or not out[-1].strip()):
            continue
        out.append(line if line.strip() or fence else "")
    while out and not out[-1].strip():
        out.pop()
    return out


def drop_empty_sections(lines):
    """Drop a heading whose section lost all its content (the next heading is at its level or above)."""
    fence = False
    level = []
    for line in lines:
        if line.strip().startswith("```"):
            fence = not fence
        m = None if fence else re.match(r"^(#{1,6})\s", line)
        level.append(len(m.group(1)) if m else 0)
    keep = [True] * len(lines)
    for k in range(len(lines) - 1, -1, -1):
        if not level[k]:
            continue
        nxt = next((j for j in range(k + 1, len(lines))
                    if keep[j] and lines[j].strip() and not lines[j].startswith("[^")), None)
        if nxt is None or 0 < level[nxt] <= level[k]:
            keep[k] = False
    return [ln for ln, ok in zip(lines, keep) if ok]


def strip(lines):
    """Return the lines with the Chinese units removed, then empty sections dropped."""
    return tidy(drop_empty_sections(_strip(lines))) + [""]


def _strip(lines):
    """Remove the Chinese units."""
    out, i, n = [], 0, len(lines)
    if lines and lines[0] == "---":
        end = lines.index("---", 1)
        out, i = lines[:end + 1], end + 1
    while i < n:
        line = lines[i]
        s = line.strip()
        if s.startswith("```"):
            j = i + 1
            while j < n and not lines[j].strip().startswith("```"):
                j += 1
            out += lines[i:j + 1]
            i = j + 1
            continue
        m = ADMONITION.match(line)
        if m:
            ind = len(m.group(1))
            j = i + 1
            while j < n and (not lines[j].strip() or indent_of(lines[j]) > ind):
                j += 1
            while j > i + 1 and not lines[j - 1].strip():
                j -= 1
            body = [b[ind + 4:] if b.strip() else "" for b in lines[i + 1:j]]
            body = [] if (m.group(4) or "").strip() in TRANSLATION else tidy(_strip(body))
            if body:
                out += [line, ""] + [(" " * (ind + 4) + b) if b else "" for b in body]
            i = j
            continue
        if not s or s.startswith("#"):
            out.append(line)
            i += 1
            if s.startswith("#") and i < n and ITALIC_LINE.match(lines[i]) and CJK.search(lines[i]):
                i += 1
            continue
        if s.startswith("|"):
            j = i
            while j < n and lines[j].strip().startswith("|"):
                j += 1
            out += table(lines[i:j])
            i = j
            continue
        if s.startswith("<table"):
            j = i
            while j < n and "</table>" not in lines[j]:
                j += 1
            out += html_table(lines[i:j + 1])
            i = j + 1
            continue
        j = i + 1
        while j < n and lines[j].strip() and not (
                LIST_ITEM.match(lines[j]) or ADMONITION.match(lines[j])
                or lines[j].strip()[0] in "#|" or lines[j].strip().startswith("```")):
            j += 1
        unit = lines[i:j]
        if any(plain_line(u) for u in unit):
            out += [drop_br_chinese(u) if plain_line(u) else strip_segments(u)
                    for u in unit if plain_line(u) or not is_chinese(u)]
        elif not is_chinese(" ".join(unit)):
            out += [strip_segments(u) for u in unit]
        i = j
    return tidy(out) + [""]


def main(argv):
    ap = argparse.ArgumentParser(description="Drop the Chinese from a blog post.")
    ap.add_argument("post")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    with open(a.post, encoding="utf-8") as fh:
        before = fh.read().split("\n")
    after = strip(before)
    left = [(k, ln) for k, ln in enumerate(after, 1) if CJK.search(ln)]
    print(f"{a.post}: {len(before)} -> {len(after)} lines, {len(left)} with CJK left")
    for k, ln in left:
        print(f"  {k}: {ln.strip()[:120]}")
    if a.write:
        with open(a.post, "w", encoding="utf-8") as fh:
            fh.write("\n".join(after))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
