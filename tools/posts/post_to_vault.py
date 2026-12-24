"""Mirror an essay post into an Obsidian vault note: the post's English plus a 中譯 callout per block.

The post stays the source of the English. Chinese lives in ZH.md, one block per translation unit:
a line "=== u001", then the Chinese for that unit. HEAD.md (frontmatter, title, abstract, reading
guide) and TAIL.md (vault-only sections) wrap the converted body; "@@REFS@@" in TAIL.md becomes the
post's References list.

  python3 tools/posts/post_to_vault.py units POST.md > units.txt
      list every unit with its id and English, the input for writing ZH.md
  python3 tools/posts/post_to_vault.py build POST.md ZH.md HEAD.md TAIL.md OUT.md --fig-dir VAULT/RELATIVE/DIR
      write the note; exits 1 and names the ids when a unit has no Chinese or ZH.md has extra ids

Unit ids follow block order, so adding or removing a block in the post shifts every later id:

  python3 tools/posts/post_to_vault.py shift ZH.md FROM BY
      renumber in place every id from uFROM on by BY (1 after adding a block at uFROM, -1 after
      deleting the block uFROM-1 and its Chinese)
 Headings, paragraphs, lists, tables, figure captions and
admonitions are units; display math is copied without a translation. Figures become
![[FIG_DIR/name.png]] embeds, so copy docs/assets/blog/<slug>/ into that vault folder.
"""

import argparse
import pathlib
import re
import sys



def inline(s):
    s = re.sub(r"\\\((.+?)\\\)", lambda m: "$" + m.group(1).strip() + "$", s)
    s = s.replace("&amp;", "&")
    return s


def blocks(text):
    text = text.split("\n---\n", 1)[1] if text.startswith("---") else text
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        if ln.startswith("<figure"):
            j = i
            while "</figure>" not in lines[j]:
                j += 1
            out.append(("figure", "\n".join(lines[i:j + 1])))
            i = j + 1
            continue
        if ln.startswith("!!! ") or ln.startswith("??? "):
            j = i + 1
            while j < len(lines) and (lines[j].startswith("    ") or not lines[j].strip()):
                j += 1
            while not lines[j - 1].strip():
                j -= 1
            out.append(("box", "\n".join(lines[i:j])))
            i = j
            continue
        if ln.startswith("$$"):
            j = i + 1
            while not lines[j].startswith("$$"):
                j += 1
            out.append(("math", "\n".join(lines[i:j + 1])))
            i = j + 1
            continue
        j = i
        while j < len(lines) and lines[j].strip():
            j += 1
        chunk = "\n".join(lines[i:j])
        if ln.startswith("#"):
            out.append(("head", chunk))
        elif ln.startswith("|"):
            out.append(("table", chunk))
        elif ln.startswith("*2026"):
            pass
        else:
            out.append(("para", chunk))
        i = j
    return out


def body_and_refs(post):
    """Split off the Citation and References sections: the vault note keeps the list in TAIL.md."""
    m = re.search(r"^## (Citation|References)\s*$", post, re.M)
    if not m:
        return post, ""
    body, rest = post[:m.start()], post[m.start():]
    refs = re.split(r"^## References\s*$", rest, maxsplit=1, flags=re.M)
    return body, inline(refs[1].strip()) if len(refs) == 2 else ""


def units(post):
    """Yield (id, kind, english) for every block that needs a translation."""
    post = body_and_refs(post)[0]
    n = 0
    for kind, b in blocks(post):
        if kind == "math":
            yield None, kind, b
            continue
        n += 1
        yield f"u{n:03d}", kind, b


def figure(b, fig_dir):
    src = re.search(r'src="/assets/blog/[^/"]+/([^"]+)"', b).group(1)
    cap = re.search(r"<figcaption>(.*?)</figcaption>", b, re.S).group(1)
    cap = re.sub(r'<span class="pb-cap-src">(.*?)</span>', r" *\1*", cap)
    cap = re.sub(r'<a href="([^"]+)">(.*?)</a>', r"[\2](\1)", cap)
    cap = cap.replace("<strong>", "**").replace("</strong>", "**")
    return f"![[{fig_dir}/{src}]]\n\n" + inline(cap)


def quote(text, depth=1):
    p = "> " * depth
    return "\n".join((p + ln).rstrip() for ln in text.split("\n"))


def split_lists(zh):
    """Put a blank line between a list and a plain line after it, so the line is not glued to the last item."""
    out, in_list = [], False
    for ln in zh.split("\n"):
        item = re.match(r"(\d+\.|-) ", ln) is not None
        cont = ln.startswith("   ") or ln.startswith("  ")
        if in_list and not item and not cont and ln.strip():
            out.append("")
        if item:
            in_list = True
        elif not cont:
            in_list = False
        out.append(ln)
    return "\n".join(out)


def zh_callout(zh, depth=1):
    return quote("[!note] 中譯\n" + split_lists(zh), depth)


def box(b, zh):
    head, body = b.split("\n", 1)
    m = re.match(r'(!!!|\?\?\?) (\w+) "(.*)"', head)
    fold = "-" if m.group(1) == "???" else ""
    body = "\n".join(ln[4:] if ln.startswith("    ") else ln for ln in body.split("\n"))
    body = inline(body)
    return quote(f"[!{m.group(2)}]{fold} {m.group(3)}\n{body}\n") + "\n>\n" + zh_callout(zh, 2)


def build(post, zh_text, head, tail, fig_dir):
    zh = {}
    for part in re.split(r"^=== ", zh_text, flags=re.M)[1:]:
        key, _, body = part.partition("\n")
        zh[key.strip()] = body.strip()
    parts, missing = [], []
    for uid, kind, b in units(post):
        if kind == "math":
            parts.append(b)
            continue
        t = zh.get(uid)
        if t is None:
            missing.append(uid)
            t = "TODO"
        if kind == "head":
            if b.startswith("# "):
                continue
            parts.append(f"{b}\n*{t}*")
        elif kind == "figure":
            parts.append(figure(b, fig_dir) + "\n\n" + zh_callout(t))
        elif kind == "box":
            parts.append(box(b, t))
        else:
            parts.append(inline(b) + "\n\n" + zh_callout(t))
    extra = sorted(set(zh) - {u for u, _, _ in units(post) if u})
    refs = body_and_refs(post)[1]
    tail = tail.replace("@@REFS@@", refs)
    return head.rstrip() + "\n\n" + "\n\n".join(parts) + "\n\n" + tail.strip() + "\n", missing, extra


def shift(zh_text, start, by):
    """Renumber every unit id from u<start> on by <by>."""
    def move(m):
        n = int(m.group(1))
        return f"=== u{n + by:03d}" if n >= start else m.group(0)
    return re.sub(r"^=== u(\d+)", move, zh_text, flags=re.M)


def main(argv):
    ap = argparse.ArgumentParser(description="Mirror an essay post into a vault note with 中譯 callouts.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("units")
    u.add_argument("post")
    b = sub.add_parser("build")
    for name in ("post", "zh", "head", "tail", "out"):
        b.add_argument(name)
    b.add_argument("--fig-dir", required=True, help="vault-relative folder that holds the post's figures")
    s = sub.add_parser("shift")
    s.add_argument("zh")
    s.add_argument("start", type=int)
    s.add_argument("by", type=int)
    a = ap.parse_args(argv)
    if a.cmd == "shift":
        z = pathlib.Path(a.zh)
        z.write_text(shift(z.read_text(), a.start, a.by))
        return 0
    post = pathlib.Path(a.post).read_text()
    if a.cmd == "units":
        for uid, kind, blk in units(post):
            if uid:
                print(f"=== {uid} [{kind}]\n{blk}\n")
        return 0
    out, missing, extra = build(post, pathlib.Path(a.zh).read_text(), pathlib.Path(a.head).read_text(),
                                pathlib.Path(a.tail).read_text(), a.fig_dir)
    pathlib.Path(a.out).write_text(out)
    print("missing:", missing, "extra:", extra)
    return 1 if missing or extra else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
