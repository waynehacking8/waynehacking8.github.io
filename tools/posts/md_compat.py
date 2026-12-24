"""Make CommonMark-style Markdown read the same under Python-Markdown (what MkDocs uses).

Obsidian, GitHub and most editors follow CommonMark. Python-Markdown differs in ways that
silently break the page instead of failing the build:

1. A list right under a line of text is glued into that paragraph ("Parameters:\n- a").
   Python-Markdown needs a blank line before the list.
2. Nested list items need 4 spaces per level; 2 or 3 spaces flatten the list.
3. A fenced code block inside a list item must sit at that item's 4-space content indent,
   after a blank line; otherwise its code is run into the item text.
4. A fenced code block or a table right under a line of text needs a blank line too.

Admonition bodies (!!! and ??? blocks) are fixed as documents of their own.

fix(lines) applies all four without touching any text. tests/test_post_markdown.py fails
when a post still needs it. Usage: python3 tools/posts/md_compat.py docs/blog/post.md [...]
rewrites the files in place (front matter is left alone).
"""
import re
import sys

LIST_ITEM = re.compile(r"^( *)([-*+]|\d+[.)])( +)(.*)$")
ADMONITION = re.compile(r"^( *)(!!!|\?\?\?\+?) ")


def _is_fence(line):
    return line.lstrip().startswith("```") or line.lstrip().startswith("~~~")


def fix(lines):
    out, stack = [], []  # stack: (content column in the source, nesting level) per open item
    i = 0
    while i < len(lines):
        line = lines[i]
        prev = out[-1] if out else ""
        indent = len(line) - len(line.lstrip())
        a = ADMONITION.match(line)
        if a:
            # an admonition body is a document of its own, indented 4 spaces under the header
            base = len(a.group(1)) + 4
            j = i + 1
            while j < len(lines) and (not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) >= base):
                j += 1
            while j > i + 1 and not lines[j - 1].strip():
                j -= 1  # trailing blank lines belong to the outer document
            out.append(line)
            out += [(" " * base + b) if b.strip() else "" for b in fix([b[base:] for b in lines[i + 1:j]])]
            stack = []
            i = j
            continue
        if _is_fence(line):
            # find the closing fence; the whole block moves by one shift
            j = i + 1
            while j < len(lines) and not (_is_fence(lines[j]) and lines[j].strip().strip("`~") == ""):
                j += 1
            while stack and indent < stack[-1][0]:
                stack.pop()  # the fence belongs to the deepest item whose content it reaches
            if stack:
                shift = 4 * (stack[-1][1] + 1) - indent
            else:
                shift, stack = 0, []
            if prev.strip():
                out.append("")
            for k in range(i, min(j + 1, len(lines))):
                src = lines[k]
                if not src.strip():
                    out.append(src)
                elif shift >= 0:
                    out.append(" " * shift + src)
                else:
                    cut = min(-shift, len(src) - len(src.lstrip()))
                    out.append(src[cut:])
            i = j + 1
            continue
        m = LIST_ITEM.match(line)
        if m:
            while stack and indent < stack[-1][0]:
                stack.pop()
            if not stack and prev.strip() and not LIST_ITEM.match(prev):
                out.append("")
            level = len(stack)
            stack.append((indent + len(m.group(2)) + len(m.group(3)), level))
            out.append(" " * (4 * level) + m.group(2) + " " + m.group(4))
            i += 1
            continue
        if not line.strip():
            out.append(line)
            i += 1
            continue
        if stack and indent >= stack[-1][0]:
            out.append(" " * (4 * (stack[-1][1] + 1)) + line.lstrip())  # continuation of an item
            i += 1
            continue
        if stack and not prev.strip():
            stack = []  # text after a blank line at a lower indent ends the list
        if line.lstrip().startswith("|") and prev.strip() and not prev.lstrip().startswith("|"):
            out.append("")
        out.append(line)
        i += 1
    return out


def split_front_matter(text):
    if text.startswith("---\n"):
        end = text.index("\n---\n", 4) + 5
        return text[:end], text[end:]
    return "", text


def main(paths):
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            front, body = split_front_matter(fh.read())
        new = "\n".join(fix(body.split("\n")))
        if new != body:
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(front + new)
            print("fixed", p)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
