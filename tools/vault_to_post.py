"""Copy an Obsidian vault note into a blog post without changing its text.

Wayne asked on 2026-12-09 that vault notes move to the blog as they are ("原封不動"), so this
script only converts Obsidian syntax that MkDocs cannot render:

1. Callouts (`> [!note] title`, `> [!info]- title`, nested ones) become admonitions
   (`!!! note "title"`, collapsible `???`).
2. Embeds (`![[path|300]]`) become images; the files are copied to docs/assets/blog/<slug>/.
   Figures named fig_* get the pb-diagram class (white mat, see docs/stylesheets/extra.css).
3. Wikilinks to a note that is also a post become links to that post (with the heading anchor);
   wikilinks to anything else (raw/ copies, course pages) become their label as plain text.
4. A table whose first column repeats the same value on consecutive rows (a Group column)
   becomes an HTML table with that cell merged (rowspan), at his request on 2026-12-09.
   Cell text is unchanged; each cell's inline Markdown (code, bold, links) is rendered to HTML
   here, since md_in_html leaves a table's cells unparsed.
5. Lists follow Obsidian's (CommonMark) rules, which Python-Markdown reads differently: a list
   right under a line of text gets the blank line Python-Markdown needs, and nested items are
   re-indented to 4 spaces per level (Obsidian accepts 2 or 3). The same goes for a table
   right under text.
6. The vault front matter is replaced with the blog front matter given on the command line.

Every other line is copied byte for byte. Usage:
  python3 tools/vault_to_post.py NOTE.md SLUG --vault VAULT --description TEXT --image FILE \
      --tag Agents --tag Evals [--link "Other note=other-slug" ...]
"""
import argparse
import os
import re
import shutil
import sys

import markdown
from markdown.extensions.toc import slugify

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALLOUT = re.compile(r"^\[!(\w+)\]([-+]?)\s*(.*)$")
EMBED = re.compile(r"!\[\[([^\]|]+?)(?:\\?\|(\d+))?\]\]")
WIKILINK = re.compile(r"\[\[([^\]|#]*)(#[^\]|]*)?(?:\\?\|([^\]]*))?\]\]")


def split_front_matter(text):
    if text.startswith("---\n"):
        end = text.index("\n---\n", 4)
        return text[end + 5:]
    return text


TABLE_SEP = re.compile(r"^\|(\s*:?-+:?\s*\|)+\s*$")


def split_row(row):
    """Split a Markdown table row into cells; an escaped pipe stays inside its cell."""
    cells, cur, i, row = [], "", 0, row.strip()
    row = row[1:] if row.startswith("|") else row
    row = row[:-1] if row.endswith("|") and not row.endswith("\\|") else row
    while i < len(row):
        if row[i] == "\\" and i + 1 < len(row) and row[i + 1] == "|":
            cur += "|"
            i += 2
            continue
        if row[i] == "|":
            cells.append(cur.strip())
            cur = ""
        else:
            cur += row[i]
        i += 1
    cells.append(cur.strip())
    return cells


def grouped_table(header, rows, indent):
    """HTML for a table whose first-column runs are merged into one cell each."""
    def cell(tag, text, extra=""):
        inner = markdown.markdown(text)
        inner = inner[3:-4] if inner.startswith("<p>") and inner.endswith("</p>") else inner
        return f"<{tag}{extra}>{inner}</{tag}>"
    out = ["<table>", "<thead><tr>" + "".join(cell("th", h) for h in header) + "</tr></thead>", "<tbody>"]
    i = 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1][0] == rows[i][0]:
            j += 1
        for k in range(i, j + 1):
            tds = [cell("td", c) for c in rows[k][1:]]
            if k == i:
                span = f' rowspan="{j - i + 1}"' if j > i else ""
                tds.insert(0, cell("td", rows[k][0], ' class="pb-group"' + span))
            cls = ' class="pb-group-start"' if k == i and i > 0 else ""
            out.append(f"<tr{cls}>" + "".join(tds) + "</tr>")
        i = j + 1
    out += ["</tbody>", "</table>"]
    return [indent + line for line in out]


def merge_group_tables(lines):
    """Rewrite tables with a repeated first column as grouped HTML tables; leave the rest."""
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        indent = line[: len(line) - len(line.lstrip())]
        if line.lstrip().startswith("|") and i + 1 < len(lines) and TABLE_SEP.match(lines[i + 1].strip()):
            j = i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            header, rows = split_row(line), [split_row(r) for r in lines[i + 2:j]]
            if any(a[0] and a[0] == b[0] for a, b in zip(rows, rows[1:])):
                out += grouped_table(header, rows, indent)
            else:
                out += lines[i:j]
            i = j
            continue
        out.append(line)
        i += 1
    return out


LIST_ITEM = re.compile(r"^( *)([-*+]|\d+[.)])( +)(.*)$")


def fix_lists(lines):
    """Make CommonMark lists read the same under Python-Markdown (see point 5 above)."""
    out, stack, fence = [], [], False  # stack: content column of each open list item
    for line in lines:
        if line.lstrip().startswith("```"):
            fence = not fence
        if fence or line.lstrip().startswith("```"):
            out.append(line)
            continue
        m = LIST_ITEM.match(line)
        prev = out[-1] if out else ""
        if m:
            indent = len(m.group(1))
            while stack and indent < stack[-1][0]:
                stack.pop()
            if not stack and prev.strip() and not LIST_ITEM.match(prev):
                out.append("")
            level = len(stack)
            stack.append((indent + len(m.group(2)) + len(m.group(3)), level))
            out.append(" " * (4 * level) + m.group(2) + " " + m.group(4))
            continue
        if not line.strip():
            out.append(line)
            continue
        indent = len(line) - len(line.lstrip())
        if stack and indent >= stack[-1][0]:
            out.append(" " * (4 * (stack[-1][1] + 1)) + line.lstrip())  # continuation of an item
            continue
        if stack and not prev.strip():
            stack = []  # text after a blank line at a lower indent ends the list
        if line.lstrip().startswith("|") and prev.strip() and not prev.lstrip().startswith("|"):
            out.append("")
        out.append(line)
    return out


def convert_callouts(lines):
    """Turn Obsidian callout blocks into admonitions; recurse for nested callouts."""
    lines = fix_lists(lines)
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        m = CALLOUT.match(line[1:].lstrip()) if line.startswith(">") else None
        if not m:
            out.append(line)
            i += 1
            continue
        kind, fold, title = m.groups()
        body = []
        i += 1
        while i < len(lines) and lines[i].startswith(">"):
            inner = lines[i][1:]
            body.append(inner[1:] if inner.startswith(" ") else inner)
            i += 1
        marker = {"": "!!!", "-": "???", "+": "???+"}[fold]
        title = title.replace('"', "&quot;")
        out.append(f'{marker} {kind} "{title}"' if title else f"{marker} {kind}")
        out.append("")
        for b in convert_callouts(body):
            out.append(("    " + b) if b.strip() else "")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("note")
    ap.add_argument("slug")
    ap.add_argument("--vault", required=True)
    ap.add_argument("--description", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--image", required=True, help="vault path of the figure used as the social card")
    ap.add_argument("--tag", action="append", default=[])
    ap.add_argument("--link", action="append", default=[], help="'Note name=post-slug'")
    a = ap.parse_args()

    links = dict(item.split("=", 1) for item in a.link)
    self_name = os.path.splitext(os.path.basename(a.note))[0]
    asset_dir = os.path.join(ROOT, "docs/assets/blog", a.slug)
    os.makedirs(asset_dir, exist_ok=True)

    def asset(vault_path):
        src = os.path.join(a.vault, vault_path)
        name = os.path.basename(vault_path)
        shutil.copyfile(src, os.path.join(asset_dir, name))
        return f"/assets/blog/{a.slug}/{name}"

    def embed(m):
        path, width = m.group(1), m.group(2)
        url = asset(path)
        alt = os.path.splitext(os.path.basename(path))[0]
        # Our own draw.io figures (fig_*) are exported with a 6 px border, which shrinks to about
        # 4 px in the text column; the pb-diagram class gives them a white mat (extra.css).
        attrs = ([".pb-diagram"] if alt.startswith("fig_") else []) + ([f'width="{width}"'] if width else [])
        attr = "{ " + " ".join(attrs) + " }" if attrs else ""
        return f"![{alt}]({url}){attr}"

    def wikilink(m):
        target, heading, label = m.group(1).strip(), m.group(2), m.group(3)
        name = os.path.basename(target)
        anchor = "#" + slugify(heading[1:], "-") if heading else ""
        text = label or (heading[1:] if heading and not target else name or heading[1:])
        if not target or name == self_name:
            return f"[{text}]({anchor or '#'})"
        if name in links:
            return f"[{text}](../{links[name]}/{anchor})"
        return text

    with open(a.note, encoding="utf-8") as fh:
        body = split_front_matter(fh.read())
    lines = []
    in_fence = False
    for line in body.split("\n"):
        if line.lstrip("> ").startswith("```"):
            in_fence = not in_fence
        if not in_fence:
            line = WIKILINK.sub(wikilink, EMBED.sub(embed, line))
        lines.append(line)
    lines = merge_group_tables(convert_callouts(lines))

    tags = "".join(f"  - {t}\n" for t in a.tag)
    desc = a.description.replace('"', '\\"')
    front = (f'---\ndescription: "{desc}"\ndate: "{a.date}"\nlanguage: "en"\n'
             f'image: "https://wayne.is-a.dev{asset(a.image)}"\ntags:\n{tags}---\n')
    out = os.path.join(ROOT, "docs/blog", a.slug + ".md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(front + "\n".join(lines))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
