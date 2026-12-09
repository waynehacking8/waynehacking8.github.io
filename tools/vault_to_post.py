"""Copy an Obsidian vault note into a blog post without changing its text.

Wayne asked on 2026-12-09 that vault notes move to the blog as they are ("原封不動"), so this
script only converts Obsidian syntax that MkDocs cannot render:

1. Callouts (`> [!note] title`, `> [!info]- title`, nested ones) become admonitions
   (`!!! note "title"`, collapsible `???`).
2. Embeds (`![[path|300]]`) become images; the files are copied to docs/assets/blog/<slug>/.
3. Wikilinks to a note that is also a post become links to that post (with the heading anchor);
   wikilinks to anything else (raw/ copies, course pages) become their label as plain text.
4. The vault front matter is replaced with the blog front matter given on the command line.

Every other line is copied byte for byte. Usage:
  python3 tools/vault_to_post.py NOTE.md SLUG --vault VAULT --description TEXT --image FILE \
      --tag Agents --tag Evals [--link "Other note=other-slug" ...]
"""
import argparse
import os
import re
import shutil
import sys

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


def convert_callouts(lines):
    """Turn Obsidian callout blocks into admonitions; recurse for nested callouts."""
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
        attr = f'{{ width="{width}" }}' if width else ""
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
    lines = convert_callouts(lines)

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
