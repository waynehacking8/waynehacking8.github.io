"""Copy an Obsidian vault note into a blog post without changing its text.

Wayne asked on 2026-12-09 that vault notes move to the blog as they are ("原封不動"), so this
script only converts Obsidian syntax that MkDocs cannot render:

1. Callouts (`> [!note] title`, `> [!info]- title`, nested ones) become admonitions
   (`!!! note "title"`, collapsible `???`).
2. Embeds (`![[name|300]]`) become images; the files are copied to docs/assets/blog/<slug>/.
   A figure of our own (fig_*) stands there already as an SVG in the site's look, drawn by
   tools/figs/vault_posts.py: the post uses that one, and the note keeps its own file. One
   without a caption gets its alt text from --diagram.
3. Wikilinks to a note that is also a post become links to that post (with the heading anchor);
   wikilinks to anything else (raw/ copies, course pages) become their label as plain text.
4. A table whose first column repeats the same value on consecutive rows (a Group column)
   becomes an HTML table with that cell merged (rowspan), at his request on 2026-12-09.
   Cell text is unchanged; each cell's inline Markdown (code, bold, links) is rendered to HTML
   here, since md_in_html leaves a table's cells unparsed.
5. Lists, code blocks and tables follow Obsidian's (CommonMark) rules, which Python-Markdown
   reads differently; tools/posts/md_compat.py rewrites them so they render the same.
6. The vault front matter is replaced with the blog front matter given on the command line.
7. Private material stays in the vault (Wayne, 2026-12-10: no local paths, wstack or other
   notes of our own in a post). --drop-section, --drop-block, --drop-line and --replace remove
   or reword it, and each must match, so a renamed heading fails loudly instead of leaking. An
   option whose removal leaves the post unchanged fails too, so dead options get deleted. A
   quotation found in a linked vault mirror of a private source (post_copy.PRIVATE_SOURCES in
   its front matter `source:`) fails as well: a post quotes only what its reader can open.
   --url points wikilinks to a raw/ copy at the public original (a prefix ending in / maps a
   folder and appends .md). tools/posts/refresh_vault_posts.sh holds the arguments for each post.
8. Lil'Log-style figures (Wayne, 2026-12-14): an embed followed on the next line by an italic
   caption `*Figure N. text (Image source: ...)*` becomes a <figure> with a numbered
   <figcaption>; the source note goes into the pb-cap-src span.
9. The post is English only (Wayne, 2026-12-15: 「把中譯都拿掉」). The last step,
   tools/posts/english_only.py, drops the 中譯 callouts, the Chinese subtitles and every other Chinese
   unit, and keeps the English as it is. The vault note keeps its 中譯.

Every other line is copied byte for byte. Usage:
  python3 tools/posts/vault_to_post.py NOTE.md SLUG --vault VAULT --date DAY [--updated DAY] --description TEXT --image /assets/... \
      --tag Agents --tag Evals [--link "Other note=other-slug" ...] [--url "raw/x/=https://..."] \
      [--drop-section "Heading"] [--drop-block TEXT] [--drop-line TEXT] [--replace "OLD=>NEW"] \
      [--diagram "fig_name=alt text"]
"""
import argparse
import html
import os
import re
import shutil
import struct
import sys

import markdown

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import english_only  # noqa: E402
import post_copy  # noqa: E402
import md_compat  # noqa: E402
from markdown.extensions.toc import slugify

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CALLOUT = re.compile(r"^\[!(\w+)\]([-+]?)\s*(.*)$")
EMBED = re.compile(r"!\[\[([^\]|]+?)(?:\\?\|(\d+))?\]\]")
WIKILINK = re.compile(r"\[\[([^\]|#]*)(#[^\]|]*)?(?:\\?\|([^\]]*))?\]\]")


class Vault:
    """Finds the file a link or an embed names, as Obsidian does: by its name, or by the end of its path."""

    def __init__(self, root):
        self.root, self.files = root, {}
        for folder, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in files:
                self.files.setdefault(name, []).append(os.path.relpath(os.path.join(folder, name), root))

    def find(self, target):
        """The path from the vault root of the one file called `target`, or None."""
        for name in (target, target + ".md"):
            hits = self.files.get(os.path.basename(name), [])
            hits = [name] if name in hits else [h for h in hits if ("/" + h).endswith("/" + name)]
            if len(hits) > 1:
                raise SystemExit(f"{target!r} names {len(hits)} files in the vault:\n  " + "\n  ".join(sorted(hits)))
            if hits:
                return hits[0]
        return None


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


def convert_callouts(lines):
    """Turn Obsidian callout blocks into admonitions; recurse for nested callouts."""
    lines = md_compat.fix(lines)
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


IMG_MD = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+)\)(?:\{[^}]*\})?$")
CAPTION = re.compile(r"^\*(Figure \d+\.)\s+(.*)\*$")
CAP_SRC = re.compile(r"\s*\((Image source: .*)\)\s*$")


def png_size(path):
    """Width and height of a PNG file, or None for any other file."""
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack(">II", head[16:24])


def name_drawings(body, diagrams, slug):
    """Give our own figures that stand without a caption ('fig_name=alt text') their words."""
    for item in diagrams:
        name, alt = item.split("=", 1)
        figure = f'<figure>\n  <img src="{drawing(slug, name)}" alt="{html.escape(alt)}">\n</figure>'
        body, found = re.subn(rf"^!\[\[{re.escape(name)}\.svg\]\]$", lambda _: figure, body, flags=re.M)
        if not found:
            raise SystemExit(f"--diagram names a figure the note does not embed: {name}")
    return body


def drawing(slug, name):
    """The site path of one of our own figures, which has to be there."""
    url = f"/assets/blog/{slug}/{name}.svg"
    if not os.path.isfile(os.path.join(ROOT, "docs", url.lstrip("/"))):
        raise SystemExit(f"no drawing {url}: add it to tools/figs/vault_posts.py")
    return url


def inline_html(text):
    """Inline Markdown (links, code, emphasis) rendered to HTML without the paragraph tags."""
    out = markdown.markdown(text)
    return out[3:-4] if out.startswith("<p>") and out.endswith("</p>") else out


def figure_captions(lines, locate=None):
    """Turn an image line followed by an italic 'Figure N.' line into a captioned <figure>.
    locate(url) gives the image file, whose PNG size goes on the <img>."""
    out, i = [], 0
    while i < len(lines):
        img = IMG_MD.match(lines[i])
        cap = CAPTION.match(lines[i + 1]) if img and i + 1 < len(lines) else None
        if not cap:
            out.append(lines[i])
            i += 1
            continue
        _, url = img.groups()
        label, text = cap.groups()
        src = CAP_SRC.search(text)
        if src:
            text = text[: src.start()]
        alt = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text).strip()
        tags = [f'src="{url}"']
        path = locate(url) if locate else None
        size = png_size(path) if path and os.path.isfile(path) else None
        if size:
            tags.append('width="%d" height="%d"' % size)
        tags.append(f'alt="{html.escape(alt)}"')
        tags.append('loading="lazy" decoding="async"')
        caption = f"<strong>{label}</strong> {inline_html(text.strip())}"
        if src:
            caption += f'<span class="pb-cap-src">{inline_html(src.group(1))}</span>'
        out += ['<figure class="pb-article-hero pb-article-contain">',
                f"  <img {' '.join(tags)}>",
                f"  <figcaption>{caption}</figcaption>",
                "</figure>"]
        i += 2
    return out


QUOTE = re.compile(r'"([^"\n]{20,}?)"')


def private_quotes(lines, vault, targets):
    """Quotations in the post that appear in a linked vault mirror of a private source (front
    matter `source:` matching post_copy.PRIVATE_SOURCES): a post quotes only what its reader can open."""
    texts = []
    for target in targets:
        path = os.path.join(vault, target + ".md")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            front = text[: len(text) - len(split_front_matter(text))]
            if post_copy.PRIVATE_SOURCES.search(front):
                texts.append(" ".join(text.split()))
    if not texts:
        return []
    found = []
    for q in QUOTE.findall("\n".join(lines)):
        q = " ".join(q.split())
        if any(q in t for t in texts) and q not in found:
            found.append(q)
    return found


def github_slug(heading):
    """GitHub's anchor for a Markdown heading."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def strip_private(body, sections=(), blocks=(), lines=(), replace=()):
    """Remove sections, blocks (runs of non-blank lines) and lines that hold private material."""
    for title in sections:
        m = re.search(rf"^## {re.escape(title)}\n.*?(?=^## |\Z)", body, flags=re.S | re.M)
        if not m:
            raise SystemExit(f"--drop-section not found: {title}")
        body = body[: m.start()] + body[m.end():]
    parts = body.split("\n\n")
    for text in blocks:
        hits = [i for i, p in enumerate(parts) if text in p]
        if not hits:
            raise SystemExit(f"--drop-block not found: {text}")
        parts = [p for i, p in enumerate(parts) if i not in hits]
    body = "\n\n".join(parts)
    for text in lines:
        kept = [ln for ln in body.split("\n") if text not in ln]
        if len(kept) == body.count("\n") + 1:
            raise SystemExit(f"--drop-line not found: {text}")
        body = "\n".join(kept)
    for item in replace:
        old, new = item.split("=>", 1)
        if old not in body:
            raise SystemExit(f"--replace not found: {old}")
        body = body.replace(old, new)
    return body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("note")
    ap.add_argument("slug")
    ap.add_argument("--vault", required=True)
    ap.add_argument("--description", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--updated", help="date of the last change of substance, shown beside the date")
    ap.add_argument("--image", required=True, help="site path of the card and social image, /assets/...")
    ap.add_argument("--tag", action="append", default=[])
    ap.add_argument("--hero", help="opening scene of the post, overrides/partials/NAME.html")
    ap.add_argument("--link", action="append", default=[], help="'Note name=post-slug'")
    ap.add_argument("--url", action="append", default=[], help="'raw/path=public URL' (prefix/ for a folder)")
    ap.add_argument("--drop-section", action="append", default=[])
    ap.add_argument("--drop-block", action="append", default=[])
    ap.add_argument("--drop-line", action="append", default=[])
    ap.add_argument("--replace", action="append", default=[], help="'OLD=>NEW'")
    ap.add_argument("--diagram", action="append", default=[], help="'fig_name=alt text', for a figure of ours without a caption")
    a = ap.parse_args()

    self_name = os.path.splitext(os.path.basename(a.note))[0]
    asset_dir = os.path.join(ROOT, "docs/assets/blog", a.slug)
    os.makedirs(asset_dir, exist_ok=True)

    vault = Vault(a.vault)
    unpublished = set()

    def render(opts):
        """The post body for one set of --link, --url and private-material options, and the vault
        files it embeds (copied only for the final render)."""
        embeds = {}
        unpublished.clear()

        def embed(m):
            path, width = m.group(1), m.group(2)
            alt, ext = os.path.splitext(os.path.basename(path))
            if alt.startswith("fig_"):
                return f"![{alt}]({drawing(a.slug, alt)})"
            url = f"/assets/blog/{a.slug}/{alt}{ext}"
            source = vault.find(path)
            if not source:
                raise SystemExit(f"embed not found in the vault: {path}")
            embeds[url] = os.path.join(a.vault, source)
            return f"![{alt}]({url})" + (f'{{ width="{width}" }}' if width else "")

        links = dict(item.split("=", 1) for item in opts["link"])
        urls = [item.split("=", 1) for item in opts["url"]]

        def wikilink(m):
            target, heading, label = m.group(1).strip(), m.group(2), m.group(3)
            name = os.path.basename(target)
            anchor = "#" + slugify(heading[1:], "-") if heading else ""
            text = label or (heading[1:] if heading and not target else name or heading[1:])
            if not target or name == self_name:
                return f"[{text}]({anchor or '#'})"
            if name in links:
                return f"[{text}](../{links[name]}/{anchor})"
            found = vault.find(target)
            if not found:
                print(f"no file in the vault for the link [[{target}]]", file=sys.stderr)
                return text
            target = os.path.splitext(found)[0]
            for prefix, url in urls:
                if prefix.endswith("/") and target.startswith(prefix):
                    gh = "#" + github_slug(heading[1:]) if heading else ""
                    return f"[{text}]({url}{target[len(prefix):]}.md{gh})"
                if target == prefix:
                    return f"[{text}]({url})"
            unpublished.add(target)
            return text

        body = strip_private(note, opts["drop_section"], opts["drop_block"], opts["drop_line"], opts["replace"])
        body = name_drawings(body, opts["diagram"], a.slug)
        lines = []
        in_fence = False
        for line in body.split("\n"):
            if line.lstrip("> ").startswith("```"):
                in_fence = not in_fence
            if not in_fence:
                line = WIKILINK.sub(wikilink, EMBED.sub(embed, line))
            lines.append(line)
        lines = merge_group_tables(convert_callouts(figure_captions(lines, lambda url: embeds.get(url, os.path.join(ROOT, "docs", url.lstrip("/"))))))
        return english_only.strip(lines), embeds

    if not os.path.isfile(os.path.join(ROOT, "docs", a.image.lstrip("/"))):
        raise SystemExit(f"--image not found under docs/: {a.image}")
    with open(a.note, encoding="utf-8") as fh:
        note = split_front_matter(fh.read())
    opts = {k: getattr(a, k) for k in ("link", "url", "drop_section", "drop_block", "drop_line", "replace", "diagram")}
    lines, embeds = render(opts)
    leaked = private_quotes(lines, a.vault, unpublished)
    if leaked:
        raise SystemExit("quotes from a private source (post_copy.PRIVATE_SOURCES); reword them in the note:\n  "
                         + "\n  ".join(leaked))
    # An option whose removal leaves the post unchanged does nothing, often because it matches
    # only text the post drops anyway (a 中譯 line): stop so it gets deleted instead of piling up.
    for key, items in opts.items():
        for i, item in enumerate(items):
            try:
                same = render(dict(opts, **{key: items[:i] + items[i + 1:]}))[0] == lines
            except SystemExit:
                same = False
            if same:
                raise SystemExit(f"--{key.replace('_', '-')} has no effect on the post, delete it: {item}")
    for url, src in embeds.items():
        shutil.copyfile(src, os.path.join(asset_dir, os.path.basename(url)))

    tags = "".join(f"  - {t}\n" for t in a.tag)
    desc = a.description.replace('"', '\\"')
    front = (f'---\ndescription: "{desc}"\ndate: "{a.date}"\n'
             + (f'updated: "{a.updated}"\n' if a.updated else "") + 'language: "en"\n'
             f'image: "https://wayne.is-a.dev{a.image}"\ntags:\n{tags}'
             + (f"hero: {a.hero}\n" if a.hero else "") + "---\n")
    out = os.path.join(ROOT, "docs/blog", a.slug + ".md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(front + "\n".join(lines))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
