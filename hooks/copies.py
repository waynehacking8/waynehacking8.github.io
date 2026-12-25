"""The posts for readers that are not browsers: a Markdown copy beside each page, the list in llms.txt and the Atom feed.

All three come from the posts themselves, so a new post is in them without a hand. The address of a copy follows
https://llmstxt.org: index.md in the folder of the page.
"""
import html
import posixpath
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urljoin

MARK = "<!-- blog:posts -->"
AUTHOR = "Wei Cheng (Wayne) Chiu"
ATOM = "http://www.w3.org/2005/Atom"

FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
BOX = re.compile(r'^(\s*)(?:\?\?\?\+?|!!!)\s+([\w-]+)(?:\s+"(.*)")?\s*$')
CODE = re.compile(r"(`+)(?!`).+?(?<!`)\1(?!`)", re.S)
FIGURE = re.compile(r"<figure\b[^>]*>(.*?)</figure>", re.S)
CAPTION = re.compile(r"<figcaption\b[^>]*>(.*?)</figcaption>", re.S)
IMG = re.compile(r"<img\b[^>]*>")
LINK = re.compile(r"(\]\()([^)\s]+)")
ADDRESS = re.compile(r'(\b(?:href|src)=")([^"]+)')
TABLE = re.compile(r"<table\b.*?</table>", re.S)


def attribute(tag, name):
    found = re.search(rf'\b{name}="([^"]*)"', tag)
    return html.unescape(found[1]) if found else ""


def _caption(text):
    text = re.sub(r"</?strong>", "**", text)
    text = re.sub(r"</?em>", "*", text)
    text = re.sub(r"</?code>", "`", text)
    text = re.sub(r'<a\b[^>]*\bhref="([^"]*)"[^>]*>(.*?)</a>', r"[\2](\1)", text, flags=re.S)
    return html.unescape(" ".join(re.sub(r"<[^>]+>", " ", text).split()))


def _figure(match):
    caption = CAPTION.search(match[1])
    body = CAPTION.sub("", match[1])
    body = IMG.sub(lambda m: f"![{attribute(m[0], 'alt')}]({attribute(m[0], 'src')})", body)
    return "\n\n".join(filter(None, (body.strip(), caption and _caption(caption[1]))))


def _table(match):
    text = re.sub(r"<colgroup\b.*?</colgroup>\s*", "", match[0], flags=re.S)
    return re.sub(r'\s(?:class|style)="[^"]*"', "", text)


def _boxes(lines):
    """Notes and fold-outs become a bold title and plain paragraphs."""
    out, depth, fence = [], None, None
    for line in lines:
        if depth is not None:
            if line.strip() and len(line) - len(line.lstrip()) < depth:
                depth = None
            else:
                line = line[4:]
        mark = FENCE.match(line)
        if mark:
            fence = None if fence and mark[1].startswith(fence) else fence or mark[1]
        box = None if fence else BOX.match(line)
        if box:
            depth = len(box[1]) + 4
            line = f"{box[1]}**{html.unescape(box[3] or box[2].capitalize())}**\n"
        out.append(line)
    return out


def _outside_code(text, change):
    """Applies change to everything but code blocks and code spans."""
    parts, block, fence = [], [], None

    def flush():
        joined = "".join(block)
        if fence:
            parts.append(joined)
        else:
            held = []
            hidden = CODE.sub(lambda m: held.append(m[0]) or f"\0{len(held) - 1}\0", joined)
            parts.append(re.sub(r"\0(\d+)\0", lambda m: held[int(m[1])], change(hidden)))
        block.clear()

    for line in text.splitlines(keepends=True):
        mark = FENCE.match(line)
        if mark and not fence:
            flush()
            fence = mark[1]
            block.append(line)
        elif mark and mark[1].startswith(fence):
            block.append(line)
            flush()
            fence = None
        else:
            block.append(line)
    flush()
    return "".join(parts)


def plain(markdown, url, source, addresses):
    """The Markdown of a post without what only the site's own build understands, every link absolute.

    addresses maps a source file (blog/x.md) to the address of its page.
    """
    def absolute(match):
        target, _, anchor = match[2].partition("#")
        file = posixpath.normpath(posixpath.join(posixpath.dirname(source), target))
        address = addresses[file] if target.endswith(".md") and file in addresses else urljoin(url, target)
        return match[1] + address + (f"#{anchor}" if anchor else "")

    def change(text):
        text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
        text = TABLE.sub(_table, FIGURE.sub(_figure, text))
        return ADDRESS.sub(absolute, LINK.sub(absolute, text))

    text = "\n".join(_boxes(markdown.splitlines()))
    return re.sub(r"\n{3,}", "\n\n", _outside_code(text, change)).strip() + "\n"


def copy(post, addresses):
    title, rest = re.match(r"\s*(# [^\n]+)\n(.*)", post["markdown"], re.S).groups()
    dates = f"Published {post['date']}" + (f", updated {post['updated']}" if post["updated"] != post["date"] else "")
    head = f"{title}\n\n> {post['description']}\n\nBy {AUTHOR}. {dates}. The page with its pictures: {post['url']}\n\n"
    return head + plain(rest, post["url"], post["source"], addresses)


def listing(posts):
    return "\n".join(f"- [{p['title']}]({p['url']}index.md): {p['description']}" for p in posts)


def feed(posts, home):
    ET.register_namespace("", ATOM)
    root = ET.Element(f"{{{ATOM}}}feed")

    def add(parent, name, text=None, **attributes):
        node = ET.SubElement(parent, f"{{{ATOM}}}{name}", attributes)
        node.text = text
        return node

    add(root, "title", "Wayne Chiu")
    add(root, "id", home)
    add(root, "link", href=home + "blog/")
    add(root, "link", rel="self", type="application/atom+xml", href=home + "feed.xml")
    add(root, "updated", max(p["updated"] for p in posts) + "T00:00:00Z")
    add(add(root, "author"), "name", AUTHOR)
    for p in posts:
        entry = add(root, "entry")
        add(entry, "title", p["title"])
        add(entry, "id", p["url"])
        add(entry, "link", href=p["url"])
        add(entry, "link", rel="alternate", type="text/markdown", href=p["url"] + "index.md")
        add(entry, "published", p["date"] + "T00:00:00Z")
        add(entry, "updated", p["updated"] + "T00:00:00Z")
        add(entry, "summary", p["description"])
    ET.indent(root)
    return ET.tostring(root, encoding="unicode", xml_declaration=False)


_state: dict = {}


def on_env(env, files, **_):
    pages = [f.page for f in files.documentation_pages()]
    posts = []
    for page in pages:
        if not page.url.startswith("blog/") or page.url == "blog/":
            continue
        for name in ("date", "description"):
            if not page.meta.get(name):
                raise ValueError(f"{page.file.src_uri} has no {name}, which llms.txt and the feed show")
        date = str(page.meta["date"])
        posts.append({"title": html.unescape(page.title), "url": page.canonical_url, "source": page.file.src_uri,
                      "file": page.file.dest_uri, "description": page.meta["description"], "date": date,
                      "updated": str(page.meta.get("updated") or date), "markdown": page.markdown})
    _state["posts"] = sorted(posts, key=lambda p: p["date"], reverse=True)
    _state["addresses"] = {p.file.src_uri: p.canonical_url for p in pages}
    return env


def on_post_build(config, **_):
    site, posts = Path(config["site_dir"]), _state["posts"]
    for post in posts:
        (site / post["file"]).with_name("index.md").write_text(copy(post, _state["addresses"]), encoding="utf-8")
    llms = (site / "llms.txt").read_text(encoding="utf-8")
    if MARK not in llms:
        raise ValueError(f"docs/llms.txt has no {MARK}")
    (site / "llms.txt").write_text(llms.replace(MARK, listing(posts)), encoding="utf-8")
    text = '<?xml version="1.0" encoding="utf-8"?>\n' + feed(posts, config["site_url"]) + "\n"
    (site / "feed.xml").write_text(text, encoding="utf-8")
