#!/usr/bin/env python3
"""What the site shows outside its own pages: browser tab, phone home screen, share card, search result, crawlers.

Usage: outside.py FOLDER|URL     the build, or the live site. Exit 1 and one line for each thing that is wrong.
A new kind of place that shows the site (a new file at the root, a new tag in the head) gets its line here.
"""
import json
import re
import struct
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

HOME = "https://wayne.is-a.dev/"
# Every file at the root of the build that is not a page, and who asks for it.
ROOT = {
    "404.html": "GitHub Pages, for an address that does not exist",
    "CNAME": "GitHub Pages, for the domain",
    "apple-touch-icon.png": "iPhone: home screen, bookmarks, tab overview",
    "build.json": "the deploy check and tools/state.sh",
    "cv.pdf": "readers",
    "ed35ceef199c70020ad5979ea2317c70.txt": "IndexNow, the key",
    "feed.xml": "feed readers",
    "favicon.ico": "browsers and search engines that do not read the page",
    "googlef29bf360a35798d8.html": "Google Search Console, proof of ownership",
    "llms.txt": "language models",
    "robots.txt": "crawlers",
    "site.webmanifest": "Android: home screen",
    "sitemap-cv.txt": "crawlers, for the CV",
    "sitemap.xml": "crawlers",
    "sitemap.xml.gz": "crawlers",
}
# Every folder at the root that holds no page.
FOLDERS = {"assets", "javascripts", "search", "stylesheets"}
ICONS = ("icon", "apple-touch-icon", "manifest")
PICTURE = (b"\x89PNG", b"\xff\xd8\xff", b"RIFF", b"GIF8", b"<svg", b"<?xml")


class Head(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.meta, self.link, self.title, self.inside = {}, {}, "", False
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta" and (a.get("property") or a.get("name")):
            self.meta[a.get("property") or a["name"]] = a.get("content") or ""
        if tag == "link" and a.get("rel"):
            for rel in a["rel"].split():
                self.link.setdefault(rel, []).append(a.get("href") or "")
        self.inside = tag == "title" and not self.title

    def handle_data(self, data):
        if self.inside:
            self.title += data

    def handle_endtag(self, tag):
        self.inside = False


def reader(target):
    """A function that gives the bytes behind an address of the site, or None."""
    if not target.startswith("http"):
        def read(url):
            path = Path(target) / urlsplit(url).path.lstrip("/")
            path = path / "index.html" if path.is_dir() else path
            return path.read_bytes() if path.is_file() else None
        return read

    def read(url):
        parts = urlsplit(url)
        request = urllib.request.Request(urljoin(target, parts.path + (f"?{parts.query}" if parts.query else "")), headers={"User-Agent": "site-check"})
        try:
            with urllib.request.urlopen(request, timeout=30) as answer:
                return answer.read()
        except urllib.error.HTTPError:
            return None
    return read


def png_size(data):
    return struct.unpack(">II", data[16:24]) if data and data[:8] == b"\x89PNG\r\n\x1a\n" else None


def ico_sizes(data):
    if not data or data[:4] != b"\0\0\1\0":
        return set()
    return {data[6 + 16 * i] for i in range(struct.unpack("<H", data[4:6])[0])}


def check(target):
    read, wrong = reader(target), []

    def want(ok, text):
        if not ok:
            wrong.append(text)

    for name, who in ROOT.items():
        want(read(HOME + name), f"/{name} is missing ({who})")
    pages = re.findall(r"<loc>([^<]+)</loc>", (read(HOME + "sitemap.xml") or b"").decode())
    want(pages, "the sitemap is empty")
    if not target.startswith("http"):
        built = {HOME + p.parent.relative_to(target).as_posix().removeprefix(".") for p in Path(target).rglob("index.html")}
        built = {u if u.endswith("/") else u + "/" for u in built}
        want(built == set(pages), f"the sitemap and the pages of the build differ: {sorted(built ^ set(pages))}")
        folders = FOLDERS | {urlsplit(u).path.split("/")[1] for u in pages}
        for path in sorted(Path(target).iterdir()):
            want(path.name in folders if path.is_dir() else path.name == "index.html" or path.name in ROOT,
                 f"/{path.name} is not in ROOT of .claude/skills/verify-site/scripts/outside.py: say there who asks for it, or take it out of docs/")

    want({16, 32, 48} <= ico_sizes(read(HOME + "favicon.ico")), "/favicon.ico does not hold 16, 32 and 48 pixels")
    want(png_size(read(HOME + "apple-touch-icon.png")) == (180, 180), "/apple-touch-icon.png is not a PNG of 180 by 180")
    icons = json.loads(read(HOME + "site.webmanifest") or b"{}").get("icons", [])
    want({"192x192", "512x512"} <= {i["sizes"] for i in icons}, "the manifest does not name 192 and 512 pixels")
    for i in icons:
        size = png_size(read(urljoin(HOME, i["src"])))
        want(size and "{}x{}".format(*size) == i["sizes"], f"manifest icon {i['src']} is {size}, it says {i['sizes']}")
    robots = (read(HOME + "robots.txt") or b"").decode()
    want("Sitemap: " + HOME + "sitemap.xml" in robots, "robots.txt does not name the sitemap")
    want(not re.search(r"^\s*disallow:\s*\S", robots, re.I | re.M), "robots.txt keeps crawlers out of a part of the site")
    want((read(HOME + "CNAME") or b"").decode().strip() == urlsplit(HOME).netloc, "CNAME is not the domain of the site")

    with ThreadPoolExecutor(8) as pool:
        heads = dict(zip([*pages, HOME + "404.html"], pool.map(lambda u: Head((read(u) or b"").decode()), [*pages, HOME + "404.html"])))
        links = {urljoin(HOME, href) for h in heads.values() for r in ICONS for href in h.link.get(r, [])}
        links |= {h.meta[m] for h in heads.values() for m in ("og:image", "twitter:image") if h.meta.get(m)}
        links = {u for u in links if u.startswith(HOME)}
        answers = dict(zip(links, pool.map(lambda u: (read(u) or b"")[:64].lstrip(), links)))
    versions = {urlsplit(href).query for h in heads.values() for r in ICONS for href in h.link.get(r, [])}
    want(len(versions) == 1 and "" not in versions, f"the icon links carry {sorted(versions)}: all of them come from hooks/icons.py, with one ?v=")
    posts = [u for u in pages if u.startswith(HOME + "blog/") and u != HOME + "blog/"]
    llms, feed = ((read(HOME + name) or b"").decode() for name in ("llms.txt", "feed.xml"))
    want("<!--" not in llms, "/llms.txt still holds a mark that the build should have filled")
    entries = re.findall(r"<id>([^<]+)</id>", feed.partition("<entry>")[2])
    want(sorted(entries) == sorted(posts), f"the feed and the posts differ: {sorted(set(entries) ^ set(posts))}")
    with ThreadPoolExecutor(8) as pool:
        copies = dict(zip(posts, pool.map(lambda u: (read(u + "index.md") or b"").decode(), posts)))
    for url, text in copies.items():
        want(f"]({url}index.md)" in llms, f"{url}: not in llms.txt")
        want(text.startswith("# ") and url in text, f"{url}: index.md, its Markdown copy, is missing or is not one")
        want(url + "index.md" in heads[url].link.get("alternate", []), f"{url}: the head does not name its Markdown copy")
    titles = {}
    for url, h in heads.items():
        for rel in ICONS:
            for href in h.link.get(rel, [""]):
                want(href.startswith("/") and answers.get(urljoin(HOME, href)), f"{url}: rel={rel} is {href or 'missing'}, it must be an address from the root that answers")
        if url.endswith("404.html"):
            continue
        want("/feed.xml" in h.link.get("alternate", []), f"{url}: the head does not name the feed")
        for m in ("description", "og:title", "og:description", "og:image", "twitter:card", "twitter:title", "twitter:image"):
            want(h.meta.get(m), f"{url}: no {m}")
        for m in ("og:image", "twitter:image"):
            want(answers.get(h.meta.get(m), b"").startswith(PICTURE), f"{url}: {m} {h.meta.get(m)} is not a picture of this site")
        want("noindex" not in h.meta.get("robots", ""), f"{url}: search engines are told to leave it out")
        want(h.link.get("canonical") == [url] and h.meta.get("og:url") == url, f"{url}: canonical {h.link.get('canonical')}, og:url {h.meta.get('og:url')}")
        want(h.title.strip() and h.title not in titles, f"{url}: title {h.title!r} is empty or also on {titles.get(h.title)}")
        titles[h.title] = url
    return len(pages), wrong


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    count, wrong = check(sys.argv[1].rstrip("/"))
    for line in wrong:
        print("FAIL", line)
    print(f"{'FAIL' if wrong else 'ok  '} outside: {count} pages, {len(ROOT)} files at the root, {len(wrong)} wrong")
    sys.exit(bool(wrong))
