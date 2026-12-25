"""Puts the newest posts on the home page, and under a post the two to read next.
The cards of docs/blog/index.md are the one list of posts."""
import pathlib
import re

MARK = "<!-- blog:latest -->"
CARD = re.compile(r'<a class="pb-post-card" href="([^"]+)".*?(<img [^>]+>)<span class="pb-image-credit">(.*?)</span>.*?<span class="pb-post-title">(.*?)</span>.*?<span class="pb-post-excerpt">(.*?)</span>', re.S)
TOPICS = re.compile(r'<a class="pb-post-card" href="([^"]+)" data-tags="([^"]*)".*?<span class="pb-post-title">(.*?)</span>', re.S)


def latest(index: str, n: int = 3) -> str:
    cards = CARD.findall(index)[:n]
    if len(cards) < n:
        raise ValueError("docs/blog/index.md has fewer cards than the home page shows")
    return "<ul>\n" + "\n".join(
        f'<li><a href="blog/{href}">{img.replace('loading="eager"', 'loading="lazy"')}<b>{title}</b><span>{says}</span></a><small>Picture: {credit}</small></li>'
        for href, img, credit, title, says in cards) + "\n</ul>"


def read_next(index: str, slug: str, n: int = 2) -> list[dict]:
    """The posts that share the most topics with this one, newer ones first among equals."""
    cards = [(href, set(tags.split(",")), title) for href, tags, title in TOPICS.findall(index)]
    own = next((tags for href, tags, _ in cards if href == slug), None)
    if own is None:
        return []
    others = sorted((c for c in cards if c[0] != slug), key=lambda c: -len(c[1] & own))
    return [{"url": "blog/" + href, "title": title} for href, _, title in others[:n]]


def cards_of(config) -> str:
    return pathlib.Path(config["docs_dir"], "blog/index.md").read_text(encoding="utf-8")


def on_page_context(context, page, config, **_):
    if page.url.startswith("blog/") and page.url != "blog/":
        context["read_next"] = read_next(cards_of(config), page.url.removeprefix("blog/"))
    return context


def on_page_markdown(markdown: str, config, **_):
    if MARK in markdown:
        markdown = markdown.replace(MARK, latest(cards_of(config)))
    return markdown
