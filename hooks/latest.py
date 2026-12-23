"""Puts the newest posts on the home page. The cards of docs/blog/index.md are the one list of posts."""
import pathlib
import re

MARK = "<!-- blog:latest -->"
CARD = re.compile(r'<a class="pb-post-card" href="([^"]+)".*?(<img [^>]+>)<span class="pb-image-credit">(.*?)</span>.*?<span class="pb-post-title">(.*?)</span>', re.S)


def latest(index: str, n: int = 3) -> str:
    cards = CARD.findall(index)[:n]
    if len(cards) < n:
        raise ValueError("docs/blog/index.md has fewer cards than the home page shows")
    return "<ul>\n" + "\n".join(
        f'<li><a href="blog/{href}">{img.replace('loading="eager"', 'loading="lazy"')}<b>{title}</b></a><small>Picture: {credit}</small></li>'
        for href, img, credit, title in cards) + "\n</ul>"


def on_page_markdown(markdown: str, config, **_):
    if MARK in markdown:
        markdown = markdown.replace(MARK, latest(pathlib.Path(config["docs_dir"], "blog/index.md").read_text(encoding="utf-8")))
    return markdown
