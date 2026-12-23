"""Puts the blog's own figures (tools/figs/, SVG) into the page itself.

A post names a figure as <img src="/assets/blog/.../fig_x.svg" alt="...">. As part of the page its text uses
the site's typeface, its motion obeys the reader's setting, and fig_x.phone.svg replaces it on a phone.
"""
import html
import pathlib
import re

IMG = re.compile(r'<img\b[^>]*\bsrc="(/assets/blog/[^"]+/fig_[^"]+\.svg)"[^>]*>')


def on_page_content(content: str, config, **_):
    def draw(match):
        alt = re.search(r'\balt="([^"]*)"', match[0])
        label = alt[1] if alt else ""
        wide = pathlib.Path(config["docs_dir"], match[1].lstrip("/"))
        parts = []
        for path, kind in ((wide, "wide"), (wide.with_suffix(".phone.svg"), "phone")):
            svg = path.read_text(encoding="utf-8").strip()
            head = f'<svg class="pb-fig pb-fig--{kind}" role="img" aria-label="{html.escape(html.unescape(label))}"'
            parts.append(svg.replace("<svg", head, 1))
        return "".join(parts)
    return IMG.sub(draw, content)
