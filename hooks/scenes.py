"""Puts an interactive picture where a post has the line <!-- scene: NAME -->.

The words come from overrides/partials/scenes/NAME.html, as for the opening picture that `hero: NAME` sets.
"""
import re
from pathlib import Path

PARTIALS = Path(__file__).resolve().parent.parent / "overrides/partials/scenes"
MARK = re.compile(r"<!-- scene: ([\w-]+) -->")


def on_page_content(content: str, page, **_):
    def picture(match):
        file = PARTIALS / f"{match[1]}.html"
        if not file.is_file():
            raise ValueError(f"{page.file.src_uri} names the picture {match[1]}, and there is no {file.name}")
        return re.sub(r"\{#.*?#\}\s*", "", file.read_text(encoding="utf-8"), flags=re.S).strip()
    return MARK.sub(picture, content)
