"""Gives every blog picture and logo smaller WebP copies, and lets the browser take the one that fits its screen.

A page names one full-size file. Here its <img> gets a srcset of the copies, the width it is shown at, and its own
width and height. src stays the full file: the enlarged view and share cards use it. The copies are made once per
content and quality, into .cache/pictures, and only the site gets them.
"""
import hashlib
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

WIDTHS = (240, 480, 720, 1080, 1440, 2100)
LOGO = (96,)
QUALITY = 86
CACHE = Path(__file__).resolve().parent.parent / ".cache/pictures"
IMG = re.compile(r'<img\b[^>]*\bsrc="(/?(?:\.\./)*assets/(?:blog|logos)/[^"?]+\.(?:png|jpe?g|webp))"[^>]*>')
# Where a picture stands says how wide extra.css shows it, on the largest screens too. An em is 16 px here and a rem would be, too.
PHONE = "calc(100vw - 48px)"
SIZES = {
    "first": f"(max-width: 40em) {PHONE}, (max-width: 60em) 45vw, 605px",
    "card": "(max-width: 40em) 120px, 220px",
    "latest-first": f"(max-width: 60em) {PHONE}, 893px",
    "latest": f"(max-width: 40em) {PHONE}, (max-width: 60em) 45vw, 331px",
    "post": f"(max-width: 60em) {PHONE}, 1012px",
}
FRAME = 16 / 9  # of a card: a wider picture is cut at its sides, so it is drawn wider than the card


def place(before: str, src: str) -> str:
    """The key of SIZES for a picture, from the page up to it."""
    if "/logos/" in src:
        return "logo"
    card, latest = before.rfind('class="pb-post-card"'), before.rfind('<section class="pb-latest"')
    if card > before.rfind("</a>"):
        return "card" if before.count('class="pb-post-card"') > 1 else "first"
    if latest > before.rfind("</ul>"):
        return "latest" if "<img" in before[latest:] else "latest-first"
    return "post"


def sizes_of(where: str, ratio: float) -> str:
    wider = ratio / FRAME
    if where not in ("first", "card") or wider < 1.02:
        return SIZES[where]
    return re.sub(r"(calc\([^)]*\)|\d+(?:px|vw))(?=,|$)", lambda m: f"calc({wider:.2f} * {m[1]})", SIZES[where])


def copy_name(src: str, width: int) -> str:
    return f"{src.rsplit('.', 1)[0]}.{width}.webp"


def shrink(source: Path, width: int, target: Path):
    key = hashlib.sha256(source.read_bytes() + f"{width} {QUALITY}".encode()).hexdigest()[:20]
    kept = CACHE / f"{key}.webp"
    if not kept.is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as im:
            im = im.convert("RGBA" if im.has_transparency_data else "RGB")
            im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
            part = CACHE / f"{key}.{os.getpid()}"
            im.save(part, "WEBP", quality=QUALITY, method=6)
        part.replace(kept)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(kept, target)


def on_post_build(config, **_):
    site, copies, sizes = Path(config["site_dir"]), {}, {}

    def fit(match, page):
        tag, src = match[0], match[1]
        path = src.lstrip("./")
        file = site / path
        if "srcset=" in tag or not file.is_file():
            return tag
        if path not in sizes:
            with Image.open(file) as im:
                sizes[path] = (*im.size, getattr(im, "n_frames", 1))
        width, height, frames = sizes[path]
        where = place(match.string[: match.start()], src)
        widths = [w for w in (LOGO if where == "logo" else WIDTHS) if w < width]
        if where != "logo" and width <= WIDTHS[-1] and file.suffix != ".webp":
            widths.append(width)
        if frames > 1 or not widths:
            return tag
        for w in widths:
            copies[copy_name(path, w)] = (file, w)
        if where == "logo":
            tag = tag.replace(f'src="{src}"', f'src="{copy_name(src, widths[0])}"')
            return tag if " loading=" in tag else tag.replace("<img", '<img loading="lazy"', 1)
        offers = ", ".join(f"{copy_name(src, w)} {w}w" for w in widths)
        if widths[-1] < width <= WIDTHS[-1]:
            offers += f", {src} {width}w"
        more = f' srcset="{offers}" sizes="{sizes_of(where, width / height)}"'
        if " width=" not in tag:
            more += f' width="{width}" height="{height}"'
        return tag.replace(f'src="{src}"', f'src="{src}"{more}')

    for page in site.rglob("*.html"):
        text = page.read_text(encoding="utf-8")
        new = IMG.sub(lambda m: fit(m, page), text)
        if new != text:
            page.write_text(new, encoding="utf-8")
    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda job: shrink(job[1][0], job[1][1], site / job[0]), copies.items()))
