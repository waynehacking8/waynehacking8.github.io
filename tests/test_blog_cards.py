"""Blog index cards: each card's image is the post's social image, and it is a credited cover from
the post's source, never one of our own diagrams (Wayne, 2026-12-15).

Our own diagrams are fig_* files and the images tools/figs scripts write. A card credited to the
site owner is one too. Run: python -m unittest discover -s tests
"""
import glob
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = "https://wayne.is-a.dev"
CARD = re.compile(
    r'<a class="pb-post-card" href="([^"]+)/"[^\n]*\n<span class="pb-post-image[^"]*"><img src="([^"]+)"[^\n]*?'
    r'(?:<span class="pb-image-credit">([^<]*)</span>)?</span>\n')


def cards():
    with open(os.path.join(ROOT, "docs/blog/index.md"), encoding="utf-8") as fh:
        return CARD.findall(fh.read())


def own_figures():
    names = set()
    for path in glob.glob(os.path.join(ROOT, "tools/figs/*")):
        if os.path.isfile(path):
            with open(path, encoding="utf-8", errors="ignore") as fh:
                names |= set(re.findall(r"[\w-]+\.(?:png|svg|jpg|webp)", fh.read()))
    return names


class BlogCards(unittest.TestCase):
    def test_every_post_has_a_card(self):
        posts = {os.path.basename(p)[:-3] for p in glob.glob(os.path.join(ROOT, "docs/blog/*.md"))} - {"index"}
        self.assertEqual(posts - {slug for slug, _, _ in cards()}, set())

    def test_every_post_is_on_the_map(self):
        with open(os.path.join(ROOT, "docs/blog/index.md"), encoding="utf-8") as fh:
            text = fh.read()
        on_map = re.findall(r"\]\(([\w-]+)\.md\)", text[:text.index('<div class="pb-filters"')])
        self.assertEqual(sorted(on_map), sorted(slug for slug, _, _ in cards()))

    def test_every_post_is_in_the_menu(self):
        with open(os.path.join(ROOT, "mkdocs.yml"), encoding="utf-8") as fh:
            menu = re.findall(r"^\s+- (?:[^:\n]+: )?(blog/\S+\.md)$", fh.read(), re.M)
        posts = [os.path.relpath(p, os.path.join(ROOT, "docs")) for p in glob.glob(os.path.join(ROOT, "docs/blog/**/*.md"), recursive=True)]
        self.assertEqual(sorted(menu), sorted(posts))

    def test_card_image_is_a_credited_source_cover(self):
        own = own_figures()
        bad = []
        for slug, src, credit in cards():
            name = os.path.basename(src)
            if not os.path.isfile(os.path.join(ROOT, "docs", src.lstrip("/"))):
                bad.append(f"{slug}: {src} is missing")
            if not credit or credit.strip() == "Wayne":
                bad.append(f"{slug}: credit the cover's source, not {credit!r}")
            if name.startswith("fig_") or name in own:
                bad.append(f"{slug}: {name} is our own diagram; use a cover from the source")
        self.assertEqual(bad, [], "\n".join(bad))

    def test_filter_buttons_match_the_topics(self):
        with open(os.path.join(ROOT, "docs/blog/index.md"), encoding="utf-8") as fh:
            text = fh.read()
        buttons = re.findall(r'<button type="button" data-tag="([^"]+)">', text)
        topics = [t for tags in re.findall(r'data-tags="([^"]*)"', text) for t in tags.split(",")]
        self.assertEqual({t for t in topics if topics.count(t) > 1} - set(buttons), set(), "topics without a button")
        self.assertEqual(set(buttons) - set(topics), set(), "buttons without a card")

    def test_card_image_is_the_social_image(self):
        bad = []
        for slug, src, _ in cards():
            with open(os.path.join(ROOT, "docs/blog", slug + ".md"), encoding="utf-8") as fh:
                m = re.search(r'^image: "([^"]*)"', fh.read(), re.M)
            if not m or m.group(1) != SITE + src:
                bad.append(f"{slug}: front matter image {m.group(1) if m else None!r}, card {SITE + src!r}")
        self.assertEqual(bad, [], "\n".join(bad))


if __name__ == "__main__":
    unittest.main()
