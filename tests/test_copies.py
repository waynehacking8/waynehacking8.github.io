import re
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "hooks"))
import copies  # noqa: E402

HOME = "https://wayne.is-a.dev/"
SOURCES = {p.relative_to(ROOT / "docs").as_posix(): p for p in (ROOT / "docs/blog").rglob("*.md") if p.name != "index.md"}
ADDRESSES = {s: HOME + s.removesuffix(".md") + "/" for s in SOURCES}


def words(text):
    return re.sub(r"\s+", " ", text)


class PlainTest(unittest.TestCase):
    def plain(self, text):
        return copies.plain(text, HOME + "blog/fde/a/", "blog/fde/a.md", {"blog/fde/b.md": HOME + "blog/fde/b/"})

    def test_a_figure_becomes_a_picture_and_its_caption(self):
        got = self.plain('<figure class="x">\n  <img src="/assets/a.svg" alt="A &quot;b&quot;" loading="lazy">\n'
                         '  <figcaption><strong>Figure 1.</strong> One.<span class="s">Source: <a href="https://e.org/">E</a>.</span></figcaption>\n</figure>')
        self.assertEqual(got, f'![A "b"]({HOME}assets/a.svg)\n\n**Figure 1.** One. Source: [E](https://e.org/).\n')

    def test_links_are_absolute(self):
        self.assertEqual(self.plain("[1](b.md#x) [2](../c/) [3](#y) [4](https://e.org/)"),
                         f"[1]({HOME}blog/fde/b/#x) [2]({HOME}blog/fde/c/) [3]({HOME}blog/fde/a/#y) [4](https://e.org/)\n")

    def test_a_fold_out_becomes_a_title_and_text(self):
        self.assertEqual(self.plain('??? success "Answers"\n    1. One.\n\n    2. Two.\n\nAfter.'), "**Answers**\n\n1. One.\n\n2. Two.\n\nAfter.\n")

    def test_code_stays_as_it_is(self):
        code = "```html\n<!-- keep --> [a](b.md)\n!!! note\n```\n"
        self.assertEqual(self.plain(code), code)
        self.assertEqual(self.plain("`[a](b.md)` <!-- gone -->"), "`[a](b.md)`\n")


class PostsTest(unittest.TestCase):
    def test_every_post_loses_only_what_the_build_needs(self):
        for source, path in SOURCES.items():
            front, body = re.match(r"---\n(.*?)\n---\n(.*)", path.read_text(encoding="utf-8"), re.S).groups()
            got = copies.plain(body, ADDRESSES[source], source, ADDRESSES)
            with self.subTest(source):
                prose = copies.CODE.sub("", re.sub(r"^\s*```.*?^\s*```", "", got, flags=re.S | re.M))
                self.assertNotRegex(prose, r"<!--|</?(figure|figcaption|img|span)\b|\sstyle=|\sclass=|^\s*(\?\?\?|!!!)")
                self.assertEqual([u for u in re.findall(r"\]\(([^)\s]+)", prose) if not re.match(r"https?://|mailto:", u)], [])
                self.assertNotRegex(got, r"(?m)^(hero|image|tags|language):")
                for block in re.findall(r"^( *)```(.*?)^\1```", body, re.S | re.M):
                    self.assertIn(words(block[1]), words(got))
                for heading in re.findall(r"^#+ .*$", body, re.M):
                    self.assertIn(heading, got)
                self.assertGreater(len(got), 0.7 * len(re.sub(r"<[^>]*>", "", body)))

    def test_the_list_and_the_feed_name_every_post_they_are_given(self):
        posts = [{"title": f"T & {n}", "url": f"{HOME}blog/{n}/", "description": "D < E", "date": "2026-12-01", "updated": u}
                 for n, u in (("a", "2026-12-01"), ("b", "2026-12-09"))]
        for p in posts:
            self.assertIn(f"- [{p['title']}]({p['url']}index.md): D < E", copies.listing(posts))
        feed = ET.fromstring(copies.feed(posts, HOME))
        atom = {"a": copies.ATOM}
        self.assertEqual([e.findtext("a:id", namespaces=atom) for e in feed.findall("a:entry", atom)], [p["url"] for p in posts])
        self.assertEqual(feed.findtext("a:updated", namespaces=atom), "2026-12-09T00:00:00Z")


if __name__ == "__main__":
    unittest.main()
