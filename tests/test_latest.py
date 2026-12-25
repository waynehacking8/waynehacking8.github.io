import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "hooks"))

from latest import latest, read_next  # noqa: E402

INDEX = (ROOT / "docs/blog/index.md").read_text(encoding="utf-8")


class LatestTest(unittest.TestCase):
    def test_home_shows_the_first_three_cards_in_order(self):
        cards = re.findall(r'class="pb-post-card" href="([^"]+)"', INDEX)[:3]
        html = latest(INDEX)
        self.assertEqual(re.findall(r'<a href="blog/([^"]+)"', html), cards)
        self.assertEqual(html.count("Picture: "), 3)
        self.assertEqual(html.count("<b>"), 3)

    def test_a_post_is_followed_by_two_others_that_share_its_topics(self):
        topics = {h: set(t.split(",")) for h, t in re.findall(r'class="pb-post-card" href="([^"]+)" data-tags="([^"]*)"', INDEX)}
        for slug, own in topics.items():
            after = [p["url"].removeprefix("blog/") for p in read_next(INDEX, slug)]
            self.assertEqual(len(set(after) - {slug}), 2)
            best = max(len(own & t) for h, t in topics.items() if h != slug)
            self.assertEqual(len(own & topics[after[0]]), best)

    def test_too_few_cards_stop_the_build(self):
        with self.assertRaises(ValueError):
            latest("")


if __name__ == "__main__":
    unittest.main()
