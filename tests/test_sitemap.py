import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hooks"))
from sitemap import on_page_markdown  # noqa: E402


class SitemapDateTest(unittest.TestCase):
    def lastmod(self, meta):
        page = SimpleNamespace(meta=meta, update_date="build date")
        self.assertEqual(on_page_markdown("text", page), "text")
        return page.update_date

    def test_an_update_wins_over_the_publish_date(self):
        self.assertEqual(self.lastmod({"date": "2026-05-31", "updated": "2026-12-15"}), "2026-12-15")

    def test_a_post_without_updates_uses_its_publish_date(self):
        self.assertEqual(self.lastmod({"date": "2026-12-14"}), "2026-12-14")

    def test_a_page_without_a_date_claims_none(self):
        self.assertEqual(self.lastmod({}), "")


if __name__ == "__main__":
    unittest.main()
