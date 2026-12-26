"""hooks/pictures.py: a picture gets copies that exist, at the size its place shows, and keeps its full file as src.
Run: python -m unittest discover -s tests
"""
import re
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hooks"))
from pictures import on_post_build, place, sizes_of  # noqa: E402

CARD = '<a class="pb-post-card" href="x/"><span><img src="/assets/blog/a.png"></span></a>'


class Pictures(unittest.TestCase):
    def test_copies_exist_and_the_full_file_stays(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp)
            for folder in ("assets/blog", "assets/logos"):
                (site / folder).mkdir(parents=True)
            Image.new("RGB", (1000, 500), "white").save(site / "assets/blog/a.png")
            Image.new("RGBA", (300, 300)).save(site / "assets/logos/l.png")
            (site / "index.html").write_text(CARD + '<img src="assets/logos/l.png" width="64">')
            on_post_build({"site_dir": tmp})
            page = (site / "index.html").read_text()
            self.assertIn('src="/assets/blog/a.png"', page)
            self.assertIn('width="1000" height="500"', page)
            offered = re.findall(r"/(assets/\S+) (\d+)w", page)
            self.assertEqual([w for _, w in offered], ["240", "480", "720", "1000"])
            for path, width in offered:
                with Image.open(site / path) as im:
                    self.assertEqual(im.size, (int(width), int(width) // 2))
            with Image.open(site / re.search(r'src="(assets/logos/[^"]+)"', page)[1]) as im:
                self.assertEqual(im.size, (96, 96))

    def test_the_place_of_a_picture(self):
        card, src = CARD.split("<img")[0], "/assets/blog/a.png"
        home = '<section class="pb-latest"><ul><li>'
        self.assertEqual(place(card, src), "first")
        self.assertEqual(place(CARD + card, src), "card")
        self.assertEqual(place(CARD + "<p>", src), "post")
        self.assertEqual(place(home, src), "latest-first")
        self.assertEqual(place(home + "<img></li><li>", src), "latest")

    def test_a_wide_cover_is_asked_for_wider_than_its_card(self):
        self.assertEqual(sizes_of("card", 32 / 9), "(max-width: 40em) calc(2.00 * 120px), calc(2.00 * 220px)")
        self.assertEqual(sizes_of("card", 16 / 9), "(max-width: 40em) 120px, 220px")


if __name__ == "__main__":
    unittest.main()
