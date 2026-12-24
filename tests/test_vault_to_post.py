"""Figure captions (Lil'Log style, Wayne 2026-12-14) and the private-quote check in
tools/posts/vault_to_post.py. Run: python -m unittest discover -s tests
"""
import os
import sys
import unittest

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "posts"))
import vault_to_post as v  # noqa: E402


class FigureCaptions(unittest.TestCase):
    def test_image_and_italic_caption_become_a_figure(self):
        out = v.figure_captions([
            "![fig_x](/assets/blog/s/fig_x.svg)",
            "*Figure 1. Five phases of the job. (Image source: drawn by me from [Sticha, 2026](https://a.b/c).)*",
        ])
        self.assertEqual(out[0], '<figure class="pb-article-hero pb-article-contain">')
        self.assertIn('alt="Five phases of the job."', out[1])
        self.assertIn('<img src="/assets/blog/s/fig_x.svg" alt=', out[1])
        self.assertEqual(out[2], '  <figcaption><strong>Figure 1.</strong> Five phases of the job.'
                         '<span class="pb-cap-src">Image source: drawn by me from '
                         '<a href="https://a.b/c">Sticha, 2026</a>.</span></figcaption>')
        self.assertEqual(out[3], "</figure>")

    def test_image_without_caption_is_unchanged(self):
        lines = ["![a](/x.png)", "", "*just italics*"]
        self.assertEqual(v.figure_captions(lines), lines)


class OwnFigures(unittest.TestCase):
    """The post shows the site's drawing of a figure, whatever the note shows."""

    SLUG, NAME = "poteto-seven-layers", "fig_poteto_overnight"

    def test_a_figure_without_a_caption_gets_its_words(self):
        self.assertEqual(v.name_drawings(f"a\n\n![[{self.NAME}.svg]]\n\nb", [f'{self.NAME}=A "loop".'], self.SLUG),
                         f'a\n\n<figure>\n  <img src="/assets/blog/{self.SLUG}/{self.NAME}.svg" alt="A &quot;loop&quot;.">\n</figure>\n\nb')

    def test_words_or_a_drawing_that_is_missing_stop_the_copy(self):
        with self.assertRaises(SystemExit):
            v.name_drawings("no figure here", [f"{self.NAME}=A loop."], self.SLUG)
        with self.assertRaises(SystemExit):
            v.drawing(self.SLUG, "fig_missing")


class VaultFiles(unittest.TestCase):
    """A link or an embed names a file by its name or by the end of its path."""

    def setUp(self):
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for path in ("a/one/SKILL.md", "a/two/SKILL.md", "b/attachments/pic.png", ".trash/pic.png"):
            os.makedirs(os.path.dirname(os.path.join(tmp.name, path)), exist_ok=True)
            open(os.path.join(tmp.name, path), "w").close()
        self.vault = v.Vault(tmp.name)

    def test_found_by_name_by_path_end_and_by_full_path(self):
        self.assertEqual(self.vault.find("pic.png"), "b/attachments/pic.png")
        self.assertEqual(self.vault.find("one/SKILL"), "a/one/SKILL.md")
        self.assertEqual(self.vault.find("a/two/SKILL"), "a/two/SKILL.md")
        self.assertIsNone(self.vault.find("other"))

    def test_a_name_of_two_files_stops_the_copy(self):
        with self.assertRaises(SystemExit):
            self.vault.find("SKILL")


class PrivateQuotes(unittest.TestCase):
    """A post never quotes a vault mirror of a private source (post_copy.PRIVATE_SOURCES)."""

    def setUp(self):
        import tempfile
        self.vault = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.vault, "wiki"))
        with open(os.path.join(self.vault, "wiki/page.md"), "w", encoding="utf-8") as fh:
            fh.write('---\nsource: https://github.com/bohr109/cs329z-learning-notes/x.md\n---\n'
                     'Threat modeling starts with what you are building.\n')
        with open(os.path.join(self.vault, "wiki/public.md"), "w", encoding="utf-8") as fh:
            fh.write('---\nsource: https://example.com/post\n---\nThreat modeling starts with what you are building.\n')

    def test_quote_from_private_mirror_is_found(self):
        lines = ['It says "Threat modeling starts with what you are building."']
        self.assertEqual(v.private_quotes(lines, self.vault, {"wiki/page"}),
                         ["Threat modeling starts with what you are building."])

    def test_public_source_and_paraphrase_pass(self):
        self.assertEqual(v.private_quotes(['"Threat modeling starts with what you are building."'], self.vault, {"wiki/public"}), [])
        self.assertEqual(v.private_quotes(["Threat modeling starts from the system you build."], self.vault, {"wiki/page"}), [])
