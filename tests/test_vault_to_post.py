"""Figure captions and one-sentence-per-line 中譯 boxes in tools/vault_to_post.py (Lil'Log style,
Wayne 2026-12-14). Run: python -m unittest discover -s tests
"""
import os
import sys
import unittest

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vault_to_post as v  # noqa: E402


class FigureCaptions(unittest.TestCase):
    def test_image_and_italic_caption_become_a_figure(self):
        out = v.figure_captions([
            "![fig_x](/assets/blog/s/fig_x.png){ .pb-diagram }",
            "*Figure 1. Five phases of the job. (Image source: drawn by me from [Sticha, 2026](https://a.b/c).)*",
        ])
        self.assertEqual(out[0], '<figure class="pb-article-hero pb-article-contain">')
        self.assertIn('alt="Five phases of the job."', out[1])
        self.assertIn('class="pb-diagram"', out[1])
        self.assertEqual(out[2], '  <figcaption><strong>Figure 1.</strong> Five phases of the job.'
                         '<span class="pb-cap-src">Image source: drawn by me from '
                         '<a href="https://a.b/c">Sticha, 2026</a>.</span></figcaption>')
        self.assertEqual(out[3], "</figure>")

    def test_image_without_caption_is_unchanged(self):
        lines = ["![a](/x.png)", "", "*just italics*"]
        self.assertEqual(v.figure_captions(lines), lines)


class LineBreaks(unittest.TestCase):
    def test_each_sentence_stays_on_its_own_line(self):
        lines = ["> [!note] 中譯", "> 第一句。", "> 第二句。", "> 第三句。"]
        out = v.convert_callouts(lines, {"中譯"}, {"中譯"})
        self.assertEqual(out[:2], ['??? note "中譯"', ""])
        self.assertEqual(out[2:], ["    第一句。<br>", "    第二句。<br>", "    第三句。"])
        html = markdown.markdown("\n".join(out), extensions=["admonition", "pymdownx.details"])
        self.assertEqual(html.count("<br"), 2)

    def test_tables_lists_and_other_callouts_are_left_alone(self):
        lines = ["> [!note] 中譯", "> | a | b |", "> |---|---|", "> | 1 | 2 |", "> 1. 一", "> 2. 二"]
        self.assertNotIn("<br>", "\n".join(v.convert_callouts(lines, (), {"中譯"})))
        other = ["> [!info] 說明", "> 第一句。", "> 第二句。"]
        self.assertNotIn("<br>", "\n".join(v.convert_callouts(other, (), {"中譯"})))


if __name__ == "__main__":
    unittest.main()
