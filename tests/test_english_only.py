"""tools/posts/english_only.py: posts lose their Chinese and keep their English, figures and tables.

Wayne, 2026-12-15: 「把中譯都拿掉」. The fixtures are shapes from the seven bilingual posts: 中譯
boxes (one holding a table of links), heading subtitles, a figure with a Chinese caption, a
bilingual table header, a 中譯 table column and a bilingual HTML table.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "posts"))
import english_only as eo  # noqa: E402


def run(text):
    return "\n".join(eo.strip(text.split("\n")))


class Drops(unittest.TestCase):
    def test_translation_box_and_subtitle(self):
        text = ("## Tools and skills\n*Tool、skill 和 MCP*\n\nAn English paragraph.\n\n"
                '??? note "中譯"\n\n    | 技能 | 教材 |\n    |---|---|\n    | Eval | [Intro](https://e.com) |\n\nNext.\n')
        self.assertEqual(run(text), "## Tools and skills\n\nAn English paragraph.\n\nNext.\n")

    def test_chinese_answer_inside_question_box(self):
        text = ('??? question "1. Why?"\n\n    Because the clause is not grounded.\n\n'
                "    預測下一個 token 碰上知識的缺口，條款沒有根據。\n")
        self.assertEqual(run(text), '??? question "1. Why?"\n\n    Because the clause is not grounded.\n')

    def test_chinese_only_box_goes_whole(self):
        self.assertEqual(run('??? info "閱讀說明"\n\n    1. 英文在上，中譯在下。\n\nText.\n'), "Text.\n")


class Keeps(unittest.TestCase):
    def test_figure_stays_when_its_caption_goes(self):
        text = "![router](/assets/r.jpg)\n*[pstack guide 02](https://g.com) 插圖*\n"
        self.assertEqual(run(text), "![router](/assets/r.jpg)\n")

    def test_br_halves_and_columns(self):
        text = ("| Number | What it measures<br>代表什麼 |\n|---|---|\n| 3T | Parameters |\n\n"
                "| Group | Term | 中譯 |\n|---|---|---|\n| Core | Skill | 技能 |\n")
        self.assertEqual(run(text), "| Number | What it measures |\n|---|---|\n| 3T | Parameters |\n\n"
                                    "| Group | Term |\n|---|---|\n| Core | Skill |\n")

    def test_glossary_with_chinese_definitions_goes_with_its_heading(self):
        text = ("## Words\n\nIntro.\n\n### Glossary\n\n#### Evals\n\n| Term | 中譯 |\n|---|---|\n"
                "| Ablation | 消融實驗 |\n\n## Next\n\nText.\n")
        self.assertEqual(run(text), "## Words\n\nIntro.\n\n## Next\n\nText.\n")

    def test_html_table(self):
        # The explanation column carries English with a Chinese subtitle that may hold <code>; a
        # Chinese-only column would vanish whole (2026-12-15, tests/test_post_tables.py).
        text = ("<table>\n<thead><tr><th>領域 Field</th><th>詞 Word</th><th>白話解釋 Explanation</th></tr></thead>\n"
                "<tr><td rowspan=\"2\"><b>Game feel</b><br><span>遊戲手感</span></td><td>coyote time</td>"
                "<td>Changes <code>&lt;</code> to <code>&lt;=</code>.<br><span>把 <code>&lt;</code> 改成 <code>&lt;=</code></span></td></tr>\n</table>\n")
        self.assertEqual(run(text), "<table>\n<thead><tr><th>Field</th><th>Word</th><th>Explanation</th></tr></thead>\n"
                                    "<tr><td rowspan=\"2\"><b>Game feel</b></td><td>coyote time</td>"
                                    "<td>Changes <code>&lt;</code> to <code>&lt;=</code>.</td></tr>\n</table>\n")

    def test_english_with_a_chinese_name_and_code(self):
        text = "## The engines in 云八云's video\n\nRun it:\n\n```\n\n\nx = '中文'\n```\n"
        self.assertEqual(run(text), text)


if __name__ == "__main__":
    unittest.main()
