"""tools/posts/style_check.py: each rule fires on the mistake it names and stays quiet on what it exempts.

The fixtures come from drafts of the agentic KV post (2026-12-15): an entity's semicolon (Q&amp;A)
counted as prose, and a sentence starting with "vLLM's" was not split from the one before it.
"""
import glob
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "posts"))
import style_check  # noqa: E402


def rules(text, kind=0):
    return [r for _, r, _ in style_check.check(text)[kind]]


class Errors(unittest.TestCase):
    def test_semicolon_in_prose(self):
        self.assertIn("semicolon", rules("The pool fills; it evicts.\n"))

    def test_entity_semicolon_is_not_prose(self):
        self.assertEqual(rules("See the [DeepInfer Q&amp;A](https://example.com).\n"), [])

    def test_contrast_template(self):
        self.assertIn("contrast template (X, not Y)", rules("It is a budget, not a guarantee.\n"))

    def test_banned_words(self):
        self.assertIn("filler verb", rules("We leverage the cache.\n"))
        self.assertIn("stock emphasis", rules("It's worth noting that hits are cheap.\n"))

    def test_chinese_bans(self):
        # The agentic KV vault note's 中譯 had 「保留一天而不是31分鐘」 (2026-12-15).
        self.assertIn("contrast template (X而不是Y, X 不等於 Y)", rules("> 保留一天而不是31分鐘。\n"))
        self.assertIn("contrast template (不是X，而是Y)", rules("這不是快取策略，而是介面。\n"))
        self.assertIn("stock conclusion (Chinese)", rules("簡單來說，它是一個池。\n"))
        self.assertEqual(rules("他說「不是X，而是Y」這種句型。\n"), [])

    def test_quotes_code_math_and_references_are_exempt(self):
        text = (
            'The RFC says "a hint; not a lease".\n\n'
            "Set `a; b` and \\(x; y\\).\n\n"
            "## References\n\n1. A paper; another paper.\n"
        )
        self.assertEqual(rules(text), [])

    def test_title_case_name_is_not_a_contrast(self):
        self.assertEqual(rules("Test Behavior, Not Implementation asks for observable checks.\n"), [])

    def test_html_table_is_exempt(self):
        text = "<table>\n<tr><td>Test Behavior, Not Implementation</td></tr>\n</table>\n"
        self.assertEqual(rules(text), [])


class Posts(unittest.TestCase):
    def test_every_post_has_no_errors(self):
        bad = []
        for p in sorted(glob.glob(os.path.join(ROOT, "docs/blog/**/*.md"), recursive=True)):
            with open(p, encoding="utf-8") as fh:
                errors, _ = style_check.check(fh.read())
            bad += [f"{os.path.basename(p)}:{n}: {rule}: {hit}" for n, rule, hit in errors]
        self.assertEqual(bad, [], "\n".join(bad))


class Warnings(unittest.TestCase):
    def test_long_sentence(self):
        long = " ".join(["word"] * 30) + ".\n"
        self.assertTrue(any(r.startswith("sentence of 30") for r in rules(long, 1)))

    def test_lowercase_sentence_start_still_splits(self):
        text = ("UMBP keeps the inclusive copies and removes the blind spot with touch. "
                "vLLM's connector reports each GPU prefix hit to the pool, which marks those blocks.\n")
        self.assertEqual(rules(text, 1), [])

    def test_abbreviation_does_not_split(self):
        self.assertEqual(style_check.sentences("Use a pool, e.g. UMBP. It works."),
                         ["Use a pool, e.g. UMBP.", "It works."])

    def test_question_only_in_exercises(self):
        self.assertIn("question outside Exercises", rules("Why does it work?\n", 1))
        self.assertEqual(rules("## Exercises\n\n1. Why does it work?\n", 1), [])

    def test_every_formula_is_listed(self):
        for line in (r"It lasts \(C / W\) hours.", "It is:\n\n$$\nR = C / W\n$$", "It lasts `R = C / W` hours."):
            with self.subTest(line):
                self.assertIn("formula", rules(line + "\n", 1))
        for line in ("It costs $5 and $6.", "Set `n = 4`.", "```\nR = C / W\n```"):
            with self.subTest(line):
                self.assertNotIn("formula", rules(line + "\n", 1))


if __name__ == "__main__":
    unittest.main()
