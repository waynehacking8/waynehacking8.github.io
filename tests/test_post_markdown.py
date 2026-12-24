"""Posts must not rely on CommonMark list rules that Python-Markdown reads differently.

On 2026-12-09, 30 lists in the two vault posts were glued into paragraphs, and pp-intro had
flattened sublists and code blocks run into list text, all with a green build. Each fixture
below is one of those real cases. Fix a failing post with: python3 tools/posts/md_compat.py POST.md
"""
import glob
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "posts"))
import md_compat  # noqa: E402


class PostMarkdown(unittest.TestCase):
    def test_every_post_is_already_compatible(self):
        bad = []
        for p in sorted(glob.glob(os.path.join(ROOT, "docs/blog/**/*.md"), recursive=True)):
            with open(p, encoding="utf-8") as fh:
                body = md_compat.split_front_matter(fh.read())[1].split("\n")
            if md_compat.fix(body) != body:
                bad.append(os.path.basename(p))
        self.assertEqual(bad, [], "run: python3 tools/posts/md_compat.py " + " ".join(bad))

    def test_list_under_text_gets_a_blank_line(self):
        self.assertEqual(md_compat.fix(["Parameters:", "- a", "- b"]), ["Parameters:", "", "- a", "- b"])

    def test_nested_items_use_four_spaces(self):
        self.assertEqual(md_compat.fix(["1. a", "   1. b", "2. c"]), ["1. a", "    1. b", "2. c"])

    def test_code_block_in_item_moves_to_item_content(self):
        src = ["1. **x**", "   - y", "   ```cpp", "   f();", "   ```"]
        self.assertEqual(md_compat.fix(src), ["1. **x**", "    - y", "", "    ```cpp", "    f();", "    ```"])

    def test_code_block_and_table_under_text_get_a_blank_line(self):
        self.assertEqual(md_compat.fix(["Run:", "```", "x", "```"]), ["Run:", "", "```", "x", "```"])
        self.assertEqual(md_compat.fix(["Table:", "| a |", "|---|"]), ["Table:", "", "| a |", "|---|"])

    def test_plain_text_is_untouched(self):
        src = ["# Title", "", "Text with 2026-12-09 and a - dash.", "", "- a", "- b", "", "After."]
        self.assertEqual(md_compat.fix(src), src)


if __name__ == "__main__":
    unittest.main()
