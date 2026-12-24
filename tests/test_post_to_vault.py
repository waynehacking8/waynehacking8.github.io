"""tools/posts/post_to_vault.py: units, 中譯 callouts, figures, boxes and the references split.

The list case comes from the agentic KV vault note (2026-12-15): a Chinese line right after a list
in a callout was glued onto the last list item.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "posts"))
import post_to_vault as ptv  # noqa: E402

POST = """---
description: "x"
---

# Title

A paragraph with \\(T = C/R\\).

$$
T = \\frac{C}{R}
$$

<figure class="pb-article-hero">
  <img src="/assets/blog/demo/fig_a.png" width="10" height="10" alt="a">
  <figcaption><strong>Figure 1.</strong> A caption.<span class="pb-cap-src">Source: <a href="https://e.com">E 2026</a>.</span></figcaption>
</figure>

!!! example "Worked example 1: one"
    1. Step one.
    2. Step two.

## Citation

> cite

## References

1. A reference &amp; more.
"""

ZH = """=== u001
標題

=== u002
一段，含 $T = C/R$。

=== u003
**圖 1.** 說明。

=== u004
1. 第一步。
2. 第二步。
結論。
"""


class Units(unittest.TestCase):
    def test_ids_skip_math_and_stop_at_citation(self):
        got = [(u, k) for u, k, _ in ptv.units(POST) if u]
        self.assertEqual(got, [("u001", "head"), ("u002", "para"), ("u003", "figure"), ("u004", "box")])


class Shift(unittest.TestCase):
    def test_ids_from_start_move_and_earlier_ones_stay(self):
        zh = "=== u001\n一\n\n=== u002\n二\n\n=== u010\n十\n"
        self.assertEqual(ptv.shift(zh, 2, 1), "=== u001\n一\n\n=== u003\n二\n\n=== u011\n十\n")
        self.assertEqual(ptv.shift(ptv.shift(zh, 2, 1), 3, -1), zh)


class Build(unittest.TestCase):
    def setUp(self):
        self.out, self.missing, self.extra = ptv.build(POST, ZH, "HEAD", "## References\n\n@@REFS@@", "att/demo")

    def test_complete(self):
        self.assertEqual((self.missing, self.extra), ([], []))

    def test_inline_math_and_callout(self):
        self.assertIn("A paragraph with $T = C/R$.\n\n> [!note] 中譯\n> 一段，含 $T = C/R$。", self.out)

    def test_figure_embed_and_source(self):
        self.assertIn("![[att/demo/fig_a.png]]", self.out)
        self.assertIn("*Source: [E 2026](https://e.com).*", self.out)

    def test_box_with_nested_translation_and_list_break(self):
        self.assertIn("> [!example] Worked example 1: one", self.out)
        self.assertIn("> > 2. 第二步。\n> >\n> > 結論。", self.out)

    def test_references_go_to_tail(self):
        self.assertTrue(self.out.rstrip().endswith("1. A reference & more."))
        self.assertNotIn("> cite", self.out)

    def test_missing_unit_is_reported(self):
        _, missing, _ = ptv.build(POST, ZH.split("=== u004")[0], "H", "T", "att")
        self.assertEqual(missing, ["u004"])


if __name__ == "__main__":
    unittest.main()
