"""Blog copy rules as a CI check: every post must pass tools/posts/post_copy.py.

Each rule was broken in a real past commit (Chinese halves and dashes before 403dc51 and fdb1afd,
an sm_120 mention found on 2026-12-08), so the fixtures below mirror those mistakes.
"""
import glob
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "posts"))
import post_copy  # noqa: E402


class PostCopyRules(unittest.TestCase):
    def test_every_post_passes(self):
        bad = []
        for p in sorted(glob.glob(os.path.join(ROOT, "docs/blog/**/*.md"), recursive=True)):
            with open(p, encoding="utf-8") as fh:
                bad += [f"{os.path.basename(p)}:{n}: {rule}: {hit!r}" for n, rule, hit in post_copy.findings(fh.read(), post_copy.skip_for(p))]
        self.assertEqual(bad, [], "\n".join(bad))

    def test_each_rule_fires(self):
        cases = {
            "dash punctuation": "Serving — the fast path",
            "emoji": "## Results \U0001F680",
            "Chinese text (posts are English only)": "*中文版*",
            "workstation GPU model (say Blackwell workstation)": "measured on an RTX PRO 6000 (sm_120)",
            "private CS329Z wiki": "see github.com/bohr109/cs329z-learning-notes",
            "private local detail (paths, wstack, vault, raw copies)": "**Source:** `~/wstack/docs/AUDIT-2026-12.md`",
        }
        for rule, line in cases.items():
            with self.subTest(rule=rule):
                self.assertIn(rule, [r for _, r, _ in post_copy.findings(line)])

    def test_no_post_keeps_chinese(self):
        # Wayne, 2026-12-15: 「把中譯都拿掉」. The vault-copy posts lost their exemption.
        self.assertEqual(post_copy.skip_for("docs/blog/poteto-seven-layers.md"), set())
        hits = [r for _, r, _ in post_copy.findings("> 中譯", post_copy.skip_for("poteto-seven-layers.md"))]
        self.assertEqual(hits, [post_copy.CHINESE])

    def test_cited_chinese_names_pass(self):
        line = "the animated walkthrough by 轩辕的编程宇宙 and the video by 云八云"
        self.assertEqual(list(post_copy.findings(line)), [])
        self.assertIn(post_copy.CHINESE, [r for _, r, _ in post_copy.findings("云八云 說")])

    def test_hyphens_and_plain_text_pass(self):
        ok = "TensorRT-LLM on a Blackwell workstation, 2026-12-08, pass^k and sm_90 kernels"
        self.assertEqual(list(post_copy.findings(ok)), [])

    def test_a_decimal_is_not_the_card(self):
        self.assertEqual(list(post_copy.findings("6,000 tokens take 1.96 GB, and the pool 196 GB")), [])
        self.assertTrue(list(post_copy.findings("one card with 96 GB")))


if __name__ == "__main__":
    unittest.main()
