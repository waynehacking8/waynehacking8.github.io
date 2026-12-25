import html
import re
import sys
import unittest
from pathlib import Path

import markdown

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hooks"))
from patches import _render, build, cv_macros, tally  # noqa: E402

CONFIG = {
    "skip": ["Study/notes"],
    "projects": [
        {"name": "vLLM", "url": "u", "logo": "l", "reviewed": True, "repos": {"vllm-project/vllm": None, "vllm-project/llm-compressor": "llm-compressor"}},
        {"name": "NVIDIA", "url": "u", "logo": "l", "repos": {"NVIDIA/cutlass": "CUTLASS"}},
        {"name": "Empty", "url": "u", "logo": "l", "repos": {"x/y": None}},
    ],
    "landed": {"https://github.com/pytorch/pytorch/pull/1": "landed as `abc`"},
    "picks": {
        "https://github.com/vllm-project/vllm/pull/2": "Short two",
        "https://github.com/vllm-project/vllm/pull/1": "Short one",
        "https://github.com/vllm-project/llm-compressor/pull/3": "Compressor",
        "https://github.com/NVIDIA/cutlass/pull/4": "Cutlass",
        "https://github.com/vllm-project/vllm/pull/9": "Now closed",
        "https://github.com/pytorch/pytorch/pull/1": "Landed fix",
    },
}


def pr(repo, n, state):
    return {"repo": repo, "url": f"https://github.com/{repo}/pull/{n}", "title": f"Raw {n}", "state": state}


FEED = {
    "generatedAt": "2026-11-05T13:13:14.536Z",
    "user": {"username": "Me"},
    "prs": [
        pr("me/own-lab", 8, "merged"),
        pr("study/notes", 6, "merged"),
        pr("vllm-project/vllm", 1, "merged"),
        pr("vllm-project/vllm", 2, "open"),
        pr("vllm-project/vllm", 5, "draft"),
        pr("vllm-project/vllm", 9, "closed"),
        pr("vllm-project/llm-compressor", 3, "merged"),
        pr("NVIDIA/cutlass", 4, "open"),
        pr("new-org/new-repo", 7, "open"),
    ],
}


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.body, self.warnings = build(CONFIG, FEED)

    def section(self, name):
        start = self.body.index(f">{name}</a>")
        end = self.body.find('<section class="pb-split', start)
        return self.body[start:end if end != -1 else None]

    def test_totals_count_every_pr_and_landed_ones(self):
        # merged: vllm#1, compressor#3, landed pytorch#1; review: vllm#2, #5 draft, cutlass#4, new#7
        stats = tally(CONFIG, FEED)
        self.assertEqual((stats["merged"], stats["review"]), (3, 4))

    def test_state_comes_from_the_feed_not_the_config(self):
        vllm = self.section("vLLM")
        merged, review = vllm.split(">In review<")
        self.assertIn("[Short one](https://github.com/vllm-project/vllm/pull/1)", merged)
        self.assertIn("[Short two](https://github.com/vllm-project/vllm/pull/2)", review)

    def test_project_line_counts_unpicked_prs_and_names_sub_repos(self):
        self.assertIn("2 merged</a>, 2 in review, including llm-compressor", self.section("vLLM"))
        self.assertIn("1 in review across CUTLASS", self.section("NVIDIA"))
        self.assertIn("[Compressor](https://github.com/vllm-project/llm-compressor/pull/3) (llm-compressor)", self.section("vLLM"))

    def test_claimed_project_links_live_github_searches(self):
        vllm = self.section("vLLM")
        self.assertIn("https://github.com/search?type=pullrequests&q=is%3Apr+is%3Amerged+author%3Ame+repo%3Avllm-project/vllm+repo%3Avllm-project/llm-compressor", vllm)
        self.assertIn("reviewed-by%3Ame+-author%3Ame", vllm)
        self.assertNotIn("github.com/search", self.section("new-org/new-repo"))

    def test_no_link_to_an_empty_search(self):
        self.assertNotIn("is%3Amerged", self.section("NVIDIA"))  # nothing merged there

    def test_review_link_only_for_projects_marked_reviewed(self):
        self.assertIn(">Reviews</a>", self.section("vLLM"))
        self.assertNotIn(">Reviews</a>", self.section("NVIDIA"))

    def test_closed_pick_is_dropped_with_a_warning(self):
        self.assertNotIn("Now closed", self.body)
        self.assertEqual(self.warnings, ["pick not open or merged, skipped: https://github.com/vllm-project/vllm/pull/9"])

    def test_landed_pr_counts_as_merged_with_its_note(self):
        self.assertIn("[Landed fix](https://github.com/pytorch/pytorch/pull/1), landed as `abc`", self.body)

    def test_unclaimed_repo_gets_its_own_group_and_empty_projects_vanish(self):
        self.assertIn("[Raw 7](https://github.com/new-org/new-repo/pull/7)", self.section("new-org/new-repo"))
        self.assertNotIn(">Empty</a>", self.body)


    def test_empty_feed_fails_instead_of_publishing_zeros(self):
        with self.assertRaises(ValueError):
            build(CONFIG, {**FEED, "prs": [pr("me/own-lab", 8, "merged")]})

    def test_raw_titles_stay_text(self):
        for title in ("Fix <T> in [x]", r"a\](javascript:alert(1)) [b", r"\<img src=x onerror=alert(1)>", "`a` *b* __c__ &lt;"):
            with self.subTest(title):
                url = "https://github.com/other/repo/pull/1"
                body, _ = build(CONFIG, {**FEED, "prs": [{"repo": "other/repo", "url": url, "title": title, "state": "open"}]})
                page = markdown.markdown(body, extensions=["md_in_html"])
                link = re.search(r"<li>(.*?)</li>", page, re.S)[1]
                self.assertEqual(re.findall(r"<[^>]*>", link), [f'<a href="{url}">', "</a>"])
                self.assertEqual(html.unescape(re.sub(r"<[^>]*>", "", link)), title)

    def test_cv_macros_name_projects_and_count_per_repo(self):
        tex = cv_macros(tally(CONFIG, FEED))
        self.assertIn(r"\newcommand{\upstreammerged}{3}", tex)
        # vLLM's 2 merged are one per repo, pytorch/pytorch 1 (landed); NVIDIA has none merged.
        self.assertIn(r"\newcommand{\upstreamgroups}{vLLM (1) $\cdot$ llm-compressor (1) $\cdot$ pytorch/pytorch (1)}", tex)
        self.assertIn(r"\newcommand{\upstreamwhere}{vLLM and pytorch/pytorch}", tex)

    def test_prs_into_my_own_repos_are_not_patches(self):
        self.assertNotIn("own-lab", self.body)

    def test_skipped_repos_are_neither_shown_nor_counted(self):
        self.assertNotIn("study/notes", self.body)
        self.assertEqual(tally(CONFIG, FEED)["merged"], 3)


class SourceTest(unittest.TestCase):
    def test_cv_has_no_control_characters(self):
        # A "\b" written through a non-raw string once turned \begin into a
        # backspace and broke the CI LaTeX build.
        tex = (Path(__file__).resolve().parent.parent / "cv" / "cv.tex").read_text(encoding="utf-8")
        self.assertEqual([c for c in tex if ord(c) < 32 and c not in "\n\r\t"], [])


if __name__ == "__main__":
    unittest.main()
