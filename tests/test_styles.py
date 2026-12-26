"""hooks/styles.py: a page carries the rules it needs, and the full stylesheets come behind it.
Run: python -m unittest discover -s tests
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hooks"))
from styles import needed, on_post_build, squeeze  # noqa: E402

NAMES = {"body", "a", "card", "open", "p"}


class Styles(unittest.TestCase):
    def test_only_rules_for_what_is_there(self):
        for css, kept in {
            ".card{x:1}.gone{x:1}": ".card{x:1}",
            ".gone,.card a:hover{x:1}": ".card a:hover{x:1}",
            ".card:not(.gone){x:1}": ".card:not(.gone){x:1}",
            ":is(.gone,.card) > p{x:1}:is(.gone,.lost) p{x:1}": ":is(.gone,.card) > p{x:1}",
            'a[href=".gone"]::before{content:"}"}': 'a[href=".gone"]::before{content:"}"}',
            "@media (width<9px){.gone{x:1}}@media (width<9px){p{x:1}}": "@media (width<9px){p{x:1}}",
            "@media print{p{x:1}}": "",
            "/* .card{ */p{x:1}": "p{x:1}",
        }.items():
            self.assertEqual(needed(css, NAMES), kept, css)

    def test_what_nothing_reads_goes(self):
        css = "p{--a:var(--b);--b:1;--c:url(\"data:x;y\");--d:2;color:var(--d)}@keyframes go{to{x:1}}@keyframes on{to{x:1}}a{animation:on 1s}"
        self.assertEqual(squeeze(css, set()), "p{--d:2;color:var(--d)}@keyframes on{to{x:1}}a{animation:on 1s}")
        self.assertIn("--a:var(--b);--b:1", squeeze(css, {"--a"}))

    def test_a_page_waits_for_no_stylesheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp)
            (site / "css").mkdir()
            (site / "blog").mkdir()
            (site / "css/a.css").write_text('.card{background:url("../b.png")}.made{x:1}.gone{x:1}')
            (site / "own.js").write_text('e.className = "made"')
            (site / "blog/index.html").write_text(
                '<head>\n  <link rel="stylesheet" href="../css/a.css?v=1">\n</head><p class="card"></p><script src="../own.js"></script>')
            on_post_build({"site_dir": tmp})
            page = (site / "blog/index.html").read_text()
            self.assertIn('<style id="pb-first">.card{background:url("/b.png")}.made{x:1}</style>', page)
            self.assertIn('<link rel="stylesheet" data-late="../css/a.css?v=1" media="print">', page)
            self.assertEqual(page.count('href="../css/a.css?v=1"'), 1)
            self.assertIn('<noscript><link rel="stylesheet" href="../css/a.css?v=1"></noscript>', page)


if __name__ == "__main__":
    unittest.main()
