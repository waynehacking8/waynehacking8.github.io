# wayne.is-a.dev

Wayne's personal site: MkDocs Material with our own templates, scripts and styles. `tools/state.sh` says what is live;
[docs/HANDOFF.md](docs/HANDOFF.md) is the open work.

Before a change, read [wiki/README.md](wiki/README.md) and the page of the thing you change. The page names its files, its
checks and its traps. In the same commit, bring the page up to date. A new thing gets a page and a line in the index.

Done means all three:

1. `.venv/bin/python -m unittest discover -s tests`
2. `.claude/skills/verify-site/scripts/check.sh`, which opens every page as each kind of reader
3. for anything that shows: you looked at it at computer and phone width, still and moving

What holds each rule:

| Rule | Held by |
| --- | --- |
| Every page works for computer, phone, less motion, no JavaScript | `check.sh readers` |
| Tab, home screen, share card, search and crawlers are right on every page | `outside.py`, on the build and on the live site |
| Every file has a wiki page, every post a picture, every check a page | `tests/test_wiki.py` |
| A page shows its text before its stylesheets arrive, looks the same after them, and stays light | `check.sh first-styles` and `check.sh speed` |
| A picture, a bar, a filter does what its page says | the check of its name in `check.sh` |
| Text of posts: English, no dashes, no stock phrases, sound Markdown | `tests/test_post_*.py`, `tests/test_style_check.py` |
| No unused picture, script or stylesheet, no tool without its use, no px sizes | `tests/test_assets.py`, `tests/test_wiki.py`, `tests/test_css_units.py` |
| A build that fails a check is not published, and what is live is what was built. The turning mountain (`peaks`) is the exception: only the Mac can check it | `.github/workflows/deploy.yml` |

A mistake that can come back becomes a check in one of these, proven by planting it once. A line of prose is for what no
program can hold:

- Wayne's word comes before every push, and before that he sees a picture of what will show.
- Pictures are made with professional tools and models and teach by being handled. The look: [wiki/pages.md](wiki/pages.md).
- The repo is public: no private note, customer or colleague in it.
