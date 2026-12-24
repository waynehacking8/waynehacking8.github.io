# wayne.is-a.dev

The personal site of Wei Cheng (Wayne) Chiu, built with [MkDocs Material](https://squidfunk.github.io/mkdocs-material/).

| Folder | What it holds |
| --- | --- |
| `docs/` | the pages and everything that is published |
| `overrides/` | our templates |
| `hooks/` | what the build adds: live counts, icons, figures, versions |
| `cv/` | the source of the CV |
| `tools/` | makes what is in `docs/`: posts, figures, fonts, research |
| `tests/` | the unit tests |
| `wiki/` | how each part works, which files it owns and what checks it |
| `.claude/skills/verify-site/` | the browser checks |

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/mkdocs serve                                # http://127.0.0.1:8000
.venv/bin/python -m unittest discover -s tests
.claude/skills/verify-site/scripts/check.sh           # needs ego-browser, or npm ci in its scripts/ci folder
```

A push to `main` is built, checked and published by `.github/workflows/deploy.yml`.
