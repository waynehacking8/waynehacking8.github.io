# waynehacking8.github.io

Personal website / portfolio for **Wei Cheng (Wayne) Chiu** — built with
[MkDocs Material](https://squidfunk.github.io/mkdocs-material/).

Structure: About · Experiences · Publications · Projects · Talks · Patches · Blog.

## Run locally
```bash
python3.12 -m venv .venv && source .venv/bin/activate   # Python 3.12; 3.9 cannot install requirements.txt
pip install -r requirements.txt
mkdocs serve            # http://127.0.0.1:8000
```

## Verify
`.claude/skills/verify-site/` builds the working tree, serves it on a local port and drives
it in ego-browser (table of contents, blog filter, translation boxes, readability audit),
keeping screenshots and results under `verification/runs/`. Start with its `SKILL.md`.

## Deploy
A push to `main` triggers `.github/workflows/deploy.yml`, which builds the site with
`mkdocs build --strict` and publishes it with `actions/deploy-pages`. The published site is
https://wayne.is-a.dev/.
