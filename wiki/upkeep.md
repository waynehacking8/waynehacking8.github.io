---
covers:
  - .claude/skills/verify-site/SKILL.md
  - .claude/skills/verify-site/scripts/check.sh
  - .claude/skills/verify-site/scripts/cleanup.sh
  - .claude/skills/verify-site/scripts/doctor.sh
  - .claude/skills/verify-site/scripts/drive.sh
  - .claude/skills/verify-site/scripts/launch.sh
  - .claude/skills/verify-site/scripts/ci/*
  - .github/dependabot.yml
  - .github/workflows/deploy.yml
  - .gitignore
  - CLAUDE.md
  - README.md
  - docs/HANDOFF.md
  - hooks/build.py
  - hooks/versions.py
  - mkdocs.yml
  - requirements.txt
  - tools/state.sh
  - wiki/*
checks:
  - tests/test_wiki.py
  - tests/test_handoff.py
  - tests/test_assets.py
  - tests/test_versions.py
---

# Build, checks and deploy

- `.venv` is a Python 3.12 environment with requirements.txt. Everything runs from the repo root.
- `check.sh` builds the working tree with `mkdocs build --strict`, serves it, runs `outside.py` and every browser check,
  and cleans up. On the Mac ego-browser drives it; elsewhere the Playwright browsers of the skill's `scripts/ci/` do
  (`BROWSER=chromium` or `webkit`). How to use it by hand: the skill verify-site.
- A push to main, a pull request, a run by hand on any branch and the hourly run all go through deploy.yml. A commit that is not
  live yet has to pass the checks in Chromium and in WebKit, the engine of Safari; one that is live passed already, so the
  hourly run only brings the upstream counts up to date. Only main is published.
- WebKit before a push: on any Linux machine with Docker, in a copy of the repo with python3 added to the image of
  deploy.yml, `BROWSER=webkit check.sh FOLDER FEATURE` (`docker run --ipc=host`, FOLDER is a finished build).
- `peaks` runs on the Mac only: GitHub's machines have no graphics chip and draw the turning mountain once a second.
  `readability` measures type, which is the same in both engines, so it runs in Chromium only.
  `speed` slows the network down through a Chromium interface that WebKit does not have.
- GitHub's own cron fires a few times a day, so the hourly run comes from a Cloudflare Worker (the dispatcher in the tools
  of the my-pull-requests repo) as `workflow_dispatch`. Its token expires 2027-11-06; the renewal is in that README.
- `/build.json` says which commit and which run the live site shows (`hooks/build.py`). The deploy reads it back, because
  deploy-pages can report success while Pages keeps an older build of the same commit. When that check fails, push any commit.
- `hooks/versions.py` puts the hash of the content on every link to our scripts and stylesheets. Write no `?v=` by hand.
- lychee checks internal links on the build, those to wayne.is-a.dev too. A directory link needs an index.html.
- Actions are pinned to commits and requirements.txt to versions; Dependabot proposes updates. It does not see the TeX image
  in deploy.yml: bump that by hand when the CV needs a newer one.
- GitHub Pages sends no headers of ours: HSTS, CSP and frame headers cannot be added, and scanners will say so.
- GitHub stops scheduled workflows after 60 days without a push.
