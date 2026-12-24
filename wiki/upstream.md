---
covers:
  - hooks/patches.py
  - patches.yml
  - docs/patches.md
  - docs/assets/logos/*
  - cv/cv.tex
  - cv/stats.tex
  - docs/cv.pdf
checks:
  - tests/test_patches.py
---

# Upstream patches and the CV

State and every count come live from the feed of the PR wall, <https://prs.wayne.is-a.dev/api/contributions.json>, at each
build: the Patches page, About, llms.txt, JSON-LD and the CV. Type no count into a page. A failed fetch fails the build,
so the last good deploy stays.

- `patches.yml` groups repositories into projects, lists the featured PRs with short titles (`picks`), and names PRs that
  landed outside the merge button. A repository in no project gets its own group; those under `skip` do not count.
- A featured PR that is closed fails the strict build: take it out of `picks`.
- A Reviews link shows only for a project with `reviewed: true`.
- PR_COUNT of the PR wall must stay above the real total, or the page counts too few.
- `python hooks/patches.py cv/stats.tex` writes the counts for the CV. CI builds `cv/cv.tex` with XeLaTeX and puts the
  result over `docs/cv.pdf`; the tracked copy is for local builds.
- The CV is exactly one page or the deploy fails. CI sets it longer than a local `tectonic`: leave 9 pt free at the bottom.
- The role is written in About, Experiences, llms.txt, JSON-LD in overrides/main.html and cv.tex: change them together.
