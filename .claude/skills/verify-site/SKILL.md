---
name: verify-site
description: Drive Wayne's personal site (wayne.is-a.dev, MkDocs Material with the pb overrides) the way a reader does and keep evidence. Use after any change to overrides/, docs/javascripts/, docs/stylesheets/, mkdocs.yml or a blog post's layout, before pushing to main, and after a deploy to check the live site. Covers the turning mountain drawings, the climb, the article table of contents, the blog topic filter, English-only posts (no 中譯 boxes), the drawn figures and the readability audit.
---

# verify-site

The site is static: `mkdocs build --strict` writes HTML, and pb-filter.js adds the behaviour (soft
navigation, the contents bar of a post, the climb, the opening pictures of posts, the blog filter, phone tables). Verification builds the
working tree, serves the build on a port this run owns, drives it in ego-browser, and keeps
screenshots and JSON results. The feature map is in `features/README.md`.

## Check

```bash
.claude/skills/verify-site/scripts/check.sh                 # everything, on a build of the working tree
.claude/skills/verify-site/scripts/check.sh peaks climb     # only these features
.claude/skills/verify-site/scripts/check.sh live peaks      # the live site, after the deploy finished
```

It builds, serves, drives and cleans up by itself. A failed check says what it saw and, where the behaviour follows a
standard, which one. Run one check at a time: `peaks` measures frame rates.

## Look at a build yourself

`launch.sh PORT` serves a copy of the build, so run it again after an edit. `doctor.sh PORT` says which commit it shows,
`drive.sh BASE SCRIPT.mjs DIR` runs a script of your own on it, `cleanup.sh PORT` stops it. Never stop a server by name: a
`python3 -m http.server` on 8765 may belong to another session.

## Evidence

Evidence goes to `verification/runs/<date>-<time>-<feature>/` (git-ignored): the JSON result, the full
ego-browser log and screenshots. Proof standards:

1. Drive the reader's path: load the page, scroll, click the card, the button or the box title. No
   calls into pb-filter.js internals.
2. Record the state after each action, not only the final screen: the scripts check after every step.
3. A layout claim needs a screenshot looked at by eye; the checks measure boxes, not looks.
4. A new check must fail on the broken build before it counts: build the old commit into another run
   (or `git show OLD:path` into a scratch copy) and drive it once.
5. To keep a run's result in the repo, write a dated `verification/<topic>-<date>.md` that quotes the
   JSON and names the screenshots, as the existing files there do.

## Older checks

The Playwright specs in `verification/*.spec.js` and `toc-patches.spec.js` are older checks that need
`@playwright/test` and a browser Playwright can launch; on the Mac use the ego-browser scripts.
