---
name: verify-site
description: Check Wayne's personal site (wayne.is-a.dev) the way its readers meet it, and keep evidence. Use after any change to the site (templates, scripts, styles, hooks, mkdocs.yml, icons, a post or its picture), before a push to main, and after a deploy on the live site. Opens every page as computer, phone, less motion and no JavaScript, drives each interactive part, and checks what the tab, the home screen, share cards and search show.
---

# verify-site

What each part of the site does, which files it owns and its traps are in the wiki, `wiki/README.md`. A check has the name of
its wiki page or stands on it under `checks`.

## Check

```bash
.claude/skills/verify-site/scripts/check.sh                 # everything, on a build of the working tree
.claude/skills/verify-site/scripts/check.sh peaks climb     # only these
.claude/skills/verify-site/scripts/check.sh live readers    # the live site, after the deploy finished
```

It builds, serves, drives and cleans up by itself. A failed check says what it saw and, where the behaviour follows a
standard, which one. Run one at a time: `peaks` measures frame rates. CI runs the others in Chromium and WebKit before a deploy; `peaks` has only this Mac.

## Look at a build yourself

`launch.sh PORT` serves a copy of the build, so run it again after an edit. `doctor.sh PORT` says which commit it shows,
`drive.sh BASE SCRIPT.mjs DIR` runs a script of your own on it, `cleanup.sh PORT` stops it. Never stop a server by name: it
may belong to another session.

## Writing a check

1. Drive the reader's path: load, scroll, click, drag. No calls into the scripts of the site. Record the state after each action.
2. Desktop is 1470 px wide, phone 390 px. Load pages with `?nc=<time>`, so no copy is served from a cache. Prefer the `pb-`
   classes and `data-` attributes to what Material generates.
3. The script prints one JSON line last: `{ pass, checks: [{ name, ok, detail }] }`. It uses only what ego-browser and
   `scripts/ci/browser.mjs` both have.
4. It counts once it has failed on the fault it is for: plant the fault, run it, take the fault out.
5. Boxes are measured, looks are not: look at the screenshots in `verification/runs/` (git-ignored).
