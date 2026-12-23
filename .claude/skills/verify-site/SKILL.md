---
name: verify-site
description: Drive Wayne's personal site (wayne.is-a.dev, MkDocs Material with the pb overrides) the way a reader does and keep evidence. Use after any change to overrides/, docs/javascripts/, docs/stylesheets/, mkdocs.yml or a blog post's layout, before pushing to main, and after a deploy to check the live site. Covers the article table of contents, the blog topic filter, English-only posts (no 中譯 boxes), the drawn figures and the readability audit.
---

# verify-site

The site is static: `mkdocs build --strict` writes HTML, and pb-filter.js adds the behaviour (soft
navigation, the contents bar of a post, the climb, the blog filter, phone tables). Verification builds the
working tree, serves the build on a port this run owns, drives it in ego-browser, and keeps
screenshots and JSON results. The feature map is in `features/README.md`.

## Launch

Needs `mkdocs` from the repo's `.venv` (Python 3.12 with `requirements.txt`; the Mac's system python3 3.9
cannot install it) and network access (the build hook `hooks/patches.py` fetches the PR wall data).

```bash
.claude/skills/verify-site/scripts/launch.sh 8790
```

It refuses a port that is already in use, builds with `--strict` into `$TMPDIR/verify-site/8790/site`,
starts a small Python file server on 127.0.0.1:8790, and prints the run directory once `/sitemap.xml`
answers. A failed build leaves `build.log` in the run directory. Pick another port for a second run.

## Doctor

```bash
.claude/skills/verify-site/scripts/doctor.sh 8790
```

Read-only. One OK line names the server pid, the commit the build came from, how many uncommitted files
the working tree had at build time, and the site directory. It fails when the run's pid does not own
the port, or `/`, `/sitemap.xml` or `/blog/` does not return 200. Run it first whenever a result looks
wrong. If the build revision is older than your change, relaunch.

## Drive

ego-browser is the harness. Its scripts cannot read argv or env, so `drive.sh` substitutes the base URL
and the evidence directory, runs the script and saves its last JSON line. It also opens the browser
space, which the script gets as `task`, and closes it when the script ends or throws:

```bash
K=.claude/skills/verify-site/scripts
$K/drive.sh http://127.0.0.1:8790 $K/article-toc.mjs verification/runs/$(date +%F)-article-toc
$K/drive.sh http://127.0.0.1:8790 $K/climb.mjs verification/runs/$(date +%F)-climb
$K/drive.sh http://127.0.0.1:8790 $K/blog-filter.mjs verification/runs/$(date +%F)-blog-filter
$K/drive.sh http://127.0.0.1:8790 $K/english-only.mjs verification/runs/$(date +%F)-english-only
$K/drive.sh http://127.0.0.1:8790 $K/figures.mjs verification/runs/$(date +%F)-figures
mkdir -p verification/runs/$(date +%F)-readability
sed 's#__BASE__#http://127.0.0.1:8790#' tools/readability_audit.mjs | ego-browser nodejs > verification/runs/$(date +%F)-readability/audit.json
```

Each feature script prints `{ "pass": true|false, "checks": [...] }`; a check that fails names what it
saw. For the live site, pass `https://wayne.is-a.dev` as the base URL (no launch needed). Handles used:
`.pb-bar`, `.pb-bar__box`, `a.pb-toc-active`, `.climb`,
`a.pb-post-card`, `.pb-fig`, `.pb-filters button[data-tag]`, and a box titled `中譯` (english-only.mjs checks there is none).

## Evidence

Evidence goes to `verification/runs/<date>-<feature>/` (git-ignored): the JSON result, the full
ego-browser log and screenshots. Proof standards:

1. Drive the reader's path: load the page, scroll, click the card, the button or the box title. No
   calls into pb-filter.js internals.
2. Record the state after each action, not only the final screen: the scripts check after every step.
3. A layout claim needs a screenshot looked at by eye; the checks measure boxes, not looks.
4. A new check must fail on the broken build before it counts: build the old commit into another run
   (or `git show OLD:path` into a scratch copy) and drive it once.
5. To keep a run's result in the repo, write a dated `verification/<topic>-<date>.md` that quotes the
   JSON and names the screenshots, as the existing files there do.

## Cleanup

```bash
.claude/skills/verify-site/scripts/cleanup.sh 8790
```

Stops the server only if the pid this run recorded still owns the port, then deletes
`$TMPDIR/verify-site/8790`. Evidence under `verification/runs/` stays. Never stop a server by name: a
`python3 -m http.server` on 8765 may belong to another session.

## Helpers

All in `scripts/`, run from the repo root:

| Script | Use |
| --- | --- |
| `launch.sh [PORT]` | build and serve the working tree |
| `doctor.sh [PORT]` | read-only health and ownership check |
| `drive.sh BASE_URL SCRIPT.mjs EVIDENCE_DIR` | run one feature script, keep its output |
| `cleanup.sh [PORT]` | stop this run's server, delete its build |
| `article-toc.mjs`, `climb.mjs`, `peaks.mjs`, `blog-filter.mjs`, `english-only.mjs`, `figures.mjs` | feature drives, see `features/` |

The Playwright specs in `verification/*.spec.js` and `toc-patches.spec.js` are older checks that need
`@playwright/test` and a browser Playwright can launch; on the Mac use the ego-browser scripts.
