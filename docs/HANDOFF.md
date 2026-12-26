# Handoff: wayne.is-a.dev

Start with `CLAUDE.md`, then `wiki/README.md`; `tools/state.sh` prints what is live. This file holds the open work only and is
not published (`exclude_docs` in mkdocs.yml).

## Open

1. 49 pictures, 17 of them stories, are live and wait for Wayne's own look (`wiki/toys.md`, `wiki/pages.md`).
   The weakest on a phone: small parts (cuda, gemm, pentest, printshop, ready), and stories that begin low on the first
   screen. Not seen on a real iPhone: the tab icon and the mountain after a page change.
2. Dependabot: one Pillow alert (ImageMath, 13.0.0 and older). No fixed release yet.
3. Cause unknown: now and then a page opens in WebKit on Linux and never finishes loading, so `page.goto` runs into its
   timeout (`readers`, `climb`). It is rare and may be older than the late stylesheets. The log of a failed check names
   the files the page waited for: start there, and run the failed job again only after reading it.

## Traps

- WebKit reports an undeclared name that Chrome hides when a browser global has it (`when`, `name`, `status`): run a changed
  picture in both, `BROWSER=webkit` in CI.
- Other sessions may work in this checkout: stage only your own files, and `git log origin/main..HEAD` holds only commits
  Wayne agreed to before a push.
- `site/` is built by CI and never committed.
