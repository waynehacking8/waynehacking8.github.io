# wayne.is-a.dev verification map

This directory is the maintained source for verifying what a reader of wayne.is-a.dev sees and does.
Read the index, then use the matching feature file as the recipe. How to run them is in
`../SKILL.md`.

## Driving conventions

- Pages are loaded with `?nc=<time>` so neither the browser nor GitHub Pages serves a cached copy.
- `hooks/versions.py` gives our scripts and stylesheets a `?v=` from their content; none is written by hand.
- Desktop is 1470 px wide, phone 390 px. The profile sidebar exists from 1024 px, never on a post.
- Prefer the `pb-` classes and `data-` attributes of the overrides to what Material generates.

## Proof and skip reporting

- Each feature script prints one JSON line with `pass` and every check; keep it with the screenshots.
- Report a feature as verified only through the entry point that was driven.
- If a precondition is missing (no tag with posts), report it
  as unmet, do not weaken the check.

## Features

A feature is one file here and one script of the same name in `../scripts/` (`tests/test_verify_site.py`).
