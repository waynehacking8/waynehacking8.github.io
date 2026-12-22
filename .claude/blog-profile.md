# Blog profile: this site

The site profile for the wayne-writing skill: what is specific to this repo. The method lives in the
skill. Paths are relative to the repo root.

1. **Site**: MkDocs Material with the pb overrides, deployed by GitHub Actions (`.github/workflows/deploy.yml`) on push to main. Read `docs/HANDOFF.md` first. Other sessions may work in the same checkout at the same time.
2. **Build env**: `$V` is `.venv/bin`, the repo's git-ignored Python 3.12 venv with `requirements.txt` (the system python3 is too old). Rebuild it: `<python3.12> -m venv .venv && .venv/bin/pip install -r requirements.txt`.
3. **Sources and notes**: study notes live in Wayne's Obsidian vault (its location is in his local notes, never in this repo). Save sources under the vault's `raw/articles/<slug>_<date>/`. A note sits in its topic folder, with figures and their scripts in a media folder beside it.
4. **Publish**: front matter like the other posts, a nav line in `mkdocs.yml`, a card in `docs/blog/index.md` (`tests/test_blog_cards.py` checks its image).
   1. Note first: add a block to `tools/refresh_vault_posts.sh` and run it with the vault path. `tools/vault_to_post.py` converts the note and always runs `tools/english_only.py`, so the post loses the 中譯. Drop or replace private lines with its options (`--help`), never by editing the note. It stops on an option that no longer changes the post (delete it) and on a quote from a private source (reword it in the note).
   2. Post first: figure scripts in `tools/figs/`, assets in `docs/assets/blog/<slug>/`. A note from the post: `tools/post_to_vault.py`.
5. **Style**: STE-flavored prose (approved 2026-12-15): sentences of about 25 words or fewer, active voice, no semicolons, lists for sequences. The banned patterns are in the `AGENTS.md` of this repo's parent folder. `tools/style_check.py` checks both, on a post or on a note with 中譯. Judge each hit.
6. **Checks**, from the repo root. For the Chinese rule the scripts win over any prose.

```sh
python3 tools/style_check.py docs/blog/<slug>.md                        # prose rules; also takes a note
python3 -I tools/check_quote_links.py docs/blog/<slug>.md                # quotes vs the pages they link
$V/python tools/post_copy.py && $V/python -m unittest discover -s tests -q   # English only, private terms, tests
NO_MKDOCS_2_WARNING=1 $V/mkdocs build --strict -d <scratch>/site         # the CI build
```

   Then serve the build on a free port and run the repo's `verify-site` skill: it drives the pages in a browser, runs the readability audit (`tools/readability_audit.mjs`) at desktop and phone width and the English-only check. Display math: `tools/math_overflow.mjs`. Long paragraphs of a note-first post are split in the note with `tools/split_long_paragraphs.py`.
7. **Commit and push**: stage only your own files or hunks and check `git diff --cached --name-only`. Before pushing, `git log origin/main..HEAD` must hold only commits whose owners and Wayne agreed. Bump the `?v=` of `extra.css` or `pb-filter.js` in `mkdocs.yml` when you change them. Never `--no-verify`.
8. **Read back**: `gh run watch <id> --exit-status`, then `verify-site` on the live page with the cache disabled.
9. **Close**: a line in `docs/HANDOFF.md` (finished entries move to `docs/HISTORY.md`, `tests/test_handoff.py` keeps it inside the SessionStart hook budget). For a note, a line in the vault `index.md` and `log.md` and links from related notes.
