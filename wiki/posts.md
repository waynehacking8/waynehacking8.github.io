---
covers:
  - docs/blog/*.md
  - docs/blog/fde/*.md
  - docs/assets/blog/**
  - hooks/latest.py
  - tools/posts/*
  - tools/research/*
checks:
  - .claude/skills/verify-site/scripts/english-only.mjs
  - tests/test_blog_cards.py
  - tests/test_latest.py
  - tests/test_english_only.py
  - tests/test_post_copy.py
  - tests/test_post_markdown.py
  - tests/test_post_tables.py
  - tests/test_post_to_vault.py
  - tests/test_style_check.py
  - tests/test_vault_to_post.py
---

# Writing and changing posts

The method is in the wayne-writing skill; here is what is special to this site.

## Where a post comes from

| Posts | Source |
| --- | --- |
| `poteto-seven-layers`, `poteto-software-factory`, `agent-harness-design-frame`, `inference-engines-talked-about`, `inference-engine-lessons` | copies of vault notes: change the note, then run `tools/posts/refresh_vault_posts.sh` with `.venv/bin` on PATH |
| `docs/blog/fde/` | translated by hand from the vault folder `FDE教科書`: change both |
| the others | the post itself |

Notes live in Wayne's Obsidian vault, with sources under `raw/articles/<slug>_<date>/`; the vault is never pushed. The refresh
script finds the notes by name, drops the Chinese and private lines, and stops on an option that changes nothing (delete
it) or on a quote from a private source (reword it in the note). `tools/posts/post_to_vault.py` makes a note from a post.
`split_long_paragraphs.py` splits a long paragraph of a note and its translation at the same sentence.
Agree the outline with Wayne before writing.
What is only in Chinese in a note vanishes from its post; `--replace` lines in the script reword English that pointed at it.
`sane_lists` stays on in mkdocs.yml for these copies.

## A new post

1. Front matter like the other posts, with `hero: NAME` for its [opening picture](scenes.md).
2. A nav line in `mkdocs.yml` and a card in `docs/blog/index.md`. The home page takes its three newest from there.
   A link in the map above the cards too, in the layer the post belongs to: engineer, harness, serving, model, GPU, or beside.
   "Read next" at the end of a post outside a series comes from the cards too: the two that share most topics, newest first.
3. A cover from the source, credited, never one of our diagrams, on paper (`tools/figs/paper.py`), as large as the card
   shows it. Our own drawings: [figures](figures.md).

## The text

- Start with the whole: what the system is for, its parts, and what passes through them in order. Then who else solves the
  same problem and by which idea, with links. Only then one part or one example in detail.
- No symbol, abbreviation or equation of our own. A sum is said in words with its numbers. A symbol stays when the source or
  the field uses it and the reader will meet it there. `style_check.py` lists every formula as a warning: judge each one.
- English only. A cited Chinese name goes into `CJK_NAMES` of `tools/posts/post_copy.py` and `NAMES` of the
  `english-only` script. `check.sh english-only` reads `innerText`, so text in a closed box counts.
- Sentences of about 25 words or fewer, active voice, no semicolons, no dashes, lists for sequences.
  `tools/posts/style_check.py` holds these and the banned phrases. A false hit means fixing the checker, never the text.
- Every sourced item links inline to its original, on the date or post number.
- MkDocs is Python-Markdown: a list right under a line of text, items indented 2 or 3 spaces and code blocks in list items
  break without an error. `tools/posts/md_compat.py POST.md` repairs them. `**__name__**` shows as bold "name"; write **`__name__`**.

```sh
python3 tools/posts/style_check.py docs/blog/SLUG.md
python3 -I tools/posts/check_quote_links.py docs/blog/SLUG.md             # quotes against the pages they link
python3 tools/posts/check_quotes.py docs/blog/SLUG.md SOURCE_DIR          # read every MISS
```

## Research for a post

`tools/research/` holds one script for each step. The top of each says how it is used.

| Need | Script |
| --- | --- |
| README, stars and licence of a list of repositories, at the current commit | `fetch_repo_snapshot.sh` |
| their design documents at a pinned commit | `fetch_design_docs.py` |
| how much of a repository coding agents wrote | `agent_signals.py` |
| who made it and where people discussed it | `community_signals.py` |
| links to files at pinned commits, written as short macros | `expand_links.py` |
| who speaks when in a recording of two people | `pitch_segments.py` |
| a second transcript by another model | `second_pass.py` |
| quotes from a recording against both transcripts | `check_stream_quotes.py` |
