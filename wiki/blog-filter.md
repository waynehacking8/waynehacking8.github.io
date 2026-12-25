---
covers:
  - docs/javascripts/pb-filter.js
  - docs/blog/index.md
  - docs/stylesheets/extra.css
checks:
  - .claude/skills/verify-site/scripts/blog-filter.mjs
  - tests/test_blog_cards.py
---

# Blog topic filter

The blog index lists every post as a card. The topic buttons above the list filter the cards to posts
with all pressed topics, and the URL records the topics so a filtered view can be shared.
A topic with two or more cards has a button (`tests/test_blog_cards.py`).

## Sub-features

- `filter-on` hides cards without the pressed topic and sets `aria-pressed="true"`.
- `filter-url` writes `?tag=<topic>` into the URL without a reload.
- `filter-off` restores every card when the button is pressed again.
- `filter-link` opens `/blog/?tag=<topic>` already filtered.

## How to get to it (user POV)

- Open `/blog/` and press a topic button, for example `Serving`.
- Open a link such as `/blog/?tag=Serving`.

## Checking it

Preconditions:

- At least one post card carries the `Serving` tag in `data-tags`, and at least one does not.

- **Press a topic.** Run `check.sh blog-filter`. After
  the click on `.pb-filters button[data-tag="Serving"]` some cards show, none of the shown cards lacks
  the tag, the button reports `aria-pressed="true"`, and the URL has `tag=Serving`.
- **Press again.** Every card shows and the URL has no `tag=`.
- **Shared link.** Loading `/blog/?tag=Serving` shows the same cards as the pressed state.
- **Proof.** `blog-filter.json` has `"pass": true`; `blog-filter-on.png` shows the filtered list.

## Gotchas

- Several pressed topics combine with AND: a card must carry all of them.
- A new post's card is hand-written in `docs/blog/index.md`; a wrong `data-tags` value shows up here.
