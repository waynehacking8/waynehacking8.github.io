---
covers:
  - overrides/main.html
  - hooks/icons.py
  - hooks/sitemap.py
  - docs/assets/icon.png
  - docs/assets/previews/*
  - docs/CNAME
  - docs/robots.txt
  - docs/llms.txt
  - docs/sitemap-cv.txt
  - docs/ed35ceef199c70020ad5979ea2317c70.txt
  - docs/googlef29bf360a35798d8.html
checks:
  - .claude/skills/verify-site/scripts/outside.py
  - tests/test_icons.py
  - tests/test_sitemap.py
---

# What the site shows outside its pages

The browser tab, the phone's home screen, bookmarks and tab overview, share cards, search results, crawlers and language
models. Nobody sees these while looking at a page, so `outside.py` asks for each one.

- Every icon is made from `docs/assets/icon.png` by `hooks/icons.py` at build time: `/favicon.ico`,
  `/apple-touch-icon.png`, the manifest and its sizes. To change the icon, change that one file
  (`tools/figs/yushan/icon.py` draws it).
- Phones ask for `/favicon.ico` and `/apple-touch-icon.png` by name, whatever the page says.
- Safari on iPhone keeps the icon it has stored for a site and no page can make it load a new one. The reader deletes the
  website data in the Safari settings.
- `outside.py` holds the list of files at the root with who asks for each. A file or folder that is not in the list fails.
  Every icon link of a page has to come from `hooks/icons.py`.
- Title, description, share picture and canonical address of a page come from its front matter through overrides/main.html.
- The sitemap gives a date only when the page states one (`hooks/sitemap.py`).
- `docs/assets/previews/` is shown by the is-a.dev registration, not by this site.

A new place that shows the site gets a line in `outside.py`.
