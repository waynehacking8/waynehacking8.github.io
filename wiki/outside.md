---
covers:
  - overrides/main.html
  - hooks/copies.py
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
  - tools/indexnow.py
checks:
  - .claude/skills/verify-site/scripts/outside.py
  - tests/test_copies.py
  - tests/test_icons.py
  - tests/test_indexnow.py
  - tests/test_sitemap.py
---

# What the site shows outside its pages

The browser tab, the phone's home screen, bookmarks and tab overview, share cards, search results, crawlers and language
models. Nobody sees these while looking at a page, so `outside.py` asks for each one.

- Every icon is made from `docs/assets/icon.png` by `hooks/icons.py` at build time: `/favicon.ico`,
  `/apple-touch-icon.png`, the manifest and its sizes. To change the icon, change that one file
  (`tools/figs/yushan/icon.py` draws it).
- Phones ask for `/favicon.ico` and `/apple-touch-icon.png` by name, whatever the page says.
- Safari on iPhone keeps the icon it has stored for a page and renews it by its own clock. In the iPhone simulator it asked
  for a changed icon once and still kept the old one, also at a new address or name. Readers report days to months. In
  Safari's own icon store on a Mac an entry ends after 7 days, a new icon of the same size never replaced the stored one, and
  a 48 pixel one at a new address did. That is why the tab icon is 48 pixels; on an iPhone this is not proven. A reader can
  also clear Safari's history and website data, which signs them out of sites.
- `outside.py` holds the list of files at the root with who asks for each. A file or folder that is not in the list fails.
  Every icon link of a page has to come from `hooks/icons.py`.
- Title, description, share picture and canonical address of a page come from its front matter through overrides/main.html.
- The sitemap gives a date only when the page states one (`hooks/sitemap.py`).
- `hooks/copies.py` makes three things from the posts at each build: a Markdown copy of each post (`index.md` in the folder of
  the page, the address that llmstxt.org proposes), the list of posts in `/llms.txt` and the Atom feed `/feed.xml`. A post needs
  only its title, `description` and `date`. They serve coding agents and feed readers. Google says that Search
  does not use llms.txt or Markdown copies.
- The link to the Markdown copy is written `rel="alternate "`, with a space at the end. Without it Material's script takes the copy
  for a translation and asks for a `sitemap.xml` under each post, which is not there. `check.sh readers` holds it.
- After a deploy `tools/indexnow.py` tells Bing and the other engines of IndexNow which addresses changed. It compares the hashes
  of the page texts in `/build.json` before and after, so an hourly build or a change of code sends nothing. The log of the
  deploy job has the addresses and the answer. Google takes no part in IndexNow.
- `docs/assets/previews/` is shown by the is-a.dev registration, not by this site.

A new place that shows the site gets a line in `outside.py`.
