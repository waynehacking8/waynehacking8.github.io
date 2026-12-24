# The wiki of this repo

One page for each thing the site has. The front matter of a page says which files belong to it (`covers`) and what checks it
(`checks`). `tests/test_wiki.py` fails when a file has no page, a page names a file that is gone, a check is on no page, a link is dead or
this index misses a page.

Every page of the site:

- [pages](pages.md): the frame, the look, every kind of reader, readability, formulas, the Chinese name
- [outside](outside.md): browser tab, phone icons, share cards, search, crawlers, language models
- [upstream](upstream.md): the Patches page, the live counts, the CV

Home and section pages:

- [peaks](peaks.md): the turning drawings of Yushan

Posts:

- [posts](posts.md): where a post comes from, how a new one is made, the rules for its text
- [scenes](scenes.md): the opening picture a reader plays with
- [toys](toys.md): the 3D stage and the models those pictures are made of
- [film](film.md): an opening picture that is a 3D animation of its own
- [climb](climb.md): the mountain that opens the FDE textbook
- [figures](figures.md): our own drawings inside a post, and pictures from elsewhere
- [article-toc](article-toc.md): the contents bar
- [blog-filter](blog-filter.md): the topic buttons on the blog index

The repo:

- [upkeep](upkeep.md): build, checks, CI, deploy, dependencies
