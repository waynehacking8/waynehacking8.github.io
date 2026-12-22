"""Sitemap dates.

MkDocs stamps every page with the build date, and this site builds hourly, so
the sitemap claimed that every page changed every day. Search engines ignore
such dates. List only a date the page itself states in its front matter.
"""


def on_page_markdown(markdown: str, page, **_):
    page.update_date = str(page.meta.get("updated") or page.meta.get("date") or "")
    return markdown
