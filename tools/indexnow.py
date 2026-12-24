#!/usr/bin/env python3
"""Tells the search engines of IndexNow (Bing, Yandex, Seznam, Naver) which addresses a deploy changed.

Usage: indexnow.py BEFORE.json AFTER.json [--dry-run]     build.json of the live site before and after the deploy

An address counts as changed when its text did (hooks/build.py), so a deploy of code or an hourly build sends nothing.
A deploy is done by the time this runs, so a refusal is a warning in the log and never fails it.
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

DOCS = Path(__file__).resolve().parent.parent / "docs"
API = "https://api.indexnow.org/indexnow"


def changed(before, after):
    """New, changed and removed addresses. A live build from before the list existed names none, so all are new."""
    old, new = before.get("pages", {}), after["pages"]
    return sorted(url for url in old.keys() | new.keys() if old.get(url) != new.get(url))


def key():
    return next(p.stem for p in DOCS.glob("*.txt") if p.read_text(encoding="utf-8").strip() == p.stem)


def message(urls):
    host = urlsplit(urls[0]).netloc
    return {"host": host, "key": key(), "keyLocation": f"https://{host}/{key()}.txt", "urlList": urls}


def main(before, after, dry=False):
    try:
        old = json.loads(Path(before).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("::warning::IndexNow: the build that was live before is unknown, nothing sent")
        return
    urls = changed(old, json.loads(Path(after).read_text(encoding="utf-8")))
    print(f"IndexNow: {len(urls)} changed", *urls, sep="\n  ")
    if dry or not urls:
        return
    request = urllib.request.Request(API, json.dumps(message(urls)).encode(), {"Content-Type": "application/json; charset=utf-8"})
    try:
        with urllib.request.urlopen(request, timeout=30) as answer:
            print(f"IndexNow answered {answer.status}")
    except (urllib.error.URLError, TimeoutError) as error:
        print(f"::warning::IndexNow refused {len(urls)} addresses: {error}")


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a != "--dry-run"]
    if len(names) != 2:
        sys.exit(__doc__)
    main(*names, dry="--dry-run" in sys.argv)
