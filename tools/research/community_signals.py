#!/usr/bin/env python3
"""Who made a repository and where people discussed it, for a survey post.

Usage: community_signals.py LIST_FILE OUT.json

LIST_FILE has one `owner/repo [search words...]` per line (# starts a comment). The search words
default to the repo name. For each repository the script records:

1. GitHub: stars, creation date, last push, licence, description, homepage, and the owner's
   type, display name and blog (gh api, so `gh auth login` must have run).
2. Hacker News: stories whose URL or title names the repository (hn.algolia.com search), with
   points, comment count, date and the HN link.
3. Reddit r/LocalLLaMA: the top posts for the search words (reddit.com search.json), with score,
   comment count, date and link. Reddit may refuse automated clients; a refusal is recorded, not
   retried.

It sends only repository names and search words to those services.
"""
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request

UA = "survey-post-research/1.0 (static site build tool)"


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def gh(path):
    out = subprocess.run(["gh", "api", path], capture_output=True, text=True, timeout=60)
    if out.returncode:
        return {"error": out.stderr.strip()[:200]}
    return json.loads(out.stdout)


def github(full):
    r = gh(f"repos/{full}")
    if "error" in r:
        return r
    owner = gh(f"users/{r['owner']['login']}")
    return {
        "stars": r["stargazers_count"], "created": r["created_at"][:10], "pushed": r["pushed_at"][:10],
        "license": (r.get("license") or {}).get("spdx_id"), "description": r.get("description"),
        "homepage": r.get("homepage"), "fork_of": (r.get("parent") or {}).get("full_name"),
        "owner": {"login": r["owner"]["login"], "type": owner.get("type"), "name": owner.get("name"),
                  "blog": owner.get("blog"), "bio": owner.get("bio")},
    }


def hacker_news(full):
    hits = {}
    for q in (f"github.com/{full}", full.split("/")[1]):
        url = "https://hn.algolia.com/api/v1/search?" + urllib.parse.urlencode(
            {"query": q, "tags": "story", "hitsPerPage": 30})
        for h in get_json(url)["hits"]:
            text = f"{h.get('url') or ''} {h.get('title') or ''}".lower()
            if full.lower() in text or (q != full.split("/")[1] and q.lower() in text):
                hits[h["objectID"]] = h
            elif full.split("/")[1].lower() in (h.get("url") or "").lower():
                hits[h["objectID"]] = h
    rows = [{"title": h["title"], "points": h.get("points"), "comments": h.get("num_comments"),
             "date": h["created_at"][:10], "url": h.get("url"),
             "hn": f"https://news.ycombinator.com/item?id={h['objectID']}"} for h in hits.values()]
    return sorted(rows, key=lambda x: -(x["points"] or 0))[:5]


def reddit(words):
    url = "https://www.reddit.com/r/LocalLLaMA/search.json?" + urllib.parse.urlencode(
        {"q": words, "restrict_sr": 1, "sort": "top", "t": "year", "limit": 10})
    try:
        data = get_json(url)
    except Exception as e:  # noqa: BLE001 - a refusal is data, not a crash
        return {"error": str(e)[:200]}
    rows = []
    for c in data.get("data", {}).get("children", []):
        p = c["data"]
        rows.append({"title": p["title"], "score": p.get("score"), "comments": p.get("num_comments"),
                     "date": time.strftime("%Y-%m-%d", time.gmtime(p["created_utc"])),
                     "url": "https://www.reddit.com" + p["permalink"]})
    return rows[:5]


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    out = {}
    for line in open(sys.argv[1], encoding="utf-8"):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        full, *words = line.split()
        words = " ".join(words) or full.split("/")[1]
        print(full, file=sys.stderr)
        out[full] = {"github": github(full), "hacker_news": hacker_news(full), "reddit": reddit(words)}
        time.sleep(2)
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
