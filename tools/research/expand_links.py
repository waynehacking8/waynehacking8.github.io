#!/usr/bin/env python3
"""Expand <<key|path|lines>> link macros in a note template into GitHub links at pinned commits.

Usage: expand_links.py TEMPLATE.md OUT.md REPOS.tsv

REPOS.tsv has one `key<TAB>owner/repo<TAB>sha` per line. In the template:

  <<key||>>          the repository tree at that commit
  <<key|path|>>      a file at that commit
  <<key|path|12-15>> lines 12 to 15 of the file (?plain=1#L12-L15, so Markdown shows line numbers)

Every macro must expand, so a wrong key fails instead of leaving `<<` in a post. Prints the count
of file links written.
"""
import re
import sys
import urllib.parse


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    src, out, table = sys.argv[1:]
    repos = {}
    for line in open(table, encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            key, repo, sha = line.split()
            repos[key] = (repo, sha)

    def url(m):
        key, path, lines = m.group(1), m.group(2), m.group(3)
        repo, sha = repos[key]
        if not path:
            return f"https://github.com/{repo}/tree/{sha}"
        u = f"https://github.com/{repo}/blob/{sha}/{urllib.parse.quote(path)}?plain=1"
        if lines:
            a, _, b = lines.partition("-")
            u += f"#L{a}" + (f"-L{b}" if b else "")
        return u

    text = open(src, encoding="utf-8").read()
    text = re.sub(r"<<(\w+)\|([^|>]*)\|?([0-9-]*)>>", url, text)
    if "<<" in text:
        sys.exit("unexpanded macro: " + text[text.index("<<"):][:60])
    open(out, "w", encoding="utf-8").write(text)
    print("links", len(re.findall(r"https://github.com/[^)]+/blob/", text)))


if __name__ == "__main__":
    main()
