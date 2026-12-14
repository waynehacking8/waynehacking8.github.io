#!/usr/bin/env python3
"""Fetch the design docs of GitHub repos at a pinned commit, for a post that compares how engines work.

Usage: fetch_design_docs.py LIST_FILE OUT_DIR [--max-files N]

LIST_FILE: one "owner/repo" per line, optionally followed by a commit SHA and extra paths to always
fetch ("owner/repo SHA path/a.md path/b.md"); "-" as the SHA means the default branch head.
Lines starting with # are ignored.

For each repo this writes OUT_DIR/OWNER_REPO/ with the root README, every Markdown file whose path
matches a design keyword (KV cache, experts, offload, memory, architecture...), ranked by how many
keywords the path hits and capped at --max-files, and the extra paths. Translations, tests and
vendored code are skipped. OUT_DIR/manifest.tsv lists repo, sha, path, bytes and the saved name, so
every quote in a post can be linked as https://github.com/OWNER/REPO/blob/SHA/PATH?plain=1#Lx.

Needs an authenticated gh CLI. Read-only against GitHub.
"""
import json
import os
import re
import subprocess
import sys

KEYWORDS = re.compile(
    r"kv|cache|expert|moe|offload|memory|paged|radix|prefix|hicache|attention|design|architecture|"
    r"internal|how[-_ ]?it[-_ ]?works|overview|placement|stream|quant|draft|mtp|spec[-_]?dec|"
    r"hybrid|cpu|ram|vram|disk|ssd|nvme|long[-_]?context|sparse|scheduler|batch",
    re.I,
)
SKIP = re.compile(
    r"(^|/)(tests?|third_party|vendor|node_modules|\.github|licenses?|changelog|release[-_]?notes)(/|$)|"
    r"(^|/)(zh|zh[-_]cn|zh[-_]tw|ja|ko|cn)(/|$)|[-_.](zh|cn|ja|ko)\.md$|changelog",
    re.I,
)


def gh(path, raw=False):
    cmd = ["gh", "api", path]
    if raw:
        cmd += ["-H", "Accept: application/vnd.github.raw"]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0:
        raise RuntimeError(f"gh api {path}: {out.stderr.decode(errors='replace').strip()[:200]}")
    return out.stdout


def main():
    args = sys.argv[1:]
    max_files = 25
    if "--max-files" in args:
        i = args.index("--max-files")
        max_files = int(args[i + 1])
        del args[i : i + 2]
    if len(args) != 2:
        sys.exit(__doc__)
    list_file, out_dir = args
    os.makedirs(out_dir, exist_ok=True)
    manifest = open(os.path.join(out_dir, "manifest.tsv"), "w", encoding="utf-8")
    for line in open(list_file, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        repo, sha, extra = parts[0], (parts[1] if len(parts) > 1 else "-"), parts[2:]
        try:
            if sha == "-":
                meta = json.loads(gh(f"repos/{repo}"))
                sha = json.loads(gh(f"repos/{repo}/commits/{meta['default_branch']}"))["sha"]
            tree = json.loads(gh(f"repos/{repo}/git/trees/{sha}?recursive=1"))
        except RuntimeError as e:
            print(f"skip {repo}: {e}", file=sys.stderr)
            continue
        if tree.get("truncated"):
            print(f"note {repo}: tree truncated, keyword match is partial", file=sys.stderr)
        blobs = {t["path"]: t.get("size", 0) for t in tree["tree"] if t["type"] == "blob"}
        readme = next((p for p in blobs if p.lower() in ("readme.md", "readme.markdown", "readme")), None)
        picked = []
        ranked = sorted(
            (p for p in blobs if p.lower().endswith(".md") and p != readme and not SKIP.search(p)),
            key=lambda p: (-len(KEYWORDS.findall(p)), p),
        )
        picked = [p for p in ranked if KEYWORDS.search(p)][:max_files]
        want = ([readme] if readme else []) + picked + [p for p in extra if p not in picked]
        dest = os.path.join(out_dir, repo.replace("/", "_"))
        os.makedirs(dest, exist_ok=True)
        for p in want:
            if p not in blobs:
                print(f"miss {repo}: {p}", file=sys.stderr)
                continue
            if blobs[p] > 400_000:
                print(f"big  {repo}: {p} ({blobs[p]} bytes), skipped", file=sys.stderr)
                continue
            try:
                body = gh(f"repos/{repo}/contents/{p}?ref={sha}", raw=True)
            except RuntimeError as e:
                print(f"fail {repo}: {p}: {e}", file=sys.stderr)
                continue
            name = p.replace("/", "__")
            with open(os.path.join(dest, name), "wb") as f:
                f.write(body)
            manifest.write(f"{repo}\t{sha}\t{p}\t{len(body)}\t{repo.replace('/', '_')}/{name}\n")
            manifest.flush()
        print(f"{repo} {sha[:7]}: {len(want)} files", file=sys.stderr)
    manifest.close()


if __name__ == "__main__":
    main()
