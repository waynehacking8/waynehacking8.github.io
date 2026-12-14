#!/bin/sh
# Snapshot GitHub repos for a post: metadata and the README at the default branch's current commit.
# Usage: fetch_repo_snapshot.sh LIST_FILE OUT_DIR
#   LIST_FILE: one owner/repo per line (# comments allowed).
#   OUT_DIR:   created if missing; gets OWNER_REPO.meta.json, OWNER_REPO.sha and OWNER_REPO.README.md,
#              plus snapshot.tsv (repo, sha, stars, created, pushed, licence, description).
# Needs an authenticated gh CLI. Read-only against GitHub.
set -eu
[ "$#" -eq 2 ] || { echo "usage: $0 LIST_FILE OUT_DIR" >&2; exit 2; }
list=$1; out=$2
[ -f "$list" ] || { echo "no list file: $list" >&2; exit 2; }
mkdir -p "$out"
: > "$out/snapshot.tsv"
grep -v '^[[:space:]]*#' "$list" | grep -v '^[[:space:]]*$' | while read -r repo; do
  base=$(printf '%s' "$repo" | tr / _)
  if ! gh api "repos/$repo" > "$out/$base.meta.json" 2>/dev/null; then
    echo "skip $repo (not found)" >&2; rm -f "$out/$base.meta.json"; continue
  fi
  branch=$(python3 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["default_branch"])' "$out/$base.meta.json")
  sha=$(gh api "repos/$repo/commits/$branch" --jq .sha)
  printf '%s\n' "$sha" > "$out/$base.sha"
  gh api "repos/$repo/readme?ref=$sha" -H 'Accept: application/vnd.github.raw' > "$out/$base.README.md" 2>/dev/null || : > "$out/$base.README.md"
  python3 -I - "$out/$base.meta.json" "$sha" >> "$out/snapshot.tsv" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
lic = (m.get("license") or {}).get("spdx_id") or "none"
desc = (m.get("description") or "").replace("\t", " ").replace("\n", " ")
print("\t".join([m["full_name"], sys.argv[2][:7], str(m["stargazers_count"]), m["created_at"][:10], m["pushed_at"][:10], lic, desc]))
PY
done
echo "wrote $(wc -l < "$out/snapshot.tsv") repos to $out"
