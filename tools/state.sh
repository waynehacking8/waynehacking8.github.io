#!/usr/bin/env bash
# The state of this repo and of the live site, read from their sources.
set -uo pipefail
cd "$(dirname "$0")/.."
git fetch -q origin main 2>/dev/null || echo "No network: origin/main may be old."
echo "Branch $(git branch --show-current): $(git status --porcelain | wc -l | tr -d ' ') uncommitted files, $(git rev-list --count origin/main..HEAD) commits ahead of main, $(git rev-list --count HEAD..origin/main) behind."
live=$(curl -fsS -m 5 "https://wayne.is-a.dev/build.json?nc=$$" 2>/dev/null | python3 -c 'import json, sys; b = json.load(sys.stdin); print(b["commit"], b["built"])' 2>/dev/null)
if [ -n "$live" ]; then
  read -r commit built <<<"$live"
  echo "Live: ${commit:0:7}, built $built, $(git rev-list --count "$commit..origin/main" 2>/dev/null || echo '?') commits behind main."
else
  echo "The live site does not answer with a build.json."
fi
command -v gh >/dev/null && gh run list --workflow deploy.yml --limit 20 --json conclusion,event,createdAt,url \
  --jq '[.[] | select(.conclusion == "failure")] | if length == 0 then "The last 20 runs of the deploy passed." else "Failed in the last 20 runs: " + (map(.createdAt + " " + .url) | join(", ")) end' 2>/dev/null
# A date written as "expires 2027-11-06" shows from 30 days before.
soon=$(date -d '+30 days' +%F 2>/dev/null || date -v+30d +%F)
git grep -hoE '.{0,60}expires [0-9]{4}-[0-9]{2}-[0-9]{2}' -- wiki docs/HANDOFF.md | awk -v soon="$soon" '{ if (substr($0, length($0) - 9) <= soon) print "Due: " $0 }'
exit 0
