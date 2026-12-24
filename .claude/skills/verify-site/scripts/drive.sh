#!/usr/bin/env bash
# Run a check against a site and keep its output as evidence. ego-browser drives it; a machine without
# ego-browser, such as GitHub's, uses the Playwright browsers of ci/ (BROWSER=chromium or webkit).
# ego-browser scripts cannot read argv or env, so this substitutes __BASE__ (site URL) and __OUT__
# (evidence directory) first.
# Usage: drive.sh BASE_URL SCRIPT.mjs EVIDENCE_DIR
#   BASE_URL      http://127.0.0.1:PORT from launch.sh, or https://wayne.is-a.dev for the live site
#   ONLY          in the environment: the posts scenes.mjs drives, with commas between, or a share of them such as 2/3; all of them without it
#   EVIDENCE_DIR  created if missing; stdout is saved there as <script name>.json
set -euo pipefail
[ $# -eq 3 ] || { echo "usage: drive.sh BASE_URL SCRIPT.mjs EVIDENCE_DIR" >&2; exit 2; }
BASE="$1"; SCRIPT="$2"; OUT="$3"
HERE="$(cd "$(dirname "$0")" && pwd)"
case "$BASE" in http://127.0.0.1:*|https://wayne.is-a.dev) ;; *) echo "BASE_URL must be http://127.0.0.1:PORT or https://wayne.is-a.dev" >&2; exit 2 ;; esac
[ -f "$SCRIPT" ] || { echo "no script $SCRIPT" >&2; exit 2; }
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
NAME="$(basename "$SCRIPT" .mjs)"
# The browser space is opened and closed here, so a script that throws leaves none behind.
# Its name holds the process id: two runs with one name would share a space, and the first to end would close it for both.
RUN="$OUT/$NAME.run.mjs"
{
  command -v ego-browser >/dev/null || echo "import { taskSpace } from \"$HERE/ci/browser.mjs\";"
  echo "const task = await taskSpace(\"verify-site ${NAME//-/ } $$\"); try {"
  sed -e "s#__BASE__#$BASE#g" -e "s#__OUT__#$OUT#g" -e "s#__ONLY__#${ONLY:-}#g" "$SCRIPT"
  echo '} finally { await task.finish({ keep: [] }); }'
} >"$RUN"
drive() { if command -v ego-browser >/dev/null; then ego-browser nodejs <"$RUN"; else node "$RUN"; fi; }
drive >"$OUT/$NAME.log" 2>&1 || { head -c 600 "$OUT/$NAME.log" >&2; exit 1; }
# The scripts print one JSON line last; ego-browser may add blank lines after it.
grep '^{' "$OUT/$NAME.log" | tail -1 >"$OUT/$NAME.json"
cat "$OUT/$NAME.json"
