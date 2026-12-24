#!/usr/bin/env bash
# Run an ego-browser script against a site and keep its output as evidence.
# ego-browser scripts cannot read argv or env, so this substitutes __BASE__ (site URL) and __OUT__
# (evidence directory) before piping the script in.
# Usage: drive.sh BASE_URL SCRIPT.mjs EVIDENCE_DIR
#   BASE_URL      http://127.0.0.1:PORT from launch.sh, or https://wayne.is-a.dev for the live site
#   EVIDENCE_DIR  created if missing; stdout is saved there as <script name>.json
set -euo pipefail
[ $# -eq 3 ] || { echo "usage: drive.sh BASE_URL SCRIPT.mjs EVIDENCE_DIR" >&2; exit 2; }
BASE="$1"; SCRIPT="$2"; OUT="$3"
case "$BASE" in http://127.0.0.1:*|https://wayne.is-a.dev) ;; *) echo "BASE_URL must be http://127.0.0.1:PORT or https://wayne.is-a.dev" >&2; exit 2 ;; esac
[ -f "$SCRIPT" ] || { echo "no script $SCRIPT" >&2; exit 2; }
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
NAME="$(basename "$SCRIPT" .mjs)"
# The browser space is opened and closed here, so a script that throws leaves none behind.
# Its name holds the process id: two runs with one name would share a space, and the first to end would close it for both.
{
  echo "const task = await taskSpace(\"verify-site ${NAME//-/ } $$\"); try {"
  sed -e "s#__BASE__#$BASE#g" -e "s#__OUT__#$OUT#g" "$SCRIPT"
  echo '} finally { await task.finish({ keep: [] }); }'
} | ego-browser nodejs >"$OUT/$NAME.log" 2>&1 || { head -c 600 "$OUT/$NAME.log" >&2; exit 1; }
# The scripts print one JSON line last; ego-browser may add blank lines after it.
grep '^{' "$OUT/$NAME.log" | tail -1 >"$OUT/$NAME.json"
cat "$OUT/$NAME.json"
