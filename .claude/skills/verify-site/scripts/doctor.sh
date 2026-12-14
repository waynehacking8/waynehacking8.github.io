#!/usr/bin/env bash
# Read-only check: is the verify-site instance on PORT ours, up, and built from which revision?
# Usage: doctor.sh [PORT]        (default 8790). Exit 0 and one OK line, or exit 1 and one FAIL line.
set -euo pipefail
PORT="${1:-8790}"
case "$PORT" in ''|*[!0-9]*) echo "PORT must be a number" >&2; exit 2 ;; esac
REPO="$(cd "$(dirname "$0")/../../../.." && pwd)"
BASE_TMP="${TMPDIR:-/tmp}"
RUN="${BASE_TMP%/}/verify-site/$PORT"

[ -f "$RUN/server.pid" ] || { echo "FAIL no run at $RUN: launch.sh $PORT was not run"; exit 1; }
PID="$(cat "$RUN/server.pid")"
kill -0 "$PID" 2>/dev/null || { echo "FAIL server pid $PID is not running"; exit 1; }
OWNER="$(lsof -nP -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | head -1 || true)"
[ "$OWNER" = "$PID" ] || { echo "FAIL port $PORT is held by pid ${OWNER:-none}, not by this run ($PID)"; exit 1; }
for path in / /sitemap.xml /blog/; do
  code="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT$path")"
  [ "$code" = 200 ] || { echo "FAIL $path returned $code"; exit 1; }
done
echo "OK http://127.0.0.1:$PORT pid $PID, built from $(cat "$RUN/revision") with $(cat "$RUN/dirty_files") uncommitted files (HEAD now $(git -C "$REPO" rev-parse --short HEAD)), site $RUN/site"
