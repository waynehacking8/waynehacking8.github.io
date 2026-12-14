#!/usr/bin/env bash
# Stop the server launch.sh started on PORT and delete its build. Evidence directories are not touched.
# Usage: cleanup.sh [PORT]        (default 8790)
set -euo pipefail
PORT="${1:-8790}"
case "$PORT" in ''|*[!0-9]*) echo "PORT must be a number" >&2; exit 2 ;; esac
BASE_TMP="${TMPDIR:-/tmp}"
RUN="${BASE_TMP%/}/verify-site/$PORT"

if [ -f "$RUN/server.pid" ]; then
  PID="$(cat "$RUN/server.pid")"
  OWNER="$(lsof -nP -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | head -1 || true)"
  if [ "$OWNER" = "$PID" ]; then
    kill "$PID"
    echo "stopped pid $PID on port $PORT"
  else
    echo "pid $PID no longer holds port $PORT; nothing to stop"
  fi
fi
rm -rf "${RUN:?}"
echo "removed $RUN"
