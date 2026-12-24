#!/usr/bin/env bash
# Build the site with `mkdocs build --strict` and serve the build on 127.0.0.1:PORT, for verification.
# Usage: launch.sh [PORT] [FOLDER]   (default 8790; FOLDER is a build that is there already, and is served as it is)
# Prints the run directory (TMPDIR/verify-site/PORT) when the server answers. Stop it with cleanup.sh PORT.
set -euo pipefail
PORT="${1:-8790}"
case "$PORT" in ''|*[!0-9]*) echo "PORT must be a number" >&2; exit 2 ;; esac
REPO="$(cd "$(dirname "$0")/../../../.." && pwd)"
BASE_TMP="${TMPDIR:-/tmp}"
RUN="${BASE_TMP%/}/verify-site/$PORT"

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "port $PORT is already in use; pick another port (never drive a server this run did not start)" >&2
  exit 1
fi
export PATH="$REPO/.venv/bin:$PATH"
SITE="${2:+$(cd "$2" && pwd)}"
if [ -z "$SITE" ] && ! command -v mkdocs >/dev/null 2>&1; then
  echo "no mkdocs: make $REPO/.venv with Python 3.12 and install requirements.txt in it" >&2
  exit 1
fi

mkdir -p "$RUN"
rm -rf "${RUN:?}/site"
if [ -n "$SITE" ]; then
  ln -s "$SITE" "$RUN/site"
elif ! (cd "$REPO" && NO_MKDOCS_2_WARNING=1 mkdocs build --strict -d "$RUN/site") >"$RUN/build.log" 2>&1; then
  echo "build failed, see $RUN/build.log" >&2
  exit 1
fi
git -C "$REPO" rev-parse --short HEAD >"$RUN/revision"
git -C "$REPO" status --porcelain | wc -l | tr -d ' ' >"$RUN/dirty_files"

# `python3 -m http.server` queues 5 connections, so a page with many images loses some at random.
nohup python3 -c 'import functools, http.server as h, sys
h.ThreadingHTTPServer.request_queue_size = 128
handler = functools.partial(h.SimpleHTTPRequestHandler, directory=sys.argv[2])
h.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), handler).serve_forever()' "$PORT" "$RUN/site" >"$RUN/server.log" 2>&1 &
echo $! >"$RUN/server.pid"
for _ in $(seq 1 50); do
  if curl -fsS -o /dev/null "http://127.0.0.1:$PORT/sitemap.xml" 2>/dev/null; then
    echo "$RUN"
    exit 0
  fi
  sleep 0.2
done
echo "server did not answer on port $PORT; see $RUN/server.log" >&2
exit 1
