#!/usr/bin/env bash
# Check the site the way a reader uses it: build, serve, drive in ego-browser, say what failed, clean up.
# Usage: check.sh [live] [FEATURE ...]
#   live      check https://wayne.is-a.dev instead of a build of the working tree
#   FEATURE   a name from features/ (peaks, climb ...); without one, all of them
# Exit 0 when everything passes. Screenshots and results stay in verification/runs/.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
FEATURES="$(cd "$HERE" && ls ./*.mjs | sed 's#^\./##; s#\.mjs$##')"

BASE=""
if [ "${1:-}" = live ]; then BASE="https://wayne.is-a.dev"; shift; fi
for f in "$@"; do
  [ -f "$HERE/$f.mjs" ] || { echo "no feature \"$f\"; there are:" $FEATURES >&2; exit 2; }
done
[ $# -gt 0 ] || set -- $FEATURES

if [ -z "$BASE" ]; then
  PORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
  trap '"$HERE/cleanup.sh" "$PORT" >/dev/null' EXIT
  "$HERE/launch.sh" "$PORT" >/dev/null
  BASE="http://127.0.0.1:$PORT"
fi

RUN="$REPO/verification/runs/$(date +%F-%H%M%S)"
failed=0
for f in "$@"; do
  "$HERE/drive.sh" "$BASE" "$HERE/$f.mjs" "$RUN-$f" >/dev/null || true
  python3 - "$f" "$RUN-$f" <<'PY' || failed=1
import json, sys
name, out = sys.argv[1:]
try:
    result = json.load(open(f"{out}/{name}.json"))
except (OSError, ValueError):
    sys.exit(f"FAIL {name}: the script broke off, see {out}/{name}.log")
wrong = [c for c in result["checks"] if not c["ok"]]
good = result["pass"] and result["checks"] and not wrong
print("ok  " if good else "FAIL", f"{name}: {len(result['checks']) - len(wrong)} of {len(result['checks'])} checks, {out}")
for c in wrong:
    print("    ", c["name"])
    saw = c.get("detail", c.get("saw"))
    print("       saw:", saw if isinstance(saw, str) else json.dumps(saw, ensure_ascii=False))
    if c.get("standard"):
        print("       standard:", c["standard"])
sys.exit(not good)
PY
done
exit $failed
