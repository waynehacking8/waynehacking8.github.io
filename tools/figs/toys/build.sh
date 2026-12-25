#!/usr/bin/env bash
# Builds the toy scenes' engine and parts: build.sh WORK [scene ...]. WORK holds the downloads and the tools, outside
# the repo; wiki/toys.md says what goes into it. Without a scene only docs/javascripts/toys.js is built.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); site=$(cd "$here/../../.." && pwd); work=$(cd "$1" && pwd); shift
tools="$work/three/node_modules"; py="$work/bake/v/bin/python"; out="$site/docs/assets/toys"
NODE_PATH="$tools" "$tools/.bin/esbuild" "$here/src/stage.js" --bundle --format=esm --target=es2022 --minify --legal-comments=eof --outfile="$site/docs/javascripts/toys.js" --log-level=warning
mkdir -p "$out"
for name in "$@"; do (
  if [ -f "$here/$name.py" ]; then
    "$py" "$here/$name.py" "$work/$name.glb" > /dev/null
    "$tools/.bin/gltf-transform" optimize "$work/$name.glb" "$out/$name.glb" --compress meshopt --join false --flatten false --instance false --palette false --simplify false --texture-compress false | tail -1
    exit
  fi
  read -r strip dir parts < <(grep "^$name " "$here/casts" | cut -d' ' -f2-)
  "$py" "$here/strip.py" "$strip" "$work/$name.png"
  # shellcheck disable=SC2086
  "$py" "$here/cast.py" "$work/$name.glb" "$work/$name.png" "$work/$dir" $parts | grep PART
  "$tools/.bin/gltf-transform" optimize "$work/$name.glb" "$out/$name.glb" --compress meshopt --join false --flatten false --instance false --palette false --simplify false --texture-compress webp | tail -1
) & done
wait
