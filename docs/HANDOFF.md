# Handoff: wayne.is-a.dev

Start with `CLAUDE.md`, then `wiki/README.md`; `tools/state.sh` prints what is live. This file holds the open work only and is
not published (`exclude_docs` in mkdocs.yml).

## Open

1. The opening pictures of the posts are too crude for Wayne. All 25 scenes and the hiker of the climb are made again as toys
   with professional models (Kenney kits, CC0), Blender and Three.js. The mountain stays. Branch `plates`, on this Mac
   only: the stage, the new hiker, the software factory and the KV cache are done, 23 are left (`wiki/toys.md` says how).
   Each goes live when its checks pass; he looks when all are up.

## Traps

- Other sessions may work in this checkout: stage only your own files, and `git log origin/main..HEAD` holds only commits
  Wayne agreed to before a push.
- `site/` is built by CI and never committed.
