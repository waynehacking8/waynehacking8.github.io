# English-only posts

Posts on the site are English only. Wayne reversed the bilingual format on 2026-12-15
(「把中譯都拿掉」): the vault notes keep their 中譯 callouts, and the posts copied from them do not.

## Sub-features

- `no-zh-boxes`: no post shows a box titled `中譯`.
- `no-chinese`: the article text of every post holds no Chinese, apart from the cited names in
  `CJK_NAMES` of `tools/post_copy.py` (a channel name and a video title).

## How to get to it (user POV)

- Open any post from `/blog/` and read it: English throughout.

## Driving it with ego-browser

Preconditions:

- `doctor.sh PORT` prints OK, or the live site is the target.
- The posts were regenerated with `tools/refresh_vault_posts.sh` (vault_to_post.py drops the Chinese
  through `tools/english_only.py`).

- **Load.** Run `drive.sh BASE scripts/english-only.mjs verification/runs/DATE-english-only`. It
  reads every `/blog/.../` page from the sitemap.
- **Proof.** `english-only.json` has `"pass": true`; `fde-post-top.png` shows the top of the FDE post.

## Gotchas

- A new cited Chinese name must go into both `CJK_NAMES` (tools/post_copy.py) and `NAMES` in the
  script, or both checks fail on it.
- The text check reads `innerText`, so Chinese inside a collapsed box still counts.
