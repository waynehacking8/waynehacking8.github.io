# 中譯 translation boxes

Bilingual posts copied from Wayne's vault notes put a Chinese translation under each English block,
in a collapsed box titled `中譯`. The reader opens a box by clicking its title.

## Sub-features

- `zh-collapsed` renders every 中譯 box closed on load.
- `zh-open` opens a box on a click of its title and shows the Chinese text.

## How to get to it (user POV)

- Open a bilingual post, for example `/blog/inference-engines-talked-about/`, and click a `中譯` title.

## Driving it with ego-browser

Preconditions:

- `doctor.sh PORT` prints OK, or the live site is the target.
- The post was generated with `--fold "中譯"` (tools/refresh_vault_posts.sh), which turns the vault's
  `> [!note] 中譯` callouts into collapsed `??? note "中譯"` boxes.

- **Load.** Run `drive.sh BASE scripts/translation-boxes.mjs verification/runs/DATE-translation-boxes`. The
  post has `details` boxes titled `中譯` and none is open.
- **Open.** The script clicks the first box's `summary`. The box is open, taller than its title, and
  its body has Chinese text.
- **Proof.** `translation-boxes.json` has `"pass": true`; `translation-open.png` shows the open box.

## Gotchas

- A post refreshed without `--fold "中譯"` shows open callouts; the collapsed check then fails, which
  is the intended signal.
- `tools/post_copy.py` allows Chinese only in posts listed in `VERBATIM`; a new bilingual post must be
  added there before its build passes CI.
