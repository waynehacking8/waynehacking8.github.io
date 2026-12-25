"""Copy rules for blog posts, as code (run by tests/test_post_copy.py in CI).

Rules (docs/HANDOFF.md, Traps): posts are English only (2026-11-16), no dash punctuation and no
emoji in anything published, never name the workstation GPU model (say "Blackwell workstation"),
and no material from the private CS329Z course wiki. No private local detail either (Wayne,
2026-12-10): home paths, wstack, vault or raw/ copies, "local copy"; tools/posts/refresh_vault_posts.sh
keeps those parts of the vault notes out of the posts.
Posts copied from vault notes kept the notes' Chinese translations from 2026-12-09 (the MFlashKV
post from 2026-12-10) until Wayne reversed it on 2026-12-15: 「把中譯都拿掉」. Since then no post is
exempt; tools/posts/vault_to_post.py drops the Chinese (tools/posts/english_only.py). CJK_NAMES lists the
Chinese proper names a post may cite: a channel name and a video title as their authors wrote them.
Usage: python3 tools/posts/post_copy.py [file.md ...]   (default: every post); exit 1 on a finding.
"""
import glob
import os
import re
import sys

# Private sources: named in no post, and (tools/posts/vault_to_post.py) never quoted from a vault mirror
# whose front matter `source:` matches.
PRIVATE_SOURCES = re.compile(r"cs329z-learning-notes|bohr109", re.I)
RULES = [
    ("dash punctuation", re.compile(r"[–—]")),
    ("emoji", re.compile(r"[\U0001F300-\U0001FAFF☀-➿⭐⭕]")),
    ("Chinese text (posts are English only)", re.compile(r"[㐀-䶿一-鿿　-〿！-～]")),
    ("workstation GPU model (say Blackwell workstation)", re.compile(r"sm_?12\d\b|\bsm12x\b|pro ?6000|max-q|(?<![\d.])96 ?gb", re.I)),
    ("private CS329Z wiki", PRIVATE_SOURCES),
    ("private local detail (paths, wstack, vault, raw copies)",
     re.compile(r"wstack|~/|/Users/|\braw/|local copy|本機副本|\bvault\b|vault 裡|全文存在", re.I)),
]
CHINESE = RULES[2][0]
VERBATIM = set()
CJK_NAMES = ("云八云", "轩辕的编程宇宙", "GPU被卡脖子，MiniMax把KV Cache放到硬盘，绝地反击，一个动画彻底搞懂！")


def _drop_names(line):
    for name in CJK_NAMES:
        line = line.replace(name, "")
    return line


def findings(text: str, skip=()):
    """Yield (line number, rule, matched text) for every rule broken in text."""
    for n, line in enumerate(text.splitlines(), 1):
        for name, pat in RULES:
            if name in skip:
                continue
            m = pat.search(line if name != CHINESE else _drop_names(line))
            if m:
                yield n, name, m.group(0)


def skip_for(path):
    """Rules a post is exempt from."""
    return {CHINESE} if os.path.basename(path) in VERBATIM else set()


def main(paths) -> int:
    bad = 0
    for p in paths or sorted(glob.glob("docs/blog/**/*.md", recursive=True)):
        with open(p, encoding="utf-8") as fh:
            for n, name, hit in findings(fh.read(), skip_for(p)):
                print(f"{p}:{n}: {name}: {hit!r}")
                bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
