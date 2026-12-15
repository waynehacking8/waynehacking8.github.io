"""Copy rules for blog posts, as code (run by tests/test_post_copy.py in CI).

Rules (docs/HANDOFF.md, Traps): posts are English only (2026-11-16), no dash punctuation and no
emoji in anything published, never name the workstation GPU model (say "Blackwell workstation"),
and no material from the private CS329Z course wiki. No private local detail either (Wayne,
2026-12-10): home paths, wstack, vault or raw/ copies, "local copy"; tools/refresh_vault_posts.sh
keeps those parts of the vault notes out of the posts.
Exception: posts copied verbatim from Wayne's vault notes (tools/vault_to_post.py) keep the notes'
Chinese translations, at his request on 2026-12-09. The MFlashKV post is bilingual in the same
format (English paragraphs, 中譯 callouts), at his request on 2026-12-10. VERBATIM lists them.
Usage: python3 tools/post_copy.py [file.md ...]   (default: docs/blog/*.md); exit 1 on a finding.
"""
import glob
import os
import re
import sys

RULES = [
    ("dash punctuation", re.compile(r"[–—]")),
    ("emoji", re.compile(r"[\U0001F300-\U0001FAFF☀-➿⭐⭕]")),
    ("Chinese text (posts are English only)", re.compile(r"[㐀-䶿一-鿿　-〿！-～]")),
    ("workstation GPU model (say Blackwell workstation)", re.compile(r"sm_?12\d\b|\bsm12x\b|pro ?6000|max-q|96 ?gb", re.I)),
    ("private CS329Z wiki", re.compile(r"cs329z-learning-notes|bohr109", re.I)),
    ("private local detail (paths, wstack, vault, raw copies)",
     re.compile(r"wstack|~/|/Users/|\braw/|local copy|本機副本|\bvault\b|vault 裡|全文存在", re.I)),
]
CHINESE = RULES[2][0]
VERBATIM = {"poteto-seven-layers.md", "poteto-software-factory.md", "agent-harness-design-frame.md", "mflashkv-ssd-sparse-kv.md", "inference-engine-lessons.md", "inference-engines-talked-about.md", "forward-deployed-engineering.md"}


def findings(text: str, skip=()):
    """Yield (line number, rule, matched text) for every rule broken in text."""
    for n, line in enumerate(text.splitlines(), 1):
        for name, pat in RULES:
            if name in skip:
                continue
            m = pat.search(line)
            if m:
                yield n, name, m.group(0)


def skip_for(path):
    """Rules a post is exempt from."""
    return {CHINESE} if os.path.basename(path) in VERBATIM else set()


def main(paths) -> int:
    bad = 0
    for p in paths or sorted(glob.glob("docs/blog/*.md")):
        with open(p, encoding="utf-8") as fh:
            for n, name, hit in findings(fh.read(), skip_for(p)):
                print(f"{p}:{n}: {name}: {hit!r}")
                bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
