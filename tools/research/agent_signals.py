#!/usr/bin/env python3
"""Count coding-agent signals in GitHub repos, read-only, through the gh CLI.

Usage: agent_signals.py LIST_FILE OUT_TSV
  LIST_FILE: one owner/repo per line (# comments allowed).
  OUT_TSV:   one row per repo with these columns:
    repo, sha (default-branch head, 7 chars), commits_sampled (latest, at most 300),
    claude_trailer (commits whose message names Claude: a Co-Authored-By trailer or "Claude Code"),
    codex_trailer (messages naming Codex), cursor_trailer (messages naming Cursor),
    assisted_by (messages with an Assisted-by: trailer, which llama.cpp asks agents to use),
    any_agent (messages matching any of the above, or a Co-Authored-By trailer naming Copilot,
    Gemini, Opus, Sonnet or GPT, counted once per commit),
    agent_files (root entries among CLAUDE.md, AGENTS.md, .claude, .cursor, .codex, GEMINI.md),
    contributors (up to 100, anonymous included), top_share (share of the sampled commits by the
    most frequent author login or name), oldest_sampled (date of the oldest sampled commit),
    span_days (time from the oldest to the newest sampled commit), commits_per_day (sampled commits
    over span_days), top_author_per_day (the most frequent author's commits over span_days).
The counts are lower bounds: an agent leaves no trailer unless its tool adds one.
"""
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime

AGENT_FILES = {"CLAUDE.md", "AGENTS.md", ".claude", ".cursor", ".codex", "GEMINI.md"}
CLAUDE = re.compile(r"co-authored-by:[^\n]*claude|claude code|generated with \[?claude", re.I)
CODEX = re.compile(r"\bcodex\b", re.I)
CURSOR = re.compile(r"co-authored-by:[^\n]*cursor|\bcursor agent\b", re.I)
ASSISTED = re.compile(r"^assisted-by:", re.I | re.M)
OTHER = re.compile(r"co-authored-by:[^\n]*(copilot|gemini|opus|sonnet|gpt)", re.I)


def gh(path):
    out = subprocess.run(["gh", "api", path], capture_output=True, text=True)
    if out.returncode != 0:
        return None
    return json.loads(out.stdout)


def main(list_file, out_tsv):
    repos = [l.strip() for l in open(list_file, encoding="utf-8") if l.strip() and not l.lstrip().startswith("#")]
    rows = []
    for repo in repos:
        meta = gh(f"repos/{repo}")
        if not meta:
            print(f"skip {repo}", file=sys.stderr)
            continue
        branch = meta["default_branch"]
        commits = []
        for page in (1, 2, 3):
            batch = gh(f"repos/{repo}/commits?sha={branch}&per_page=100&page={page}") or []
            commits += batch
            if len(batch) < 100:
                break
        msgs = [c["commit"]["message"] for c in commits]
        authors = Counter((c.get("author") or {}).get("login") or c["commit"]["author"]["name"] for c in commits)
        root = gh(f"repos/{repo}/contents?ref={branch}") or []
        files = sorted(e["name"] for e in root if e["name"] in AGENT_FILES)
        contrib = gh(f"repos/{repo}/contributors?per_page=100&anon=1") or []
        stamps = [datetime.fromisoformat(c["commit"]["committer"]["date"].replace("Z", "+00:00")) for c in commits]
        span = (max(stamps) - min(stamps)).total_seconds() / 86400 if len(stamps) > 1 else 0.0
        top_n = authors.most_common(1)[0][1] if commits else 0
        rows.append([
            repo,
            commits[0]["sha"][:7] if commits else "",
            str(len(commits)),
            str(sum(bool(CLAUDE.search(m)) for m in msgs)),
            str(sum(bool(CODEX.search(m)) for m in msgs)),
            str(sum(bool(CURSOR.search(m)) for m in msgs)),
            str(sum(bool(ASSISTED.search(m)) for m in msgs)),
            str(sum(any(rx.search(m) for rx in (CLAUDE, CODEX, CURSOR, ASSISTED, OTHER)) for m in msgs)),
            ",".join(files) or "-",
            str(len(contrib)),
            f"{authors.most_common(1)[0][1] / len(commits):.2f}" if commits else "",
            commits[-1]["commit"]["author"]["date"][:10] if commits else "",
            f"{span:.1f}",
            f"{len(commits) / span:.0f}" if span else "",
            f"{top_n / span:.0f}" if span else "",
        ])
        print("\t".join(rows[-1]), flush=True)
    with open(out_tsv, "w", encoding="utf-8") as f:
        f.write("repo\tsha\tcommits_sampled\tclaude\tcodex\tcursor\tassisted_by\tany_agent\tagent_files\tcontributors\ttop_share\toldest_sampled\tspan_days\tcommits_per_day\ttop_author_per_day\n")
        for r in rows:
            f.write("\t".join(r) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: agent_signals.py LIST_FILE OUT_TSV")
    main(sys.argv[1], sys.argv[2])
