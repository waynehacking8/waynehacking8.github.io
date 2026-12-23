"""Build the Patches page from live PR state.

The page used to hard-code which PRs were merged and how many were in review,
so it drifted every time a PR moved. Now patches.yml only says how repos group
into projects and which PRs to feature; state, counts and the date come from
the PR wall's public feed (prs.wayne.is-a.dev) at build time. The deploy
workflow rebuilds on a schedule, so the page follows GitHub without edits.

A failed fetch fails the build on purpose: the last good deploy stays live,
which beats publishing a page with no data.
"""

from __future__ import annotations

import html
import json
import logging
import re
import urllib.request
from pathlib import Path

import yaml

log = logging.getLogger("mkdocs.hooks.patches")

CONFIG = Path(__file__).resolve().parent.parent / "patches.yml"
SUMMARY_MARK = "<!-- patches:summary -->"
PROJECTS_MARK = "<!-- patches:projects -->"
MERGED_MARK = "<!-- upstream:merged -->"


def fetch(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "waynehacking8.github.io build"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def _bucket(state: str) -> str | None:
    if state == "merged":
        return "merged"
    if state in ("open", "draft"):
        return "review"
    return None  # closed PRs are not shown


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _counts(merged: int, review: int) -> str:
    parts = [f"{merged} merged"] if merged else []
    if review:
        parts.append(f"{review} in review")
    return ", ".join(parts)


def _search(project: dict, terms: str) -> str:
    """A live GitHub PR search across every repo of a project."""
    repos = "+".join(f"repo%3A{repo}" for repo in project["repos"])
    return f"https://github.com/search?type=pullrequests&q=is%3Apr+{terms}+{repos}"


def build(config: dict, feed: dict) -> tuple[str, str, list[str]]:
    """Return (summary sentence, projects markdown, warnings). Pure: no I/O."""
    return _render(config, feed)[:3]


def tally(config: dict, feed: dict) -> dict:
    """Totals and merged count per project, for the CV, About and metadata."""
    return _render(config, feed)[3]


def _render(config: dict, feed: dict):
    warnings: list[str] = []
    landed: dict[str, str] = config.get("landed") or {}
    picks: dict[str, str] = config.get("picks") or {}

    # Upstream work only: PRs into my own repos are not patches to anyone's stack,
    # and neither are the repos listed under `skip`.
    skip = {repo.lower() for repo in config.get("skip") or []}
    me = feed["user"]["username"].lower()
    prs: dict[str, dict] = {}
    for pr in feed["prs"]:
        bucket = _bucket(pr["state"])
        if bucket and pr["repo"].split("/")[0].lower() != me and pr["repo"].lower() not in skip:
            prs[pr["url"]] = {"repo": pr["repo"], "title": pr["title"], "bucket": bucket}
    if not any(pr["bucket"] == "review" or url not in landed for url, pr in prs.items()):
        # A feed that parses but lists nothing is a broken upstream, not a
        # fact to publish; fail like a fetch error so the last deploy stays.
        raise ValueError("PR feed has no open or merged upstream PRs")
    for url in landed:
        repo = "/".join(url.split("/")[3:5])
        prs[url] = {"repo": repo, "title": picks.get(url, url), "bucket": "merged"}

    owner: dict[str, tuple[int, str | None]] = {}
    projects = []
    for i, project in enumerate(config["projects"]):
        projects.append({**project, "repos": dict(project["repos"])})
        for repo, label in project["repos"].items():
            owner[repo.lower()] = (i, label)
    for pr in prs.values():
        if pr["repo"].lower() not in owner:
            owner[pr["repo"].lower()] = (len(projects), None)
            org = pr["repo"].split("/")[0]
            projects.append({
                "name": pr["repo"],
                "url": f"https://github.com/{pr['repo']}",
                "logo": f"https://github.com/{org}.png?size=128",
                "repos": {pr["repo"]: None},
                "unclaimed": True,
            })

    for url in picks:
        if url not in prs:
            warnings.append(f"pick not open or merged, skipped: {url}")

    blocks = []
    total = {"merged": 0, "review": 0}
    merged_by_project: list[tuple[str, int]] = []
    merged_by_repo: list[tuple[str, int]] = []
    for i, project in enumerate(projects):
        mine = [(url, pr) for url, pr in prs.items() if owner[pr["repo"].lower()][0] == i]
        if not mine:
            continue
        count = {"merged": 0, "review": 0}
        for _, pr in mine:
            count[pr["bucket"]] += 1
            total[pr["bucket"]] += 1
        if count["merged"]:
            merged_by_project.append((project["name"], count["merged"]))
        for repo, label in project["repos"].items():
            n = sum(pr["bucket"] == "merged" and pr["repo"].lower() == repo.lower() for _, pr in mine)
            if n:
                merged_by_repo.append((label or project["name"], n))

        shown = [(url, title) for url, title in picks.items() if url in prs and owner[prs[url]["repo"].lower()][0] == i]
        if not shown:
            # Raw GitHub titles: escape so `<T>` or `[x]` stays text.
            shown = [(url, html.escape(pr["title"]).replace("[", "\\[").replace("]", "\\]")) for url, pr in mine]

        used = {pr["repo"].lower() for _, pr in mine}
        labels = [label for repo, label in project["repos"].items() if label and repo.lower() in used]
        names = ""
        if labels:
            unlabeled = any(label is None and repo.lower() in used for repo, label in project["repos"].items())
            names = (", including " if unlabeled else " across ") + _join(labels)
        counts = _counts(count["merged"], count["review"])
        if count["merged"] and not project.get("unclaimed"):
            # The count opens the live GitHub search behind it, so a reader can check it at the source.
            search = _search(project, f"is%3Amerged+author%3A{me}")
            counts = counts.replace(f"{count['merged']} merged", f'<a href="{search}">{count["merged"]} merged</a>')

        lines = [
            '<section class="pb-split pb-patches" markdown>',
            f'<div class="pb-project"><img src="{project["logo"]}" alt="" width="64" height="64" />',
            f'<h2><a href="{project["url"]}">{project["name"]}</a></h2>',
            f'<p>{counts}{names}</p>',
        ]
        if project.get("reviewed"):
            # Only for projects marked `reviewed` in patches.yml, so no link opens an empty search.
            lines.append(f'<p><a href="{_search(project, f"reviewed-by%3A{me}+-author%3A{me}")}">Reviews</a></p>')
        lines.append("</div>")
        lines.append("")
        for bucket, heading in (("merged", "Merged"), ("review", "In review")):
            items = [(url, title) for url, title in shown if prs[url]["bucket"] == bucket]
            if not items:
                continue
            lines += [f'<p class="pb-patch-group">{heading}</p>', ""]
            for url, title in items:
                label = owner[prs[url]["repo"].lower()][1]
                line = f"- [{title}]({url})"
                if url in landed:
                    line += f", {landed[url]}"
                if label:
                    line += f" ({label})"
                lines.append(line)
            lines.append("")
        lines.append("</section>")
        blocks.append("\n".join(lines))

    day = feed["generatedAt"][:10]
    summary = f"**{total['merged']} merged and {total['review']} in review** as of {day}"
    body = "\n\n".join(blocks)
    merged_by_project.sort(key=lambda item: -item[1])  # stable: config order breaks ties
    merged_by_repo.sort(key=lambda item: -item[1])
    return summary, body, warnings, {**total, "merged_by_project": merged_by_project, "merged_by_repo": merged_by_repo}


def cv_macros(stats: dict) -> str:
    r"""LaTeX macros the CV reads with \input{stats}."""
    names = [name for name, _ in stats["merged_by_project"]]
    # Per repo, so each number matches a GitHub search on that repo.
    groups = r" $\cdot$ ".join(f"{name} ({n})" for name, n in stats["merged_by_repo"])
    return "\n".join([
        "% Generated by hooks/patches.py from the PR wall feed. Do not edit.",
        rf"\newcommand{{\upstreammerged}}{{{stats['merged']}}}",
        rf"\newcommand{{\upstreamwhere}}{{{_join(names)}}}",
        rf"\newcommand{{\upstreamgroups}}{{{groups}}}",
        "",
    ])


_state: dict = {}


def _load() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    feed = fetch(config["source"])
    summary, body, warnings, stats = _render(config, feed)
    for warning in warnings:
        log.warning(warning)
    _state.update(summary=summary, body=body, stats=stats)


def on_config(config, **_):
    # One fetch per build; templates read config.extra.upstream.
    _load()
    config["extra"]["upstream"] = {"merged": _state["stats"]["merged"]}
    return config


def on_page_markdown(markdown: str, page, **_):
    if SUMMARY_MARK in (page.meta.get("lead") or ""):  # shown by the template, so as HTML
        summary = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", _state["summary"])
        summary = re.sub(r"\d{4}-\d\d-\d\d", r'<time>\g<0></time>', summary)
        page.meta["lead"] = page.meta["lead"].replace(SUMMARY_MARK, summary)
    return (
        markdown.replace(PROJECTS_MARK, _state["body"])
        .replace(MERGED_MARK, str(_state["stats"]["merged"]))
    )


def on_post_build(config, **_):
    # llms.txt is copied as a static file, so it never passes on_page_markdown.
    path = Path(config["site_dir"]) / "llms.txt"
    if path.exists():
        path.write_text(path.read_text(encoding="utf-8").replace(MERGED_MARK, str(_state["stats"]["merged"])), encoding="utf-8")


if __name__ == "__main__":
    # CI: python hooks/patches.py cv/stats.tex  (before the LaTeX step)
    import sys

    _load()
    Path(sys.argv[1]).write_text(cv_macros(_state["stats"]), encoding="utf-8")
