"""Writes /build.json: which commit and which run of the workflow made this build, so anybody can ask the live site.

It also holds a hash of the text of every page. tools/indexnow.py compares two builds by them.
"""
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


_pages: dict = {}


def on_env(env, files, **_):
    _pages.clear()
    for page in (f.page for f in files.documentation_pages()):
        text = "\n".join((page.title or "", str(page.meta.get("description", "")), page.markdown))
        _pages[page.canonical_url] = hashlib.sha256(text.encode()).hexdigest()[:12]
    return env


def on_post_build(config, **kwargs):
    commit = os.environ.get("GITHUB_SHA") or subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    run = "-".join(filter(None, (os.environ.get("GITHUB_RUN_ID"), os.environ.get("GITHUB_RUN_ATTEMPT")))) or "local"
    built = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (Path(config["site_dir"]) / "build.json").write_text(json.dumps({"commit": commit, "run": run, "built": built, "pages": _pages}) + "\n")
