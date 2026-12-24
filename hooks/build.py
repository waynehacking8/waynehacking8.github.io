"""Writes /build.json: which commit and which run of the workflow made this build, so anybody can ask the live site."""
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def on_post_build(config, **kwargs):
    commit = os.environ.get("GITHUB_SHA") or subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    run = "-".join(filter(None, (os.environ.get("GITHUB_RUN_ID"), os.environ.get("GITHUB_RUN_ATTEMPT")))) or "local"
    built = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (Path(config["site_dir"]) / "build.json").write_text(json.dumps({"commit": commit, "run": run, "built": built}) + "\n")
