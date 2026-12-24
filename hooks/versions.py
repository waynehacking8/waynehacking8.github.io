"""Puts ?v=<hash of the file> on every link to our own scripts and stylesheets, so a deploy reaches readers at once.

GitHub Pages lets browsers keep a file for 10 minutes. A name that changes with the content needs no hand to bump it.
"""
import hashlib
import re
from pathlib import Path

LINK = re.compile(r"""(?<=["'=])((?:https?://[^"'\s>]*?/|[./]*)(?:javascripts|stylesheets)/([\w.-]+\.(?:js|css)))(?=["'\s>])""")


def on_post_build(config, **kwargs):
    site = Path(config["site_dir"])
    files = {p.name: p for d in ("javascripts", "stylesheets") for p in (site / d).glob("*.*") if p.suffix in (".js", ".css")}

    def version(name, above=()):
        """The hash of a file, after the links inside it have theirs."""
        if name in above:
            raise ValueError("scripts import each other: " + " ".join(above))
        stamp(files[name], (*above, name))
        return hashlib.sha256(files[name].read_bytes()).hexdigest()[:10]

    def stamp(path, above=()):
        text = path.read_text(encoding="utf-8")
        new = LINK.sub(lambda m: f"{m[1]}?v={version(m[2], above)}" if m[2] in files else m[0], text)
        if new != text:
            path.write_text(new, encoding="utf-8")

    for page in site.rglob("*.html"):
        stamp(page)
