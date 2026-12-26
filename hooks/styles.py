"""Puts the style rules a page needs into the page, so its first picture waits for no other file.

The full stylesheets load after the page has and take over in one step when all of them are there. window.pbStyles says when:
whatever else comes after the page waits for it and never for the load event, which one hanging file or a browser can withhold.
A rule counts as needed when every class, id and element of one of its selectors is in the page or in a script the page
runs. What stands in :not() and [] is left out of that, so a rule is kept once too often and never missing.
Has to run after versions.py, which writes the addresses of the stylesheets.
"""
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urljoin, urlsplit

SHEET = re.compile(r'[ \t]*<link rel="stylesheet" href="([^"]+)">\n?')
SCRIPT = re.compile(r'<script\b[^>]*\bsrc="([^"]+)"')
INLINE = re.compile(r"<script\b(?![^>]*\b(?:src|type=\"application))[^>]*>(.*?)</script>", re.S)
NAMES = re.compile(r'\b(?:class|id)=(?:"([^"]*)"|([^\s>"]+))')
WORD = re.compile(r"[\w-]+")
ASIDE = re.compile(r":not\((?:[^()]|\([^()]*\))*\)|\[[^\]]*\]")
CHOICE = re.compile(r":(?:is|where)\(((?:[^()]|\([^()]*\))*)\)")
NEEDS = re.compile(r"([.#]?)(-?[A-Za-z_][\w-]*)")
VARIABLE = re.compile(r"""(?<=[{;\s])(--[\w-]+)\s*:((?:url\("[^"]*"\)|"[^"]*"|'[^']*'|[^;}"'])*);?""")
READ = re.compile(r"var\(\s*(--[\w-]+)")
GROUP = ("@media", "@supports", "@layer", "@container")
VENDOR = "/assets/javascripts/"  # Material's own script is minified: only its md- names tell a class from a variable

LOADER = """<script>window.pbStyles = new Promise(function (done) {
  var started = false;
  function start() {
    if (started) return;
    started = true;
    var links = [].slice.call(document.querySelectorAll("link[data-late]")), left = links.length;
    links.forEach(function (link) {
      link.onload = link.onerror = function () {
        link.onload = link.onerror = null;
        if (--left) return;
        links.forEach(function (one) { one.media = "all"; });
        if (links.every(function (one) { return one.sheet; })) document.getElementById("pb-first").remove();
        done();
      };
      link.href = link.dataset.late;
    });
  }
  if (document.readyState === "complete") start(); else addEventListener("load", start, { once: true });
  setTimeout(start, 8000);  // one picture that never comes must not hold the styles back
});</script>
"""


def split(text: str, mark: str = ",") -> list:
    """The parts of a list, brackets kept whole."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in "([") - (c in ")]")
        if c == mark and not depth:
            parts.append(text[start:i])
            start = i + 1
    return [*parts, text[start:]]


@lru_cache(maxsize=None)
def rules(css: str) -> tuple:
    """(head, body) for each block and (statement, None) for each line such as @import."""
    found, i, start, size = [], 0, 0, len(css)
    quote = depth = 0
    head = ""
    while i < size:
        c = css[i]
        if c == "\\":
            i += 1
        elif quote:
            quote = 0 if c == quote else quote
        elif c in "\"'":
            quote = c
        elif css.startswith("/*", i):
            end = css.index("*/", i) + 2
            css, size = css[:i] + css[end:], size - (end - i)
            continue
        elif c == "{":
            depth += 1
            if depth == 1:
                head, start = css[start:i].strip(), i + 1
        elif c == "}":
            depth -= 1
            if not depth:
                found.append((head, css[start:i].strip()))
                start = i + 1
        elif c == ";" and not depth:
            found.append((css[start : i + 1].strip(), None))
            start = i + 1
        i += 1
    return tuple(found)


@lru_cache(maxsize=None)
def wants(selector: str) -> tuple:
    """Names that all have to be there, and lists of which one has to."""
    selector = ASIDE.sub("", selector)
    choices = tuple(tuple(wants(s) for s in split(m[1])) for m in CHOICE.finditer(selector))
    plain = re.sub(r"\\.", "\\\\", CHOICE.sub("", selector))
    plain = re.sub(r"::?[\w-]+(\([^)]*\))?", " ", plain)
    return tuple(name for _, name in NEEDS.findall(plain)), choices


def there(want: tuple, names: set) -> bool:
    return all(n in names for n in want[0]) and all(any(there(w, names) for w in one) for one in want[1])


def needed(css: str, names: set) -> str:
    kept = []
    for head, body in rules(css):
        if body is None:
            kept.append(head)
        elif head.startswith(GROUP):
            if not head.startswith("@media print") and (inner := needed(body, names)):
                kept.append(f"{head}{{{inner}}}")
        elif head.startswith("@"):
            kept.append(f"{head}{{{body}}}")
        elif use := [s.strip() for s in split(head) if there(wants(s), names)]:
            kept.append(f"{','.join(use)}{{{body}}}")
    return "".join(kept)


def squeeze(css: str, names: set) -> str:
    """Drops the variables no rule or script reads, the keyframes nothing names, and the line breaks."""
    size = 0
    while size != len(css):  # a variable can be the only reader of another
        size, read = len(css), set(READ.findall(css)) | names
        css = VARIABLE.sub(lambda m: m[0] if m[1] in read else "", css)
    for head, body in rules(css):
        if head.startswith("@keyframes") and not re.search(rf"animation[\w-]*:[^;}}]*\b{re.escape(head.split()[1])}\b", css):
            css = css.replace(f"{head}{{{body}}}", "", 1)
    return re.sub(r"\s*\n\s*", " ", css)


def on_post_build(config, **_):
    site = Path(config["site_dir"])

    @lru_cache(maxsize=None)
    def read(path):
        return (site / path.lstrip("/")).read_text(encoding="utf-8")

    @lru_cache(maxsize=None)
    def sheet(path):
        """A stylesheet whose addresses hold from any page."""
        return re.sub(r"""url\((["']?)(?!data:|https?:|#|/)([^"')]+)\1\)""", lambda m: f'url("{urljoin(path, m[2])}")', read(path))

    @lru_cache(maxsize=None)
    def words(path):
        found = WORD.findall(read(path))
        return frozenset(w for w in found if w.startswith("md-")) if VENDOR in path else frozenset(found)

    for page in sorted(site.rglob("*.html")):
        text = page.read_text(encoding="utf-8")
        links = list(SHEET.finditer(text))
        if not links:
            continue
        here = "/" + page.relative_to(site).as_posix()
        names = {n for m in NAMES.finditer(text) for n in (m[1] or m[2] or "").split()}
        names |= {t.lower() for t in re.findall(r"<([a-zA-Z][\w-]*)", text)}
        names |= {w for m in INLINE.finditer(text) for w in WORD.findall(m[1])}
        for m in SCRIPT.finditer(text):
            path = urlsplit(urljoin(here, m[1])).path
            if "//" not in m[1]:
                names |= words(path)
        css = "".join(needed(sheet(urlsplit(urljoin(here, m[1])).path), names) for m in links)
        late = "".join(f'<link rel="stylesheet" data-late="{m[1]}" media="print">\n' for m in links)
        plain = "".join(f'<link rel="stylesheet" href="{m[1]}">' for m in links)
        first = f'<style id="pb-first">{squeeze(css, names)}</style>\n{late}<noscript>{plain}</noscript>\n{LOADER}'
        at = links[0].start()
        text = SHEET.sub("", text)
        page.write_text(text[:at] + first + text[at:], encoding="utf-8")
