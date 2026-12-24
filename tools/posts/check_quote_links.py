"""Check every quotation in a post or vault note against the web pages it links to.

Usage: python3 -I tools/posts/check_quote_links.py NOTE_OR_POST.md [--skip HOST ...]

tools/posts/check_quotes.py checks quotes against saved local sources; this one fetches the cited pages.
For each English paragraph before "## Citation" (中譯 callouts, indented blocks, <figure> HTML and
code skipped), every "double-quoted" string of 12 or more characters is searched in the text of the
pages linked in the same paragraph; a paragraph with no link uses the links of the nearest earlier paragraphs of the
same section. Page text is fetched once per URL, tags stripped, whitespace, curly quotes and dashes
folded. Prints OK / MISS / ERR per quote and exits 1 if any quote is missing.

A MISS is a question, not a verdict. Read each one: it can be a heading cross-reference, a phrase of
your own in quotes, a page that refuses scripts (YouTube, DOIs, some PDFs) or text split across tags.
Check those against your saved copy of the source and say so in the review notes.
"""
import argparse
import html
import pathlib
import re
import sys
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (Macintosh) quote-checker"}
QUOTE = re.compile(r'"([^"]{12,}?)"')
LINK = re.compile(r"\]\((https?://[^)\s]+)\)")
DEFAULT_SKIP = ("youtube.com", "youtu.be")


def norm(s):
    s = html.unescape(s)
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace(" ", " ").replace("×", "x")
    s = re.sub(r"[*_`]", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def page_text(url, cache={}):
    if url not in cache:
        req = urllib.request.Request(url, headers=UA)
        raw = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
        if "<html" in raw.lower():
            raw = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
        raw = raw.replace("\\u0026", "&").replace('\\"', '"').replace("\\n", " ")  # Next.js payloads
        cache[url] = norm(re.sub(r"<[^>]+>", " ", raw))
    return cache[url]


def blocks(text):
    """English paragraphs before the Citation section, front matter dropped."""
    if text.startswith("---\n"):
        text = text.split("\n---\n", 1)[1]
    body = re.sub(r"(?s)<figure.*?</figure>", "", text.split("## Citation")[0])
    for block in re.split(r"\n\s*\n", body):
        b = block.strip("\n")
        if b.startswith(("    ", "\t")):
            continue  # admonition bodies in a post (the 中譯 boxes)
        yield b.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--skip", nargs="*", default=[], help="extra hosts to skip, e.g. github.com/xdash")
    a = ap.parse_args()
    skip = DEFAULT_SKIP + tuple(a.skip)
    bad, recent = 0, []
    for b in blocks(pathlib.Path(a.path).read_text(encoding="utf-8")):
        if b.startswith("#"):
            recent = []
            continue
        if b.startswith((">", "```", "???", "!!!", "<")):
            continue
        links = [u for u in LINK.findall(b) if not any(h in u for h in skip)]
        cands = links or [u for blk in reversed(recent) for u in blk][:6]
        if links:
            recent.append(links)
        for q in QUOTE.findall(b):
            if q.startswith(("http", "#")) or "](" in q:
                continue
            hit = None
            for u in cands:
                try:
                    if norm(q) in page_text(u):
                        hit = u
                        break
                except Exception as e:  # network or HTTP error
                    print(f"ERR  {u}  {e}")
            bad += hit is None
            print(f"{'OK  ' if hit else 'MISS'} {q[:72]!r}  <- {hit or ' | '.join(cands) or 'no link'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
