# Readability across all pages

Every page in the sitemap reads well at desktop and phone width: no word split across lines, no leaked
Markdown, no tiny or low-contrast text, no sideways scroll, tables that fit, and on posts a table of
contents that stays in the window without writing anchors into the URL.

## Sub-features

- `read-text` checks split words, leaked Markdown, text under 12 px and contrast under 4.5:1.
- `read-layout` checks sideways scrolling, skipped heading levels, table cells and shrunk images.
- `read-toc` checks `tocBelowWindow`, `tocActiveHidden` and `hashTracking` on posts.

## How to get to it (user POV)

- Open any page of the site at 1470 px or 390 px wide and read it.

## Driving it with ego-browser

Preconditions:

- `doctor.sh PORT` prints OK, or the live site is the target.

- **Whole site.** Run `mkdir -p verification/runs/DATE-readability`, then `sed 's#__BASE__#http://127.0.0.1:PORT#' tools/readability_audit.mjs | ego-browser nodejs > verification/runs/DATE-readability/audit.json`.
  The output is one JSON array of `{ width, path, issues }`; an empty array is clean.
- **Some pages.** Add `-e 's#^const paths = \(.*\);$#const paths = \1.filter((p) => p.includes("/blog/"));#'`
  to the `sed` to audit only matching paths.
- **Proof.** Keep `audit.json`. Every finding is either fixed or one of the accepted kinds below.

## Gotchas

- Accepted findings: `lineTooLong` on CJK lines, `wallOfText`, `imageShrunk` on diagrams on a phone, and
  `codeScrolls` on the pp-intro post. Anything else is a regression.
- Use `127.0.0.1`, never `localhost`: `localhost` can resolve to `::1`, where another session's server
  may listen on 8765.
- The full run visits every sitemap page twice and takes several minutes.
