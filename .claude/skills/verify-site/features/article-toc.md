# Article table of contents

On a blog post the desktop sidebar holds a table of contents under the profile. It stays inside the
window while the sticky sidebar is pinned, marks the section being read and keeps that entry in view,
and reading never writes `#section` anchors into the URL. On a phone the table of contents is a
collapsible box above the post.

## Sub-features

- `toc-fit` keeps the desktop TOC box inside the window while the sidebar is pinned.
- `toc-follow` marks the current section (`a.pb-toc-active`, `aria-current="location"`) and scrolls the box to it.
- `toc-no-hash` leaves the URL without `#anchor` while reading (`navigation.tracking` is off).
- `toc-soft-nav` rebuilds the TOC after soft navigation from the blog index.
- `toc-phone` shows `.pb-article-toc--mobile` and hides the desktop TOC under 1024 px.
- `toc-compact-profile` shrinks the profile above the TOC on posts (`pb-side--compact`: photo thumbnail, name and links in one block) and restores it on other pages after soft navigation.
- `toc-collapse` lists subsections under the current section only (`li.pb-toc-open`), so no post's TOC needs a scrollbar at a 760 px window.

## How to get to it (user POV)

- Open a post directly, for example `/blog/inference-engines-talked-about/`, and scroll.
- Open the blog index `/blog/` and choose a post card; pb-filter.js swaps the page in place.
- Open a post on a phone.

## Driving it with ego-browser

Preconditions:

- `doctor.sh PORT` prints OK, or the live site is the target.
- `/blog/inference-engines-talked-about/` exists; it has 19 TOC entries, ten of them subsections (2026-12-15).

- **Hard load, two heights.** Load the post at 1470x700 and 1470x900 and scroll to 30, 60 and 90 percent.
  Run `drive.sh BASE scripts/article-toc.mjs verification/runs/DATE-article-toc`. At each stop the box
  bottom is at or above the window bottom, the active entry lies inside the box, and `location.hash` is empty.
- **Soft navigation.** The same script opens `/blog/`, clicks the post's `a.pb-post-card`, waits for
  `pb-is-navigating` to clear, and repeats the scroll checks. Exactly one entry has `aria-current`.
- **Compact profile.** After the soft navigation the sidebar has `pb-side--compact`; the script then clicks the `About` tab and the class is gone.
- **Phone.** At 390x844 the mobile TOC is visible and the desktop TOC has no height.
- **Proof.** `article-toc.json` has `"pass": true`; look at `toc-desktop-700.png` (TOC inside the
  window, current section highlighted) and `toc-phone.png`.

## Gotchas

- The longest TOC (poteto-seven-layers: 13 sections, up to 7 subsections) shows 20 rows at most and
  fits a 760 px window; the readability audit reports `tocScrolls` for any post whose TOC needs a
  scrollbar at 900 px. Below about 760 px the box scrolls as a fallback.
- The box height is set in JS (`fitDesktopToc`); `max-height` and `min-height` in extra.css are only
  the fallback. A larger CSS `min-height` pushes the box below the window again.
- When the page reaches its end the sidebar scrolls up with the footer; the fit checks apply only
  while the sidebar is pinned (`.pb-side` top at or below 0).
- The checks were shown to fail on the build before the fix (commit 4a3963e): box bottom 983 px in a
  900 px window, and `#at-a-glance`, `#seppia` written into the URL.
- Moving between a page with the full profile and a post (tab click or browser back) runs a view transition. The sidebar's old snapshot is hidden and its group does not animate (extra.css), or the big photo shows as a ghost under the compact header. To check, capture screenshots right after the click; the scripts do not catch it.
