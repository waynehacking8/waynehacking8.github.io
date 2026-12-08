# Handoff: wayne.is-a.dev

Not published: `exclude_docs` in mkdocs.yml keeps this file out of the site.

## State (2026-11-05)

- Deploys on push to main and hourly: `.github/workflows/deploy.yml` runs the unit tests, writes cv/stats.tex, builds `cv/cv.tex` with XeLaTeX, copies it to `docs/cv.pdf`, runs `mkdocs build --strict`, checks internal links with lychee, and publishes the `site/` folder as a Pages artifact (Pages source: GitHub Actions; gh-pages is no longer used). Only the deploy job holds `pages: write` and `id-token: write`. Actions are pinned to commit SHAs and requirements.txt to exact versions; Dependabot (`.github/dependabot.yml`) proposes weekly updates. Rollback to the old flow: `gh api -X PUT repos/waynehacking8/waynehacking8.github.io/pages -f build_type=legacy -f source[branch]=gh-pages -f source[path]=/` and restore the previous deploy.yml.
- Current role: Field Application Engineer, Taiwan AILabs (About, Experiences, llms.txt, JSON-LD in overrides/main.html, cv.tex).
- Deploys also run hourly (cron :17) so the Patches page follows GitHub. `hooks/patches.py` reads `https://prs.wayne.is-a.dev/api/contributions.json` at build time and fills the `<!-- patches:summary -->` and `<!-- patches:projects -->` markers in docs/patches.md. State and every count come from the feed; `patches.yml` only groups repos into projects, lists the featured PRs with short titles, and names PRs that landed outside the merge button (PyTorch ghstack). PRs into my own repos are skipped. A repo no project claims shows up as its own group. A featured PR that gets closed drops off with a build warning. If the feed is down the build fails and the last deploy stays live. Tests: `python -m unittest discover -s tests` (also run in CI).
- GitHub's own cron fires only a few times a day, so the hourly run really comes from a Cloudflare Worker (`tools/dispatcher` in the my-pull-requests repo, live since 2026-11-06) that calls workflow_dispatch on deploy.yml at :17. Those runs show as event `workflow_dispatch`. Its token expires 2027-11-06; renewal steps are in that README.
- Every run redeploys the same commit, and deploy-pages tracks deployments by commit SHA, so a deploy can report success while Pages keeps serving an older build (actions/deploy-pages#383; the PR wall sat 8 hours stale on 2026-11-10). The deploy job therefore ends by checking that the live `cv.pdf` hash equals this build's (XeLaTeX stamps the build time, so it differs every build) and fails otherwise. Fix a failure by pushing any commit, which gives the next deploy a new SHA.
- Home is the About page (docs/index.md, Material layout). A one-page redesign modeled on another person's site went live on 2026-11-16 and was reverted the same day at Wayne's request; do not redo it. Patches page links are live GitHub searches across every repo of a project (`_search` in hooks/patches.py); a Reviews link shows only for projects with `reviewed: true` in patches.yml. CI builds with `--strict`, so a pick whose PR closed fails the deploy: drop picks when PRs close.
- To feature a new PR: add its URL and short title under `picks`. Nothing else needs editing.
- Every upstream count on the site is live, from the same fetch: Patches page, About (`<!-- upstream:merged -->` in docs/index.md), llms.txt (rewritten in `on_post_build`, since it is a static file), the JSON-LD description (`config.extra.upstream.merged` in overrides/main.html), and the CV. For the CV, CI runs `python hooks/patches.py cv/stats.tex` before LaTeX; cv.tex does `\input{stats}` and uses `\upstreammerged`, `\upstreamwhere`, `\upstreamgroups`. The committed cv/stats.tex is only a snapshot for local LaTeX builds. Do not type a count into any page again. Cross-check: `gh api -X GET search/issues -f q='is:pr author:waynehacking8 is:merged -user:waynehacking8 -repo:is-a-dev/register -repo:chihmingyang/cs2680'` plus the landed PyTorch PR.
- MathJax (blog math pages) loads from jsDelivr with an SRI sha384; bumping the version means recomputing the hash from the npm tarball.

- 2026-12-08: added the MFlashKV post (blog/mflashkv-ssd-sparse-kv.md). Its hero PNG comes from `tools/figs/mflashkv_window.py` (SVG, then a 1200x630 browser screenshot; see tools/figs/README.md). The same commit dropped the TensorRT-LLM#16276 pick, which closed unmerged on 2026-12-03 and had failed every hourly deploy since.
- 2026-12-08 (later): rewrote the MFlashKV post around design trade-offs with few numbers, comparisons with prior work at the end of each section, and five in-body figures (four paper figures from `tools/figs/crop_paper_figs.py`, one README screenshot under `docs/assets/blog/mflashkv/`). Shipped (e0ff692, b512bff), plus a site-wide fix so figure captions sit flush under the image (8e83c90, extra.css key bumped in 8ae7808).
- 2026-12-08: removed the vLLM FlashInfer async race post (blog/vllm-flashinfer-async-race.md), its card, nav entry and chart image at Wayne's request (72e3123).
- 2026-12-08: editorial styling pass (275679e), the last block of extra.css. Wayne called the old look AI-template: no floating rounded card, no side accent bars, no pills, glass or hover lift, blog index is a ruled list, two text faces, post titles come from each post's h1 (nav entries carry no labels). Keep new styling inside these rules; `impeccable detect --json docs/stylesheets/extra.css` should return [].
- Local build: the system python3 (3.9) cannot install requirements.txt (backrefs 8.2.1); make the scratchpad venv from a Python 3.12, for example a micromamba env.

## Traps

- No custom response headers on GitHub Pages: HSTS, CSP and frame headers are missing and cannot be added here. Scanners will flag them.
- Copy rules: no emoji, no dash punctuation, no AI-template phrasing. Blog posts are English only since 2026-11-16 (Wayne: "所有blog改成全英文 把中文都拔掉"): no zh-Hant halves, no Chinese titles or cards. Never mention RTX PRO 6000 or 96GB; say "Blackwell workstation".
- A locally built `site/` must not be committed; CI builds its own.
- The TeXLive image is pinned by digest in deploy.yml (`docker_image`); Dependabot does not see it, so bump it by hand when the CV needs a newer TeX. lychee remaps `https://wayne.is-a.dev/...` onto the build, so self-links are checked; directory links need an index.html.
- requirements.txt was frozen on Windows, so it lists colorama; harmless on Linux. The gh-pages branch is no longer deployed from and can be deleted.
- GitHub disables scheduled workflows after 60 days without repo activity; a push re-enables them. The PR wall's PR_COUNT must stay above the real open plus merged total, or the Patches page undercounts.

## Open

- Nothing blocking.
