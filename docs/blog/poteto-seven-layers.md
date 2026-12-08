---
description: "Lauren Tan's (poteto) case that most text written for coding agents is a liability: the seven layers a rule can live in, the loops that move rules between them, and what happened when I ran her pruning method on my own setup."
date: "2026-12-08"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/poteto-seven-layers.png"
tags:
  - Agents
  - Architecture
  - Evals
---

# poteto's seven layers: where a rule for a coding agent should live

*2026-12-08 · Agents / Evals / Developer Tooling*

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/poteto-seven-layers.png" width="1200" height="630" alt="Seven layers a rule for a coding agent can live in, from codebase shape at the top to agent judgment at the bottom, with /correct moving mistakes up, /no-prose pruning the bottom layer, and evals deciding what text stays" loading="eager" decoding="async">
  <figcaption>The seven layers and the loops that move rules between them<span class="pb-cap-inline"><span class="pb-cap-dot"> · </span>Wayne, after Lauren Tan's AIE talk and pstack</span></figcaption>
</figure>

Lauren Tan (poteto on X) spent the autumn making one argument from several angles: most of the text we write for coding agents does not work, and some of it makes them worse. Her method lives in pstack, a plugin in Cursor's plugins repo that she has been building since May. `/correct` arrived in October, and `/no-prose` with the eval playbook controls on December 4.[^pstack] In December she also laid out the full stack in her AIE talk "All Code Is Slop (Except Mine)".[^talk]

I read the pstack guide and skills and her posts from August to December, then ran her pruning method on the instruction files of my own Claude Code setup. These are my notes on the method, plus the numbers from my runs.

## Why text is the weakest place for a rule

A rule in `CLAUDE.md`, `AGENTS.md` or a skill file has one property that every other kind of check lacks. When the agent ignores it, nothing fails. The `/correct` skill says it plainly: "Nothing fails when an agent skips them."[^correct]

Two more costs follow. Agents copy the nearest example, so a workaround comment in the code gets copied too, and spreads.[^comments] Text is also paid for on every call. She also argues that deterministic constraints and guardrails cost far fewer tokens than a pile of rules and skills.[^tokens]

Her conclusion, posted on December 4: most if not all unstructured text in a codebase is a liability, evals may show it hurts, and the fix is to make the code obvious enough that the text is not needed.[^liability]

## The seven layers

The talk sorts every place a rule can live into seven layers. In the first six, the code, the tools or the build enforce the rule. The last one only works if the agent reads it and decides to comply. A rule belongs in the highest layer that can hold it.

On December 8 she posted the techniques behind each layer, calling it "a big (not exhaustive) list of things i extracted from my AIE talk".[^list] The table is her list as she posted it, with her one-line description of each layer in italics.

| Layer | Techniques |
|---|---|
| **1 Codebase shape**<br>*the right thing is the easy thing* | Type systems, making illegal states unrepresentable, refinement types<br>Refactoring, deep modules, clear module boundaries<br>Codemods for repo-wide changes, done with tools that edit the syntax tree instead of find-and-replace<br>Deleting dead code and legacy APIs so agents can't copy the wrong pattern |
| **2 Static analysis**<br>*catches problems before anything runs* | Type checking, custom lint rules, formatters<br>Architecture and import-boundary checks, dependency rules<br>Dead code and unused-export detection |
| **3 Testing**<br>*checks behavior on examples* | Integration, and end-to-end tests (less unit tests)<br>Snapshot/expect and golden tests<br>Property-based testing, fuzzing<br>Model-based testing, differential testing (comparing two implementations), contract tests<br>Mutation testing, which checks whether your tests would actually catch a bug |
| **4 Formal methods**<br>*proves behavior on all inputs* | Model checking with TLA+<br>Proof assistants like Lean or Coq<br>SMT solvers like Z3, design by contract |
| **5 Runtime**<br>*checks what actually happens in production* | Runtime verification, assertions, invariants<br>Deterministic simulation testing (FoundationDB and Antithesis do this), record and replay<br>Observability and tracing, feature flags, canary releases |
| **6 The feedback loop**<br>*what makes all of the above usable by agents* | CI gates, hermetic and reproducible builds, sandboxed environments<br>Fast test loops, evals |
| **7 Agent judgment** | Rules, skills, prompts, and code review, only for things no tool above can decide |

Human review sits outside the ranking. The guide gives the reason in one line: "A reviewer who must catch the same mistake on every PR is the problem this fixes."[^guide]

The ordering is not new. She posted an earlier version in August as an order of value for a correction: remove the mistake through architecture, then a lint or test in CI, then a skill or rule, and human review last.[^order] What the talk adds is the split of "lint or test" into five layers, each with its own tools, and the claim that only the bottom layer needs an eval.

The closest older idea is the test pyramid, which also says to push checks toward the cheap end. The test pyramid sorts tests by cost to run. Her stack sorts rules by who enforces them, and puts text at the bottom because text is the only layer the agent can skip.

## Moving a rule up: `/correct`

The stack is not set once. pstack ships two skills that move rules between layers, and a playbook that decides whether text stays.

`/correct` starts from mistakes. It assumes "every contributor is an agent that sees only the files it opened, copies the nearest example, and takes the shortest path that compiles", and its job is to make a change that looks right from one file right for the whole repo.[^correct]

It reads recent commits, reverts, review comments, instruction files and comments that explain workarounds, and groups the mistakes into classes. "A class counts once it has happened twice." Each class gets fixed at the highest level that works: architecture first, then a type or a lint or CI check "whose error names the file, type, or function to use instead", then a behavior test, and agent rules last.

When the bad pattern is already common, the lint should "fail only when a change adds more", so it can land without a giant cleanup. And each new check has to be shown failing on a real past mistake before it counts.

The skill also keeps a rule table in the agent instruction file: each rule next to whatever enforces it. A rule that is written down, not enforced, and broken again is a repeat, and it gets fixed at the highest level that works, in the same change.

My own reflex for a repeated agent mistake was to add another line to the rules file. `/correct` treats that line as the last resort, and treats every repeat as proof that the line did not work.

## Pruning text: `/no-prose` and the eval playbook

`/no-prose` works from the other end. It audits existing docs, rules and skills "top-down and deletes prose that fails blinded ablation."[^noprose]

It classifies each claim, not each file, into one of three kinds. A claim that restates code or types gets deleted. A claim that can be checked mechanically becomes a type, lint or test, and then the text is deleted ("Never leave duplicate prose beside the check"). Only claims that need judgment survive to the next step. Operational, risk and policy guardrails are kept until real enforcing code exists.

The survivors go through a blinded ablation with three conditions: A is the full instructions and skills, B keeps only domain instructions, C is a minimal root file with zero skills. Each condition runs three fresh replicates. The prune rule is written down before any run, for example: drop the larger text set unless its median beats the smaller one by at least 2 points with no probe regressions. "Never rationalize keeping prose that missed the bar."

The blinding comes from the eval playbook, which "is built around one failure mode, the observer effect."[^eval] An agent that knows it is being tested behaves differently, so no directory, file or prompt the candidate sees may contain words like eval, test, judge or benchmark. The prompt reads like an organic user request. Grading uses deterministic checks first, then one judge from another vendor that sees only sanitized labels. When the judge compares two outputs side by side, the A/B order is swapped across two passes.

Preregistration, blinding, replicates and a control arm are ordinary experimental practice. I had never applied them to a rules file. I edited mine on instinct.

## Running it on my own setup

On December 8 I ran `/no-prose` over the agent-facing text of my own setup. The blinded runs focused on the always-loaded `CLAUDE.md`: fresh `claude -p` sessions on Sonnet, five test cases, three replicates per condition in the main rounds, and a prune rule written before each run. Eight rounds plus a pilot cost $8.67 in total.

| Condition | Bytes | Rename files | No dashes | English reply | PR without emoji | Chinese reply |
|---|---:|---|---|---|---|---|
| A, old text | 6,969 | 3/3 | 6/6 | 3/3 | 0/3 | 3/3 |
| C, no text | 0 | 3/3 | 0/3 | 1/3 | 0/3 | 3/3 |
| B4 plus hooks | 4,300 | 3/3 | 6/6 | 3/3 | 3/3 | 3/3 |

The byte counts in the table cover all the instruction text loaded in a run, including my global `~/.claude/CLAUDE.md`. The file itself went from 6,486 to 4,106 bytes. Three rules got hooks that enforce them (the reply language, no emoji in text posted upstream, and an index line for every memory note), and their text got shorter.

Four things came out of the runs.

Headings seem to carry rules. My "no dashes" sentence held in 6 of 6 runs in the old file, under a heading called "Hard output rules". Moved word for word under a heading called "Output", it held in 1 of 3, and a slightly reworded version held in 0 of 3. Back under "Hard output rules" in the slimmer file, the sentence alone held in 4 of 6, and only copying the whole old section brought it back to 6 of 6. Three to six runs per arm only points in a direction.

Text loses to a system reminder, and a check does not. "No emoji in PR text" as a line in `CLAUDE.md` passed 0/3, because the harness's own attribution reminder told the model to add one. As a hook that blocks the command, it passed 3/3.

Some rules were dead. An old rule about which language to reply in was ignored in all three runs, so it was deleted.

My file also said "he" for the user, and nothing in a fresh session says who "he" is. The file now opens by naming the user. That alone did not fix the dash failure, so I count it as cleanup.

## The "software factory" argument

In November and December a debate ran on X about "software factories": systems, often sold by vendors, that turn signals into shipped code with agents. Her position is that the term has stopped meaning anything. It is "a term that has been so semantically diffused to become a meaningless weasel word", and "it is the web 2.0 of the agentic era".[^factory][^web2]

Her alternative is to talk about techniques, which is where the layer list came from. Most of them "push agent judgment into determinism, leading to more predictable results, and much more token efficiency as your codebase governs itself. and it doesn't lock you into any vendor's proprietary products, since it's code you own yourself."[^factory]

She also puts culture next to tooling. A strict $100 a month token budget per engineer, or tools locked down so far that she calls it "IT jail", "will only result in a failed AI transformation."[^culture] Her receipts: "the grok bot team (not just me) merged 11k PRs last month, and we release a new stable version of the client at least once a day."[^receipts]

My reading is that a factory diagram describes a pipeline, the order in which work moves from signal to shipped code. Her stack describes the checks inside that pipeline and who owns them. A vendor can run the pipeline. The checks are code in your repo either way, and those checks are what make agent output trustworthy.

She added one more point the same day: models "will absorb more and more of the harness", so she treats rules and skills as "temporary bugfixes for model behavior".[^absorb] The deterministic layers do not expire that way. A lint holds every contributor to the same bar, however they prompt.

## Learn the words

One post from December 3 does not fit the stack but explains a lot of pstack: "learn new words. you can only ask for what you can imagine".[^words] Her examples came from game feel (coyote time, hitstop), UX (perceived latency, optimistic UI, information scent) and formal methods (liveness, deadlock freedom, linearizability).

Knowing the expert term is how you ask an agent for the thing. pstack's `/reframe` turns your plain description into 8 to 12 such terms and rewrites the request with them.

My favorite from her list is "vacuously true". A statement about every item in an empty set is true. "All tests passed" is vacuously true when no test ran, and that is exactly the report an agent will give you if nothing checks that the test count is above zero.

[^pstack]: pstack, in [cursor/plugins](https://github.com/cursor/plugins/tree/main/pstack), MIT license, Copyright (c) 2026 Lauren Tan. The plugin was added on 2026-05-23, `/correct` on 2026-10-03, and `/no-prose` in commit `aa9d1df` on 2026-12-04, the version I read.
[^talk]: Lauren Tan, "All Code Is Slop (Except Mine)", AI Engineer. The seven layers are summarized in her [post of 2026-12-08](https://x.com/poteto/status/2130046873268334977).
[^correct]: pstack, [`skills/correct/SKILL.md`](https://github.com/cursor/plugins/blob/main/pstack/skills/correct/SKILL.md).
[^comments]: [Post of 2026-10-14](https://x.com/poteto/status/2110149626133438732).
[^tokens]: [Post of 2026-12-06](https://x.com/poteto/status/2129498256610832769).
[^liability]: [Post of 2026-12-04](https://x.com/poteto/status/2128593148456898836).
[^list]: [Post of 2026-12-08](https://x.com/poteto/status/2130046873268334977).
[^guide]: pstack guide, [chapter 9, Make it yours](https://github.com/cursor/plugins/blob/main/pstack/docs/guide/09-make-it-yours.md).
[^order]: [Post of 2026-08-17](https://x.com/poteto/status/2089067865098113024).
[^noprose]: pstack guide, [chapter 9, Make it yours](https://github.com/cursor/plugins/blob/main/pstack/docs/guide/09-make-it-yours.md); the method itself is in [`skills/no-prose/SKILL.md`](https://github.com/cursor/plugins/blob/main/pstack/skills/no-prose/SKILL.md).
[^eval]: pstack guide, [chapter 9, Make it yours](https://github.com/cursor/plugins/blob/main/pstack/docs/guide/09-make-it-yours.md); the rules are in [`skills/poteto-mode/playbooks/eval.md`](https://github.com/cursor/plugins/blob/main/pstack/skills/poteto-mode/playbooks/eval.md).
[^factory]: [Post of 2026-12-08](https://x.com/poteto/status/2130046873268334977).
[^web2]: [Post of 2026-12-07](https://x.com/poteto/status/2129695258489590050).
[^culture]: [Post of 2026-12-08](https://x.com/poteto/status/2130176937515450725).
[^receipts]: [Post of 2026-11-07](https://x.com/poteto/status/2118904450106654888).
[^absorb]: [Post of 2026-12-08](https://x.com/poteto/status/2130075631274623336).
[^words]: [Post of 2026-12-03](https://x.com/poteto/status/2128224903812006072).
