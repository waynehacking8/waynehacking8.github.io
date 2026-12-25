---
description: "My study notes on Lauren Tan's (poteto) pstack: the seven layers a rule for a coding agent can live in, the loops that move rules between them, and the task flow."
date: "2026-12-08"
updated: "2026-12-25"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/poteto-seven-layers/cover-talk.jpg"
tags:
  - Agents
  - Architecture
  - Evals
hero: coupon
---
# poteto's method: pstack and agent-facing text

Teams keep adding text for agents: rules files, [skills](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview) (instruction folders loaded when needed) and docs. Nothing fails when an agent ignores one of those sentences. The open question is which of them actually change what an agent does, and what should replace the ones that don't.

This note is my study of how Lauren Tan (poteto), who writes about coding agents on X, answers it. Her answer is to put each rule in the highest layer of checks that can enforce it. Other text stays only when a blinded test shows that it helps, where blinded means the grader cannot tell which version made each output. The note draws on [pstack](https://github.com/cursor/plugins/tree/main/pstack), her plugin of skills, on her talk at the [AI Engineer](https://www.ai.engineer/) conference and on her X posts.

The whole system looks like this. You give an agent a task with a done check. The harness, the program around the model, lets it read the repo, edit files and run commands. Its change then passes a stack of checks before it merges.

Some of those checks are code, such as types, lint and tests, which fail on their own. The others are sentences that the model may skip. This note is about where each rule belongs in that stack and how repeated mistakes move rules up. The model itself and the servers behind it are outside its scope.

Others work on the same problem from different ends. OpenAI describes [linters whose error messages say how to fix, and a short `AGENTS.md` used as a map](https://openai.com/index/harness-engineering/) to the docs. Claude Code [hooks](https://code.claude.com/docs/en/hooks-guide) run a command at fixed points, whether or not the model chooses to. [Spec Kit](https://github.com/github/spec-kit) puts its weight on a written spec and plan before code. A [study of repository context files](https://arxiv.org/abs/2602.11988) found that they generally did not improve task success and raised inference cost by over 20%.

The note starts with what you bring to the agent, a done check and the right words. It then covers the seven layers where a rule can live and the three loops that move rules between them. It ends with how one task runs through the flow that uses those layers as checks.

**Sources:** [pstack on GitHub](https://github.com/cursor/plugins/tree/main/pstack) (MIT, Copyright (c) 2026 Lauren Tan) | [pstack guide](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/README.md) at commit `aa9d1df` (2026-12-04) | [her X posts, 2026-06-12 to 2026-12-14](https://x.com/poteto) | [more posts from the same months](https://x.com/poteto) | [AI Engineer talk transcript](https://www.youtube.com/watch?v=O_zcc6Xl12g)

## The method in six points

1. Most text written for agents is a liability: enforce what code can enforce, and keep the rest only if a blinded eval shows it helps.
2. Part 1: you can only ask for what you can name, so bring a done check and the right words.
3. Part 2: seven layers check every change. Put each rule in the highest layer that can hold it, and leave agent judgment last.
4. Part 3: `/correct` moves repeated mistakes up the layers, `/no-prose` prunes the text, and the Eval playbook decides what stays.
5. Part 4: `/poteto-mode` runs each task through understand, design, build, verify and ship, using the layers as its checks.
6. On "software factory": she calls it a meaningless term, and her answer is this whole stack, built as code you own. Her techniques for each layer are in the appendix, while the debate and her stream on it have [their own note](../poteto-software-factory/).

The main text runs from here to Exercises and takes about 20 minutes. Each list marked "click to open" is optional. The three appendices at the end are reference: her posts, her 24 principles and the vocabulary.

## Five words to know first

| Term | Meaning |
|---|---|
| Agent-facing prose | Text that people write for an AI to read and obey: `CLAUDE.md`, [`AGENTS.md`](https://agents.md) (a README for coding agents), `.cursor/rules`, `SKILL.md` and architecture docs. |
| Unstructured text | Rules written in natural language. The contrast is types, lint, tests and scripts: those fail when broken, and this text does not. |
| Skill | A folder with a `SKILL.md` file, loaded when needed (on-demand). A root file loads every time (always-on). |
| Lint | A static checker that reports an error when it finds a violation. poteto wants the error message to say how to fix it. |
| Eval | A test of agent performance on fixed tasks, used to compare which of two versions of the instructions works better. |

## The framework

**Source:** her X posts, each linked in [the appendix](#appendix-her-posts) | X post, 2026-12-03 | [no-prose](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/no-prose/SKILL.md) | [pstack guide](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/README.md)

Everything she has posted and packaged fits one system with four parts, summarized in [The method in six points](#the-method-in-six-points) and laid out below. [An appendix](#appendix-her-posts) lists the posts, each tagged with the part it belongs to.

| Part | Question it answers | pstack pieces | Posts |
|---|---|---|---|
| 1 What you bring | What can I ask for? | the five-part prompt, `/in-your-own-words`, `/reframe`, `/sharpen` | [8](https://x.com/poteto/status/2128224903812006072), [16](https://x.com/poteto/status/2104744961904394699), [22](https://x.com/poteto/status/2126754224843473374), [23](https://x.com/poteto/status/2127183911050690606) |
| 2 The stack | Where should a rule live? | `/architect`, types, lints, `/tdd`, formal verification skills, verification skill, CI | [1](https://x.com/poteto/status/2089067865098113024), [4](https://x.com/poteto/status/2110149626133438732), [6](https://x.com/poteto/status/2111133080526495985), [10](https://x.com/poteto/status/2129498256610832769), [12](https://x.com/poteto/status/2130046873268334977), [13](https://x.com/poteto/status/2130101150418346219), [17](https://x.com/poteto/status/2109699980248408574), [18](https://x.com/poteto/status/2117043478140276847), [20](https://x.com/poteto/status/2118416074601545968), [21](https://x.com/poteto/status/2121646643124809848) |
| 3 The loops | How does a rule move up, or die? | `/correct`, `/no-prose`, Eval playbook, `/reflect` | [2](https://x.com/poteto/status/2093182292915298366), [3](https://x.com/poteto/status/2094287476840124811), [5](https://x.com/poteto/status/2110161793331208527), [7](https://x.com/poteto/status/2126374995098288438), [9](https://x.com/poteto/status/2128593148456898836), [11](https://x.com/poteto/status/2129636897622516071), [14](https://x.com/poteto/status/2065261102888575028), [15](https://x.com/poteto/status/2090546476464451907) |
| 4 The task flow | How does one task run? | `/poteto-mode`, 22 playbooks, overnight loop | guide 02 to 07, [19](https://x.com/poteto/status/2117437607940681849) |

pstack is how she packages this. It ships 60 skills ([24 principles](#appendix-the-24-principles) and 36 working skills), and `/poteto-mode` routes each task to one of 22 playbooks. The guide adds the reason human review sits outside the ranking: "A reviewer who must catch the same mistake on every PR is the problem this fixes."

## Part 1 · What you bring

**Source:** [guide 02](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/02-poteto-mode.md) | posts [16](https://x.com/poteto/status/2104744961904394699), [22](https://x.com/poteto/status/2126754224843473374), [23](https://x.com/poteto/status/2127183911050690606)

A useful prompt carries up to five things:

1. The goal.
2. The done check ("It must be able to pass or fail").
3. The proof you want to see (real command output, a video, the stored value, a before-and-after number).
4. What you already know (a symptom, a repro step, a log line).
5. The real constraints ("repro first", "don't change any code yet", "zero behavior change", "let me review before proceeding").

Leave out the how, including a list of skills. Leave out your theory of the cause at first: "A stated guess narrows the search to wherever you pointed." Let the agent restate the problem first. Say "new task" when you switch subjects, or a mode mid-Feature "tends to treat your question as the next feature step".

Three of her posts are prompts she uses herself:

1. **Restate first.** "restate in your own words what you think my goals are and what the problem i'm trying to solve is". She called it "one of my most used prompts", ([post 16](https://x.com/poteto/status/2104744961904394699)), and added: "just yap for 10 minutes over voice and then ask it to restate the problem and your goals" ([reply](https://x.com/poteto/status/2104745542828122358)). pstack ships it as `/in-your-own-words`. [guide 02](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/02-poteto-mode.md) explains why: "A misreading shows up in the restatement, before any code exists."
2. **Aim high.** "your prompts should feel a little delusional": "make this 100x faster", "delete half the codebase without breaking anything", "turn every bug we've ever fixed into a property test", "find all implicit invariants, formally prove them or find counterexamples" ([post 22](https://x.com/poteto/status/2126754224843473374)).
3. **Ask for evidence.** "it’s kind of a cheat code to sprinkle in “empirical(ly)” into your prompts": "be empirical", "prove empirically" ([post 23](https://x.com/poteto/status/2127183911050690606)).

In my reading, a delusional goal still needs the done check from the list above. Without it there is no way to tell whether the goal was met.

She keeps coming back to the second one: "we need to go way faster. way, way, way, way, way, way faster. impress me. i believe in u big dawg" ([post 25](https://x.com/poteto/status/2130563337302004007)), and "also, delusional goals work!" ([post 26](https://x.com/poteto/status/2130720250438230217)).

On 2026-12-13 she rewrote post 22 for game development as a "rageprompt" ([post 27](https://x.com/poteto/status/2131783153215766591)). She had shared a clip of the streamer xQc building a game with agents. In my reading, each bullet is a method from this note:

- Build several versions and keep the best.
- Fuzz with bots and keep every crash as a replay seed.
- Prove invariants or get a counterexample.
- Turn each bug into a property test.
- Profile to a number.
- Verify empirically.

??? quote "Her 2026-12-13 post, the seven prompts (click to open)"

    rageprompt like a super overlord

    - spawn a fuckton of agents to megacook 5 different versions of the game in parallel. keep the best and delete the others
    - mass swarm 10,000 headless bots to grief the map until they clip through walls, dupe loot, or crash the server. save every crash as a replay seed and don't stop until all 10,000 pass
    - swarm it hard: have bots play 1,000 matches like the most disgusting rats imaginable. find every degenerate strategy and patch out the boring ones
    - effort max. find every implicit invariant in the loot and extraction loop (no dupes, no softlocks, no clipping out of bounds). prove them or hand me a counterexample. make no mistakes
    - turn every scuffed bug into a permanent property test so the next swarm can never reintroduce it
    - spawn 200 exploding cars downtown, profile until it holds 120fps, then delete half the codebase without breaking anything
    - stop telling me "it works." i buy tokens for you to know what the problem is. boot the game, verify it empirically, and get everybody back to work before i get really mad

    ([2026-12-13](https://x.com/poteto/status/2131783153215766591))

The twelve words from her post are in [the appendix](#learn-new-words).

## Part 2 · The stack

**Source:** [post 12](https://x.com/poteto/status/2130046873268334977) (2026-12-08, from [the AI Engineer talk](https://www.youtube.com/watch?v=O_zcc6Xl12g)) | [correct/SKILL.md](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/correct/SKILL.md) | [guide 08](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/08-principles.md)

Layers 1 to 6 fail by themselves, but layer 7 does nothing when an agent skips it. A rule therefore goes in the highest layer that can hold it. Which pstack pieces and principles sit in each layer is my mapping, and the post numbers refer to [the list in the appendix](#appendix-her-posts).

In the picture below you can send the same mistake into each layer, or drag the note onto a layer to make it a check.

<!-- scene: layers -->

| Layer | What it stops | pstack pieces and principles | Posts |
|---|---|---|---|
| 1 Codebase shape | A change that looks right from one file but is wrong for the repo | `/architect`; Model the Domain, Migrate Callers Then Delete Legacy APIs, Separate Before Serializing Shared State; delete old ways, dead code and workaround comments an agent would copy | [4](https://x.com/poteto/status/2110149626133438732), [13](https://x.com/poteto/status/2130101150418346219) |
| 2 Static analysis | Bad states that still compile | Type System Discipline; a lint whose message names the replacement; fail only when a change adds more | [3](https://x.com/poteto/status/2094287476840124811), [5](https://x.com/poteto/status/2110161793331208527), [10](https://x.com/poteto/status/2129498256610832769) |
| 3 Testing | Behavior that breaks without anyone noticing | `/tdd`; Test Behavior, Not Implementation |  |
| 4 Formal methods | Paths tests rarely reach: overlapping retries, a lock that expires mid-write | [TLA+](https://lamport.azurewebsites.net/tla/tla.html) (a language for modeling systems) and Lean 4 skills; the words liveness, deadlock freedom, linearizability | [12](https://x.com/poteto/status/2130046873268334977) |
| 5 Runtime | Bad input and half-finished steps in a running system | Boundary Discipline, Make Operations Idempotent |  |
| 6 Feedback loop | Regressions between changes | CI gates, evals, the verification skill, `/benchmark-checklist`; Prove It Works | [7](https://x.com/poteto/status/2126374995098288438), [11](https://x.com/poteto/status/2129636897622516071) |
| 7 Agent judgment | Only what no tool above can decide | rules, skills, prompts, review; must be eval-ed | [2](https://x.com/poteto/status/2093182292915298366), [9](https://x.com/poteto/status/2128593148456898836), [12](https://x.com/poteto/status/2130046873268334977), [13](https://x.com/poteto/status/2130101150418346219) |
| Outside: human review | A mistake no layer has caught yet | "A reviewer who must catch the same mistake on every PR is the problem this fixes." | [1](https://x.com/poteto/status/2089067865098113024), [6](https://x.com/poteto/status/2111133080526495985) |

### Each layer, with her examples

**Source:** [correct/SKILL.md](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/correct/SKILL.md) | [guide 08](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/08-principles.md) | [guide 06](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/06-verify-and-ship.md) | posts [17](https://x.com/poteto/status/2109699980248408574), [18](https://x.com/poteto/status/2117043478140276847), [20](https://x.com/poteto/status/2118416074601545968), [21](https://x.com/poteto/status/2121646643124809848) | [AI Engineer talk](https://www.youtube.com/watch?v=O_zcc6Xl12g) (YouTube automatic captions, with times linking to the video)

Each item gives what pstack says about the layer, then her examples from X and from the talk. tibo.dog is her game: about 1,150 PRs in four days ([post 18](https://x.com/poteto/status/2117043478140276847)). Grok Bot is the product she works on, and Dune is its client framework.

1. **Codebase shape.** "Give each piece of state one owner and each task one supported way. Hide internals so the wrong import fails." Agents copy the nearest example, so whatever the repo makes easy is what they repeat.
    - "yes, your codebase is a form of memory to agents! agents love extending what already exists." So "an even better direction is to refactor/rewrite your code such that agent anti-patterns become categorically impossible" ([post 17](https://x.com/poteto/status/2109699980248408574)).
    - "quick fixes considered harmful": a bandaid gets copied by the next agent, so "sometimes you want it to fix the root cause instead even if it’s more invasive" ([post 21](https://x.com/poteto/status/2121646643124809848)).
    - "anything that requires nuance to use well often leads to slop" ([5:15](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=315s)). Dune bans React's `useEffect` in product code, so "this problem has now been categorically eliminated" ([5:55](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=355s)).
    - "we decided to just ban 99% of comments": they go stale, give an agent "an escape hatch to justify not doing the right thing", and "they're not enforceable" ([8:22](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=502s)). In tibo.dog "comments are banned by a lint rule. if code needs explaining, the fix is a better name or a test" ([post 18](https://x.com/poteto/status/2117043478140276847)).
2. **Static analysis.** Type System Discipline "makes illegal states unrepresentable." When bad code still compiles, a lint names the file, type or function to use instead. If the pattern is already common, the lint fails only on new uses.
    - tibo.dog: "every time i found an issue in the code i asked bot to make a lint rule against it". Code that runs every frame gets a `.hot.ts` extension, and "a lint rule bans allocating in it", so "GC doesn't cause stutters" ([post 18](https://x.com/poteto/status/2117043478140276847)).
    - Grok Bot keeps the Electron renderer and main code in two top-level directories. Imports between them "are forbidden or banned by our dependency graph analyzer and some lint rules" ([6:36](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=396s)).
    - The lint error messages tell "the agent to fix the root cause" instead of patching around it ([9:02](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=542s)).
3. **Testing.** Test Behavior, Not Implementation "asserts what the code's users can observe, so a test fails when that behavior breaks and survives a change to the internals."
4. **Formal methods.** "Whether events can happen in a bad order suits a model checker over a small model of the design, and TLA+ is the default for that in any language." The property is shown failing on a broken variant first.
    - tibo.dog has "many formal verification skills, one for each major system" ([post 18](https://x.com/poteto/status/2117043478140276847)).
    - A proof shows the code "matches the spec under certain assumptions", and with TLA+ "there's always a risk of drift", so she pairs it "with empirical verification (running the code)" ([post 20](https://x.com/poteto/status/2118416074601545968)).
5. **Runtime.** Boundary Discipline "validates at the boundary and trusts internal types." Make Operations Idempotent "converges retries on the same end state."
6. **Feedback loop.** "Run the same command locally and in CI." Each new check is proven to fail on a real past mistake, and runs locally and in CI.
    - Cindy "says that 70% of her daily tokens go into verification" ([11:53](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=713s)), and "most of my token usage goes to verification" ([12:13](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=733s)).
7. **Agent judgment.** "Write docs or agent rules last, only for judgment calls. Nothing fails when an agent skips them." She calls rules and skills temporary bugfixes for model behavior ([post 13](https://x.com/poteto/status/2130075631274623336)).
    - Agents use docs, comments, rules or skills "as a place to write down their justifications for not doing the right thing" ([6:57](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=417s)).
8. **Outside: human review.** When every correction becomes a check, agents can merge most of their own PRs ([9:23](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=563s)). "our code review process has now really shrunk into looking at verification artifacts instead": videos, screenshots, diagrams ([9:45](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=585s)).

### Why this order

Each step down depends more on someone reading text. A lint fails by itself. A rule in an instruction file fails silently ("Nothing fails when an agent skips them."). Agents copy the nearest example, so a workaround comment spreads ([post 4](https://x.com/poteto/status/2110149626133438732)). Deterministic checks cost fewer tokens than rules and skills ([post 10](https://x.com/poteto/status/2129498256610832769)), and they hold every builder to the same bar however they prompt ([post 13](https://x.com/poteto/status/2130101150418346219)).

In the talk the same order is an inverse pyramid: API design and architecture, then lint rules, types and tests, then runtime and formal verification, then "a little bit of prose". Her advice for adopting it: "start with a lint rule to prevent new occurrences of anti-patterns and then clean up those old patterns as well". Automate the loop last, because "if your inner coding loop produces slop, then automating that loop just produces more slop" ([15:21](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=921s)).

On her stream of 9 December 2026 she redrew the pyramid with a cost arrow. Prose is paid in tokens on every conversation and in evals on every new model. Human review is paid in salary. That part is in [the software factory note](../poteto-software-factory/#why-the-bottom-of-the-pyramid-costs-the-most).

## Part 3 · The loops

The stack is not set once, because three loops move rules across it. `/correct` starts from mistakes and moves each class up, and `/no-prose` starts from the text in layer 7 and deletes or converts it. Both use the Eval playbook as the test before any text stays.

### Method 1: `/correct`

**Source:** [correct/SKILL.md](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/correct/SKILL.md) | [guide 09](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/09-make-it-yours.md#fix-the-environment-with-correct)

"Assume every contributor is an agent that sees only the files it opened, copies the nearest example, and takes the shortest path that compiles. Design the repo so a change that looks right from one file is right for the whole repo."

1. **Find the mistake classes.** Read recent commits, reverts, review comments, agent instruction files and comments that explain workarounds. "A class counts once it has happened twice."
2. **Fix each class at the highest level that works.** Follow the order of the stack in Part 2: architecture, then types and lints, then tests, and docs or agent rules last. A lint or CI check is one "whose error names the file, type, or function to use instead".
3. **Fix and prove.** Most frequent classes first, one commit each. "Prove each new check fails on a real past mistake." Same command locally and in CI. Exceptions go on the offending line "with a reason, an expiry date, and a human's approval."
4. **Keep the rule table.** A table in the agent instruction file pairs each rule with what enforces it. A rule that exists, is not enforced and gets broken again is a repeat. Fix it at the highest level that works, in the same change. "Drop a rule once its mistake can't happen."

The reply lists each class with its evidence, the level picked, and why a higher level didn't work.

Two older posts describe the same loop. "start with nothing. don’t download any  plugins or skills. no AGENTS.md either. just prompt and observe the failure modes. codify them into skills when they repeat. even better, write lint rules or structure your codebase so certain mistakes are impossible." ([post 14](https://x.com/poteto/status/2065261102888575028)). And "every team needs a gardener", someone noticing "the third isRecord this week, the lint suppressions creeping like ivy": "every weed you pull becomes a rule, so it can't grow back. without that, it's just whatever grew." ([post 15](https://x.com/poteto/status/2090546476464451907)).

### Method 2: `/no-prose`

**Source:** [no-prose/SKILL.md](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/no-prose/SKILL.md) | [guide 09](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/09-make-it-yours.md#prune-agent-facing-prose-with-no-prose)

Ablation here means removing one part to see whether performance gets worse.
"`/correct` starts from recurring agent mistakes and encodes fixes. `/no-prose` audits existing docs, rules, and skills top-down and deletes prose that fails blinded ablation."

1. **Inventory and classify.** List every agent-facing file in scope. For multi-file audits, record byte sizes before and after. "Classify each individual claim, not just whole files": restates code or types, mechanically enforceable, or irreducible judgment call.
2. **Enforce first and delete dead prose.**
    1. Delete claims that restate code, types, package scripts or rules an existing check already enforces.
    2. Convert enforceable claims into types, lints whose message names the replacement, or tests. Verify each check fails on a real violation, then delete the prose. "Never leave duplicate prose beside the check."
    3. "Keep operational, risk, and policy guardrails until real enforcing code exists and passes verification."
    4. Shrink always-on root files to concise survivors no check can catch. Move task-specific judgment into on-demand skills or path-scoped rules.
3. **Blinded ablation on surviving prose**, following the Eval playbook (Method 3). "Pre-register the prune rule before running any arm", then run three fresh replicates of each condition (A: full instructions and skills, B: domain-only instructions, C: minimal root instructions) and grade blinded diffs only.
4. **Report, prune by the rule, and encode failures.** The report lists a scorecard (medians, replicate spreads, probe pass rates, byte sizes before and after), every doc never opened and every leak. "Never rationalize keeping prose that missed the bar." Recurring failures become a test, type or lint instead of new prose.

If no prose survives step 2, skip the ablation.

### Method 3: the Eval playbook

**Source:** [eval.md](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/poteto-mode/playbooks/eval.md) | [guide 09](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/09-make-it-yours.md#test-a-skill-change-blind)

"The Eval playbook is built around one failure mode, the observer effect. An agent that knows it's being evaluated behaves differently."

**Blinding rules:**

1. None of `eval`, `test`, `judge`, `experiment`, `rubric`, `score`, `compare`, `benchmark`, `candidate`, `arena` in any directory, file or prompt the candidate sees.
2. The prompt looks like an organic user request. It states the goal and leaves out the meta.
3. "No chain-eliciting cues." Grade chain-following from code shape instead of self-report.
4. Sanitized, project-shaped directory names.
5. Candidates are not told other candidates exist.
6. The judge sees outputs by sanitized label only. Pairwise judging swaps A/B order across two passes (order flips count as ties) and checks whether winners are simply longer.

**Steps:**

1. Frame and preregister. Freeze the variants, tasks, checks, exclusion rule and promote threshold before running. Keep an unmodified control arm. Add a negative-control task when the edit could over-trigger. For multi-part edits, add an ablation (minimal subset or leave-one-out) so dead clauses do not ride along. Write deterministic checks first, and a 3 to 6 criterion rubric only for subjective parts.
2. Sanitized environment per candidate.
3. Organic prompts. "Pilot baseline once to rule out ceiling or floor effects before scaling up."
4. Run `k >= 2` trials per cell when variance could flip the verdict, report the spread or [`pass^k`](https://arxiv.org/abs/2406.12045) (the rate at which all k trials pass), and "call gaps inside noise inconclusive".
5. Grade deterministically first, then one blinded judge from another vendor (skip it when deterministic checks decide).
6. Verify adherence and zero contamination from transcripts. With dropouts, report intention-to-treat (count every assigned run) before per-protocol (count only runs that followed the plan).
7. "Read every candidate output yourself" and compare with the judge.

## Part 4 · The task flow

Each step leans on the stack:

1. Design settles layer 1 (`/architect`).
2. Build adds layers 2 and 3 (`/tdd`, `/deslop`).
3. Verify runs layers 3, 4 and 6 (the verification skill, formal verification, `/benchmark-checklist`).
4. The overnight loop only runs when every stage can stop the line.

### Route through `/poteto-mode`

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/poteto-seven-layers/router.jpg" alt="The routing step. A person at a lever routes carts toward gates for bug fix, feature and investigation, under a board that reads &quot;/poteto-mode&quot;." loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> The routing step. A person at a lever routes carts toward gates for bug fix, feature and investigation, under a board that reads "/poteto-mode".<span class="pb-cap-src">Image source: illustration in <a href="https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/02-poteto-mode.md">pstack guide 02</a>.</span></figcaption>
</figure>

**Source:** [guide 02](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/02-poteto-mode.md) | [poteto-mode/SKILL.md](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/poteto-mode/SKILL.md)

<figure>
  <img src="/assets/blog/poteto-seven-layers/fig_poteto_router.svg" alt="Your prompt goes to poteto-mode, which reads the Principles section and matches the task to a playbook: Investigation, Bug fix, Feature, Refactoring, Perf issue or figure-it-out. Each ends with verify and report.">
</figure>

??? info "The 22 playbooks (click to open)"

    Investigation, Bug fix, Perf issue, Hillclimb, Runtime forensics, Trace forensics, Feature, Refactoring, Prototype, Visual parity, Authoring a skill, Eval, Babysit, Shipping, Autonomous run, Autopilot-full, Autopilot-stack, Session pickup, Pause safely, Multi-phase plan, Worktree cleanup, Opening a PR.

Large, cross-cutting or unattended work, or a task no playbook fits, routes to `/figure-it-out`.

### Understand before changing

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/poteto-seven-layers/understanding.jpg" alt="Understanding before changing. A reader traces a machine drawing under the labels /how and /why, beside a sign that reads &quot;TRACE IT FIRST&quot;." loading="lazy" decoding="async">
  <figcaption><strong>Figure 3.</strong> Understanding before changing. A reader traces a machine drawing under the labels /how and /why, beside a sign that reads "TRACE IT FIRST".<span class="pb-cap-src">Image source: illustration in <a href="https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/03-understand.md">pstack guide 03</a>.</span></figcaption>
</figure>

**Source:** [guide 03](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/03-understand.md)

"`/how` explains what the code does now. `/why` digs up the reasons it's shaped that way. `/teach` blends both into one explanation. `/recall` rebuilds your own recent context on a topic."

1. `/how` answers with the runtime flow, the key types and the non-obvious parts.
2. `/why` reads the commits and PR discussions, marks its own inferences as inferences, and says what the record does not answer.
3. `/teach` builds up diagram by diagram, and "convince me" turns it into an argument you can test.
4. `/recall` also reads the shared record: issues, prior fixes, errors still firing.
5. Session pickup takes over a branch someone else left mid-flight and treats the prior trail as authoritative.

### Design the change

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/poteto-seven-layers/design.jpg" alt="Designing the change. Three candidate bridges are built side by side under the labels /architect, /arena and /interrogate, and a helper holds a sign that reads &quot;BREAK IT&quot;." loading="lazy" decoding="async">
  <figcaption><strong>Figure 4.</strong> Designing the change. Three candidate bridges are built side by side under the labels /architect, /arena and /interrogate, and a helper holds a sign that reads "BREAK IT".<span class="pb-cap-src">Image source: illustration in <a href="https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/04-design.md">pstack guide 04</a>.</span></figcaption>
</figure>

**Source:** [guide 04](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/04-design.md)

<figure>
  <img src="/assets/blog/poteto-seven-layers/fig_poteto_arena.svg" alt="One task goes to a configured panel of candidates. A cross-judge compares them, a base is picked, the best parts are grafted onto it and the result is verified.">
</figure>

| Skill | What it does |
|---|---|
| `/architect` | Sketches types, signatures and module boundaries before code; picks the shape where each piece of state has one owner |
| `/arena` | N agents attempt the same brief; a judge from another vendor scores them; pick a base and graft the best parts of the losers |
| `/swarm` | N workers cover independent slices or race declared arms; each worker reports `PASS`, `ISSUES` or `BLOCKED`, and the parent returns one compact report |
| `/interrogate` | Adversaries try to break a change; "A finding survives only when rerunning its command shows a failure"; the report also lists what was dropped and why |
| Prototype playbook | Throwaway variants behind one switcher, compared by screenshots or timings |
| `/sharpen`, `/reframe` | Make a prompt deeper, not bigger; borrow expert terms from neighboring fields |

"pstack has no planning skill, on purpose." Prototypes settle open questions, shared code gets its README or tutorial first, and the written plan comes last. Don't spend adversaries on an abstract plan: "Adversarial review of a plan with no code behind it invents risks that will never happen."

She has since cooled on adversarial review in general (2026-11-03, [post 19](https://x.com/poteto/status/2117437607940681849)):

> maybe a hot take but i now consider adversarial reviews mostly a waste of tokens. far better to use those tokens on empirical combined with formal verification. i have updated pstack to use the interrogate skill less, and eventually i think i may remove it altogether

`/interrogate` is still in pstack at `aa9d1df`.

### Build and clean

**Source:** [guide 05](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/05-build-and-clean.md)

Each build playbook supplies the steps you didn't type: "reproduce before fixing, name the data shape before implementing, pin behavior before restructuring, profile before optimizing."

1. `/tdd` writes a failing test only when a cheap local test path exists. When a test would need broad setup or brittle mocks, it uses the closest real command instead.
2. "`/deslop` cleans slop out of the code, `/unslop` cleans it out of prose, and `/no-comments` hands the comments to a reviewer who didn't write them."
3. `/deslop` ships in the `cursor-team-kit` plugin and is not part of pstack. Without it, ask for the same outcome: "remove narrating comments, unsupported guards, dead compatibility paths, and unrelated edits."
4. A comment that claims a constraint ("do not remove") gets offered as a type, test or lint, and the comment comes out.

### Verify and ship

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/poteto-seven-layers/verification.jpg" alt="Verifying the change. A plane flies while a laptop shows &quot;verify: pass&quot; and &quot;evidence: captured&quot;, beside signs that read &quot;PROVE IT&quot; and &quot;REAL THING ONLY&quot;." loading="lazy" decoding="async">
  <figcaption><strong>Figure 5.</strong> Verifying the change. A plane flies while a laptop shows "verify: pass" and "evidence: captured", beside signs that read "PROVE IT" and "REAL THING ONLY".<span class="pb-cap-src">Image source: illustration in <a href="https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/06-verify-and-ship.md">pstack guide 06</a>.</span></figcaption>
</figure>

**Source:** [guide 06](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/06-verify-and-ship.md) | [guide 01](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/01-setup.md)

"'It compiles' is not evidence." Match the check to the change:

- A CLI change runs the real command.
- A UI change walks the flow in the running app.
- A parser or migration replays a saved input.
- A perf change compares profiles.
- A storage change reads back the written value.

`/benchmark-checklist` asks seven questions before a number is trusted. The verdict is one of faster, slower, no measurable difference, or inconclusive.

??? info "The seven questions (click to open)"

    1. What limits the number, and why isn't it double?
    2. Did every side run tuned the way production runs?
    3. Does the result break a physical limit, like disk bandwidth or core count?
    4. Did anything error or return wrong output?
    5. Does it reproduce over alternating runs, with a median and a range?
    6. Does it matter end to end, on the path a user waits on?
    7. Did the work actually happen inside the timed region?

1. `/create-verification-skill` writes a project `verify-<app>` skill (Launch, Doctor, Drive, Evidence, Cleanup, plus a feature map). It proves the skill once end to end before handing it over. "Of everything in this guide, the verification skill pays off the most."
2. `/maintain-verification-skill` runs at least daily and ends in `clean`, `changed` or `blocked`.
3. Formal verification skills check one property with TLA+ or Lean 4. They target paths tests rarely reach (two retries that overlap, a lock that expires mid-write, out-of-order state changes). They show the property failing on a broken variant first: "a check you've never seen fail proves nothing."
4. PRs go through Opening a PR, then Babysit, then Shipping. Babysit takes a PR to merge-ready and never rebases, force-pushes or merges. Shipping uses one fresh agent to verify each PR, and only the contiguous verified run from the bottom lands.

### Run work while you sleep

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/poteto-seven-layers/overnight.jpg" alt="The overnight loop. Robots work a conveyor under a decision log, and a sign by the door reads &quot;DONE = CHECKS PASS&quot;." loading="lazy" decoding="async">
  <figcaption><strong>Figure 6.</strong> The overnight loop. Robots work a conveyor under a decision log, and a sign by the door reads "DONE = CHECKS PASS".<span class="pb-cap-src">Image source: illustration in <a href="https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/07-overnight.md">pstack guide 07</a>.</span></figcaption>
</figure>

**Source:** [guide 07](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/07-overnight.md)

"A loop you don't trust just produces unchecked work faster." Make it autonomous only when all four hold:

1. You have done the task once or watched it done.
2. The agent has your tools and signals.
3. Every stage proves its work and can stop the line.
4. Repeated failures from transcripts are already tools, skills or checks.

<figure>
  <img src="/assets/blog/poteto-seven-layers/fig_poteto_overnight.svg" alt="A loop: check the finish condition, make the smallest justified change, verify against the real artifact, commit on progress or discard without it, log one decision row, and start again.">
</figure>

The overnight contract has the goal, the finish condition, permissions and an escape hatch. "A duration is not a finish condition."

In the morning, `/show-me-your-work` reads the decision log (`decisions.tsv`: time, phase, decision, reason, evidence, result). A reviewer on a different model family reads the trail first. The reply ends with an Attention section. Read that section first. `/ketchup` gives a quick status.

### Make it yours

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/poteto-seven-layers/recipes.jpg" alt="Recipes. Robots cook in a kitchen with a box of recipes and hanging cards for /how, /tdd and /loop." loading="lazy" decoding="async">
  <figcaption><strong>Figure 7.</strong> Recipes. Robots cook in a kitchen with a box of recipes and hanging cards for /how, /tdd and /loop.<span class="pb-cap-src">Image source: illustration in <a href="https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/10-recipes-and-pitfalls.md">pstack guide 10</a>.</span></figcaption>
</figure>

**Source:** [guide 09](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/09-make-it-yours.md) | [guide 10](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/10-recipes-and-pitfalls.md)

`/automate-me` mines your transcripts into your own mode skill. `/reflect` sorts a session's lessons into Accepted, Rejected and Backlog and waits for approval: "One weird session is an anecdote, not a rule." "A skill edit affects every future session, so test it like the experiment it is." "Don't edit a skill mid-task because it's misbehaving. Fix it in its own PR."

## Further reading

[poteto on software factories](../poteto-software-factory/) covers the debate on the term and her stream of 9 December 2026. She objects to the term but not to the idea. Her answer is this stack built as code you own, with the trigger added last.

[Agent harness interview prep](../agent-harness-design-frame/) turns this note into interview answers: the five-step frame, evals, a weaker model, guardrails by layer.

Boris Cherny, who created Claude Code, [adds Claude's mistakes to `CLAUDE.md`](https://x.com/bcherny/status/2007179840848597422), and [tags Claude on coworkers' PRs to add review lessons to `CLAUDE.md`](https://x.com/bcherny/status/2007179842928947333). poteto fixes the order. Architecture, types, lint and tests come first. Text comes only when none of them can decide, and the surviving text gets a blinded eval. Both stress [giving the agent a way to verify its work](https://x.com/bcherny/status/2007179861115511237).

## Exercises

1. Your `CLAUDE.md` says "never import the DB client outside `repo/`". Which `/correct` level would you try first, and what proves the new check works?
2. A rule passed 3 of 3 runs with full instructions and 3 of 3 with minimal ones. What does `/no-prose` tell you to do with it, and why was the prune rule written before the run?
3. An overnight prompt says "work on the parser for 4 hours". What is missing, and how would you rewrite it?
4. Place each in the seven layers: a lint that bans the old API, a `CLAUDE.md` line "prefer small diffs", a TLA+ model of two overlapping retries, and a review comment you have written on five PRs. Which loop moves the last one, and to which layer?

## Appendix: her posts

??? quote "Her posts 1 to 13, one line each, newest last (click to open)"

    1. Order of value for a correction: eliminate by architecture, then a lint or test in CI, then a skill or rule, then human review, last. ([2026-08-17](https://x.com/poteto/status/2089067865098113024)) → *Part 2, the order*
    2. Start with zero skills. Add only the ones that measurably make the agent better, and compare them scientifically. ([2026-08-28](https://x.com/poteto/status/2093182292915298366)) → *Part 3, Eval*
    3. The best memory is the one you did not need. A memory that says "use X, not Y" should be a lint against Y plus a finished migration. ([2026-08-31](https://x.com/poteto/status/2094287476840124811)) → *Part 3, `/correct` to layer 2*
    4. Delete most code comments. Agents copy what exists, so a workaround comment spreads like a weed. ([2026-10-14](https://x.com/poteto/status/2110149626133438732)) → *Part 2, layer 1*
    5. For a migration, add a lint that blocks new uses of the old pattern, then rewrite the rest. Never a deprecation comment. ([2026-10-14](https://x.com/poteto/status/2110161793331208527)) → *Part 3, `/correct` to layer 2*
    6. Inverse pyramid of effort: codebase improvements, then static analysis, then prose used minimally (keep a verification skill), then human review. ([2026-10-17](https://x.com/poteto/status/2111133080526495985)) → *Part 2, the order*
    7. Agents may update a skill when they fix something stale. Any other skill change runs an eval first. ([2026-11-28](https://x.com/poteto/status/2126374995098288438)) → *Part 3, Eval*
    8. "learn new words. you can only ask for what you can imagine" ([2026-12-03](https://x.com/poteto/status/2128224903812006072)) → *Part 1*
    9. Most if not all unstructured text in a codebase is a liability. Evals may show it hurts. Make it obvious in code so no text is needed. ([2026-12-04](https://x.com/poteto/status/2128593148456898836)) → *Part 3, `/no-prose`*
    10. Deterministic constraints and guardrails cost far fewer tokens than a pile of rules and skills. ([2026-12-06](https://x.com/poteto/status/2129498256610832769)) → *Part 2, why the order*
    11. Eval whether [ADRs](https://adr.github.io/) (architecture decision records, written reasons for design choices) help or hurt your agents. ([2026-12-07](https://x.com/poteto/status/2129636897622516071)) → *Part 3, Eval*
    12. Seven layers, from her [AI Engineer talk "All Code Is Slop (Except Mine)"](https://www.youtube.com/watch?v=O_zcc6Xl12g): codebase shape, static analysis, testing, formal methods, runtime, feedback loop (CI gates, evals), and last agent judgment (rules, skills, prompts, review), "only for things no tool above can decide". That last sliver must be eval-ed. ([2026-12-08](https://x.com/poteto/status/2130046873268334977)) → *Part 2, the seven layers*
    13. Models will absorb more of the harness (the code that runs the model's loop), so treat rules and skills as temporary bugfixes for model behavior. The codebase is the team's shared memory: deterministic checks hold the same bar for every builder, however they prompt. ([2026-12-08](https://x.com/poteto/status/2130075631274623336), [2026-12-08](https://x.com/poteto/status/2130101150418346219)) → *Part 2, layer 7 and layer 1*

??? quote "Posts 14 to 24, added 2026-12-10, newest last (click to open)"

    14. Start with nothing: no plugins, skills or AGENTS.md. Prompt, watch the failure modes, codify the repeats into skills, or better, into lint rules or code structure. ([2026-06-12](https://x.com/poteto/status/2065261102888575028)) → *Part 3, `/correct` and Eval*
    15. "every team needs a gardener": someone watching the PR stream for smells. "every weed you pull becomes a rule, so it can't grow back." ([2026-08-21](https://x.com/poteto/status/2090546476464451907)) → *Part 3, `/correct`*
    16. "restate in your own words what you think my goals are and what the problem i'm trying to solve is", one of her most used prompts. pstack ships it as `/in-your-own-words`. ([2026-09-29](https://x.com/poteto/status/2104744961904394699)) → *Part 1*
    17. "your codebase is memory": every mistake you see agents make must become a constraint, or they keep repeating it. Better still, make the anti-pattern impossible. "forget rules and skills. you can add those later." ([2026-10-13](https://x.com/poteto/status/2109699980248408574)) → *Part 2, layer 1*
    18. Her game tibo.dog: a lint rule for every issue she found, a formal verification skill for each major system, context in file paths (code in `.hot.ts` files may not allocate), comments banned by a lint rule. ([2026-11-02](https://x.com/poteto/status/2117043478140276847)) → *Part 2, layers 1, 2 and 4*
    19. Adversarial reviews are "mostly a waste of tokens". Spend them on empirical plus formal verification. pstack now uses `/interrogate` less. ([2026-11-03](https://x.com/poteto/status/2117437607940681849)) → *Part 4, design*
    20. Formal methods prove that the code matches a spec. They do not prove that the spec is right. Pair model checking with running the code, and layer it with guardrails and empirical checks. ([2026-11-06](https://x.com/poteto/status/2118416074601545968)) → *Part 2, layer 4*
    21. "quick fixes considered harmful": a bandaid gets copied by the next agent, so sometimes ask for the root cause fix even when it is more invasive. ([2026-11-15](https://x.com/poteto/status/2121646643124809848)) → *Part 2, layer 1*
    22. "your prompts should feel a little delusional": "make this 100x faster", "delete half the codebase without breaking anything". ([2026-11-29](https://x.com/poteto/status/2126754224843473374)) → *Part 1*
    23. Sprinkle "empirical(ly)" into prompts: "be empirical", "prove empirically". ([2026-11-30](https://x.com/poteto/status/2127183911050690606)) → *Part 1*
    24. "centralized software factories are planned economies" and "bet on individual excellence instead". ([2026-12-06](https://x.com/poteto/status/2129382835240710394)) → *[software factory note](../poteto-software-factory/#appendix-the-debate-on-x-november-and-december)*

??? quote "Posts 25 to 28, added 2026-12-14, newest last (click to open)"

    25. "we need to go way faster. way, way, way, way, way, way faster. impress me. i believe in u big dawg": the delusional goal, said louder. ([2026-12-09](https://x.com/poteto/status/2130563337302004007)) → *Part 1*
    26. "some of the most interesting software and games are gonna be built by people who’ve never coded in their lives but have built up a lot of taste" and "also, delusional goals work!", with a clip of the streamer xQc building a Roblox game with agents on stream. ([2026-12-10](https://x.com/poteto/status/2130720250438230217)) → *Part 1*
    27. "rageprompt like a super overlord": seven game development prompts in that voice (parallel versions, bot swarms, invariants, property tests, a frame rate target, "verify it empirically") and 28 game design terms, "some words to yell at the swarm". Her reply: "we should rename prompts to “op spells”". ([2026-12-13](https://x.com/poteto/status/2131783153215766591), [reply](https://x.com/poteto/status/2131849254553747496)) → *Part 1, Learn new words*
    28. "learn more words", then "know more words/concepts/mental models = you can describe your vision more clearly". ([2026-12-14](https://x.com/poteto/status/2132279637657235527), [reply](https://x.com/poteto/status/2132279889122476512)) → *Learn new words*

## Appendix: the 24 principles

**Source:** [guide 08](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/08-principles.md) | [poteto-mode Principles](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/poteto-mode/SKILL.md#principles)

"You don't invoke principles. You use their names to steer." The agent must say which decision a principle changed: "A principle citation with no decision behind it means the agent named the rule without applying it."

<table>
<thead><tr><th>Group</th><th>Principle</th><th>When it applies (pstack)</th><th>Part (my mapping)</th></tr></thead>
<tbody>
<tr><td class="pb-group" rowspan="10">Core</td><td>Laziness Protocol</td><td>Refactoring, sizing a diff, or tempted to add abstractions</td><td>4 build</td></tr>
<tr><td>Foundational Thinking</td><td>Before writing logic</td><td>2, layer 1</td></tr>
<tr><td>Redesign from First Principles</td><td>Integrating a new requirement</td><td>2, layer 1</td></tr>
<tr><td>Attack the Premise</td><td>Two or more fixes sharing one premise failed the same gate</td><td>4 debug</td></tr>
<tr><td>Subtract Before You Add</td><td>Sequencing an addition, refactor or rewrite</td><td>2, layer 1</td></tr>
<tr><td>Minimize Reader Load</td><td>Code that's hard to trace</td><td>2, layer 1</td></tr>
<tr><td>Outcome-Oriented Execution</td><td>Planned rewrites and migrations</td><td>2, layer 1</td></tr>
<tr><td>Experience First</td><td>Product, UX or scope tradeoffs</td><td>1</td></tr>
<tr><td>Exhaust the Design Space</td><td>No precedent in the codebase</td><td>4 design</td></tr>
<tr><td>Build the Lever</td><td>Any non-trivial work</td><td>2, layer 6</td></tr>
<tr class="pb-group-start"><td class="pb-group" rowspan="6">Architecture</td><td>Model the Domain</td><td>Stateful logic, heavy branching</td><td>2, layer 1</td></tr>
<tr><td>Boundary Discipline</td><td>Wiring validation, errors, adapters</td><td>2, layer 5</td></tr>
<tr><td>Type System Discipline</td><td>Designing types or signatures</td><td>2, layer 2</td></tr>
<tr><td>Make Operations Idempotent</td><td>Steps that run amid crashes and retries</td><td>2, layer 5</td></tr>
<tr><td>Migrate Callers Then Delete Legacy APIs</td><td>New API while old callers exist</td><td>2, layer 1</td></tr>
<tr><td>Separate Before Serializing Shared State</td><td>Concurrent actors may write the same thing</td><td>2, layer 1</td></tr>
<tr class="pb-group-start"><td class="pb-group" rowspan="5">Verification</td><td>Prove It Works</td><td>Before declaring done</td><td>2, layer 6</td></tr>
<tr><td>Fix Root Causes</td><td>Debugging</td><td>4 debug</td></tr>
<tr><td>Sequence Work into Verifiable Units</td><td>Multi-step work, stacking commits and PRs</td><td>2, layer 6</td></tr>
<tr><td>Test Behavior, Not Implementation</td><td>Writing, changing or keeping a test</td><td>2, layer 3</td></tr>
<tr><td>Explain the Number</td><td>Before you measure or trust a number</td><td>2, layer 6</td></tr>
<tr class="pb-group-start"><td class="pb-group" rowspan="2">Delegation</td><td>Guard the Context Window</td><td>Context filling up</td><td>4 delegation</td></tr>
<tr><td>Never Block on the Human</td><td>Tempted to ask about reversible work</td><td>4 delegation</td></tr>
<tr class="pb-group-start"><td class="pb-group">Meta</td><td>Encode Lessons in Structure</td><td>Writing the same instruction a second time</td><td>3 <code>/correct</code></td></tr>
</tbody>
</table>

The Part column places each principle in the framework. For Part 2 it also names the layer.

## Appendix: vocabulary

Reference for the words used above: the twelve words from her [2026-12-03 post](https://x.com/poteto/status/2128224903812006072), her techniques for each layer, and the full glossary.

### Learn new words

**Source:** X post, 2026-12-03 ([original](https://x.com/poteto/status/2128224903812006072)) | [guide 02](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/02-poteto-mode.md) (`/reframe`)

"learn new words. you can only ask for what you can imagine" ([2026-12-03](https://x.com/poteto/status/2128224903812006072)). Her follow-up: "try pstack's /reframe to help you learn and use these words!" ([reply](https://x.com/poteto/status/2128227297828421937)). Knowing the expert word for a thing is how you ask an agent for it. `/reframe` gives 8 to 12 such terms for your own description and rewrites it with them.

She said it again on 2026-12-14, "learn more words", then "i was being genuine btw lmao" and "know more words/concepts/mental models = you can describe your vision more clearly" ([post 28](https://x.com/poteto/status/2132279637657235527), [reply](https://x.com/poteto/status/2132279889122476512)). On her stream five days earlier she put vocabulary next to taste as what sets builders apart ([the software factory note](../poteto-software-factory/#where-the-engineer-moves)). Her 2026-12-13 rageprompt ends with a game design version of the twelve words: 28 terms, from "coyote time" and "input buffering" to "pity timer" and "AI director" ([post 27](https://x.com/poteto/status/2131783153215766591)).

??? quote "Her 2026-12-13 list, &quot;some words to yell at the swarm&quot; (click to open)"

    favor the shooter · bullet magnetism · hit confirmation · sound occlusion · audio prioritization · silhouette readability · air strafing · momentum preservation · coyote time · input buffering · the 40 second rule (for open world games) · visual weenies · sightlines · weight transfer · drift forgiveness · active ragdolls · systemic interactions · diegetic UI · audio ducking · loot gradient · variable ratio rewards · pity timer · economy sink · encumbrance · rubber banding · oneshot protection · AI director · invisible tutorial

    ([2026-12-13](https://x.com/poteto/status/2131783153215766591), with the bullets joined by · here)

The twelve words, grouped by field (the grouping is mine):

<table style="width:100%;table-layout:fixed">
<colgroup><col style="width:16%"><col style="width:24%"><col style="width:60%"></colgroup>
<thead><tr><th style="text-align:center;white-space:normal;overflow:visible;text-overflow:clip;">Field</th><th style="text-align:center;white-space:normal;overflow:visible;text-overflow:clip;">Word</th><th style="text-align:center;white-space:normal;overflow:visible;text-overflow:clip;">Explanation</th></tr></thead>
<tbody>
<tr><td rowspan="3" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Game feel</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">coyote time</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">A few frames after a character walks off a ledge in which it can still jump. The controls feel forgiving instead of strict.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">hitstop</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">The screen freezes for a few frames at the moment of a hit, so the hit feels heavier.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">impact frame</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">One or two exaggerated, high-contrast frames inserted at the moment of impact (common in animation) to stress the force.</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="5" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">UX</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">perceived latency</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">The wait a user feels, which differs from the measured wait. Instant feedback and skeleton screens shorten it.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">optimistic UI</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">The interface assumes the server will succeed and updates at once. If the request fails, it rolls back and tells the user.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">graceful degradation</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">When one part breaks or is not supported, the whole still works with fewer features.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">progressive disclosure</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Show only the options needed now. Advanced ones open when the user asks for them.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">information scent</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">The cues in link text and headings that tell users whether this path leads to what they want.</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="1" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Formal methods</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">liveness</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">A property that something good eventually happens, for example that every request is eventually served. Compare safety: something bad never happens.</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="2" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Concurrency</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">deadlock freedom</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">The system never reaches a state where everyone waits on someone else and no one can move.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">linearizability</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Concurrent operations look as if each took effect at one instant between its call and its return, in an order that matches real time.</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="1" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Logic</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">vacuously true</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">A claim that all of them hold, true only because the set is empty. For example, "all tests pass" when no test ran. Watch for this when an agent reports success.</td></tr>
</tbody>
</table>

### Her technique list, layer by layer

**Source:** [her post of 2026-12-08](https://x.com/poteto/status/2130046873268334977) (extracted from her [AI Engineer talk](https://www.youtube.com/watch?v=O_zcc6Xl12g))

She calls it "a big (not exhaustive) list of things i extracted from my AIE talk you can ask your agents to research for you and explain" ([2026-12-08](https://x.com/poteto/status/2130046873268334977)). The techniques are quoted as she wrote them. The explanations are mine. The headings she gives the layers:

1. Codebase shape "(the right thing is the easy thing)"
2. Static analysis "(catches problems before anything runs)"
3. Testing "(checks behavior on examples)"
4. Formal methods "(proves behavior on all inputs)"
5. Runtime "(checks what actually happens in production)"
6. Feedback loop "(what makes all of the above usable by agents)"

<table style="width:100%;table-layout:fixed">
<colgroup><col style="width:16%"><col style="width:34%"><col style="width:50%"></colgroup>
<thead><tr><th style="text-align:center;white-space:normal;overflow:visible;text-overflow:clip;">Layer</th><th style="text-align:center;white-space:normal;overflow:visible;text-overflow:clip;">Technique</th><th style="text-align:center;white-space:normal;overflow:visible;text-overflow:clip;">Explanation</th></tr></thead>
<tbody>
<tr><td rowspan="4" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">1 Codebase shape</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Type systems, making illegal states unrepresentable, refinement types</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Type systems. Make illegal states impossible to write. A refinement type adds a condition to a type, for example "an integer greater than 0".</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Refactoring, deep modules, clear module boundaries</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Refactoring. A deep module has a small interface and does a lot behind it. Modules have clear boundaries between them.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Codemods for repo-wide changes, done with tools that edit the syntax tree instead of find-and-replace</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">A codemod changes the whole repo with a program. It edits the syntax tree, so it avoids the false matches of text search and replace.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Deleting dead code and legacy APIs so agents can't copy the wrong pattern</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Delete dead code and old APIs, so the agent cannot copy the wrong pattern.</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="3" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">2 Static analysis</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Type checking, custom lint rules, formatters</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Type checking, custom lint rules and automatic formatters.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Architecture and import-boundary checks, dependency rules</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Checks on architecture and import boundaries, for example that the UI layer never imports the database directly. Rules for dependencies between modules.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Dead code and unused-export detection</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Find code that nothing calls and exports that nothing uses.</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="5" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">3 Testing</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Integration, and end-to-end tests (less unit tests)</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Integration and end-to-end tests. Write fewer unit tests.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Snapshot/expect and golden tests</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Save the output to a file as the expected answer, and compare every later run against it.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Property-based testing, fuzzing</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Property-based testing states a rule that must hold for all inputs, and a tool generates many inputs. Fuzzing sends many random or malformed inputs to find crashes.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Model-based testing, differential testing (comparing two implementations), contract tests</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Model-based testing compares the code with a simplified model. Differential testing gives one input to two implementations and expects the same result. Contract tests check the interface that services agreed on.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Mutation testing, which checks whether your tests would actually catch a bug</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Mutation testing breaks the code on purpose (for example, it changes <code>&lt;</code> to <code>&lt;=</code>) and checks whether the tests catch it. If they do not, the tests are too weak.</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="3" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">4 Formal methods</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Model checking with TLA+</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Write a small model of the design in TLA+. The tool tries every execution order to find errors.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Proof assistants like Lean or Coq</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Proof assistants prove properties of a program with mathematical proofs.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">SMT solvers like Z3, design by contract</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">An SMT solver decides automatically whether a set of logical conditions can all hold at once. Design by contract states each function's preconditions, postconditions and invariants.</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="3" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">5 Runtime</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Runtime verification, assertions, invariants</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Checks at runtime: assertions and invariants that report an error as soon as one is violated.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Deterministic simulation testing (FoundationDB and Antithesis do this), record and replay</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Deterministic simulation testing runs many scenarios in a reproducible simulator that controls the network, time and randomness, so a failure replays exactly. Record and replay records a real run to replay it later for debugging.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Observability and tracing, feature flags, canary releases</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Observability and tracing. Feature flags. A canary release gives the new version to a small share of users first.</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="2" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">6 Feedback loop</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">CI gates, hermetic and reproducible builds, sandboxed environments</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">CI gates. A hermetic build does not depend on its outside environment and gives the same result every time. Sandboxed environments.</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Fast test loops, evals</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Test loops that finish fast. Evals.</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="1" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">7 Agent judgment</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Rules, skills, prompts, and code review, only for things no tool above can decide</b></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">Rules, skills, prompts and code review, used only for what none of the tools above can decide.</td></tr>
</tbody>
</table>

### Glossary

#### Governing agent text

| Term | Meaning |
|---|---|
| Claim | One rule sentence in an instruction file. Sorting and deletion work one sentence at a time. |
| Restates code | Says what the code already says. Delete it directly. |
| Mechanically enforceable | A rule that can be written as a check that decides right and wrong automatically. |
| Irreducible judgment | A rule no tool can decide, so only the agent's judgment applies. Like a guardrail with no enforcing code yet, it may stay as text. |
| Always-on / on-demand | A root file loaded every time / a skill loaded when needed. Put task-specific judgment in the latter. |
| Path-scoped rule | A rule loaded only when work touches a given path. |
| Mistake class | The set of mistakes of one kind. It counts only after it happens twice. |
| Rule table | Each rule paired with what enforces it, so a rule nobody enforces is visible at a glance. |
| Repeat | A rule that is already written, has no enforcement, and gets broken again. The fix goes to the highest layer that can work. |
| Fail only when a change adds more | When a bad pattern is already common, the lint fails only if a new change adds more of it (layer 2 of `/correct`). People often call this a ratchet, but pstack does not use that word. |
| Guardrail | A rule about operations, security or risk. Do not delete it until real enforcing code exists. |
| ADR | Architecture Decision Record: a record of an architecture decision. |
| Slop / deslop / unslop | Filler produced by AI. deslop cleans code (`cursor-team-kit`) and unslop cleans text (pstack). |
| Comment Sicko | A read-only reviewer called up by `/no-comments`. It keeps only a few comments, such as license headers, public API docs and behavior forced by an outside dependency. |

#### Experiments and evals

| Term | Meaning |
|---|---|
| Ablation | Remove one part and see whether performance gets worse, to learn whether that part helps. |
| Conditions A / B / C | Full instructions / only the domain-relevant ones / the leanest, with zero skills. |
| Pre-registration | Fix the variants, tasks, scoring and threshold before the run, so the standard cannot change after the results are seen. |
| Prune rule | A pre-registered deletion threshold, for example delete if the median of a large set does not win by 2 points. |
| Replicate | Run the same condition again in a fresh session. An LLM is random, so one run does not count. |
| Leave-one-out | Remove one item at a time to find which one does nothing. |
| Blinding | The candidate does not know it is being tested, and the judge does not know who is who. |
| Observer effect | An agent behaves differently when it knows it is tested. Blinding guards against this. |
| Organic prompt | A prompt like one a real user would type. |
| Chain-eliciting cue | A prompt that leads the agent to report which rules it used. Avoid it. |
| Sanitized | Directories and file names scrubbed to look like an ordinary project. |
| Candidate / judge | The agent under test / the model that scores it. The judge comes from another vendor. |
| Deterministic check | A check decided by code. It comes before the judge. |
| Rubric | Scoring criteria for the subjective part, 3 to 6 items. |
| Pilot | Run the baseline once before the real run. |
| Ceiling / floor effect | Everyone scores full marks or everyone scores zero, so no difference shows. |
| Negative control | A task that should not trigger the change, used to catch over-triggering. |
| `pass^k` | The rate at which all k runs pass. It is stricter than the single-run pass rate. |
| Inconclusive | The gap is within noise, so no conclusion is drawn. |
| Position / verbosity bias | The judge prefers the answer placed first or the longer answer. |
| Intention-to-treat / per-protocol | Count every assigned run / count only runs completed as specified. Report the former first. |
| Contamination | The candidate peeks at git history, other branches or other runs. |
| Hillclimb | Try one hypothesis at a time against one number, with the measuring tool frozen. Keep a win and revert the rest. |
| Frozen harness | The measuring tool left unchanged during a hillclimb, so nobody changes the ruler to fit the result. |

#### Workflow and execution

| Term | Meaning |
|---|---|
| Operator | The person the whole run works for. The agent that writes the kickoff is someone else. |
| Playbook | Fixed steps for one kind of task, copied into a todo list. |
| Principle / leaf skill | 24 named principles. Each is one leaf skill, to be read before it is cited. |
| `worker.md` | The file every dispatched agent reads first. The kickoff's standard is the whole standard, and the worker adds no gates of its own. |
| Kickoff / brief | The task description handed to a subagent. |
| Done check / finish condition | A finish condition that can pass or fail. |
| Session override | A phrase such as "going to bed" or "run until done" that tells the agent to keep going. |
| Escape hatch | When truly stuck, stop and write down why, so the agent does not rewrite its goal at random all night. |
| Decision log | `decisions.tsv`, one line per decision. |
| Plateau | The loop makes no progress. Change direction, and never loosen the finish condition in secret. |
| Worktree / cloud subagent | Another working directory of the same repo / a subagent that runs in a cloud VM on its own branch. |
| Custom Mode | A mode in Cursor that keeps `/poteto-mode` in context on every turn. |
| Panel | A review or design group made of models from several vendors. |
| Base / graft | The base picked by `/arena` / a good idea grafted in from the other candidates. |
| Slice / race arm | An independent piece of work cut by `/swarm` / a racing branch whose selection rule is declared in advance. |
| Verification skill / feature map | A skill that teaches the agent to use the app like a user and keep evidence / its index of features. |
| Formal verification / counterexample | Use TLA+ or Lean 4 to confirm a property holds within the checked scope / the steps of a counterexample that was found. |
| Statechart | A Mermaid state diagram drawn from the TLA+ model, for PMs and designers. |
| Blast radius | What a change could break outside the diff. Proving "it is safe" by running code depends on this fact. |
| Merge-ready | Where Babysit ends: conflicts, review and CI are all handled, but it does not merge. |
| Contiguous verified run | Shipping merges only the PRs verified in an unbroken run from the bottom. |
| Autopilot-full / Autopilot-stack | Run the whole stack of PRs to merge / run to verified and leave the merge to you. |
| `/bro`, `/ketchup` | Restate the last reply in plain words / tell you what happened while you were away and which decisions wait for you. |

## References

1. Tan, L. (2026). [pstack](https://github.com/cursor/plugins/tree/main/pstack), skills and guide, read at commit `aa9d1df` (2026-12-04). MIT license.
2. Tan, L. AI Engineer talk "All Code Is Slop (Except Mine)". [YouTube](https://www.youtube.com/watch?v=O_zcc6Xl12g). The times in this note link into the video and follow YouTube's automatic captions.
3. Tan, L. (2026). [Posts on X](https://x.com/poteto), 2026-06-12 to 2026-12-14. Each post is linked where it is used.
4. Cherny, B. Two posts on `CLAUDE.md`: [corrections](https://x.com/bcherny/status/2007179840848597422) and [review lessons](https://x.com/bcherny/status/2007179842928947333).
