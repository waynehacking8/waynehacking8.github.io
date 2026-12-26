---
description: "A manager agent stands between one person and many agent sessions. What it saves in reading and switching, what the published minutes assume, and why its acceptance check carries the design."
date: "2026-12-26"
updated: "2026-12-26"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/manager-agent-attention/cover-minimax.jpg"
tags:
  - Agents
  - Architecture
hero: returns
---
# What a Manager Agent Saves, and Who Checks the Work

An engineer who runs five coding agents at once soon becomes the slowest part of the work. Each agent stops with a result or a question, and somebody has to open its session, read what happened and decide. Reading less would help, but that reading is also how wrong work gets noticed.

Several products now put one more agent between the person and the sessions. This manager agent hands out the tasks, follows them and reports the results, so the person reads less and switches less. MiniMax reports savings of 20% to 68% of the person's minutes for its own manager, Bunny. Most of that saving is text the person no longer reads. The first check of the work therefore falls to the manager, and MiniMax does not say how often it lets a wrong result through.

The design is described in [an article of December 24, 2026](https://x.com/Shijie_MiniMax/status/2135958034560291222), written in Chinese by ShiJie Xie of MiniMax. Most of the measurements come from a [technical report](https://arxiv.org/abs/2612.13801) by the same team. Below, "the article" and "the report" mean these two.

## One request, from the person to the result

Bunny has one permanent main conversation and many separate task sessions. A request passes through five stages:

1. **Request.** The person writes into the main conversation. New messages, finished tasks and timers all go into one stored inbox, so a restart loses no message.
2. **Dispatch.** The manager sets the goal and the criteria for "done". Bunny's own code adds the person's exact words and the standing rules to the task, so the manager cannot paraphrase them away.
3. **Work.** A separate session does the task with files, a shell and a browser. The manager lacks those tools and hands off anything longer than a step or two. A task session cannot hand its task on to another one.
4. **Acceptance.** The result comes back to the manager, which compares it with the request. A result that falls short returns to the same session, and the person hears nothing of it.
5. **Report.** An accepted result reaches the person, with the conclusion first and the files attached. A decision or a risky approval also interrupts them. Lesser news waits in the conversation.

The person is still needed at both ends. Permission approvals, code merges, external messages and deployments [wait for a decision](https://code.minimax.io/docs/bunny/overview). What they no longer see is the middle, stages 3 and 4.

## Other ways to spare the same person

My post on [running many agents](one-engineer-many-agents.md) describes agents waiting in line for the same person's attention. The arrangements in use differ in who keeps track of the tasks and in who looks at a result first. Either job can stay with the person or go to a program or a model:

| Arrangement | Who follows the tasks | Who checks a result first | Example |
| --- | --- | --- | --- |
| Separate sessions | the person | the person | several terminals or tabs |
| One session with several tasks | the person, in one place | the person | a list of tasks in one prompt |
| An issue tracker | the board, one agent per issue | the person, at review | [Symphony](https://openai.com/index/open-source-codex-orchestration-symphony/) by OpenAI |
| A coordinator over sessions | a model | the person, as far as the texts say | [DeepSeek's Super-agent](https://x.com/DeepSeekHarness/status/2116857257245987236), [Claude Code Projects](https://code.claude.com/docs/en/claude-projects) |
| A manager that accepts results | a model | the manager, then the person | Bunny |

A tracker or a coordinator already spares the person from searching through sessions. Only the last row also hands over the first check.

The manager costs something of its own. With a single task it adds a layer and saves no switching. The article compares it with an ordinary session on 63 single tasks. Bunny used 31% more tokens with M4, MiniMax's stronger model, and 41% more with M3.1-Flash, its cheaper one. The article therefore advises an ordinary session for a single task. Its two figures do not appear in the report.

## Where the minutes come from

The report compares separate sessions with Bunny on 24 tasks, three or five at a time. No person was timed, because a program played the user and a formula turned the logs into minutes:

- Text shown to the user counts as read once, at 300 tokens a minute. That includes the content of up to four files per task.
- Text typed by the user after the first request counts at 30 tokens a minute.
- Every return to a session counts as 5 seconds. Bunny has no returns, because the person stays in one conversation. If they open a task session to look inside, the count leaves it out.

These are the rates of the main example. The report also tries 200 and 500 tokens a minute, slower and faster typing, and returns of 0 to 60 seconds. That makes 45 combinations. In all of them Bunny needs fewer minutes than separate sessions with the same model at high reasoning effort.

| Tasks at a time | Model | Separate sessions | Bunny | Saved |
| --- | --- | --- | --- | --- |
| 3 | M4 | 190 min | 153 min | 20% |
| 5 | M4 | 204 min | 136 min | 33% |
| 3 | M3.1-Flash | 171 min | 60 min | 65% |
| 5 | M3.1-Flash | 247 min | 78 min | 68% |

These are minutes for all 24 tasks. The separate sessions ran at high reasoning effort, and the report does not give the level for Bunny. Each condition ran only once, and single runs swing widely. M4 at medium effort in separate sessions took 128 minutes with three tasks at a time and 306 with five.

## Reading and switching

The saving has two main parts, less text to read and fewer returns to a session. In all four rows of the table, reading is the larger one, with 61% to 92% of the saving. In the last row Bunny also needed 3.6 minutes of typing, which are already taken off. The opening picture takes the first row apart:

- **Reading.** Separate sessions showed the user 52,748 tokens and Bunny 45,825. At 300 tokens a minute, the difference is 23.1 minutes.
- **Switching.** The report puts everything else in the separate sessions at 14.5 minutes. At 5 seconds each, that is 174 returns, or about seven per task. Nothing was typed after the first request here, which I worked out from how the report's result changes with its rates.

The time per return is less certain than the reading speed. In the first row, switching becomes the larger part of the saving at about 8 seconds per return. With 15 seconds, switching saves 43.5 minutes and reading still 23.1. No single price fits all returns, since a glance costs seconds and picking up a hard problem again costs minutes. The article cites 10 to 25 minutes to recover from an interruption, far beyond the 60 seconds at which the report stops.

Whatever the price, Bunny removes returns, so a higher one only makes its saving larger. How large it is for a real person stays open. The authors plan to time how long people look at each task and how often they change between tasks.

## Less text without a manager

A shorter answer does not need a manager. The report also tests one shared session that receives several tasks at once and does them itself. It is compared with one session per task. Both use M4, the separate sessions at medium effort, and the report does not give the level of the shared one.

| Tasks at a time | Text from the shared session | Text from separate sessions | Passed, shared | Passed, separate |
| --- | --- | --- | --- | --- |
| 3 | 78,781 tokens | 35,927 tokens | 15 of 16 | 15 of 16 |
| 5 | 33,413 tokens | 88,191 tokens | 13 of 16 | 15 of 16 |

With three tasks, the shared session wrote out each result in full. With five, it merged them into one summary. The two rows point in opposite directions, and the separate sessions alone differ by a factor of 2.5. Single runs therefore cannot settle which way is shorter. The article quotes the first row to advise against shared sessions. For the second it mentions the lost tasks and not the shorter text.

What the table does show is how the minutes are counted. The formula rewards any system that shows less text, whether or not anybody checked what was left out. The minutes therefore mean something only beside a measure of quality.

## What the acceptance step has to replace

For the person who reads a session, the reading is also the check. A manager that takes the reading away needs another one.

A worker's own report is a weak basis for it. [Kraishan and Jitkajornwanich](https://arxiv.org/abs/2609.12205) compared 5,115 final reports of coding agents with the logs of the same sessions. On average, a report referred to 9.4% of the actions taken, so most of what an agent did stays out of its report.

About a third of the claims were about outcomes, such as "[all tests pass](https://arxiv.org/abs/2609.12205)". A reader most needs to check these, and a log of actions confirms them least directly. The cases that the authors checked by hand suggest that the action proving the outcome is often missing. The study does not show that most reports are false. It shows how little a reader can verify from the report alone.

Bunny answers with two steps, described in the article:

1. **A program looks for gaps.** It checks that the promised files exist, that no placeholder is left, and that the structure is complete. This costs no tokens and finds only what a rule can name.
2. **A model compares.** The manager holds the result against the person's own words. For complex work, a separate reviewer gets the goal, the criteria, the worker's reply and the files. It can change nothing and does not see how the worker got there.

The comparison only works while the person's words are still there. A conversation that never ends has to be shortened, and that loses rules. In [one study of such summaries](https://arxiv.org/abs/2608.11242), 17% of the side constraints survived, averaged over several methods. Bunny therefore keeps corrections and rules outside the conversation, and it can search the full transcript.

The article names two alternatives that were dropped after tests, without describing the tests. A reviewer that had to find at least one fault turned seven of eight correct answers into wrong ones. A separate heavy review for every task took 41% of all computation.

Both steps look at evidence outside the worker's own story, which is the right direction. Neither text gives a miss rate, the share of wrong results that pass this check.

The task scores are the nearest substitute. With M4 and three tasks at a time, 13 of the 16 pass-or-fail tasks passed under Bunny, against 14 in separate sessions. In all four rows of the minutes table, Bunny passed one or two tasks fewer than separate sessions. The other eight tasks are graded with points, and there its average was lower each time as well, by 1 to 8 points in 100. With so few tasks and one run each, such gaps can be chance. The report also does not say whether the manager had accepted the results that failed.

## The price of a missed fault

The size of the saving sets how good the check has to be. Take M4 with three tasks at a time, and suppose that a fault the manager misses costs you 30 minutes later. The 30 minutes are my assumption, so put in your own number. Dividing the whole saving by 24 gives the saving per task.

| Price of a return | Saved per task | One missed fault uses up the saving of |
| --- | --- | --- |
| 5 seconds | 1.6 min | 19 tasks |
| 15 seconds | 2.8 min | 11 tasks |
| 60 seconds | 8.2 min | 4 tasks |

Only a fault that you would have caught yourself counts here. If you skim a session and miss it as well, the manager has cost you nothing.

A manager with the same miss rate can therefore pay off for somebody whose returns are slow and lose time for somebody who only glances.

Some faults cost far more than 30 minutes. Bunny holds merges, deployments and outgoing messages for your approval. A wrong finding in a report passes through no such gate, and you may act on it.

## The model that manages

Whether the manager needs a strong model is disputed, and the published results point both ways.

DeepSeek's [description of its Super-agent](https://x.com/DeepSeekHarness/status/2116857257245987236) calls the upper layer a router. It talks to people and dispatches tasks, and "a lighter model can usually provide both speed and quality". The text describes no step in which the router accepts or rejects a result.

MiniMax advises its stronger model as manager over cheaper workers. In the [report](https://arxiv.org/abs/2612.13801), three managers led the same workers, and a model judged them on delegation and verification. M4 at medium effort scored 75.6 of 100, DeepSeek-V4.1-Flash 70.8 and M3.1-Flash 64.3.

The task results do not repeat that order. With M4 as the worker, M3.1-Flash as manager passed 14 of 16 tasks at three at a time, and M4 as manager passed 13. At five at a time, both passed 13.

My guess is that a strong manager pays off where it has to reject work, since that is a harder judgment than passing it on. DeepSeek's router has no such step, and Bunny's manager does. I found no published test that plants faults for a manager to catch. Such a test would show it.

## Before you hand over the check

Four things can be tried with any manager agent, in this order:

1. **Time your own returns.** For a day, note how long it takes from opening a session to knowing what it needs. This tells you which row of the table on missed faults is yours.
2. **Plant faults.** Take ten finished tasks and break some of them: a missing file, a test that no longer tests, a rule of yours ignored. Count how many the manager accepts.
3. **Ask for evidence.** The report should carry the test output, the diff or the screenshot beside the conclusion. Then you can check it without a visit to the session.
4. **Keep a sample.** Read one accepted task in full from time to time, chosen at random. This shows you faults that never came back to you.

The second test is the one missing from the published numbers. If Bunny caught nearly all planted faults, handing over the first check would cost little, and my doubt about it would be gone. A study that times real people could settle the other open point, the size of the saving.

I found no independent test of Bunny, and no discussion of it on Reddit or Hacker News, as of December 26, 2026. All figures about it here come from its maker.

## Exercises

1. A user returns to sessions 60 times a day, and each return costs 20 seconds. A manager removes all of these returns. It also spares them 9,000 tokens of reading a day, at 300 tokens a minute. Which part of the saving is larger?
2. The same user finishes 25 tasks a day, and a missed fault costs 40 minutes. How many missed faults per day use up the whole saving of exercise 1?
3. A new version of a manager cuts the text shown to the user by half, and its maker reports half the minutes. What else do you need to know?

??? note "Answers"

    1. Reading. The returns take 60 × 20 seconds, which is 20 minutes. The text takes 9,000 / 300 = 30 minutes.
    2. The saving is 20 + 30 = 50 minutes, so 50 / 40 = 1.25 faults a day, or one in 20 tasks.
    3. Whether wrong results are still found. Shorter text lowers the minutes even when it says less, so they need a measure of quality beside them, best with planted faults.

## Citation

> Chiu, Wayne. (Dec 2026). What a Manager Agent Saves, and Who Checks the Work. wayne.is-a.dev. https://wayne.is-a.dev/blog/manager-agent-attention/

## References

1. ShiJie Xie. [Harness engineering for human attention: the core mechanisms of MiniMax Bunny](https://x.com/Shijie_MiniMax/status/2135958034560291222), article on X in Chinese (title translated), December 24, 2026.
2. MiniMax. [MiniMax Code: Harness Engineering for Agent Efficiency](https://arxiv.org/abs/2612.13801). arXiv, December 8, 2026. The minutes and tasks passed are in Table 9, the 45 combinations in Table 26, the judged managers in section 4.4.
3. MiniMax. [Meet Bunny](https://code.minimax.io/docs/bunny/overview). Product documentation.
4. DeepSeek Harness. [Exploring Super-agent Design: Towards a More Autonomous Agent System](https://x.com/DeepSeekHarness/status/2116857257245987236), article on X, November 1, 2026.
5. Obada Kraishan and Kulsawasd Jitkajornwanich. [Plans They Abandon, Reports They Author: The Narrative Layer of Autonomous Agents](https://arxiv.org/abs/2609.12205). arXiv, September 2026.
6. Zhiqi Wang and others. [Lost in Context Compaction: When LLM Systems Drop Side Constraints](https://arxiv.org/abs/2608.11242). arXiv, August 2026.
7. OpenAI. [Symphony](https://openai.com/index/open-source-codex-orchestration-symphony/).
8. Claude Code documentation. [Projects](https://code.claude.com/docs/en/claude-projects).
