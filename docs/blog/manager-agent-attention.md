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

A person with five agent sessions opens each one, reads what happened, decides something and moves on. A manager agent takes over that round. The person talks to one conversation, and the manager hands out the tasks, follows them and reports the results. The person then reads less and switches less. They also see less of how each result came about. This post follows one request through such a system and splits the published savings into their parts.

The occasion is [an article of December 24, 2026](https://x.com/Shijie_MiniMax/status/2135958034560291222) by ShiJie Xie of MiniMax. It describes, in Chinese, the design of Bunny, the manager agent in MiniMax Code. Most of its measurements come from a [technical report](https://arxiv.org/abs/2612.13801) by the same team. My reading of both is that a manager agent moves the first check from the person to a model. How often that model lets a wrong result through is then the number to ask for, and neither text gives it.

## One request, from the person to the result

Bunny has one permanent main conversation and many separate task sessions. A request passes through five stages:

1. **Request.** The person writes into the main conversation. New messages, finished tasks and timers all go into one stored inbox, so a restart loses no message.
2. **Dispatch.** The manager sets the goal and the criteria for "done". The program around the manager adds the person's own words and the standing rules, so the manager cannot paraphrase them away.
3. **Work.** A separate session does the task with files, a shell and a browser. The manager lacks those tools and hands off anything longer than a step or two. A task session cannot hand its task on to another one.
4. **Acceptance.** The result comes back to the manager, which compares it with the request. A result that falls short returns to the same session, and the person hears nothing of it.
5. **Report.** An accepted result reaches the person, with the conclusion first and the files attached. A decision or a risky approval also interrupts them. Lesser news waits in the conversation.

The [report](https://arxiv.org/abs/2612.13801) gives the shares: the workers use about 90% of the tokens and the manager about 10%.

The person is still needed at both ends. Permission approvals, code merges, external messages and deployments [wait for a decision](https://code.minimax.io/docs/bunny/overview). What disappears from view is the middle, stages 3 and 4.

## Other ways to spare the same person

My post on [running many agents](one-engineer-many-agents.md) treats the person as a queue: every agent waits for the same few minutes of attention. Five arrangements deal with that queue differently.

| Arrangement | Who follows the tasks | Who checks a result first | Example |
| --- | --- | --- | --- |
| Separate sessions | the person | the person | several terminals or tabs |
| One session with several tasks | the person, in one place | the person | a list of tasks in one prompt |
| An issue tracker | the board, one agent per issue | the person, at review | [Symphony](https://openai.com/index/open-source-codex-orchestration-symphony/) by OpenAI |
| A coordinator over sessions | a model | the person, as far as the texts say | [DeepSeek's Super-agent](https://x.com/DeepSeekHarness/status/2116857257245987236), [Claude Code Projects](https://code.claude.com/docs/en/claude-projects) |
| A manager that accepts results | a model | the manager, then the person | Bunny |

Only the last row changes the third column. A tracker or a coordinator also ends the hunt through tabs. Bunny goes one step further and makes the first check part of the manager's job.

The manager costs something of its own. With a single task it adds a layer and saves no switching. The article compares Bunny with one ordinary session on 63 single tasks. Bunny used 31% more tokens with M4, MiniMax's stronger model, and 41% more with M3.1-Flash, its cheaper one. The report does not print these two figures. The article's advice is to open an ordinary session for a single task.

## Where the minutes come from

The report compares separate sessions with Bunny on 24 tasks, three or five at a time. Nobody held a stopwatch. A program played the user, and a formula turned the logs into minutes:

- Text shown to the user counts as read once, at 300 tokens a minute. Up to four files per task are included.
- Text typed by the user after the first request counts at 30 tokens a minute.
- Every return to another session counts as 5 seconds.

These are the rates of the main example. The report also tries 200 and 500 tokens a minute, slower and faster typing, and returns of 0 to 60 seconds. That makes 45 combinations. In all of them Bunny needs fewer minutes than separate sessions with the same model and effort.

| Tasks at a time | Model | Separate sessions | Bunny | Saved |
| --- | --- | --- | --- | --- |
| 3 | M4 | 190 min | 153 min | 20% |
| 5 | M4 | 204 min | 136 min | 33% |
| 3 | M3.1-Flash | 171 min | 60 min | 65% |
| 5 | M3.1-Flash | 247 min | 78 min | 68% |

These are minutes for all 24 tasks, with both models at high reasoning effort. Each condition ran once, and the results swing. With M4 at medium effort and three tasks at a time, separate sessions took only 128 minutes, less than Bunny at high effort. With five at a time they took 306.

 The manager itself counts as zero returns, because the person stays in one conversation. A person who opens a task session to look inside would pay for that return, and the count leaves it out.

## Reading and switching

The saving has two parts, and the opening picture shows them for M4 with three tasks at a time. Both can be worked out from the report:

- **Switching.** Separate sessions cost 14.5 minutes beyond reading. The report's range of results shows that nothing was typed after the first request here, so all of it is returns. At 5 seconds each, that is 174 returns to a session, or about seven per task. Bunny has none.
- **Reading.** Separate sessions showed the user 52,748 tokens and Bunny 45,825. At 300 tokens a minute, the difference is 23.1 minutes.

At these rates, reading is the larger part. The balance tips at about 8 seconds per return. At 15 seconds, switching saves 43.5 minutes and reading still 23.1. A faster reader tips it as well, as the picture shows.

The price of a return is the more uncertain of the two rates. The article itself says that an interruption takes 10 to 25 minutes to recover from. That is a different event from glancing at a tab, and it lies far beyond the report's largest value of 60 seconds. At 10 minutes, 174 returns would take 29 hours. No single price fits all returns: a glance costs seconds, and picking up a hard problem again costs minutes.

So the direction holds at every rate the report tries, while the size of the saving stays open. The authors list the missing measurement among their next steps: timing how long people look at each task, and how often they change between tasks.

## Less text without a manager

One comparison in the report separates the manager from the shorter text. In it, a single session receives several tasks at once, with no manager and no separate workers. The control is one session per task, with M4 at medium effort.

| Tasks at a time | Text shown by one shared session | Text shown by separate sessions | Passed in the shared session, of 16 |
| --- | --- | --- | --- |
| 3 | 78,781 tokens | 35,927 tokens | 15, as in separate sessions |
| 5 | 33,413 tokens | 88,191 tokens | 13, against 15 |

Of the 24 tasks, 16 can be marked as passed or failed. The separate sessions also showed very different amounts, 35,927 and 88,191 tokens, and each figure comes from a single run.

With three tasks, the session wrote out each result in full, and the user had twice as much to read. With five, it merged the results into one summary, and the text fell by 62%. The article quotes the first row to advise against shared sessions. It mentions the lost tasks of the second row and leaves out the shorter text.

The second row suggests that a short summary alone can cut the minutes. The formula rewards any system that shows less, whether or not anybody checked what was left out. The minutes must therefore be read beside a measure of quality, and the report does print both side by side.

## What the acceptance step has to replace

For the person who reads a session, the reading is also the check. A manager that takes the reading away needs another one.

A worker's own report is a weak basis for it. [Kraishan and Jitkajornwanich](https://arxiv.org/abs/2609.12205) compared 5,115 final reports of coding agents with the logs of the same sessions. On average, a report referred to 9.4% of the actions taken. The authors say that a report is of course shorter than a log. Their concern is what a reader can verify.

About a third of the claims were about outcomes, such as "[all tests pass](https://arxiv.org/abs/2609.12205)". Those are the ones a reader most needs to check, and the log is least able to confirm them. The study does not show that most reports are false. It shows that a reader cannot tell from the report how the outcome was reached.

Bunny answers with two steps, described in the article:

1. **A program looks for gaps.** It checks that the promised files exist, that no placeholder is left, and that the structure is complete. This costs no tokens and finds only what a rule can name.
2. **A model compares.** The manager holds the result against the person's own words. For complex work, a separate reviewer gets the goal, the criteria, the worker's reply and the files. It can change nothing and does not see how the worker got there.

The comparison only works while the person's words are still there. A conversation that never ends has to be shortened, and that loses rules. In [one study of such summaries](https://arxiv.org/abs/2608.11242), 17% of the side constraints survived, averaged over several methods. Bunny therefore keeps corrections and rules outside the conversation, and it can search the full transcript.

The article says that two alternatives were dropped after tests, which it does not describe further. A reviewer that had to find at least one fault ruined seven of eight correct answers. A separate heavy review for every task took 41% of all computation.

Both steps look at evidence outside the worker's own story, which is the right direction. Neither text gives a miss rate, the share of wrong results that pass this check.

The task scores are the nearest substitute. With M4 and three tasks at a time, 13 of the 16 pass-or-fail tasks passed under Bunny, against 14 in separate sessions. When manager and workers used the same model, Bunny passed one or two fewer in every comparison. Its average score on the other eight tasks was also a little lower each time. With so few tasks and one run each, such gaps can be chance. The report also does not say whether the manager had accepted the results that failed.

## The price of a missed fault

The size of the saving sets how good the check has to be. Take M4 with three tasks at a time, and suppose that a fault the manager misses costs you 30 minutes later. The 30 minutes are my invention, so put in your own number.

| Price of a return | Saved per task | One missed fault uses up the saving of |
| --- | --- | --- |
| 5 seconds | 1.6 min | 19 tasks |
| 15 seconds | 2.8 min | 11 tasks |
| 60 seconds | 8.2 min | 4 tasks |

Only a fault that you would have caught yourself counts here. If you skim a session and miss it as well, the manager has cost you nothing.

At 5 seconds per return, the manager may miss one such fault in 19 tasks before the saving is gone. At 60 seconds it may miss one in four. The same manager can thus pay off for somebody whose returns are slow and not for somebody who only glances.

Some faults cost far more than 30 minutes. Bunny holds merges, deployments and outgoing messages for your approval. A wrong conclusion that you act on passes through no such gate.

## The model that manages

Whether the manager needs a strong model is disputed, and the published results point both ways.

DeepSeek's [description of its Super-agent](https://x.com/DeepSeekHarness/status/2116857257245987236) calls the upper layer a router. It talks to people and dispatches tasks, and "a lighter model can usually provide both speed and quality". The text describes no step in which the router accepts or rejects a result.

MiniMax advises its stronger model as manager over cheaper workers. In the [report](https://arxiv.org/abs/2612.13801), three managers led the same workers, and a model judged them on delegation and verification. M4 scored 75.6 of 100, the small DeepSeek model 70.8 and M3.1-Flash 64.3.

The task results do not repeat that order. With M4 as the worker, M3.1-Flash as manager passed 14 of 16 tasks at three at a time, and M4 as manager passed 13. At five at a time, both passed 13.

I expect the difference to show once a manager may reject work, since that is a harder judgment than passing it on. These results neither confirm nor refute it. A test with planted faults would.

## Before you hand over the check

Four things can be tried with any manager agent, in this order:

1. **Time your own returns.** For a day, note how long it takes from opening a session to knowing what it needs. This tells you which row of the table above is yours.
2. **Plant faults.** Take ten finished tasks and break some of them: a missing file, a test that no longer tests, a rule of yours ignored. Count how many the manager accepts.
3. **Ask for evidence.** The report should carry the test output, the diff or the screenshot beside the conclusion. Then you can check it without a visit to the session.
4. **Keep a sample.** Read one accepted task in full from time to time, chosen at random. This shows you faults that never came back to you.

The second test is the one missing from the published numbers. My reservation would be much weaker if a manager caught the planted faults. It would also weaken if a study that times real people showed the same minutes saved at the same quality.

I found no independent test of Bunny, and no discussion of it on Reddit or Hacker News, as of December 26, 2026. All figures about it here come from its maker.

## Exercises

1. A user returns to sessions 60 times a day, and each return costs 20 seconds. A manager removes all of these returns. It also spares them 9,000 tokens of reading a day, at 300 tokens a minute. Which part of the saving is larger?
2. The same user finishes 25 tasks a day, and a missed fault costs 40 minutes. How many missed faults per day use up the saving?
3. A new version of a manager cuts the text shown to the user by half, and its maker reports half the minutes. What else do you need to know?

??? note "Answers"

    1. Reading. The returns take 60 × 20 seconds, which is 20 minutes. The text takes 9,000 / 300 = 30 minutes.
    2. The saving is 50 minutes, so 50 / 40 = 1.25 faults a day, or one in 20 tasks.
    3. Whether wrong results are still found. The minutes fall with the length of the text alone, so they need a measure of quality beside them, best with planted faults.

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
