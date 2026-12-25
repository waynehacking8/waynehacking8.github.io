---
description: "How many coding agents one engineer can run: a queueing model of attention, worked numbers for steady and irregular agents, and what each of Boris Cherny's twelve Claude Code habits changes in it."
date: "2026-12-25"
updated: "2026-12-25"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/one-engineer-many-agents/cover-claude-dev.png"
tags:
  - Agents
  - Architecture
hero: kitchen
---
# How Many Agents One Engineer Can Run

An engineer who runs one coding agent spends much of the time waiting for it, so the usual answer is to run several at once. Output grows with each agent for a while and then levels off. The agents finish, ask a question or hold a diff, and all of them wait for the same person. Starting another agent costs a few seconds, so nothing on the screen shows that the limit has been reached. This post works out where that limit lies, what moves it, and which risks come with moving it.

The occasion is [a thread of December 23, 2026](https://x.com/bcherny/status/2135821781680509089) by Boris Cherny, who created Claude Code, with twelve habits from their daily work. The thread lists the habits, and the model below is my way of explaining why they work together. Eleven of them save attention or let agents work alone for longer. The twelfth spends attention to buy understanding, so it has a section of its own.

## Attention as a single server

A person who looks after several agents is a queue with one server. Two times describe it:

- **Agent time** is how many minutes an agent works alone for each finished change, added up over all stretches between visits.
- **Attention** is how many minutes of the person each finished change takes. It includes the brief, the approvals, the answers, the check of the result, and the effort of switching back to the task.

While the person serves one agent, the others can work alone. One change occupies an agent for its agent time plus the attention it gets. Divide that total by the attention, and you have the number of agents that keeps the person fully busy. This is the limit.

Below the limit, each agent adds its own output. Above it, the person sets the pace, and the ceiling is 60 minutes divided by the attention per change.

This holds for steady agents, which all take the same time. It also assumes that the person does nothing else. A change may need several visits, as long as both times are totals per change.

Take an invented engineer whose agents work 30 minutes alone. Each change takes 10 minutes of the engineer: 2 for the brief, 3 for approving commands, and 5 for checking the result. One change occupies an agent for 40 minutes, so the limit is 40 / 10 = 4 agents. The ceiling is 60 / 10 = 6 changes an hour.

| Agents | Changes per hour | Wait of each agent per change |
| --- | --- | --- |
| 1 | 1.5 | 0 min |
| 2 | 3 | 0 min |
| 4 | 6 | 0 min |
| 8 | 6 | 40 min |

Set your own numbers in the picture below.

<!-- scene: lanes -->

Four more agents add nothing except waiting. At eight, an agent spends half of its 80-minute cycle in the queue.

Robotics measured the same limit two decades ago. Olsen and Wood ([2004](https://doi.org/10.1145/985692.985722)) call it fan-out: the number of robots that one person can keep active. Their equation divides the time a robot stays active after a command by the time the person spends interacting with it. They could not measure the second time. So they computed a stand-in without a unit, "interaction effort", from the average number of active robots. In the example that is 30 / 10 = 3 active agents. The limit of four also counts the agent being served.

The result depends on how much a robot can do alone. The robots were simulated. In the test with sparse obstacles, one that planned its own path around obstacles reached a fan-out of about 9. One that only drove straight toward its target reached about 2. The equation described many of the effects they saw, but it became unreliable at very low fan-out.

Two of their points carry over to coding agents. With several robots, giving the command was in their experience a minor part of the interaction time. They suppose that the rest goes into watching the robots, choosing the next one, getting back into its situation and solving its problem. They also expected, without measuring it, that robots past the limit can lower the result, if the extra ones still ask for attention.

Operations research knows the subject as the [machine interference problem](https://ideas.repec.org/a/eee/ejores/v179y2007i2p469-482.html). One operator looks after several machines, and a stopped machine waits while the operator is at another.

## Irregular agents

The table above assumes that agents take turns like a clock. Real tasks end at uneven moments. Three agents may finish within a minute, and then none for a quarter of an hour. The person has a queue in the first case and nothing to do in the second. An idle quarter of an hour cannot be saved up for the next rush.

Keep the averages at 30 and 10 minutes, and let both times vary at random with an exponential distribution. Under this distribution, short times are common and a few are very long. The result is a standard queue with one server and a fixed number of agents, and it has an exact solution. A simulation of my own gives the same values within about 1%.

| Agents | Steady, changes per hour | Irregular, changes per hour | Irregular, average wait |
| --- | --- | --- | --- |
| 2 | 3.00 | 2.82 | 2.5 min |
| 4 | 6.00 | 4.76 | 10.4 min |
| 6 | 6.00 | 5.69 | 23.3 min |
| 8 | 6.00 | 5.95 | 40.7 min |

<!-- scene: irregular -->

At the computed limit of four, irregular agents deliver about a fifth less, and each change waits 10 minutes. Eight agents recover almost all of the output, and the wait grows to 41 minutes. The exponential distribution varies a great deal. If real work varies less, it lies between the two columns.

This gives a choice. Running a few agents more than the limit keeps the person busy, at the price of older questions and staler branches. Running fewer keeps the answers quick. The ceiling is the same in both cases: 60 minutes divided by the attention per change.

## Fewer minutes per change

The ceiling depends on attention alone. More agents do not move it, and neither does longer agent time. A person who is already busy all the time can raise output only by spending less attention on each change. Most of the thread's habits do this, and each works on a different part of that attention.

**The brief.** Boris [states the goal](https://x.com/bcherny/status/2135821793848156191) and leaves the steps open, the way one would with a coworker. The example prompt for flaky tests names the result, the source of the data and how often to repeat it. The rest of the brief moves into places that are written once. Claude gets [the tools the team uses](https://x.com/bcherny/status/2135821795576156378), such as GitHub, Datadog and Slack. As a newer experiment, the repository holds [product principles, design principles and threat models](https://x.com/bcherny/status/2135821797371326959) as files. The cost is upkeep, because an outdated principle misleads every agent that reads it.

**The approvals.** [Auto mode](https://x.com/bcherny/status/2135821787854422273) lets a second model judge each command, where a person used to click yes. Anthropic compared the two with [1,053 paid testers](https://claude.com/resources/articles/auto-mode-default-in-claude-code) and planted one dangerous command in each session. The testers stopped 13.6% of them and auto mode stopped 89%. The commands were planted, so the figures show who is better at noticing one. They say nothing about how often one appears. About one in nine still passed.

Commands that cannot be undone belong behind a fixed rule or in a sandbox, where no model has to judge them.

**The check.** An agent that can [run its own work](https://x.com/bcherny/status/2135821789733499201) finds its own errors before a person looks. Boris advises writing the instructions into a skill named `verify`, a file that Claude loads when it needs it. The Claude Code team asks the agent to [show the output](https://claude.dev/blog/solving-code-review-at-anthropic/) of the check instead of saying that it is done. Reading a test result or a screenshot takes less time than reconstructing what the diff does. Anthropic's team goes a step further and has Claude do [most of the review, the fixing of builds, and the approvals](https://x.com/bcherny/status/2135821799330050445).

**The switching.** Boris used to cycle through terminal tabs and says of it: "it fragments your attention, and you spend all your time switching between tabs rather than doing the work." Now [95% of that work happens in Projects](https://x.com/bcherny/status/2135821783450460597), where one coordinating session splits a large task among worker sessions and comes back when it needs help. Several small interruptions become one conversation. The price is distance: the coordinator [sees what the workers report](https://code.claude.com/docs/en/claude-projects), and does not see each step.

Suppose the invented engineer now needs no time for approvals and checks evidence in 2 minutes. With 2 minutes for the brief, attention falls from 10 minutes to 4. The limit rises from 4 agents to 8.5, and the ceiling from 6 changes an hour to 15. With eight agents, steady work gives 14.1 changes an hour and irregular work 11.9.

Other teams attack the same minutes in other ways. StrongDM [removes human review](https://factory.strongdm.ai/) and judges changes with scenarios that are often stored outside the codebase, out of the agents' view. OpenAI's [Symphony](https://openai.com/index/open-source-codex-orchestration-symphony/) gives each open issue its own agent, so people review results instead of steering sessions. Its authors report that most people could comfortably manage three to five sessions before switching became painful. [Spec Kit](https://github.com/github/spec-kit) puts more into the brief, as a written specification and plan. Each approach moves attention or removes it, and each needs its own proof that the changes hold.

## Longer work alone

The second group of habits lets agents run without the person, so that fewer things stop them before they are done. Boris [runs everything in the cloud](https://x.com/bcherny/status/2135821785723757018), so that a closed laptop stops nothing. [Scheduled routines](https://x.com/bcherny/status/2135821792099041602) start maintenance work without a person: deleting dead code, fixing flaky tests, keeping the docs up to date. A [target that can be measured](https://x.com/bcherny/status/2135821801209184764), such as a page load under 500 ms, lets the agent decide for itself whether to continue.

Longer agent time raises the number of agents a person can hold. It leaves the ceiling where it was. Let each task take 60 minutes and still need 4 minutes of attention. The limit moves from 8.5 agents to 16, and the ceiling stays at 15 changes an hour. Anyone who stays at eight agents finishes fewer changes, 7.5 an hour where it was 14.1.

It pays when each change is worth more. The last tip of the thread is to [ask for a bigger version of the task](https://x.com/bcherny/status/2135821804933611812). Where one used to ask for one fixed test, the request becomes to fix all of them and keep them fixed. If the model cannot do it yet, the advice is to try again in a month or two.

If the check of the larger result takes the same few minutes, every minute of attention buys more. If the larger result needs a larger check, attention grows with it and the gain is gone. A big task is therefore only as good as the evidence it brings back.

The end of an unattended run also says little. For scheduled tasks, the documentation says that a [status of "Succeeded"](https://code.claude.com/docs/en/routines) means the session ended without a reported failure. Work that could not be completed appears only in the transcript. A routine needs a check of its result as much as a person's task does.

## Rework

So far every change was good. If some of them come back, each good change costs more visits. Divide the attention per change by the share that is good, and you have the attention per good change.

This assumes that a repair takes the same attention and the same agent time as the first attempt, and that it can fail again. Take 4 minutes of attention and one change in four coming back. A good change costs 4 / 0.75, about 5.3 minutes. Eight steady agents then deliver 10.6 good changes an hour, down from 14.1. If 60% come back, a good change costs 10 minutes. That is as much as before both changes to your attention, if nothing came back then.

<!-- scene: attention -->

Skipping the check therefore makes the attention look small on the day it is measured. The time returns later as an incident, a revert or a second repair. The Claude Code team counts [both sides](https://claude.dev/blog/solving-code-review-at-anthropic/): the time people spend reviewing, "and the time they spend fixing what bad code breaks". Its goal is at most one human in the loop for most pull requests, with no increase in reverts or incidents.

Agents can also keep each other busy. The same team describes one pull request that went through more than fifty rounds of automated review and fixes in one night. About 59% of the code that the reviewer kept flagging had been there since its first pass. The team now asks the author to reconsider the approach after three rounds.

## Evidence from companies

Review time is the check part of attention, so company data on review tests the central term of the model.

Chen and Stratton ([2026](https://fion.ac/jellyfish.pdf)) followed 720,542 workers at 655 firms. At firms that adopted coding agents, pull requests opened per worker rose by 35.7%, and merged ones by 26.0%. Resolved Jira issues rose by 13.7%, an increase that just misses statistical significance. The time from submitting a change to merging it grew by 56.1%.

The authors name code review as the bottleneck. Active review took 58.5% longer, and each pull request drew 38.6% more comments. A review tool alone did not remove it: 79.1% of the firms had one, and most still kept a person in the loop.

Anthropic loosened the approval rule itself, step by step. [Changes to its web, desktop, mobile and command-line code](https://claude.dev/blog/our-prs-doubled-every-45-days/) grew from 13,362 merged in June to 100,788 in October. Reverts per 1,000 changes fell from 4.9 to 1.6. By my arithmetic, their number still rose, from about 65 a month to about 161.

The count of reverts leaves out problems that were repaired with a further change. By early November, about a third of the changes merged with no human review. These figures cover the whole period, so they do not show what the looser rule did by itself.

The rules rest on preparation. The team collected a year of incidents, reverts and regressions, and tested its automatic reviewer and its risk classifier on them. Billing, user data, security and login keep a human approval. Every day, new incidents and reverts are used to adjust the rules. These are a vendor's figures about its own product, without a control group. They also count merged changes, and a merged change is not yet a finished piece of work.

I found no controlled study of how many agents one engineer should run. The public reports are personal. Rémy Duthu of Mergify [stopped at two agents in March 2026](https://mergify.com/blog/how-agents-work-with-parallel-agents) and ran up to a dozen eleven weeks later. For Duthu, the agent count "stopped being the limit". Review was the constraint in March already, and it became tighter.

## Understanding

One cost does not show up in these minutes. A person can approve good evidence for a change without knowing how the system now works. Addy Osmani [puts it this way](https://addyosmani.com/blog/cognitive-parallel-agents/): "What scales is your throughput of supervision, not your throughput of understanding." The debt shows when an incident needs somebody who can explain the design.

The remaining habit in the thread addresses this. Boris asks for [interactive artifacts and videos](https://x.com/bcherny/status/2135821803000156538) that explain a new codebase or a complex system, asks follow-up questions, and often adds them to code reviews.

The [clip in that post](https://x.com/bcherny/status/2135821803000156538) shows how little such a video needs. In 17 seconds, one small schema passes through the nine steps of a program that turns schemas into TypeScript types. Each step has its name, its source file and a few words, and the change it makes is visible in the example. A bar along the bottom shows all nine steps and the current one. A viewer sees the whole system before opening a file.

Watching or making such a clip takes more attention and lowers the hourly count. I would spend it on the changes that alter a design, and leave it out for a dependency update.

The model also leaves out fatigue. Osmani repeats an observation of Simon Willison: with four agents in parallel, one is worn out by 11 a.m. A limit computed from minutes says how many agents fit into an hour. How many such hours a day holds is a separate limit, and it can be the lower one.

## Your own limit

Four numbers from one ordinary day are enough:

1. **Minutes per change.** Note the time spent on each of ten finished changes, with the brief, the approvals, the answers and the switching included. The average is your attention per change.
2. **Minutes alone.** For the same ten changes, add up how long the agent worked without you. The average is your agent time.
3. **Changes that came back.** Count how many of the ten needed another visit after they were called done.
4. **Where the minutes went.** Mark each one as brief, approval, answer, check or switching.

Add the two averages and divide the sum by the average attention, which gives your limit. Compare it with the number of agents you run. Below the limit another agent helps, and near it one or two more still add some output at the price of longer waits. Above it, another agent adds little and mostly waits. Change the largest part of your attention first.

Without such numbers, I would begin with the check that the agent runs on its own work. It can lower both the time for review and the rework.

## Exercises

1. Your agents work 45 minutes alone, and each change takes 9 minutes of you. How many steady agents keep you fully busy, and what is the ceiling per hour?
2. You can either double the agent time to 90 minutes or cut the attention to 6 minutes. You already run six agents. Which one raises the number of changes per hour?
3. A colleague drops the final check and brings the attention from 9 to 5 minutes. Half of the changes now come back, and before none did. Has the colleague gained anything?
4. You run exactly the number of agents from exercise 1, and you notice both idle minutes and waiting agents in the same hour. Explain why.

??? note "Answers"

    1. (45 + 9) / 9 = 6 agents, and 60 / 9 is about 6.7 changes per hour.
    2. Cutting the attention. With 90 minutes of agent time, each change occupies an agent for 99 minutes. Six agents then give 360 / 99, about 3.6 changes per hour, fewer than before. With 6 minutes of attention it is 51 minutes, and they give 360 / 51, about 7.1. Doubling the agent time pays only if each change is worth more.
    3. No. A good change costs 5 / 0.5 = 10 minutes, one more than before.
    4. The agents finish at irregular moments. When several finish together, some wait. When none finishes, you are idle, and that time cannot be used later.

## Citation

> Chiu, Wayne. (Dec 2026). How Many Agents One Engineer Can Run. wayne.is-a.dev. https://wayne.is-a.dev/blog/one-engineer-many-agents/

## References

1. Boris Cherny. [This is how I use Claude Code today](https://x.com/bcherny/status/2135821781680509089), thread on X, December 23, 2026.
2. Dan R. Olsen Jr. and Stephen Bart Wood. [Fan-out: Measuring Human Control of Multiple Robots](https://doi.org/10.1145/985692.985722). CHI 2004.
3. Haque and Armstrong. [A survey of the machine interference problem](https://ideas.repec.org/a/eee/ejores/v179y2007i2p469-482.html). European Journal of Operational Research, 2007.
4. Fiona Chen and James Stratton. [Artificial Intelligence in the Firm: Bottlenecks in Software Production](https://fion.ac/jellyfish.pdf). Working paper, version of December 16, 2026.
5. Addy Osmani, Morgan Westlee Lunt and Qing Wang. [How the Claude Code team does code review](https://claude.dev/blog/solving-code-review-at-anthropic/). claude.dev, October 15, 2026.
6. Mohamed Hegazy. [Our PRs doubled every 45 days. Here's how code review kept up.](https://claude.dev/blog/our-prs-doubled-every-45-days/) claude.dev, December 8, 2026.
7. Anthropic. [Auto mode is now the default in Claude Code](https://claude.com/resources/articles/auto-mode-default-in-claude-code). August 7, 2026.
8. Claude Code documentation. [Projects](https://code.claude.com/docs/en/claude-projects) and [scheduled tasks](https://code.claude.com/docs/en/routines).
9. Addy Osmani. [Your parallel Agent limit](https://addyosmani.com/blog/cognitive-parallel-agents/). April 7, 2026.
10. Rémy Duthu. [How Agents Work With Parallel Agents](https://mergify.com/blog/how-agents-work-with-parallel-agents). Mergify, June 8, 2026.
