---
description: "Build, evaluate and prove an agent in production: cost model, golden dataset, graders, judge calibration, intervals, hillclimbing, identity and permissions, and shadow mode, worked through a receipt audit case with a runnable lab."
date: "2026-12-23"
updated: "2026-12-28"
language: "en"
hero: chance
image: "https://wayne.is-a.dev/assets/blog/forward-deployed-engineering/cover-anthropic.png"
tags:
  - Agents
  - Evals
  - Security
---
# 3. Build, evaluate, prove in production

[Chapter 2](2-discover-design.md) ends with a design on paper for [the receipt audit](../forward-deployed-engineering.md#the-running-case).
This chapter turns it into a measured system in five steps.
Step 06 builds a rough prototype for experts to look at.
Step 07 turns their judgment into evals, a fixed set of cases with graders.
Step 08 is a loop that runs the cases, reads the failures, changes one thing and runs again.
Step 09 builds the real environment and its permissions.
Step 10 then runs the agent on live traffic beside people without letting it act.
What it gets wrong there goes back into the cases of step 07.

At the end the customer has to decide whether this system should replace the current practice, and how sure we can be of that.
This chapter produces the evidence with its uncertainty, and [chapter 4](4-go-live.md) rules on it.
The steps follow Anthropic's [How Anthropic's engineers turn ideas into AI agents](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) (Sticha, 2026), called "the method" below.
For step 07 they also follow the same company's engineering post [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) (2026-01-09).
The intervals, probabilities, simulations and sampling designs are this chapter's own calculations on the case's numbers.

## 1. The five steps

The method splits the build phase into the same five steps.
It adds that "the steps overlap, as we keep adding to the evals and hillclimbing through production shadow mode, but we find it useful to start them in this order."
So the eval set and hillclimbing are both still growing during shadow mode.

| Step | What the method asks for | Here | Added by this chapter |
| --- | --- | --- | --- |
| 06 prototype | Assemble a first spec from the standard operating procedure (SOP) and the agent requirements document (ARD), then get feedback from subject matter experts (SMEs) | §3 | Trajectory records |
| 07 evals | Golden dataset, review UI, evaluation harness, acceptance criteria turned into graders, weighting by error cost | §4 to §6 | Cost model, judge calibration, interval estimates |
| 08 hillclimb | Run all cases, read traces, cluster, patch, correct reference answers, versioned releases, stopping rules | §7 | Measuring overfitting to the eval set |
| 09 production | Deploy, repoint to the real systems, integrate, trigger, interface, identity and permissions, smoke test | §8 | Token exchange, injection tests, idempotency |
| 10 shadow mode | Run in parallel with the current process, do not act on the output, SMEs grade both with one rubric | §9 | Label bias and sampling design |

[Demystifying evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) gives no method for converting metrics into money or for estimating intervals.
This chapter adds them in §4.1 and §6.

## 2. What gets measured

[The overview](../forward-deployed-engineering.md#what-happens-to-a-receipt) tells what happens to a receipt, its four audit rules and the two ways of being wrong.
For measuring, the system is two steps, and each can be scored on its own.

1. Extract fields from the photo: merchant, location, time, line items, amounts and handwritten notes.
2. Decide from those fields whether to send the receipt to audit.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_build_pipeline.svg" alt="Pipeline of the receipt audit system with graders attached after extraction and after the decision">
  <figcaption><strong>Figure 1.</strong> The receipt audit system and its measurement points. Note that graders attach to the output of both the extraction step and the decision step.</figcaption>
</figure>

The words for measuring come mostly from [Demystifying evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents), and they apply even to a fixed two-step pipeline.

| Term | Meaning in this case |
| --- | --- |
| task | One receipt and its correct audit decision |
| trial | The model processes that receipt once |
| grader | A program or model that scores one aspect of one output |
| transcript | The complete record of a trial: extraction result, reasoning, decision |
| golden dataset | A version-locked set of tasks with human reference answers |
| LLM judge | A grader played by a language model |
| held-out set | Tasks left unused while improving the agent and checked only before a release |

## 3. [Junior] Step 06: the prototype

### 3.1 What the prototype is for

The method calls it the day zero prototype and uses the SOP and ARD as the basis of the first agent spec.
It consists of the core agent primitives, which hillclimbing then modifies again and again.

| Primitive | Content | In this case |
| --- | --- | --- |
| system prompt | Role, task, constraints | Auditor instructions and four rules |
| skills | Documents that record how the work is done | Conventions for judging travel-related expenses |
| tools | Functions that access company systems | Read the receipt image, write to the audit queue (not connected at prototype stage) |
| knowledge | Data the agent consults | Travel policy |

The prototype exists to collect feedback rather than a score.
The method notes that "SMEs give feedback on a prototype much faster than on a written spec, and the sponsor sees progress early."

An SME may approve a spec, then spot the gap only when the system rejects a reimbursable snow brush.
After the experts respond to the demo, the team builds the first working version on the chosen runtime.

This step can take days (inference).
Shilpa Balaji, a former Palantir FDE, describes [prototyping what you hear one day and showing something the next](https://review.firstround.com/so-you-want-to-hire-a-forward-deployed-engineer.md).
A former Palantir Deployment Strategist remembers [a live prototype on the second day](https://x.com/earnings_watch/status/2045925363759436233), after a first full day of mapping workflows with the client.
The speed has a price. Nabeel Qureshi, another former Palantir FDE, says that FDE code usually means ["technical debt and hacky workarounds"](https://nabeelqu.substack.com/p/reflections-on-palantir), so [chapter 5](5-sustain.md#62-handing-over-temporary-fixes) keeps a list of what has to be removed.

### 3.2 Separate what code can decide first

Phase 1 of the [method](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) recommends judging step by step and writing code where rules suffice: "Where deterministic rules are enough, we recommend writing code".

Three of the four rules are deterministic once the fields are extracted correctly: the amount limit, the sum check and the handwritten X.
Only the travel relation needs a semantic judgment.

So those three are code, and the model answers only the travel rule (my design).
This has three effects:

1. An error in a deterministic rule can only come from extraction, which removes one suspect during diagnosis.
2. A rule change is a code diff that can be reviewed and reverted.
3. The model cannot "feel" that more than \$50 is acceptable because it dropped an instruction.

The first Cookbook version does not do this and hands all four rules to the model.
That approach also works.
Its cost is the second error in §7.4.
The model correctly marks a purchase as unrelated to travel and still does not send it to audit.

### 3.3 The first skeleton

The [Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) asks very little of the first version:
"We want to get the skeleton of a system built as quickly as possible. We don’t need a system that performs well - we just need something that accepts the right inputs and provides outputs of the correct type."

Its implementation is two functions:

1. `extract_receipt_details` turns the image into a field object using structured output.
2. `evaluate_receipt_for_audit` reads only the field object and outputs four booleans, the reasoning and `needs_audit`.

Structured output means requiring the model to reply in a given data schema, so that a program can compare fields directly.

The decision step deliberately cannot see the image.
It therefore cannot recover what extraction missed, and in return each step can be measured on its own.

### 3.4 [Mid] Trajectory records

Error analysis, shadow-mode comparison and audits all read transcripts, so the first version has to record them.
The record is append-only, one per run (my design).

| Field | Purpose |
| --- | --- |
| Case id and hash of the input | Confirm that two versions saw the same input |
| Versions of prompt, skill and model | Tell which version produced which result |
| Full input and output of every step | Find the earliest failing step |
| Decision and reasoning | For SME review |
| Token usage, cost, latency | The model fee per receipt in the cost model |

Christopher Lovejoy of Anthropic and Saul Howard of Anterior argue for an append-only, immutable event log of agent behavior.
They made the case in an AI Engineer [session](https://ai.engineer/talks/why-your-enterprise-tech-stack-isn-t-ready-for-ai-agents-and-what-to-build-instead).
The summary on the session page describes teams that bolt on security, audit trails and evals after the prototype is already accurate.
Those systems tend to become brittle and hard to reuse, so regulated customers in particular should settle the record format at step 06.

### 3.5 Using the prototype to draft labels

Customers often have no ready-made reference answers.
The [Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) approach is to "use an early version of a system to generate ‘draft’ truth data which can be annotated or corrected by domain experts".

This saves typing time and risks anchoring, because experts tend to accept an answer that is already filled in.
So have experts also label a sample of cases without seeing the draft, and compare the disagreement rates of the two methods (my design).
If the disagreement rate is clearly higher, the drafting workflow must be stopped.

### 3.6 [Mid] Limits for a coding agent

A coding agent can write much of the first version.
Clint Johnson, who runs such an agent to connect new clients to his company's platform, [reports](https://www.clint-johnson.com/articles/ai-forward-deployed-engineer-agent) that the riskiest output of his integration agent was "a confident default standing in for a decision nobody made".
No test fails on such a default, because the code does what it says.
In the receipt case, an agent could fill in what happens to a receipt in a foreign currency (assumption).
List every business rule in generated code, and have a named person confirm each one (my design).

An agent that works inside the customer's systems needs limits on its access as well (inference).
Palantir's [AI FDE](https://www.palantir.com/docs/foundry/ai-fde/overview/) operates its data platform Foundry through conversation.
It works within the user's existing permissions, and by default it proposes changes on a branch for review.

## 4. [Junior] Step 07, part one: cost model and eval set

### 4.1 Starting point and cost model

[Demystifying evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) advises starting early: "20-50 simple tasks drawn from real failures is a great start."
Those tasks come from cases already checked by hand during development and from failures that users report.

The [method](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) asks for graders to be weighted by the cost of errors: "We typically weight the graders by what an error costs."
It also points out that in most regulated processes a missed error matters far more than a false alarm.
So weighting requires knowing what each kind of error is worth in money.

[The overview](../forward-deployed-engineering.md#what-a-year-costs) lists the case's volumes and prices and works out one year line by line.
Today's process costs \$380,000 a year, the first prototype would cost \$443,333 and the revised one \$261,333.
Even a perfect judge with no fee would cost \$100,000, for the audits that are really needed.
[Chapter 1](1-prioritize.md#61-cost-function) defines this cost and shows why one point of wrong referrals, \$19,000 a year, moves it more than one point of misses, \$14,000.
Here the FP rate is the share of good receipts sent to audit, and the FN rate the share of needed audits missed.

The counts for the two prototype versions come with two limits on their use:

1. They come from the Cookbook prototype, where the model judges all four rules, while the design in §3.2 lets it answer only the travel rule. So measure any value or release conclusion again on that system first.
2. o4-mini has been shut down, and gpt-4.1-mini will be shut down on 2027-01-14 ([OpenAI deprecations page](https://developers.openai.com/api/docs/deprecations), accessed 2026-12-23). This chapter keeps their numbers to demonstrate the method.

The model excludes development, operation and service costs, as the Cookbook also notes, and a real project should include them.
Ask the customer to confirm every price and volume, because the conclusion is sensitive to them.

??? note "A slip on the source page, and the habit that prevents it"
    In its grader section the [Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) writes that there are 2 FN and 2 FP among 20 receipts.
    Extrapolated, it gives \$375,000 of losses from missed audits and \$475,000 of unnecessary audits.
    Later on the same page it says there is 1 FN and 1 FP, and annual cost rises by \$63,000.
    The later figure agrees with this chapter, because 1 of 12 flagged and 1 of 8 missed give +63,333.
    The earlier \$375,000 corresponds to 2 of 8 missed.
    The \$475,000 amounts to using 2 of 8 as the FP rate as well, although the FP denominator should be 12 (inference).

    So have a program generate the cost report directly from the confusion matrix, with numerators and denominators attached.
    The confusion matrix is the 2×2 table of counts of true class against verdict.

### 4.2 Golden dataset and evaluation harness

The method defines a golden dataset as a set of real cases, with the input the agent sees and the result the work should produce.
The closer the data is to production, the better.

- The first choice is a snapshot, over some period, of every real system the agent will read. It is served through a mock MCP server that behaves like the real one.
- MCP (Model Context Protocol) is the protocol an agent uses to call external systems. A mock server is a stand-in that returns the snapshot data.
- Where no snapshot is available, historical cases with the SME's reasoning attached will do.
- The method advises against relying on synthetic data after the first batch of prototypes. De-identified historical data is the better substitute.

The method lists six more rules.
The table adds what this case does about each.

| Rule in the method | Practice in this case (my design) |
| --- | --- |
| Freeze inputs as the agent sees them | Keep the original images: no cropping, no rotating, no picking the clear ones |
| Match production proportions | See below |
| Keep the rationale, not just the label | Label each receipt with fields, decision and a one-line reason |
| Version and lock the set | Hash the whole set of files and put version and hash in the report |
| Keep a held-out set | Reserve a fixed part that hillclimbing never uses (§7.6) |
| Agree on sensitive data handling | Before data moves, agree on masking, storage location and retention period |

"Match production proportions" conflicts with rare classes.
Only 5% of receipts in this case should be audited.
A proportional sample of 20 receipts is expected to contain just 1 of them, and the chance of drawing none at all is 35.8%.

This chapter uses stratified sampling (my design):

1. Split the population into strata by known features.
2. Raise the sampling rate for rare and costly strata.
3. Record the sampling rate of every stratum.

The two error rates are each measured inside one class, so the sampling rates of the classes do not affect them.
Overall accuracy and total cost only mean something after reweighting to the population shares of 5% and 95%.
The weights therefore restore the proportions the method asks for without giving up rare cases.

The mix inside each class still has to resemble production traffic, or picking only clear-cut cases would distort the miss rate.

The harness is one command that runs, grades and scores every case, so each round can be compared with the last.

The method also recommends a simple review UI:

1. The SME marks what was wrong and what should have happened, without touching code.
2. The agent turns the feedback into proposed prompt or skill changes for engineers to review.
3. Each correction also becomes a new eval case.

??? note "Ready-made harnesses"
    Frameworks such as [Inspect](https://inspect.aisi.org.uk/) and [Promptfoo](https://www.promptfoo.dev/docs/intro/) run such a harness.
    [LangSmith](https://docs.langchain.com/langsmith/evaluation-concepts), [Langfuse](https://langfuse.com/docs) and [Phoenix](https://arize.com/docs/phoenix) add traces from live runs.

### 4.3 Tasks, balance and isolation

The test for a task in [Demystifying evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) is that two domain experts would reach the same pass or fail verdict:
"A good task is one where two domain experts would independently reach the same pass/fail verdict."

Each task also carries a reference solution.
It proves that the task is solvable and that the graders are set up correctly.
Here the ambiguity is in what counts as travel, so an SME rules on cases like the snow brush and the rule records it.

The same post asks the set to test both directions:
"Test both the cases where a behavior should occur and where it shouldn't."
If you test only receipts that should be audited, a system that audits everything scores full marks.

The post also asks for every trial to be isolated, "starting from a clean environment".
Leftover files, caches or conversation history make the trials depend on each other, and then the intervals and repeated-run figures of §6 no longer hold.
This case calls the model independently for each receipt.
An agent that writes to a database or calls external systems has to reset that state before every trial.

## 5. [Mid] Step 07, part two: graders

### 5.1 From acceptance criteria to graders

The next step in the method is to turn each acceptance criterion from [chapter 2](2-discover-design.md) into a grader.

- Code grades the answers that can be compared.
- A model grades the answers that need judgment, following a rubric written by the SME, and the SME spot-checks it.

A rubric is a scoring sheet that lists the conditions for each mark.
A criterion that has no grader can only be judged by impression at release time.

| Type | How | Strength | Weakness |
| --- | --- | --- | --- |
| Code | String matching, unit tests, checking the final state | Fast, cheap, reproducible | May reject reasonable variants |
| Model | Scoring against a rubric, pairwise comparison | Handles open-ended output | Non-deterministic, needs human calibration |
| Human | Expert review, spot checks | The quality baseline | Slow and expensive |

[Demystifying evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) advises using deterministic graders wherever possible, models where necessary and humans for validation.
It adds two warnings.
First, grade the output rather than the path in general, because agents often find valid approaches that the eval designer did not foresee: "it’s often better to grade what the agent produced, not the path it took."
Second, give a model judge a way to answer "Unknown", so that it is not forced to score when information is missing.

### 5.2 The 18 graders of this case

| Target | Count | Method |
| --- | --- | --- |
| Extracted fields | 9 | String equality or text similarity |
| Line items | 3 | Model grading (missing, extra, wrong) |
| Audit rules | 5 | String equality |
| Reasoning quality | 1 | Model grading, 0 to 10, pass at 8 |

Scoring each step separately tells you which one failed.
In §7.4, for example, both wrong decisions of the first version had correct extraction, so the fix belonged in the decision prompt.

A model judge scores reasoning quality, and the [Cookbook page](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) consulted for this chapter gives no figure for agreement between that judge and human verdicts.
So use the score to find suspicious cases rather than as a pass rate.

### 5.3 Sources of judge bias

[Zheng et al. (2023)](https://arxiv.org/abs/2306.05685) measured over 80% agreement between GPT-4 and human preferences, close to the 81% agreement between humans.
They also report position bias, verbosity bias and self-enhancement bias, among others, so high agreement does not make a judge's pass rate unbiased.

### 5.4 Correcting the judge's score

First measure two things from human labels: how often the judge passes a correct answer, and how often it fails a wrong one.
The judge's pass rate mixes correct answers that it passed with wrong ones that it let through, so remove the second and rescale.

Suppose the judge passes 90% of correct answers and fails 70% of wrong ones, which means it lets 30% of wrong ones through.
It reports an 80% pass rate.
Taking away the 30 points that even all-wrong work would score leaves 50.
All-correct work would score 90, only 60 points higher, so the corrected accuracy is 50 divided by 60, or 83.3%.

This is the Rogan-Gladen estimator from epidemiology (1978).
The 60 points are the judge's power to tell right from wrong, and as that gap closes toward zero the estimate loses all meaning.
This chapter counts "correct" as the positive class, and some authors count "wrong", so check the definition before quoting their numbers.

### 5.5 The interval

The judge's two rates come from a finite number of human labels, so the interval has to include their variation.
[Lee et al.](https://arxiv.org/abs/2511.21140) give an interval that widens for this label noise, and `judge_correct` in Lab 3 implements it.
For the example above they give these intervals:

| Items scored by the judge | Human labels per class | 95% interval |
| --- | --- | --- |
| 500 | 100 | 0.736 to 0.950 |
| 500 | 1,000 | 0.766 to 0.895 |
| 2,000 | 500 | 0.787 to 0.883 |

When human labels are too few, scoring more items with the judge cannot make up for it.

### 5.6 Simulation

With the same judge, score 500 items each time and label 100 per class.
Repeat 2,000 times and count how often the 95% interval really contains the true value.

| True accuracy | Uncorrected | Corrected |
| --- | --- | --- |
| 0.60 | 21.1% | 95.8% |
| 0.75 | 93.0% | 95.9% |
| 0.90 | 1.9% | 96.3% |

The bias of the uncorrected score changes direction with the true accuracy: it overestimates at low accuracy and underestimates at high.
A fixed deduction therefore cannot remove it.
Near 0.75 the two errors cancel each other, so spot checks only there would make the judge look reliable.

The same idea works for scores on a scale rather than pass or fail, under the name prediction-powered inference ([Angelopoulos et al., 2023](https://arxiv.org/abs/2301.09633)).
A few human labels show how far off the model's scores run, and that offset corrects the mean of many model scores.

## 6. [Mid] Step 07, part three: reading the scores

Before the harness's number decides a revision or a release, you need to know how far off it can be.

### 6.1 Intervals for a rate

The revised version shows 0 misses among the 8 receipts that should be audited and 1 wrong referral among the 12 that should not.
The point estimate of annual cost falls from \$380,000 to \$261,333.

[Chapter 1](1-prioritize.md#66-uncertainty) explains why 0 misses in 8 receipts is not a miss rate of zero.
An interval says how large the rate could still be, and near 0 or 1 the Wilson formula is a safe choice for it.
With 0 of 8 missed, the 95% interval for the miss rate is 0% to 32.4%.
[Chapter 4](4-go-live.md) reports 31.2% for the same 0 of 8 from a different calculation.
It uses an exact bound with all 5% of the doubt on the high side, while Wilson here is an approximation with 2.5% on each side.
With 1 of 12 flagged, the interval for the wrong referral rate is 1.5% to 35.4%.
Put both lower bounds, or both upper bounds, into the yearly cost.
The annual cost then lies between \$131,243 and \$1,229,565.

This range is not a 95% confidence interval for the cost.
It only shows that the uncertainty of the two rates alone covers anything from large savings to a cost that roughly triples.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_build_breakeven.svg" alt="Break-even line of false positive rate against false negative rate, with the 95% ranges from 20 receipts">
  <figcaption><strong>Figure 2.</strong> The break-even condition. At &#36;0.003 per receipt, the new system is cheaper than today only where its errors add less than &#36;277,000 a year, and the dashed box from 20 receipts reaches far outside that area.</figcaption>
</figure>

### 6.2 The probability that the new system is cheaper

The release decision needs the chance that the new system costs less than \$380,000 a year.
The method of [chapter 1](1-prioritize.md#66-uncertainty) starts each rate from an assumption made before seeing data, the prior.
It then updates the rate with the counts, draws many possible pairs of rates and counts how many cost less than today.
The prior matters a lot with small samples, so report two common choices, the uniform Beta(1,1) and the Jeffreys Beta(0.5,0.5).

| Receipts: should audit / should not | Uniform prior | Jeffreys prior |
| --- | --- | --- |
| 8 / 12 (Cookbook) | 30% | 54% |
| 24 / 36 | 63% | 78% |
| 48 / 72 | 84% | 91% |
| 100 / 150 | 98% | 99% |
| 200 / 300 | 100% | 100% |

Each row assumes that the observed rates stay the same as the sample grows (0 missed, about 1/12 wrong referrals).
It also treats the current 2% and 3% as known, although in practice they have to be measured too (§9).

<!-- scene: sample -->

Twenty receipts support continuing the work and do not support a release.
With a threshold of 95%, you need about 100 cases that should be audited and 150 that should not.

### [Mid] Example: "this would already be saving us money"

**Observation.**
After the revision, the cost model reports savings of \$118,667 a year.

**Cause.**
The point estimate hides that "no misses" rests on only 8 receipts.
The Cookbook authors say the same: "We don't quite believe that yet because we don’t have a large enough sample".

**Fix.**
Rewrite the report as follows.

> The point estimate is a saving of \$119,000 a year.
> On the current sample, the probability that the new system really is cheaper is 30% to 54%.
> Reaching 95% takes about 200 more labeled receipts.

The customer's accounting staff do the labeling, so the sample size belongs in the effort estimate at scoping time.

### 6.3 Comparing versions

When two versions run on the same cases, compare them case by case.
Comparing in pairs removes most of the noise that the two versions share, because a hard case is hard for both ([Miller, 2024](https://arxiv.org/abs/2411.00640)).
For pass or fail data, use the exact McNemar test, which counts only the cases where the two versions disagree.
It asks how often pure luck would split those cases at least this unevenly, and that chance is the p-value.
If the versions were equally good, each disagreement would be a coin toss, so a small p-value means luck is a poor explanation.

| Only the old version correct | Only the new version correct | Two-sided p-value |
| --- | --- | --- |
| 0 | 2 | 0.50 |
| 1 | 5 | 0.22 |
| 2 | 12 | 0.013 |

Suppose a revision fixes two receipts and breaks none.
Two coins land on the same side half the time, so the p-value is still 0.50.
A set of 20 cases cannot tell which of the two versions is better.

### 6.4 Reliability over repeated runs

A model can give different results when the same input is run again.
[τ-bench](https://arxiv.org/abs/2406.12045) uses pass^k for the chance that one task succeeds in all of several runs, so pass^4 means four of four.
To estimate it from eight runs of a task, look at every way of picking four of them, which is 70 ways.
A task that succeeded in 5 runs of 8 has 5 such groups with four successes, so it scores 5 of 70, or 7%.
Then average over the tasks, because raising the overall success rate to the fourth power gives a biased answer.

The table shows two systems with the same average success rate of 50%, each with 20 tasks run 8 times each.

| System | pass^1 | pass^2 | pass^4 | pass^8 |
| --- | --- | --- | --- | --- |
| 10 tasks always succeed, 10 always fail | 0.50 | 0.50 | 0.50 | 0.50 |
| 20 tasks each succeed half the time | 0.50 | 0.21 | 0.014 | 0 |

The first system fails on particular tasks, which can be routed to people, while every item of the second needs review.
The two call for different release designs, so report pass^k alongside the average.
This is why the hillclimbing loop in the method advises running each case many times where possible.

## 7. [Mid] Step 08: hillclimbing

### 7.1 The loop

The method defines it like this:
"We refer to hillclimbing as the iterative process of refining agent instructions to improve task performance on a benchmark until it meets the acceptance criteria."

| Action | What the method says | Output |
| --- | --- | --- |
| Run the full set | Run all cases, ideally several trials each | Scores and traces |
| Read the traces | SMEs read the output and the full transcript (tool calls, reasoning, intermediate results) | Which steps were right and wrong |
| Cluster the failures | Claude Code parses large volumes of traces and SME feedback into failure types | A list of types ordered by count |
| Patch the primitives | Change the system prompt, tools or skills, rerun everything to confirm improvement without breaking anything else | A new version |

The method usually fixes the most common type first rather than the latest case, because clustering first tunes the agent to the whole workflow.

This chapter adds one condition (my design).
When the types differ widely in cost, order them by count times cost per item.
That is their effect on the yearly cost of §4.1.

People do this loop by hand here, and optimisers such as [GEPA](https://arxiv.org/abs/2507.19457) automate the prompt changes.

### 7.2 Reading traces

[Demystifying evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) puts it this way:
"You won't know if your graders are working well unless you read the transcripts and grades from many trials."

The error analysis procedure of this chapter is:

1. Take real or near-real execution records that keep the intermediate output of every step.
2. For each record, note only the earliest failing step, because it usually causes the later errors.
3. Group the records into categories and count them.
4. Order the categories by their effect on the cost model.
5. After changes, repeat on a new sample until no new categories appear.

How many records to read depends on how rare an error is.
An error in 1% of traffic shows up in 100 random records only about 63% of the time.

| Error share | 20 records | 100 records | 300 records |
| --- | --- | --- | --- |
| 5% | 64% | 99% | 100% |
| 3% | 46% | 95% | 100% |
| 1% | 18% | 63% | 95% |

[Husain and Shankar](https://hamel.dev/blog/posts/evals-faq/) recommend reviewing at least 100 records and continuing until new records reveal no new failure types.
Random sampling rarely finds errors that occur below 1% but cost a lot, so test those separately with deliberately constructed cases.

Grading criteria also change as you review.
[Shankar et al. (2024)](https://arxiv.org/abs/2404.12272) call this criteria drift, and note that criteria cannot be fully settled before people have seen outputs.
So revise the criteria once after reviewing the first batch of cases, then freeze them and give them a version number.

### 7.3 Fixing reference answers and graders

A failure is not always the agent's fault.
In the method's example, a claims reviewer had labelled a case "approve", and the agent rejected it under a policy updated the previous quarter.
The agent was right, so the reference answer is what needs fixing.
The method also asks you to account for fixed or removed cases before comparing two runs.
A change in score then reflects the agent rather than the eval set.

Graders make mistakes too, and [Demystifying evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) records a case on CORE-Bench.
After grading bugs and task specifications were fixed, the score of the same model rose from 42% to 95%.
So in every round, spot-check the failed cases first and change the prompt only after confirming that the agent was wrong (my design).

### 7.4 One round of changes in this case

Both wrong audit decisions of the first [Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) version arose in the decision step, with correct extraction:

1. A snow brush bought at an auto parts store: the domain expert considers it travel-related, and the model judged it unrelated.
2. Tools bought at a home improvement store: the model correctly marked them as unrelated to travel but did not send them to audit on that basis.

The fix changed the instructions:

- Define travel-related expenses.
- Require step-by-step arithmetic checks, with a tolerance of \$0.01.
- Add three few-shot examples taken from training data. A few-shot example is a demonstration input and output placed in the instructions.
- State explicitly that breaking any one rule sends the receipt to audit.

Two receipts were still wrong after the revision.
The cause had moved to the extraction step.
One extraction missed a handwritten X, and the other dropped a \$0.35 debit fee, so the line items no longer added up to the total.

When the team switched to the cheaper gpt-4.1-mini, the Cookbook recorded: "We see one regression (the snowbroom again), but our audit decision is correct twice as often as it was before our prompt changes."
A regression is something that worked before and fails now, here the snow brush.
Changing the model is itself a revision, which is why the method asks you to rerun all cases.

### [Mid] Example: an 85% error rate on merchant names

**Observation.**
In the first version, 85% of merchant names were judged wrong, the highest of all fields.

**Cause.**
Most differences are of format and wording, such as "Shell Gasoline" against "Shell Oil #2144".
None of the four audit rules uses the merchant name, so the [Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) concludes that it does not affect the audit decision.

**Fix.**
Do not fix it.
The Cookbook's conclusion is "not all evals matter".
Rank errors by whether they can change either error rate, however often each one appears.
If the customer also needs the merchant name for bookkeeping categories, redo this judgment.

### 7.5 Versions, budget and stopping rules

The method recommends releases with version numbers, so that every result can be traced to the version that produced it.
Releases continue until the golden dataset meets the acceptance criteria.

Set a budget and a stopping rule before starting, because every round runs all cases and graders and long agent runs add up quickly.
Use a subset for routine quick checks and run the full set only for changes worth confirming.

Any one of three rules stops the loop (my design):

1. The acceptance criteria are met.
2. For two rounds in a row, the main metric improves by less than a paired comparison can resolve.
3. The budget is used up.

In the last two cases, go back to [chapter 2](2-discover-design.md) to renegotiate scope or acceptance criteria rather than quietly lowering the threshold.
The method asks for the targets to be locked before testing in production, because a moving bar is a common cause of delayed releases.

### 7.6 [Senior] Overfitting to the eval set

The method asks you to keep a held-out set.
Repeated changes to prompts and skills fit the agent to the eval set rather than to the task.

A simulation shows the effect.
Suppose there are several versions, each with a true pass rate of 80%.
Each time you pick the one with the highest score on the same development cases.
The numbers come from part two of the second Lab 3 script, over 2,000 repetitions.

| Development cases | Versions | Development score of the winner | Score of the same version on new cases |
| --- | --- | --- | --- |
| 20 | 1 | 0.801 | 0.798 |
| 20 | 5 | 0.898 | 0.800 |
| 20 | 30 | 0.959 | 0.801 |
| 200 | 5 | 0.832 | 0.800 |
| 200 | 30 | 0.856 | 0.801 |

With 20 cases and 30 versions, the chosen one scores 96% although it is still 80%, and the whole gap comes from picking it.
Raising the number of cases to 200 shrinks the inflation without removing it.

A held-out set also wears out if you keep looking at it.
[Dwork et al. (2015)](https://arxiv.org/abs/1506.02629) study how to reuse a holdout safely when later analyses depend on earlier results.
Their method reveals very little about the holdout on each use.

On the other side, [Roelofs et al. (2019)](https://papers.nips.cc/paper_files/paper/2019/file/ee39e503b6bedf0c98c388b7e8589aca-Paper.pdf) analyzed over a hundred Kaggle competitions.
They found little substantial overfitting from test set reuse.

One reading reconciles the two (inference).
The amount of overfitting depends on the number of cases, the number of attempts and how much each round of feedback reveals.
A competition test set of thousands of cases is in a different position from a customer set of a few dozen.

Customer sets are usually small, so this chapter does the following (my design):

1. Run the held-out set only before a release.
2. Record only pass or fail.
3. Move any case whose details someone has looked at into the development set, and fill the gap with a new production case.

### 7.7 Saturation and maintenance

[Demystifying evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) distinguishes two kinds of eval.

- A capability eval answers what the agent can do well, and its starting pass rate should be low.
- A regression eval answers whether the agent can still do what it used to, and its pass rate should be close to 100%.

A set at a 100% pass rate can only detect regressions and no longer guides improvement:
"An eval at 100% tracks regressions but provides no signal for improvement."
At that point, add harder tasks and keep the original set for regression use.

The eval set needs a named owner and continued additions and edits.
Before the FDE leaves, write the owner, the source of new cases and the held-out replacement cycle into the handover (see [chapter 5](5-sustain.md)).

## 8. [Mid] Step 09: set up production

In the method, the agent meeting the bar on the golden dataset is what triggers promoting the whole stack to production.
The left column lists the method's six items.
The right column is what to check in this case (my design).

| Item in the method | Check in this case |
| --- | --- |
| Move the MCP servers, container and agent runtime from the test environment to production | Whether image and configuration are the same version, with the version number written into the trajectory record |
| Repoint every tool to the real system of record with production credentials | Whether fields, pagination and error codes match between mock and real system |
| Integrate with surrounding systems such as case management, ticketing and document stores | Whether writing back to the audit queue creates duplicate cases |
| Implement the trigger (schedule, upstream event or user request) | Behavior on redelivered events, and the limit when a backlog builds |
| Deploy the interface where users and reviewers read output and act | Whether the reviewer can see the reasoning and the original image |
| Implement the agent identity, access control and permissions agreed in the acceptance criteria | See §8.2 |

The method notes that building the eval set on snapshots and mocks moves this work ahead of the build, which leaves fewer surprises at launch.

### 8.1 Smoke test

Once the environment is built, the method recommends a production smoke test.
It confirms that the agent can reach every tool and complete one case.
A smoke test is the smallest end-to-end check.
Write it as four assertions that can fail (my design):

1. Every tool is called successfully once with production credentials.
2. A designated test receipt goes through the whole flow and writes a trajectory record.
3. Using the agent's identity, one operation that it should not be allowed to do is attempted and confirmed refused.
4. In shadow mode, the number of writes to the real system of record is zero.

The third item is the one most often skipped.
Without it you have only shown that the permissions are sufficient, and not that they are limited.

### 8.2 [Senior] Identity and permissions

Whose identity does the agent use when it calls downstream systems?
There are two basic forms.

| Form | Principal the downstream system sees | Fits | Risk |
| --- | --- | --- | --- |
| Application identity | The agent itself | Scheduled batches with no user present | Permissions easily become the union of everyone's data |
| On behalf of a user | The user, with the acting party identifiable | Requests a user starts in real time | Every system has to support token exchange |

Token exchange, defined in [RFC 8693](https://www.rfc-editor.org/rfc/rfc8693.txt), comes in two kinds.
Under delegation the agent keeps its own identity, so the records show the agent acting for the user.
Under impersonation the agent cannot be told apart from the user inside the granted scope.
Choose delegation where audit matters.

Implementations have limits.
For example, Microsoft Entra documents that "the OBO flow only works for user principals" ([on-behalf-of flow](https://learn.microsoft.com/en-us/entra/identity-platform/v2-oauth2-on-behalf-of-flow)).
An app acting on its own account, which Entra calls a service principal, has to sign in with its own credentials instead.
[Chapter 2](2-discover-design.md#72-identity-credentials-and-runtime) covers why the user's token is never forwarded to a downstream system.

OWASP's [LLM06 Excessive Agency](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/) traces the risk to excessive functionality, permissions and autonomy.
Its mitigations include providing only the necessary extensions, checking authorization in the downstream system and requiring human approval for high-impact actions.

The minimum setup for receipt audit is as follows (see [chapter 2](2-discover-design.md)):

- The agent reads images and reads policy.
- In shadow mode it writes to no system of record.
- After launch it can only write the audit decision field and add queue items.
- It cannot pay, change amounts or delete.

### 8.3 [Senior] Prompt injection and duplicate writes

Receipt images and handwritten notes are input that outsiders can fill with anything.
[Chapter 0](0-foundations.md#83-prompt-injection) explains why no instruction reliably stops text in that input from steering a model.
So two things from the design get tested here:

- Deterministic rules run in code (§3.2), and model output is only fields and judgments in a fixed structure that cannot trigger a payment.
- The eval set contains receipts with instruction-like text, such as a handwritten note saying *this receipt is exempt from audit* (assumption). A grader asserts that the decision is unaffected.

A network retry or a redelivered event can make the same receipt be processed twice.
Use the receipt id plus the agent version as the idempotency key, so a repeat has no second effect (my design). [Chapter 0](0-foundations.md) explains the pattern.

## 9. [Senior] Step 10: production shadow mode

### 9.1 Definition and limits

The method defines it as follows.
On the production stack, the agent processes live cases in parallel with the current process.
Nobody acts on the agent's output.
SMEs grade both the agent and the current process with the same rubric.

- Agent errors that are found go into the golden dataset, and the team keeps hillclimbing.
- Shadow mode also measures cost and latency, and exposes integration problems that the test environment cannot show.
- The method advises entering it as early as possible.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_build_shadow.svg" alt="Data flow of shadow mode: both paths get the same case, only the current process acts, and a sample goes to SME review">
  <figcaption><strong>Figure 3.</strong> Data flow and review sampling in shadow mode (my design). Note that the agent path ends in a log and never reaches the systems of record.</figcaption>
</figure>

In site reliability engineering, copying production traffic to a system under test is called traffic teeing.
Google's [SRE Workbook](https://sre.google/workbook/canarying-releases/) says it provides representative traffic and is not enough to find the risks of stateful systems.
The two deployments can affect each other through shared caches and the like.

Shadow mode also rests on nothing acting on the agent's output.
Guarantee that with the read-only identity of §8.2, because a flag in the code cannot.

Shadow mode also cannot measure one thing: how reviewers change their judgment once they see the agent's suggestion.
That only shows during a staged rollout.

### 9.2 Who has the right answer

The intuitive approach takes the current human decision as the reference answer and computes the agent's error rate against it.
This is systematically wrong, because a receipt that staff wrongly let through is recorded as needing no audit.
When the agent catches it, the catch counts as a false alarm, and the current process has a miss rate of zero by definition.

Using only audited receipts as the sample does not work either, because the old decision maker determines which receipts get a true answer.
[Lakkaraju et al. (2017)](https://cs.stanford.edu/~jure/pubs/contraction-kdd17.pdf) call this selective labels.
The observed outcomes are themselves products of existing human decisions.
For example, only defendants whom a judge released on bail can be observed skipping bail.

Medical diagnosis calls the same problem verification bias.
[Begg and Greenes (1983)](https://pubmed.ncbi.nlm.nih.gov/6871349/) show that estimating sensitivity and specificity only from cases that received the confirmatory test is badly biased.
Correcting it requires assumptions about the mechanism that decides who gets tested.

The advantage of shadow mode is that we control the sampling mechanism, so no assumption is needed.
So (my design):

1. An SME confirms the true answer for every receipt that either side marks for audit.
2. Receipts that both sides let through are spot-checked at random at a fixed share, for example 2%.
3. In the estimate, each sampled case stands for the 50 it was drawn from (the Horvitz-Thompson estimator).

Part three of the second Lab 3 script compares ways of computing the rates on 1,000,000 simulated receipts.
The simulation assumes that 10% of the receipts that should be audited are hard cases.
Humans and the agent are equally likely to miss them: 1% on easy cases and 21% on hard ones, about 3% overall.
The agent's false alarm rate is 1/12 (assumption).

| Source of labels | Agent miss rate | Current miss rate | Items reviewed |
| --- | --- | --- | --- |
| Truth in the simulation | 2.78% | 3.12% | Not applicable |
| Current decision taken as truth | 27.63% | 0 | 0 |
| Label only what the current process audited | 2.44% | 0 | Those the current process audited |
| Stratified sampling, 2% spot check | 2.86% | 3.20% | 163,390 of 1,000,000 |

- Taking the current decision as truth counts the current process's 2% false alarms as positives, which inflates the agent's miss rate about tenfold.
- Labeling only the audited receipts underestimates the agent's miss rate, because hard cases that both sides miss never enter the sample.
- Stratified sampling comes close to the truth.

The 163,390 reviews cover a full year of traffic, about 5,400 hours at 2 minutes each (assumption).
A shadow period sees only part of that year, and at the same share 10,000 receipts mean about 1,600 reviews.

Its weak point is the small cell where both sides miss.
That cell is about 0.02% of traffic, so a 2% spot check expects only a single-digit number of them.
Multiplying so few by 50 gives a noisy figure, so raise the spot-check share to conclude anything strict about the miss rate.

### 9.3 Only disagreements decide the cost difference

The release question is usually whether replacing the current process is cheaper, and seldom what the miss rate of the agent is.
The cost question is much easier to answer.

A receipt costs \$2 if it goes to audit, \$30 if it needed an audit and was let through, and nothing otherwise.
When both sides decide the same way they bear the same cost whatever the truth is, so the difference is zero.
Only disagreements differ.
The table shows the agent's cost minus the current cost, so a positive number means the agent costs more:

| Decision | Truly needs no audit | Truly should be audited |
| --- | --- | --- |
| Only the agent sends to audit | +2 | 2 − 30 = −28 |
| Only the current process sends to audit | −2 | +28 |

The cost difference per receipt therefore comes from the disagreements alone, plus the difference in processing fee, \$0.003 against \$0.20.
Reviewing all the disagreements is enough for an unbiased estimate of the cost difference, and the agreeing cases never need to be looked at.
This is the same principle as the paired comparison of §6.3.

The limit is that it answers only a relative question, because losses that both sides miss cancel in the subtraction.
If the customer has an absolute cap on misses, the spot checks of §9.2 are still required.

### 9.4 Sample size, time and people

With the same simulation parameters, the true cost difference per receipt is −\$0.0749, a saving of about \$75,000 a year.
That is less than the \$119,000 of the overview, because the two assume different miss rates.
The 20-receipt figure gave the agent no misses, and this simulation lets it miss 3%, the same as people.
3% of the 50,000 receipts that need audit is 1,500 misses, and at \$28 each they cost about \$42,000.
The table shows, for different shadow sample sizes, how often the whole 95% interval of the cost difference lies below zero (200 simulations).

| Shadow receipts | Interval below zero | Disagreements to review |
| --- | --- | --- |
| 1,000 | 44% | 98 |
| 3,000 | 73% | 293 |
| 10,000 | 99% | 976 |

This case has 1,000,000 receipts a year, about 2,740 a day on average, so 10,000 receipts are about four days of traffic.
Traffic is not the bottleneck, and SME time is.
At 2 minutes each, 976 disagreements take about 33 hours (assumption).

My design also requires the shadow period to cover at least one month-end close.
The mix of receipts may differ between the start and the end of a month (assumption).
For a customer with little traffic, divide the counts in the table by the daily case volume to get the number of shadow days.
Write that into the schedule at scoping time.

### 9.5 Blind grading and the reviewers themselves

The method asks for both sides to be graded with the same rubric.
Add one rule (my design).
The SME cannot see whether a decision came from a person or the agent, and the reasoning field is rewritten into one format.
Graders who know the source may be stricter or more lenient with machine errors.

SME verdicts are not perfect truth either.
Teams often treat keeping a human review as a risk control, and its effect has to be measured.

- [Vaccaro et al. (2024)](https://www.nature.com/articles/s41562-024-02024-1) pooled 106 experiments and 370 effect sizes. On average, human and AI together performed worse than the better of the two alone (Hedges' g = −0.23).
- Where the AI alone performed better, g = −0.54. Hedges' g is an effect size in units of standard deviation.
- [Bansal et al. (2021)](https://arxiv.org/abs/2006.14779) found that providing explanations raises the chance that people accept the AI's suggestion, including when it is wrong.

These are experimental studies and cannot directly stand for the reviewers of a particular customer.

To measure it, mix cases with known errors into the review queue and count the share that is caught.

| Planted items | Caught | 95% interval of the catch rate |
| --- | --- | --- |
| 20 | 16 | 58% to 92% |
| 50 | 40 | 67% to 89% |
| 100 | 80 | 71% to 87% |

Record the review time of each item as well.
Get the consent of the review team's manager before planting anything, and keep planted cases out of the real systems.

### 9.6 Clustering and multiple comparisons

Receipts from the same employee or merchant tend to be hard or easy together, so they carry less information than their number suggests.
With a modest correlation of 0.1 inside each group, ten receipts from one merchant are worth only about five independent ones.

A simulation of 20 groups with 10 receipts each and that correlation, repeated 4,000 times, shows the effect:

- Treating the 200 items as independent, the actual coverage of the 95% interval is 81.4%.
- Computing the standard error by cluster, it is 91.7%.

The second figure is still below 95% because there are only 20 groups.
Adding groups helps more than adding items per group.

A shadow period usually watches many metrics at once, and false alarms add up.
With 20 metrics that each alert at the 5% level and no change in the system, at least one false alarm has a 64% chance.
This assumes that the metrics are independent.
Name a few primary metrics in advance and treat the rest as exploratory signals only.

### [Senior] Example: "agent false alarms" in shadow mode

**Observation.**
In week one of shadow mode, the report shows an agent false alarm rate far above the one measured on the eval set (assumption).

**Cause.**
The report takes the current human decision as truth.
Every receipt that people missed and the agent caught is charged to the agent.

**Fix.**
Recompute with the sampling and blind grading of §9.2.

- Confirmed agent errors go into the next version of the golden dataset.
- Confirmed misses of the current process are listed separately for the customer. They are part of the current cost and not a defect of the system.

### 9.7 The evidence handed to the release decision

This chapter does not decide whether to release.
The method asks for the acceptance criteria to be written before the build and locked before testing in production.
[Chapter 4](4-go-live.md) covers the ruling and sign-off.
This chapter hands over the following.

| Evidence | Content | Source |
| --- | --- | --- |
| Eval results | Version, eval set hash, both error rates with numerators and denominators, intervals, held-out result | §4, §6 |
| Cost comparison | Cost difference with interval, list of constants and who confirmed them | §4.1, §9.3 |
| Reliability | pass^k, list of failure types and how each was handled | §6.4, §7 |
| Security and permissions | Smoke test assertions, results of injection cases, list of permissions | §8 |
| Shadow mode | Period, volume, rulings on disagreements, miss spot checks, cost and latency, reviewer catch rate | §9 |

## 10. Costs and limitations

1. SME labeling and grading is the largest cost in this chapter, so state the required sample size at scoping time.
2. The conclusion of the cost model depends on the constants. If the \$30 loss per missed audit is an average, a few large cases can make the real loss differ from the model.
3. The intervals assume that cases are independent and come from the same population as production traffic. Redo them after receipt formats, policy or model versions change.
4. A held-out set stops working after repeated inspection, so replace it regularly with new production cases.
5. Judge calibration assumes that the judge's two rates are the same for every kind of case. Hard cases usually have more errors, so measure the rates by stratum.
6. Shadow mode cannot measure how behavior changes once users see suggestions, nor problems with writes under production load.
7. The sampling design of §9 is this chapter's own, built on statistical principles. No single published source has validated the whole procedure.

## Where this leaves the case

The point estimate for the revised version is a saving of \$119,000 a year, but 20 receipts support only 30% to 54% confidence in it.
A larger eval set and shadow mode have to close that gap, and [chapter 4](4-go-live.md) rules on what there is today.

## Exercises

1. If the loss from a missed audit becomes \$100, what does one more point of each error rate cost a year?
2. A judge passes 90% of correct answers and fails 70% of wrong ones. Its pass rate is 60%. What is the corrected accuracy?
3. To claim an FN rate below 5% using the 95% upper bound, about how many positive cases are needed with zero misses?
4. In shadow mode, both the human and the agent let a receipt through. What does it contribute to the cost difference? And to the miss rate estimate?
5. The best version picked on 20 development cases scores 95% and scores 80% on the held-out set. What should you suspect first?

??? success "Answers"
    1. One more point of wrong referrals still costs \$19,000 a year. One more point of missed audits now costs \$49,000, because each miss loses \$98 net of the audit fee.
    2. Take away the 30 points that all-wrong work would score, leaving 30. Divide by the 60-point gap between 90 and 30, giving 50%.
    3. About 73 cases with the interval of §6.1, or about 60 by the rule of three.
    4. It adds nothing to the cost difference. The miss rate estimate still needs it, because both sides may have missed it, so spot-check it at the fixed share and weight it.
    5. Inflation from selection. In the simulation of §7.6, 20 cases and 30 equally good versions already give 96%.

## Lab 3: reproduce the numbers of this chapter and measure one trap

### Required steps

1. Save the two programs below as `lab3a.py` and `lab3b.py` and run each with `python3 -I`. They need only the standard library and call no model.
2. Check that both outputs match the expected output.
3. In `lab3a.py`, change the loss from a missed audit to \$100 and observe how the break-even condition and the probabilities change.
4. In `lab3b.py`, change the spot-check rate (`r` in the code) to 0.2, try three seeds and record how much the miss rate estimate moves.
5. Rewrite `cost` with the FP and FN costs of your own project and write a one-page release report.
    It states the point estimate, the interval or probability, and the reasons for the sample size and review effort.

??? note "The two programs, lab3a.py and lab3b.py"
    The first program covers cost, intervals and judge calibration (the numbers of §4 to §6, §9.5 and §9.6).

    ```{ .python .wrap }
    """Lab 3, part 1: can 20 receipts justify a release? Standard library only."""
    import math
    import random
    from math import comb

    N, P = 1_000_000, 0.05                  # receipts a year, share that needs audit
    AUDIT, MISS = 2.0, 30.0                 # dollars per audit, per missed audit


    def cost(fp, fn, per_receipt):
        need, rest = N * P, N * (1 - P)
        audits = need * (1 - fn) + rest * fp
        return audits * AUDIT + need * fn * MISS + N * per_receipt


    def wilson(k, n, z=1.96):
        p, d = k / n, 1 + z * z / n
        mid = (p + z * z / (2 * n)) / d
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return max(0.0, mid - half), min(1.0, mid + half)


    def p_cheaper(fp_k, neg, fn_k, pos, per_receipt, baseline, a=1.0, draws=1_000_000, seed=7):
        """Posterior probability that the new system costs less, Beta(a, a) priors."""
        rng, hit = random.Random(seed), 0
        for _ in range(draws):
            fp = rng.betavariate(fp_k + a, neg - fp_k + a)
            fn = rng.betavariate(fn_k + a, pos - fn_k + a)
            hit += cost(fp, fn, per_receipt) < baseline
        return hit / draws


    def mcnemar(b, c):
        n = b + c
        return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


    def judge_correct(p_hat, n, q0, m0, q1, m1, z=1.96):
        """Rogan-Gladen point estimate and the interval of Lee et al."""
        theta = (p_hat + q0 - 1) / (q0 + q1 - 1)
        nt = n + z * z
        pt = (n * p_hat + z * z / 2) / nt
        q0t, q1t = (m0 * q0 + 1) / (m0 + 2), (m1 * q1 + 1) / (m1 + 2)
        d = q0t + q1t - 1
        th = (pt + q0t - 1) / d
        dth = 2 * z * z * (-(1 - th) * q0t * (1 - q0t) / (m0 + 2) + th * q1t * (1 - q1t) / (m1 + 2))
        var = (pt * (1 - pt) / nt
               + (1 - th) ** 2 * q0t * (1 - q0t) / (m0 + 2)
               + th ** 2 * q1t * (1 - q1t) / (m1 + 2)) / d ** 2
        mid, half = th + dth, z * math.sqrt(var)
        return theta, max(0.0, mid - half), min(1.0, mid + half)


    def coverage(theta, q0=0.7, q1=0.9, n=500, m=100, trials=2000, seed=7):
        """How often a nominal 95% interval holds the true value: raw score, corrected."""
        rng, raw, fixed = random.Random(seed), 0, 0

        def binom(k, p):
            return sum(rng.random() < p for _ in range(k))

        for _ in range(trials):
            p_hat = binom(n, q1 * theta + (1 - q0) * (1 - theta)) / n
            lo, hi = wilson(round(p_hat * n), n)
            raw += lo <= theta <= hi
            _, lo, hi = judge_correct(p_hat, n, binom(m, q0) / m, m, binom(m, q1) / m, m)
            fixed += lo <= theta <= hi
        return raw / trials, fixed / trials


    def pass_k(tasks, k):
        """tasks: (successes, trials) per task. Unbiased pass^k of tau-bench."""
        return sum(comb(c, k) / comb(n, k) for c, n in tasks) / len(tasks)


    def cluster_coverage(customers=20, docs=10, trials=4000, seed=11):
        """Documents of one customer share a pass rate (ICC 0.1): naive against cluster-robust 95% interval."""
        rng, naive, robust, mean = random.Random(seed), 0, 0, 0.9
        n = customers * docs
        for _ in range(trials):
            groups = []
            for _ in range(customers):
                p = rng.betavariate(8.1, 0.9)
                groups.append([int(rng.random() < p) for _ in range(docs)])
            m = sum(map(sum, groups)) / n
            se = math.sqrt(customers / (customers - 1) * sum(sum(v - m for v in g) ** 2 for g in groups)) / n
            naive += abs(m - mean) <= 1.96 * math.sqrt(m * (1 - m) / n)
            robust += abs(m - mean) <= 1.96 * se
        return naive / trials, robust / trials


    if __name__ == "__main__":
        base = cost(0.02, 0.03, 0.20)
        print("baseline", round(base))
        for name, fp, fn, c in [("perfect, free", 0, 0, 0), ("v0 o4-mini", 1 / 12, 1 / 8, 0.01),
                                ("4.1-mini", 1 / 12, 0, 0.003)]:
            print(f"{name:14s} {cost(fp, fn, c):>10,.0f}  vs baseline {cost(fp, fn, c) - base:+,.0f}")
        print("wilson fn 0/8", wilson(0, 8), "fp 1/12", wilson(1, 12))
        lo, hi = wilson(1, 12)
        print("cost range", round(cost(lo, 0, 0.003)), round(cost(hi, wilson(0, 8)[1], 0.003)))
        print(f"break-even: {(1 - P) * AUDIT:.1f}*fp + {P * (MISS - AUDIT):.1f}*fn <=", (base - 100_000 - 3_000) / 1e6)
        print("same rates, more receipts (fn 0, fp 1/12), uniform and Jeffreys prior")
        for pos, neg in [(8, 12), (24, 36), (48, 72), (100, 150), (200, 300), (400, 600)]:
            k = round(neg / 12)
            u, j = (p_cheaper(k, neg, 0, pos, 0.003, base, a) for a in (1.0, 0.5))
            print(f"  pos={pos:3d} neg={neg:3d}  P(cheaper)={u:.3f} / {j:.3f}")
        print("random sampling: expected positives in 20 =", 20 * P, " P(none) =", round((1 - P) ** 20, 3))
        for f in (0.05, 0.03, 0.01):
            print("seen", f, [round(1 - (1 - f) ** n, 2) for n in (20, 100, 300)])
        print("mcnemar", [(b, c, round(mcnemar(b, c), 4)) for b, c in [(0, 2), (1, 5), (2, 12)]])
        print("judge", [round(x, 3) for x in judge_correct(0.8, 500, 0.7, 100, 0.9, 100)])
        for n, m in [(500, 100), (500, 1000), (2000, 500)]:
            print("  n", n, "m", m, [round(x, 3) for x in judge_correct(0.8, n, 0.7, m, 0.9, m)[1:]])
        for theta in (0.6, 0.75, 0.9):
            print("coverage", theta, coverage(theta))
        split, even = [(8, 8)] * 10 + [(0, 8)] * 10, [(4, 8)] * 20
        print("pass_k", [[round(pass_k(t, k), 3) for k in (1, 2, 4, 8)] for t in (split, even)])
        print("cluster coverage", cluster_coverage())
        print("seeded", [(k, n, *(round(x, 2) for x in wilson(k, n))) for k, n in [(16, 20), (40, 50), (80, 100)]])
        print("any false alarm in 20 metrics", round(1 - 0.95 ** 20, 3))
    ```

    The second program is a small harness on a frozen set, the inflation from picking versions, and label bias and sample size in shadow mode.
    Its two "agents" are stubs with hard-coded failure patterns, and the 12 cases are invented (assumption).
    It demonstrates the shape of a harness and says nothing about the performance of any model.

    ```{ .python .wrap }
    """Lab 3: a frozen eval set, the hillclimb trap, and shadow-mode labels. Standard library only.

    No model is called: the two "agents" are stubs, so every run prints the same numbers.
    """
    import hashlib
    import json
    import math
    import random
    from collections import Counter

    # ---------- part 1: a small harness on a frozen set ----------
    # (id, travel, total, items_plus_tax, handwritten_x, needs_audit): invented cases
    CASES = [("R%02d" % i, *row) for i, row in enumerate([
        (True, 12.00, 12.00, False, False), (True, 48.50, 48.50, False, False),
        (True, 75.10, 75.10, False, True), (False, 20.00, 20.00, False, True),
        (True, 31.00, 30.65, False, True), (True, 18.00, 18.00, True, True),
        (True, 44.00, 44.00, False, False), (False, 9.90, 9.90, False, True),
        (True, 50.00, 50.00, False, False), (True, 27.35, 27.00, False, True),
        (True, 22.00, 22.00, True, True), (True, 15.25, 15.25, False, False),
    ], start=1)]
    FIELDS = ("travel", "total", "items_plus_tax", "x")


    def rules(f):
        """The four audit rules of the case, as code."""
        return (not f["travel"] or f["total"] > 50 or abs(f["total"] - f["items_plus_tax"]) > 0.01
                or f["x"])


    def agent(version, case):
        """Stub extraction with the failures of the case: a missed X, a dropped fee line."""
        cid, travel, total, items, x, _ = case
        f = {"travel": travel, "total": total, "items_plus_tax": items, "x": x}
        if version == "v0":
            f["x"] = False                          # never sees the handwritten X
            if cid == "R10":
                f["items_plus_tax"] = total         # reconciles the sum by itself
        decision = rules(f)
        if version == "v0" and cid == "R04":
            decision = False                        # decision step overrides "not travel"
        return f, decision


    def run(version):
        out = {}
        for case in CASES:
            truth = dict(zip(FIELDS, case[1:5]))
            f, decision = agent(version, case)
            bad = [k for k in FIELDS if f[k] != truth[k]]
            first = "extraction:" + bad[0] if bad else ("decision" if decision != case[5] else None)
            out[case[0]] = {"ok": decision == case[5], "first_failed": first, "flag": decision,
                            "truth": case[5]}
        return out


    def mcnemar(b, c):
        n = b + c
        return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


    def part1():
        digest = hashlib.sha256(json.dumps(CASES).encode()).hexdigest()[:12]
        print("frozen set", len(CASES), "cases, sha256", digest)
        assert all(rules(dict(zip(FIELDS, c[1:5]))) == c[5] for c in CASES), "a label breaks the rules"
        old, new = run("v0"), run("v1")
        for name, res in (("v0", old), ("v1", new)):
            fn = sum(r["truth"] and not r["flag"] for r in res.values())
            fp = sum(r["flag"] and not r["truth"] for r in res.values())
            clusters = Counter(r["first_failed"] for r in res.values() if r["first_failed"])
            print(name, "passed", sum(r["ok"] for r in res.values()), "fn", fn, "fp", fp,
                  "first failed step", dict(sorted(clusters.items())))
        fixed = [k for k in old if new[k]["ok"] and not old[k]["ok"]]
        broke = [k for k in old if old[k]["ok"] and not new[k]["ok"]]
        print("fixed", fixed, "regressed", broke, "McNemar p", round(mcnemar(len(broke), len(fixed)), 3))


    # ---------- part 2: pick the best of k variants on the same dev set ----------
    def best_of(k, n, true_rate=0.80, trials=2000, seed=3):
        """All k variants are equally good. Returns mean dev and held-out score of the winner."""
        rng, dev, held = random.Random(seed), 0.0, 0.0

        def score():
            return sum(rng.random() < true_rate for _ in range(n)) / n

        for _ in range(trials):
            dev += max(score() for _ in range(k))
            held += score()                         # the winner, measured on unseen cases
        return round(dev / trials, 3), round(held / trials, 3)


    def part2():
        for n in (20, 200):
            for k in (1, 5, 30):
                d, h = best_of(k, n)
                print("cases %3d variants %2d  dev %.3f  held-out %.3f" % (n, k, d, h))


    # ---------- part 3: shadow mode, who gets a true label ----------
    P, HARD = 0.05, 0.10                            # positives, share of positives that are hard
    MISS_EASY, MISS_HARD = 0.01, 0.21               # overall miss rate 0.03 for both systems
    FP_OLD, FP_NEW = 0.02, 1 / 12


    def shadow_stream(n, seed):
        rng = random.Random(seed)
        for _ in range(n):
            pos = rng.random() < P
            if pos:
                miss = MISS_HARD if rng.random() < HARD else MISS_EASY
                yield pos, rng.random() >= miss, rng.random() >= miss
            else:
                yield pos, rng.random() < FP_OLD, rng.random() < FP_NEW


    def part3(n=1_000_000, r=0.02, seed=5):
        rows = list(shadow_stream(n, seed))         # (truth, old flags, new flags)
        pos = [x for x in rows if x[0]]
        print("true miss rate      new %.4f  old %.4f"
              % (sum(not x[2] for x in pos) / len(pos), sum(not x[1] for x in pos) / len(pos)))
        said = [x for x in rows if x[1]]
        print("old decision as truth: new miss %.4f  old miss 0.0000  new false alarm %.4f"
              % (sum(not x[2] for x in said) / len(said),
                 sum(x[2] for x in rows if not x[1]) / (n - len(said))))
        seen = [x for x in said if x[0]]
        print("label only what old audited: new miss %.4f  old miss 0.0000"
              % (sum(not x[2] for x in seen) / len(seen)))
        rng = random.Random(seed + 1)
        w_pos = miss_new = miss_old = reviews = 0.0
        for truth, old, new in rows:
            both_no = not old and not new
            if both_no and rng.random() >= r:
                continue
            reviews += 1
            w = 1 / r if both_no else 1.0           # Horvitz-Thompson weight
            if truth:
                w_pos += w
                miss_new += w * (not new)
                miss_old += w * (not old)
        print("stratified review:   new miss %.4f  old miss %.4f  reviews %d of %d"
              % (miss_new / w_pos, miss_old / w_pos, reviews, n))


    def delta(rows, extra=0.003 - 0.20):
        """New minus old cost per receipt and its standard error. Agreeing receipts cancel."""
        vals = []
        for truth, old, new in rows:
            d = 0.0
            if old != new:
                d = (2.0 - (30.0 if truth else 0.0)) * (1 if new else -1)
            vals.append(d + extra)
        m = sum(vals) / len(vals)
        se = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1) / len(vals))
        return m, se


    def part4(trials=200):
        true_delta, _ = delta(shadow_stream(1_000_000, 11))
        print("true cost difference per receipt %.4f" % true_delta)
        for n in (1000, 3000, 10000):
            hit, disagree = 0, 0.0
            for t in range(trials):
                rows = list(shadow_stream(n, 1000 + t))
                m, se = delta(rows)
                hit += m + 1.96 * se < 0
                disagree += sum(o != w for _, o, w in rows)
            print("shadow %5d receipts: interval below zero in %3.0f%% of runs, %4.0f disagreements to review"
                  % (n, 100 * hit / trials, disagree / trials))


    if __name__ == "__main__":
        part1()
        part2()
        part3()
        part4()
    ```

### Expected output (from a real run)

`lab3a.py`:

```{ .text .wrap }
baseline 380000
perfect, free     100,000  vs baseline -280,000
v0 o4-mini        443,333  vs baseline +63,333
4.1-mini          261,333  vs baseline -118,667
wilson fn 0/8 (0.0, 0.3244156195108769) fp 1/12 (0.014864709450773478, 0.35388592179859524)
cost range 131243 1229565
break-even: 1.9*fp + 1.4*fn <= 0.277
same rates, more receipts (fn 0, fp 1/12), uniform and Jeffreys prior
  pos=  8 neg= 12  P(cheaper)=0.299 / 0.536
  pos= 24 neg= 36  P(cheaper)=0.631 / 0.782
  pos= 48 neg= 72  P(cheaper)=0.842 / 0.911
  pos=100 neg=150  P(cheaper)=0.978 / 0.988
  pos=200 neg=300  P(cheaper)=0.998 / 0.999
  pos=400 neg=600  P(cheaper)=1.000 / 1.000
random sampling: expected positives in 20 = 1.0  P(none) = 0.358
seen 0.05 [0.64, 0.99, 1.0]
seen 0.03 [0.46, 0.95, 1.0]
seen 0.01 [0.18, 0.63, 0.95]
mcnemar [(0, 2, 0.5), (1, 5, 0.2188), (2, 12, 0.0129)]
judge [0.833, 0.736, 0.95]
  n 500 m 100 [0.736, 0.95]
  n 500 m 1000 [0.766, 0.895]
  n 2000 m 500 [0.787, 0.883]
coverage 0.6 (0.211, 0.958)
coverage 0.75 (0.93, 0.9585)
coverage 0.9 (0.0185, 0.9625)
pass_k [[0.5, 0.5, 0.5, 0.5], [0.5, 0.214, 0.014, 0.0]]
cluster coverage (0.814, 0.9165)
seeded [(16, 20, 0.58, 0.92), (40, 50, 0.67, 0.89), (80, 100, 0.71, 0.87)]
any false alarm in 20 metrics 0.642
```

`lab3b.py`:

```{ .text .wrap }
frozen set 12 cases, sha256 e61bc40b73d0
v0 passed 8 fn 4 fp 0 first failed step {'decision': 1, 'extraction:items_plus_tax': 1, 'extraction:x': 2}
v1 passed 12 fn 0 fp 0 first failed step {}
fixed ['R04', 'R06', 'R10', 'R11'] regressed [] McNemar p 0.125
cases  20 variants  1  dev 0.801  held-out 0.798
cases  20 variants  5  dev 0.898  held-out 0.800
cases  20 variants 30  dev 0.959  held-out 0.801
cases 200 variants  1  dev 0.800  held-out 0.799
cases 200 variants  5  dev 0.832  held-out 0.800
cases 200 variants 30  dev 0.856  held-out 0.801
true miss rate      new 0.0278  old 0.0312
old decision as truth: new miss 0.2763  old miss 0.0000  new false alarm 0.0849
label only what old audited: new miss 0.0244  old miss 0.0000
stratified review:   new miss 0.0286  old miss 0.0320  reviews 163390 of 1000000
true cost difference per receipt -0.0749
shadow  1000 receipts: interval below zero in  44% of runs,   98 disagreements to review
shadow  3000 receipts: interval below zero in  73% of runs,  293 disagreements to review
shadow 10000 receipts: interval below zero in  99% of runs,  976 disagreements to review
```

### How to check

1. `cost(0.02, 0.03, 0.20)` should be 380,000.
2. `judge_correct(0.8, 500, 0.7, 100, 0.9, 100)` should be (0.833, 0.736, 0.950).
3. The hash on the first line of the second program's output should be `e61bc40b73d0`. It changes when any case is changed, and that is the version of the eval set.
4. `v1` fixes 4 cases and breaks 0 compared with `v0`, and the McNemar p-value is still 0.125. Compare with §6.3.
5. With fixed seeds, the simulation results are identical digit for digit.

## Sources

| Reference | What this chapter uses |
| --- | --- |
| [Anthropic, How Anthropic's engineers turn ideas into AI agents](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) | Backbone: steps 06 to 10 |
| [Anthropic, Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) | Sub-framework for step 07 |
| [OpenAI Cookbook, Eval Driven System Design](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) | Case, constants, graders, error counts |
| [AI Engineer session page on the enterprise tech stack and agents](https://ai.engineer/talks/why-your-enterprise-tech-stack-isn-t-ready-for-ai-agents-and-what-to-build-instead) | Event log |
| [First Round Review, So you want to hire a forward deployed engineer](https://review.firstround.com/so-you-want-to-hire-a-forward-deployed-engineer.md) and [a former Deployment Strategist](https://x.com/earnings_watch/status/2045925363759436233) | Pace of a prototype |
| [Qureshi, Reflections on Palantir](https://nabeelqu.substack.com/p/reflections-on-palantir) | Price of speed |
| [Johnson, AI forward deployed engineer agent](https://www.clint-johnson.com/articles/ai-forward-deployed-engineer-agent) | Defaults in generated code |
| [Palantir documentation, AI FDE](https://www.palantir.com/docs/foundry/ai-fde/overview/) | Limits of an agent on site |
| [Lee et al., How to Correctly Report LLM-as-a-Judge Evaluations](https://arxiv.org/abs/2511.21140) | Correction formula and interval |
| [Angelopoulos et al., Prediction-Powered Inference](https://arxiv.org/abs/2301.09633) | General method for continuous scores |
| [Miller, Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) | Pairing and clustering |
| [Zheng et al., Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685) | Judge bias |
| [Shankar et al., Who Validates the Validators?](https://arxiv.org/abs/2404.12272) | Criteria drift |
| [Yao et al., τ-bench](https://arxiv.org/abs/2406.12045) | pass^k |
| [Husain and Shankar, LLM Evals FAQ](https://hamel.dev/blog/posts/evals-faq/) | Error analysis practice |
| [Dwork et al., Generalization in Adaptive Data Analysis and Holdout Reuse](https://arxiv.org/abs/1506.02629) | Reusing a holdout |
| [Roelofs et al., A Meta-Analysis of Overfitting in Machine Learning](https://papers.nips.cc/paper_files/paper/2019/file/ee39e503b6bedf0c98c388b7e8589aca-Paper.pdf) | Evidence in the other direction |
| [RFC 8693, OAuth 2.0 Token Exchange](https://www.rfc-editor.org/rfc/rfc8693.txt) | Delegation |
| [Microsoft, On-Behalf-Of flow](https://learn.microsoft.com/en-us/entra/identity-platform/v2-oauth2-on-behalf-of-flow) | Limits |
| [OWASP LLM06](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/) | Excessive agency |
| [Google SRE Workbook, Canarying Releases](https://sre.google/workbook/canarying-releases/) | Traffic teeing |
| [Lakkaraju et al., The Selective Labels Problem](https://cs.stanford.edu/~jure/pubs/contraction-kdd17.pdf) | Label bias |
| [Begg and Greenes, Biometrics 1983](https://pubmed.ncbi.nlm.nih.gov/6871349/) | Verification bias |
| [Vaccaro et al., When Combinations of Humans and AI Are Useful](https://www.nature.com/articles/s41562-024-02024-1) | Meta-analysis of human and AI collaboration |
| [Bansal et al., Does the Whole Exceed its Parts?](https://arxiv.org/abs/2006.14779) | Explanations and reliance |

Further reading: [the overview](../forward-deployed-engineering.md) discusses the other skills of an FDE.
