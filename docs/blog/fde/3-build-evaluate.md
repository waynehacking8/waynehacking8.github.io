---
description: "Build, evaluate and prove an agent in production: cost model, golden dataset, graders, judge calibration, intervals, hillclimbing, identity and permissions, and shadow mode, worked through a receipt audit case with a runnable lab."
date: "2026-12-23"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/forward-deployed-engineering/cover-anthropic.png"
tags:
  - Agents
  - Evals
  - Security
---
# 3. Build, evaluate, prove in production

[Chapter 2](2-discover-design.md) delivers a design: the standard operating procedure, the agent requirements document (ARD), the architecture and the acceptance criteria.
This chapter turns that design into a runnable agent, measures it and changes it until it meets the criteria.
It then runs the agent in production next to the current process.

At the end of the chapter the customer has to answer one question.
Is it worth replacing the current practice with this system, and how sure can we be of that judgment?
The inputs are the four documents above.
The output is a body of evidence that [chapter 4](4-go-live.md) can rule on.

Three markers label claims that go beyond the cited sources:

- The label (my design) marks a design of this chapter that no single published source has validated.
- The label (inference) marks a reading worked backwards from the numbers in a source.
- The label (assumption) marks a condition added to complete the case.

## 0. Where this chapter sits

The [overview page](../forward-deployed-engineering.md) holds the map of the whole book.
This chapter covers steps 06 to 10.

| Level | What you can do after reading | Sections |
| --- | --- | --- |
| Junior | Build a first prototype, set up a cost model, write decidable tasks | §3, §4 |
| Mid | Design and calibrate graders, read uncertainty, run hillclimbing, set up production | §5 to §8 |
| Senior | Prevent overfitting to the eval set, design identity and permissions, design shadow-mode sampling and release evidence | §7.6, §8.2, §9 |

??? info "How to read this chapter"
    The backbone comes from Anthropic's FDE team, [How Anthropic's engineers turn ideas into AI agents](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) (Abby Sticha, 2026-12-07).
    It is one vendor's practice for building agents and is not an industry standard.

    The sub-framework for step 07 is the same company's engineering post [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) (2026-01-09).
    The first article names it as the reference for step 07.

    The case comes from the OpenAI Cookbook, [Eval Driven System Design](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) (published 2025-06-02).
    The Cookbook describes it as a hypothetical business situation.

    The intervals, probabilities, simulations and sampling designs are calculations of this chapter on top of those numbers.
    None of the three sources contains them.

## 1. The main framework

### 1.1 Steps 06 to 10

The article splits the build phase into five steps.

!!! quote "Anthropic, Phase 3"
    "A team building agents typically runs the build in five steps: Build a prototype of the agent; Create the evals that define what good looks like; Hillclimb the agent against those evals; Set up production; and Run the agent in production shadow mode alongside the team that does the work today. In practice, the steps overlap, as we keep adding to the evals and hillclimbing through production shadow mode, but we find it useful to start them in this order."

The original sets out the five steps as a list, merged into one paragraph here.
Keep the condition in the second sentence in mind while reading this chapter.
The five steps start in order, and they do not finish in order.
The eval set still grows during shadow mode, and hillclimbing still continues.

| Step | What the article asks for | Here | Added by this chapter |
| --- | --- | --- | --- |
| 06 prototype | Assemble a first spec from the SOP and ARD (system prompt, skills, tools, knowledge) and get SME feedback | §3 | Trajectory records |
| 07 evals | Golden dataset, review UI, evaluation harness, acceptance criteria turned into graders, weighting by error cost | §4 to §6 | Cost model, judge calibration, interval estimates |
| 08 hillclimb | Run all cases, read traces, cluster, patch, correct reference answers, versioned releases, stopping rules | §7 | Measuring overfitting to the eval set |
| 09 production | Deploy, repoint to the real systems, integrate, trigger, interface, identity and permissions, smoke test | §8 | Authorization specifications, prompt injection, idempotency |
| 10 shadow mode | Run in parallel with the current process, do not act on the output, SMEs grade both with one rubric | §9 | Label bias and sampling design |

In the table, SOP means standard operating procedure and SME means subject matter expert.

### 1.2 The sub-framework for step 07

| Term | Definition (adapted from [Demystifying evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)) | In this case |
| --- | --- | --- |
| task | One test with a defined input and success criteria | One receipt and its correct audit decision |
| trial | One attempt at a task | The model processes that receipt once |
| grader | Logic that scores one aspect | 18 graders |
| transcript | The complete record of a trial | Extraction result, reasoning, decision |
| outcome | The final state of the environment when the trial ends | Whether the receipt entered the audit queue |
| evaluation suite | A set of tasks that measures a specific capability | 20 receipts |

The case is a fixed two-step pipeline and not an autonomous agent.
These terms and steps still apply.

| Step in that post | Content | Here |
| --- | --- | --- |
| Step 0 and 1 | Start early, draw from manual tests and user-reported failures | §4.1 |
| Step 2, 3 and 4 | Unambiguous tasks, balanced set, isolated execution environment | §4.3 |
| Step 5 | Design graders | §5 |
| Step 6 | Review transcripts | §7.2 |
| Step 7 and 8 | Watch for saturation, maintain over the long term | §7.7 |

That post gives no method for converting metrics into money or for estimating intervals.
This chapter adds them in §4.1 and §6.

## 2. The case: auditing expense receipts

Employees upload photos of receipts, and accounting staff judge one by one whether each needs an audit.
The system has two model steps:

1. Extract fields from the photo: merchant, location, time, line items, amounts and handwritten notes.
2. Decide from those fields whether to send the receipt to audit.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_fde_ch07_pipeline.png" width="2000" height="1048" alt="Pipeline of the receipt audit system with graders attached after extraction and after the decision" class="pb-diagram" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> The receipt audit system and its measurement points. Note that graders attach to the output of both the extraction step and the decision step.</figcaption>
</figure>

The [Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) has four audit rules, and breaking any one of them sends the receipt to audit.

1. "Expenses must be travel-related".
2. "Expenses must not exceed $50".
3. "All math should be correct; the line items plus tax should equal the total".
4. "There must not be an 'X' in the handwritten notes".

The original decision-level eval uses 20 receipts: 8 that should be audited and 12 that should not.

| Term | Meaning in this case |
| --- | --- |
| false positive (FP) | A receipt that needs no audit is sent to audit |
| false negative (FN) | A receipt that should be audited is let through |
| grader | A program or model that scores one output |
| golden dataset | A version-locked set of cases with human reference answers |
| LLM judge | A grader played by a language model |
| held-out set | Cases left unused during hillclimbing and checked only before a release |

## 3. [Junior] Step 06: the prototype

### 3.1 What the prototype is for

The article calls it the day zero prototype and uses the SOP and ARD as the basis of the first agent spec.
It consists of the core agent primitives, which hillclimbing then modifies again and again.

| Primitive | Content | In this case |
| --- | --- | --- |
| system prompt | Role, task, constraints | Auditor instructions and four rules |
| skills | Documents that record how the work is done | Conventions for judging travel-related expenses |
| tools | Functions that access company systems | Read the receipt image, write to the audit queue (not connected at prototype stage) |
| knowledge | Data the agent consults | Travel policy |

The prototype exists to collect feedback and not to collect a score.
The [article](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) notes that "SMEs give feedback on a prototype much faster than on a written spec, and the sponsor sees progress early."

An SME reads a spec and says it looks fine.
Only on seeing the system judge a snow brush as unrelated to travel does the SME point out that the company does reimburse it.
After the experts respond to the demo, the team builds the first working version on the chosen runtime.

### 3.2 Separate what code can decide first

Phase 1 of the [article](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) recommends judging step by step and writing code where rules suffice: "Where deterministic rules are enough, we recommend writing code".

Three of the four rules are deterministic once the fields are extracted correctly: the amount limit, the sum check and the handwritten X.
Only the travel relation needs a semantic judgment.

My design writes those three as code and lets the model answer only the travel rule (my design).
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
The price is that information missed upstream cannot be recovered downstream.
The benefit is that each step can be measured on its own.

### 3.4 [Mid] Trajectory records

If the first version does not record transcripts, later work has no material.
This covers error analysis, shadow-mode comparison and audit checks.
My design writes one append-only record per run (my design).

| Field | Purpose |
| --- | --- |
| Case id and hash of the input | Confirm that two versions saw the same input |
| Versions of prompt, skill and model | Tell which version produced which result |
| Full input and output of every step | Find the earliest failing step |
| Decision and reasoning | For SME review |
| Token usage, cost, latency | The $c$ in the cost model |

Christopher Lovejoy of Anthropic and Saul Howard of Anterior argue for an append-only, immutable event log of agent behavior.
They made the case in an AI Engineer [session](https://ai.engineer/talks/why-your-enterprise-tech-stack-isn-t-ready-for-ai-agents-and-what-to-build-instead).
The summary on the session page describes teams that bolt on security, audit trails and evals after the prototype is already accurate.
Their systems tend to become brittle and hard to reuse.
Regulated customers in particular should settle the record format at step 06.

### 3.5 Using the prototype to draft labels

Customers often have no ready-made reference answers.
The [Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) approach is to "use an early version of a system to generate ‘draft’ truth data which can be annotated or corrected by domain experts".

This saves typing time.
The risk is anchoring: experts tend to accept an answer that is already filled in.
My design has experts label a sample of cases independently, without seeing the draft, and compares the disagreement rates of the two methods (my design).
If the disagreement rate is clearly higher, the drafting workflow must be stopped.

## 4. [Junior] Step 07, part one: cost model and eval set

### 4.1 Starting point and cost model

[Demystifying evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) advises starting early: "20-50 simple tasks drawn from real failures is a great start."
The tasks come from items already checked by hand during development and from failures that users report.

The [article](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) asks for graders to be weighted by the cost of errors: "We typically weight the graders by what an error costs."
It also points out that in most regulated processes a missed error matters far more than a false alarm.

Weighting requires knowing what each kind of error is worth in money.
The [Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) gives these constants:

| Constant | Value |
| --- | --- |
| Receipts per year | 1,000,000 |
| Share that should be audited | 5% |
| Cost of auditing one receipt | \$2 |
| Average loss from one missed audit | \$30 |
| FP rate of the current manual process | 2% |
| FN rate of the current manual process | 3% |
| Processing cost per receipt, current process | \$0.20 |

Let $f_p$ be the FP rate, $f_n$ the FN rate and $c$ the processing cost per receipt.
The total annual cost has three terms:

$$C=\underbrace{2\,[\,50{,}000(1-f_n)+950{,}000f_p\,]}_{\text{audit cost}}+\underbrace{30\cdot50{,}000f_n}_{\text{loss from missed audits}}+\underbrace{10^6c}_{\text{processing cost}}$$

Simplified, this is

$$C=100{,}000+1{,}900{,}000\,f_p+1{,}400{,}000\,f_n+10^6c$$

The two coefficients show the relative importance of the metrics:

- Each extra percentage point of FP rate adds \$19,000 a year.
- Each extra percentage point of FN rate adds \$14,000 a year.

Per receipt, a missed audit costs \$28 more than a correct audit.
That extra \$28 is 14 times the \$2 cost of a wrong referral (the full \$30 is 15 times).
There are 19 times as many receipts that need no audit as receipts that do, so in total FP has the larger effect.
Looking only at the cost of a single error leads to the opposite conclusion.

| Option | FP rate | FN rate | Cost per receipt | Annual cost | Against today |
| --- | --- | --- | --- | --- | --- |
| Perfect judgment, no processing fee | 0 | 0 | 0 | 100,000 | −280,000 |
| Current manual process | 2% | 3% | 0.20 | 380,000 | 0 |
| First version (o4-mini) | 1/12 | 1/8 | 0.01 | 443,333 | +63,333 |
| Revised (gpt-4.1-mini) | 1/12 | 0 | 0.003 | 261,333 | −118,667 |

All amounts are in US dollars.
The counts for the two prototype versions come with two limits on their use:

1. They come from the Cookbook prototype, where the model judges all four rules. The design in §3.2 lets the model answer only the travel rule. The counts do not carry over to the designed system, so measure any value or release conclusion again on that system first.
2. o4-mini has been shut down, and gpt-4.1-mini will be shut down on 2027-01-14 ([OpenAI deprecations page](https://developers.openai.com/api/docs/deprecations), accessed 2026-12-23). This chapter keeps their numbers to demonstrate the method.

The model excludes development, operation and service costs, as the Cookbook also notes.
A real project should include them.
Ask the customer to confirm every constant, because the conclusion is sensitive to them.

### [Mid] Example: two sets of numbers on one page

**Observation.**
In its grader section the [Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) writes that there are 2 FN and 2 FP among 20 receipts.
Extrapolated, it gives \$375,000 of losses from missed audits and \$475,000 of unnecessary audits.
Later on the same page it says there is 1 FN and 1 FP, and annual cost rises by \$63,000.

**Cause.**
The later figure agrees with the formula above: substituting $f_p=1/12$ and $f_n=1/8$ gives +63,333.
The earlier \$375,000 corresponds to $f_n=2/8$.
The \$475,000 amounts to using $2/8$ as the FP rate, although the FP denominator should be 12 (inference).

**Fix.**
Have a program generate the cost report directly from the confusion matrix, with numerators and denominators attached.
The confusion matrix is the 2×2 table of counts of true class against verdict.
Once a hand-copied amount drifts from the data, the reader cannot tell which set is correct.

### 4.2 Golden dataset and evaluation harness

The [article](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) defines a golden dataset as a set of real cases, with the input the agent sees and the result the work should produce.
The closer the data is to production, the better.

- The first choice is a snapshot, over some period, of every real system the agent will read. It is served through a mock MCP server that behaves like the real one.
- MCP (Model Context Protocol) is the protocol an agent uses to call external systems. A mock server is a stand-in that returns the snapshot data.
- Where no snapshot is available, historical cases with the SME's reasoning attached will do.
- The article advises against relying on synthetic data after the first batch of prototypes. De-identified historical data is the better substitute.

The article lists six more rules.
The table adds what this case does about each.

| Rule in the article | Practice in this case (my design) |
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

$f_p$ and $f_n$ are conditional rates within each class, so the class sampling rates do not affect them.
Overall accuracy and total cost only mean something after reweighting to the population shares of 5% and 95%.
The weights therefore restore the proportions the article asks for without giving up rare cases.

The composition inside each class still has to resemble production traffic.
Picking only clear-cut receipts that should be audited would also distort $f_n$.

The harness is one command.
It runs every case through the agent, grades it and reports scores, so that each round of feedback can be compared with the previous one.

The article also recommends a simple review UI:

1. The SME marks what was wrong and what should have happened, without touching code.
2. The agent turns the feedback into proposed prompt or skill changes for engineers to review.
3. Each correction also becomes a new eval case.

### 4.3 Tasks, balance and isolation

The test for a task in [Demystifying evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) is that two domain experts would reach the same pass or fail verdict:
"A good task is one where two domain experts would independently reach the same pass/fail verdict."

Each task also carries a reference solution.
It proves that the task is solvable and that the graders are set up correctly.
The travel relation is a source of ambiguity in this case.
An SME has to rule whether a snow brush is a travel expense, and the ruling goes into the rule.

The same post asks the set to test both directions:
"Test both the cases where a behavior should occur and where it shouldn't."
If you only test receipts that should be audited, a system that sends everything to audit scores full marks.

The post also asks for every trial to be isolated, "starting from a clean environment".
Leftover files, caches or conversation history correlate the trials, and then the intervals and pass^k of §6 no longer hold.
This case calls the model independently for each receipt.
An agent that writes to a database or calls external systems has to reset that state before every trial.

## 5. [Mid] Step 07, part two: graders

### 5.1 From acceptance criteria to graders

The next step in the [article](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) is to turn each acceptance criterion from [chapter 2](2-discover-design.md) into a grader.

- Code grades the answers that can be compared.
- A model grades the answers that need judgment, following a rubric written by the SME, and the SME spot-checks it.

A rubric is a scoring sheet that lists the conditions for each mark.
An acceptance criterion with no grader can only be judged by impression at release time.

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

A model judge scores reasoning quality.
The [Cookbook page](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) consulted for this chapter gives no figure for agreement between that judge and human verdicts.
Use the score only to find suspicious cases, and do not treat it as a pass rate.

### 5.3 Sources of judge bias

[Zheng et al. (2023)](https://arxiv.org/abs/2306.05685) measured over 80% agreement between GPT-4 and human preferences, close to the 81% agreement between humans.
They also report position bias, verbosity bias and self-enhancement bias, among others.
High overall agreement does not mean that the rates a judge reports are unbiased.

### 5.4 The correction formula

First measure two conditional probabilities from human labels:

$$q_1=\Pr(\text{judge passes}\mid\text{truly correct}),\qquad q_0=\Pr(\text{judge fails}\mid\text{truly wrong})$$

Let $\theta$ be the true accuracy and $p$ the judge's pass rate.
Passing cases have two origins: truly correct ones that were passed, and truly wrong ones that were passed by mistake.

$$p=q_1\theta+(1-q_0)(1-\theta)$$

Solving for $\theta$ gives

$$\hat\theta=\frac{\hat p+q_0-1}{q_0+q_1-1}$$

This is the Rogan–Gladen estimator from epidemiology (1978).
The denominator is the discriminating power of the judge.
As $q_0+q_1$ approaches 1, the estimate loses all meaning.
This chapter takes correct as the positive class.
Some authors take wrong as positive, so check the definition before quoting their numbers.

### 5.5 The interval

$q_0$ and $q_1$ are estimated from a finite number of human labels, so the interval has to include their variation.
[Lee et al.](https://arxiv.org/abs/2511.21140) smooth the three rates and add a shift term (implemented as `judge_correct` in Lab 3).
Take a judge pass rate of 80%, $q_1=0.9$ and $q_0=0.7$, which gives $\hat\theta=0.833$:

| Items scored by the judge | Human labels per class | 95% interval |
| --- | --- | --- |
| 500 | 100 | 0.736 to 0.950 |
| 500 | 1,000 | 0.766 to 0.895 |
| 2,000 | 500 | 0.787 to 0.883 |

When human labels are too few, scoring more items with the judge cannot make up for it.

### 5.6 Simulation

With the same $q_0$ and $q_1$, score 500 items each time and label 100 per class.
Repeat 2,000 times and count how often the nominal 95% interval contains the true value.

| True accuracy | Uncorrected | Corrected |
| --- | --- | --- |
| 0.60 | 21.1% | 95.8% |
| 0.75 | 93.0% | 95.9% |
| 0.90 | 1.9% | 96.3% |

The direction of the bias in the uncorrected score changes with the true accuracy.
It overestimates at low accuracy, underestimates at high accuracy and roughly cancels near 0.75.
A fixed deduction therefore cannot remove the bias.
Spot checks only near the cancellation point would also wrongly suggest that the judge is reliable.

For continuous scores, prediction-powered inference ([Angelopoulos et al., 2023](https://arxiv.org/abs/2301.09633)) is an option.
It estimates the systematic error of model scores from a few human labels and then corrects the mean of a large number of model scores.

## 6. [Mid] Step 07, part three: reading the scores

The harness reports a number.
Before using it to decide on a revision or a release, you need to know its error.

### 6.1 Intervals for a rate

The revised version shows 0 misses among the 8 receipts that should be audited and 1 wrong referral among the 12 that should not.
The point estimate of annual cost falls from \$380,000 to \$261,333.

When a rate is close to 0 or 1 the normal approximation fails, so use the Wilson interval:

$$\frac{\hat p+\dfrac{z^2}{2n}\pm z\sqrt{\dfrac{\hat p(1-\hat p)}{n}+\dfrac{z^2}{4n^2}}}{1+\dfrac{z^2}{n}}$$

For an observed $f_n$ of 0/8, the 95% interval is 0% to 32.4%.
For an observed $f_p$ of 1/12, it is 1.5% to 35.4%.
Put both lower bounds, or both upper bounds, into the cost formula.
The annual cost then lies between \$131,243 and \$1,229,565.

This range is not a 95% confidence interval for the cost.
It only shows that the separate uncertainty of the two rates is enough to cover both large savings and a cost that roughly triples.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_fde_ch07_breakeven.png" width="1800" height="1320" alt="Break-even line of false positive rate against false negative rate, with the 95% ranges from 20 receipts" class="pb-diagram" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> The break-even condition. At &#36;0.003 per receipt, the new system is cheaper than today only where <span class="arithmatex">\(1.9f_p+1.4f_n\le0.277\)</span>, and the dashed box from 20 receipts reaches far outside it.</figcaption>
</figure>

### 6.2 The probability that the new system is cheaper

The release decision needs $\Pr(C_{new}<380{,}000)$.
To estimate it, put a Beta prior on each rate, update it with the observations and sample.
A Beta distribution describes what a rate might be, and the prior is the assumption made before seeing data.
The prior matters a lot with small samples, so report two common choices: the uniform Beta(1,1) and the Jeffreys Beta(0.5,0.5).

| Receipts: should audit / should not | Uniform prior | Jeffreys prior |
| --- | --- | --- |
| 8 / 12 (Cookbook) | 30% | 54% |
| 24 / 36 | 63% | 78% |
| 48 / 72 | 84% | 91% |
| 100 / 150 | 98% | 99% |
| 200 / 300 | 100% | 100% |

Each row assumes that the observed rates stay the same as the sample grows (0 missed, about 1/12 wrong referrals).
It also assumes that the current 2% and 3% are known values.
In practice those two numbers have to be measured as well (§9).

Twenty receipts support continuing the work and do not support a release.
With a threshold of 95%, you need about 100 cases that should be audited and 150 that should not.

### [Mid] Example: "this would already be saving us money"

**Observation.**
After the revision, the cost model reports savings of \$118,667 a year.

**Cause.**
The point estimate does not reflect that $f_n=0$ rests on only 8 receipts.
The [Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) authors say the same: "We don't quite believe that yet because we don’t have a large enough sample".

**Fix.**
Rewrite the report as follows.

> The point estimate is a saving of \$119,000 a year.
> On the current sample, the probability that the new system really is cheaper is 30% to 54%.
> Reaching 95% takes about 200 more labeled receipts.

The customer's accounting staff do the labeling, so the sample size belongs in the effort estimate at scoping time.

### 6.3 Comparing versions

When two versions run on the same cases, compare them case by case in pairs.
The variance of the paired difference is

$$\mathrm{Var}(\bar d)=\frac{\mathrm{Var}(s_A)+\mathrm{Var}(s_B)-2\,\mathrm{Cov}(s_A,s_B)}{n}$$

The scores of two versions on the same cases are highly correlated, so the covariance term cancels most of the noise ([Miller, 2024](https://arxiv.org/abs/2411.00640)).
For pass or fail data, use the exact McNemar test, which counts only the cases where the two versions disagree.

| Only the old version correct | Only the new version correct | Two-sided p-value |
| --- | --- | --- |
| 0 | 2 | 0.50 |
| 1 | 5 | 0.22 |
| 2 | 12 | 0.013 |

Even if a revision fixes two receipts and breaks none, the p-value is still 0.50.
A set of 20 cases cannot tell which of the two versions is better.

### 6.4 Reliability over repeated runs

A model can give different results when the same input is run again.
[τ-bench](https://arxiv.org/abs/2406.12045) uses pass^k for the probability that the same task succeeds $k$ times in a row.
If each task is run $n$ times with $c$ successes, the unbiased estimate is

$$\widehat{pass^k}=\text{mean}_{task}\left[\binom{c}{k}\Big/\binom{n}{k}\right]$$

Using $(c/n)^k$ instead introduces bias.
The table shows two systems with the same average success rate of 50%, each with 20 tasks run 8 times each.

| System | pass^1 | pass^2 | pass^4 | pass^8 |
| --- | --- | --- | --- | --- |
| 10 tasks always succeed, 10 always fail | 0.50 | 0.50 | 0.50 | 0.50 |
| 20 tasks each succeed half the time | 0.50 | 0.21 | 0.014 | 0 |

The failures of the first system are pinned to particular tasks, which can be routed to people.
Every item of the second system needs review.
The two call for different release designs, so report pass^k alongside the average.
The paper measured a pass^8 below 25% in the retail domain.
This is why the hillclimbing loop in the article advises running each case many times where possible.

## 7. [Mid] Step 08: hillclimbing

### 7.1 The loop

The [article](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) defines it like this:
"We refer to hillclimbing as the iterative process of refining agent instructions to improve task performance on a benchmark until it meets the acceptance criteria."

| Action | What the article says | Output |
| --- | --- | --- |
| Run the full set | Run all cases, ideally several trials each | Scores and traces |
| Read the traces | SMEs read the output and the full transcript (tool calls, reasoning, intermediate results) | Which steps were right and wrong |
| Cluster the failures | Claude Code parses large volumes of traces and SME feedback into failure types | A list of types ordered by count |
| Patch the primitives | Change the system prompt, tools or skills, rerun everything to confirm improvement without breaking anything else | A new version |

The article usually fixes the most common type first, rather than the most recently seen case.
The reason is that clustering before patching tunes the agent to the whole workflow and away from individual cases.

This chapter adds one condition (my design).
When the types differ widely in cost, order them by count times cost per item.
That is their effect on the cost formula of §4.1.

### 7.2 Reading traces

[Demystifying evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) puts it this way:
"You won't know if your graders are working well unless you read the transcripts and grades from many trials."

The error analysis procedure of this chapter is:

1. Take real or near-real execution records that keep the intermediate output of every step.
2. For each record, note only the earliest failing step, because later errors are mostly caused by it.
3. Group the records into categories and count them.
4. Order the categories by their effect on the cost model.
5. After changes, repeat on a new sample until no new categories appear.

Let a type of error make up a share $f$ of traffic.
The chance of seeing it at least once in $n$ random records is $1-(1-f)^n$.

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
In the article's example, a claims reviewer labeled a case "approve".
The agent correctly rejected it under a policy updated the previous quarter, so the reference answer is what needs fixing.
The article also asks you to account for fixed or removed cases before comparing two runs.
Then a change in score reflects a change in the agent and not in the eval set.

Graders make mistakes too.
[Demystifying evals](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) records a case on CORE-Bench.
After grading bugs and task specifications were fixed, the score of the same model rose from 42% to 95%.
In every round, this chapter first spot-checks the failed cases (my design).
Change the prompt only after confirming that the agent was wrong.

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
The cause had moved to the extraction step: one missed a handwritten X, and the other involved a \$0.35 debit card fee.

When the team switched to the cheaper gpt-4.1-mini, the Cookbook recorded: "We see one regression (the snowbroom again), but our audit decision is correct twice as often as it was before our prompt changes."
The snow brush was judged wrongly again.
Changing the model is itself a revision, which is why the article asks you to rerun all cases.

### [Mid] Example: an 85% error rate on merchant names

**Observation.**
In the first version, 85% of merchant names were judged wrong, the highest of all fields.

**Cause.**
Most differences are of format and wording, such as "Shell Gasoline" against "Shell Oil #2144".
None of the four audit rules uses the merchant name, so the [Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) concludes that it does not affect the audit decision.

**Fix.**
Do not fix it.
The Cookbook's conclusion is "not all evals matter".
Rank an error by whether it can change $f_p$ or $f_n$, and not by how often it appears.
If the customer also needs the merchant name for bookkeeping categories, redo this judgment.

### 7.5 Versions, budget and stopping rules

The [article](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) recommends releases with version numbers, so that every result can be traced to the version that produced it.
Releases continue until the golden dataset meets the acceptance criteria.

A budget and a stopping rule can be set before starting.
Every round runs all cases and graders, and the cost of long agent runs adds up quickly.
Use a subset for routine quick checks and run the full set only for changes worth confirming.

My design states three stopping rules, and any one of them stops the loop (my design):

1. The acceptance criteria are met.
2. For two rounds in a row, the main metric improves by less than a paired comparison can resolve.
3. The budget is used up.

In the last two cases, go back to [chapter 2](2-discover-design.md) to renegotiate scope or acceptance criteria.
Do not quietly lower the threshold.
The article asks for the targets to be locked before testing in production, because a moving bar is a common cause of delayed releases.

### 7.6 [Senior] Overfitting to the eval set

The article asks you to keep a held-out set.
Repeated changes to prompts and skills fit the agent to the eval set rather than to the task.

A simulation shows the effect.
Suppose there are $k$ versions, each with a true pass rate of 80%.
Each time you pick the one with the highest score on the same development cases.
The numbers come from part two of the second Lab 3 script, over 2,000 repetitions.

| Development cases | Versions | Development score of the winner | Score of the same version on new cases |
| --- | --- | --- | --- |
| 20 | 1 | 0.801 | 0.798 |
| 20 | 5 | 0.898 | 0.800 |
| 20 | 30 | 0.959 | 0.801 |
| 200 | 5 | 0.832 | 0.800 |
| 200 | 30 | 0.856 | 0.801 |

With 20 cases and 30 versions, the chosen version looks like 96% and is still 80%.
All versions are equally good, so the whole gap comes from selection.
Raising the number of cases to 200 shrinks the inflation and does not remove it.

A held-out set also wears out if you keep looking at it.
[Dwork et al. (2015)](https://arxiv.org/abs/1506.02629) study how to reuse a holdout safely when later analyses depend on earlier results.
Their method only confirms when training and holdout agree, and returns a noisy value when they differ.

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

The trigger in the article is the agent meeting the bar on the golden dataset.
The whole stack is then promoted to production.
The left column lists the six items of the [article](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents).
The right column is what to check in this case (my design).

| Item in the article | Check in this case |
| --- | --- |
| Move the MCP servers, container and agent runtime from the test environment to production | Whether image and configuration are the same version, with the version number written into the trajectory record |
| Repoint every tool to the real system of record with production credentials | Whether fields, pagination and error codes match between mock and real system |
| Integrate with surrounding systems such as case management, ticketing and document stores | Whether writing back to the audit queue creates duplicate cases |
| Implement the trigger (schedule, upstream event or user request) | Behavior on redelivered events, and the limit when a backlog builds |
| Deploy the interface where users and reviewers read output and act | Whether the reviewer can see the reasoning and the original image |
| Implement the agent identity, access control and permissions agreed in the acceptance criteria | See §8.2 |

The article notes that building the eval set on snapshots and mocks moves this work ahead of the build, which leaves fewer surprises at launch.

### 8.1 Smoke test

Once the environment is built, the article recommends a production smoke test.
It confirms that the agent can reach every tool and complete one case.
A smoke test is the smallest end-to-end check.
My design writes it as four assertions that can fail (my design):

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

[RFC 8693](https://www.rfc-editor.org/rfc/rfc8693.txt) defines the token exchange protocol and distinguishes delegation from impersonation.
Under delegation the agent keeps its own identity, and the records show who acts for whom.
Under impersonation the agent is the other party within the scope of the permissions.
Choose delegation where audit matters.

Implementations have limits.
For example, Microsoft Entra documents that its [on-behalf-of flow](https://learn.microsoft.com/en-us/entra/identity-platform/v2-oauth2-on-behalf-of-flow) applies only to user principals: "the OBO flow only works for user principals."
Service principals have to use client credentials instead.

The MCP [authorization specification](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) requires a server to accept only tokens issued for itself:
"MCP servers MUST NOT accept or transit any other tokens."
Forwarding the user's token unchanged to a downstream system (token passthrough) is explicitly forbidden by the specification.
The downstream system would wrongly assume that the token had already been validated.

OWASP's [LLM06 Excessive Agency](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/) divides the root causes into excessive functionality, excessive permissions and excessive autonomy.
Its mitigations include providing only the necessary extensions, checking authorization in the downstream system and requiring human approval for high-impact actions.

The minimum setup for receipt audit is as follows (see [chapter 2](2-discover-design.md)):

- The agent reads images and reads policy.
- In shadow mode it writes to no system of record.
- After launch it can only write the audit decision field and add queue items.
- It cannot pay, change amounts or delete.

### 8.3 [Senior] Prompt injection and duplicate writes

Receipt images and handwritten notes are input that outsiders can fill with anything.
OWASP's [LLM01 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) calls it indirect injection when a model reads an external file whose content changes its behavior.
It also lists a multimodal scenario where instructions are hidden in an image.

The page says directly that it is unclear whether a foolproof defense exists: "it is unclear if there are fool-proof methods of prevention for prompt injection".
So put the defense in what the model is able to do, and not only in its instructions:

- Deterministic rules run in code (§3.2).
- Model output can only be fields and judgments in a fixed structure, and cannot trigger a payment.
- The eval set should contain receipts with instruction-like text, such as a handwritten note saying *this receipt is exempt from audit* (assumption).
- A grader asserts that the decision is unaffected.

Network retries and event redelivery can make the same receipt be processed twice.
Idempotency means that executing the same request many times has the same effect as executing it once.
The [Stripe API documentation](https://docs.stripe.com/api/idempotent_requests) shows the common pattern.
The caller attaches an idempotency key, and after a connection error it can safely resend without doing the work twice.
This case uses the receipt id plus the agent version as the key (my design).

## 9. [Senior] Step 10: production shadow mode

### 9.1 Definition and limits

The [article](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) defines it as follows.
On the production stack, the agent processes live cases in parallel with the current process.
Nobody acts on the agent's output.
SMEs grade both the agent and the current process with the same rubric.

- Agent errors that are found go into the golden dataset, and the team keeps hillclimbing.
- Shadow mode also measures cost and latency, and exposes integration problems that the test environment cannot show.
- The article advises entering it as early as possible.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_fde_ch03_shadow.png" width="2000" height="1018" alt="Data flow of shadow mode: both paths get the same case, only the current process acts, and a sample goes to SME review" class="pb-diagram" loading="lazy" decoding="async">
  <figcaption><strong>Figure 3.</strong> Data flow and review sampling in shadow mode (my design). Note that the agent path ends in a log and never reaches the systems of record.</figcaption>
</figure>

In site reliability engineering, copying production traffic to a system under test is called traffic teeing.
Google's [SRE Workbook](https://sre.google/workbook/canarying-releases/) says it provides representative traffic and is not enough to find the risks of stateful systems.
The two deployments can affect each other through shared caches and the like.

So permissions must guarantee that nothing acts on the output (the read-only identity of §8.2). A flag in the code cannot guarantee it.

Shadow mode also cannot measure one thing: how reviewers change their judgment once they see the agent's suggestion.
That only shows during a staged rollout.

### 9.2 Who has the right answer

The intuitive approach takes the current human decision as the reference answer and computes the agent's error rate against it.
This approach is systematically wrong.
A receipt that should have been audited and that accounting staff missed is recorded as needing no audit.
When the agent catches it, it counts as a false alarm, and the miss rate of the current process is zero by definition.

Using only audited receipts as the sample does not work either, because the old decision maker determines which receipts get a true answer.
[Lakkaraju et al. (2017)](https://cs.stanford.edu/~jure/pubs/contraction-kdd17.pdf) call this selective labels.
The observed outcomes are themselves products of existing human decisions.
For example, only defendants whom a judge released on bail can be observed skipping bail.

Medical diagnosis calls the same problem verification bias.
[Begg and Greenes (1983)](https://pubmed.ncbi.nlm.nih.gov/6871349/) show that estimating sensitivity and specificity only from cases that received the confirmatory test is badly biased.
Correcting it requires assumptions about the mechanism that decides who gets tested.

The advantage of shadow mode is that we control the sampling mechanism, so no assumption is needed.
My design is (my design):

1. An SME confirms the true answer for every receipt that either side marks for audit.
2. Receipts that both sides let through are spot-checked at random with a fixed probability $r$.
3. In the estimate, each item of the second group gets weight $1/r$ to stand for its whole stratum (the Horvitz–Thompson estimator).

Part three of the second Lab 3 script compares ways of computing the rates on 1,000,000 simulated receipts.
The simulation assumes that 10% of the receipts that should be audited are hard cases.
Humans and the agent are equally likely to miss them: 1% on easy cases and 21% on hard ones, about 3% overall.
The agent's false alarm rate is 1/12 (assumption).

| Source of labels | Agent miss rate | Current miss rate | Items reviewed |
| --- | --- | --- | --- |
| Truth in the simulation | 2.78% | 3.12% | Not applicable |
| Current decision taken as truth | 27.63% | 0 | 0 |
| Label only what the current process audited | 2.44% | 0 | Those the current process audited |
| Stratified sampling, $r=2\%$ | 2.86% | 3.20% | 163,390 of 1,000,000 |

- Taking the current decision as truth counts the current process's 2% false alarms as positives, which inflates the agent's miss rate about tenfold.
- Labeling only the audited receipts underestimates the agent's miss rate, because hard cases that both sides miss never enter the sample.
- Stratified sampling comes close to the truth.

Its weak point is the small cell where both sides miss.
That cell is about 0.02% of traffic.
At $r=2\%$ only a single-digit number is expected to be sampled, and multiplying by a weight of 50 gives high variance.
To reach a strict conclusion about the miss rate itself, raise $r$.

### 9.3 Only disagreements decide the cost difference

The release question is usually whether replacing the current process is cheaper, and seldom what the miss rate of the agent is.
The cost question is much easier to answer.

The handling cost of a receipt is \$2 if it goes to audit.
It is \$30 if it should be audited but is let through, and 0 otherwise.
When both sides decide the same way, both bear the same cost whatever the truth is, and the difference is zero.
Only disagreements differ:

| Decision | Truly needs no audit | Truly should be audited |
| --- | --- | --- |
| Only the agent sends to audit | +2 | $2-30=-28$ |
| Only the current process sends to audit | −2 | +28 |

The cost difference per receipt therefore equals the average difference over the disagreements, plus the processing fee difference $0.003-0.20$.
Reviewing all the disagreements is enough for an unbiased estimate of the cost difference, and the agreeing cases never need to be looked at.
This is the same principle as the paired comparison of §6.3.

The limit is that it only answers a relative question.
Losses that both sides miss cancel in the subtraction.
If the customer has an absolute cap on misses, the spot checks of §9.2 are still required.

### 9.4 Sample size, time and people

With the same simulation parameters, the true cost difference per receipt is −\$0.0749.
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

The article asks for both sides to be graded with the same rubric.
My design adds one rule (my design).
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

Receipts from the same employee or the same merchant tend to be hard or easy together.
With $m$ items per cluster and within-cluster correlation $\rho$, the variance inflates by a factor of $1+(m-1)\rho$.

A simulation uses 20 customers with 10 documents each ($\rho=0.1$), repeated 4,000 times:

- Treating the 200 items as independent, the actual coverage of the 95% interval is 81.4%.
- Computing the standard error by cluster, it is 91.7%.

The second figure is still below 95% because there are only 20 clusters.
Adding clusters helps more than adding items per cluster.

A shadow period usually watches many metrics at once.
Take 20 metrics that each alert at the 5% significance level.
With no change in the system, the chance of at least one false alarm is 64%.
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
The article asks for the acceptance criteria to be written before the build and locked before testing in production.
[Chapter 4](4-go-live.md) covers the ruling and sign-off.
This chapter hands over the following.

| Evidence | Content | Source |
| --- | --- | --- |
| Eval results | Version, eval set hash, $f_p$ and $f_n$ with numerators and denominators, intervals, held-out result | §4, §6 |
| Cost comparison | Cost difference with interval, list of constants and who confirmed them | §4.1, §9.3 |
| Reliability | pass^k, list of failure types and how each was handled | §6.4, §7 |
| Security and permissions | Smoke test assertions, results of injection cases, list of permissions | §8 |
| Shadow mode | Period, volume, rulings on disagreements, miss spot checks, cost and latency, reviewer catch rate | §9 |

## 10. Costs and limitations

1. SME labeling and grading is the largest cost in this chapter, so state the required sample size at scoping time.
2. The conclusion of the cost model depends on the constants. If the \$30 loss per missed audit is an average, a few large cases can make the real loss differ from the model.
3. The intervals assume that cases are independent and come from the same population as production traffic. Redo them after receipt formats, policy or model versions change.
4. A held-out set stops working after repeated inspection, so replace it regularly with new production cases.
5. Judge calibration assumes that $q_0$ and $q_1$ are fixed across kinds of case. Hard cases usually have higher error rates, so measure them by stratum.
6. Shadow mode cannot measure how behavior changes once users see suggestions, nor problems with writes under production load.
7. The sampling design of §9 is this chapter's own, built on statistical principles. No single published source has validated the whole procedure.

## Chapter summary

- Step 06 builds a prototype that SMEs can see, writes deterministic rules as code and records trajectories from day one.
- Step 07 uses the cost model to set grader weights and measures with a version-locked golden dataset and a one-command harness. Judge scores need human calibration.
- Step 08 is a loop of running everything, reading traces, clustering and patching, and it needs stopping rules and a held-out set.
- Step 09 treats permissions as tests that can fail and puts the defense in what the agent is able to do.
- Step 10 compares humans and the agent without acting. The cost difference only needs review of disagreements, and error rates need stratified spot checks.

The point estimate for the revised version is a saving of \$119,000 a year.
Twenty receipts support only 30% to 54% confidence in it.
A larger eval set and shadow mode have to close that gap.

## Exercises

1. If the loss from a missed audit becomes \$100, what are the two coefficients in the break-even condition?
2. With a judge pass rate of 60%, $q_1=0.9$ and $q_0=0.7$, what is the corrected accuracy?
3. To claim an FN rate below 5% using the 95% upper bound, about how many positive cases are needed with zero misses?
4. In shadow mode, both the human and the agent let a receipt through. What does it contribute to the cost difference? And to the miss rate estimate?
5. The best version picked on 20 development cases scores 95% and scores 80% on the held-out set. What should you suspect first?

??? success "Answers"
    1. The audit cost is unchanged and the missed audit term becomes $100\cdot50{,}000f_n$. The $f_p$ coefficient stays 1,900,000 and the $f_n$ coefficient becomes 4,900,000.
    2. $(0.60+0.7-1)/(0.7+0.9-1)=0.50$.
    3. Solving $z^2/(n+z^2)\le0.05$ gives $n\ge73$. The one-sided $3/n$ approximation gives about 60.
    4. It contributes zero to the cost difference. The miss rate estimate still needs it, because both sides may have missed it, so spot-check it with probability $r$ and weight it.
    5. Inflation from selection. In the simulation of §7.6, 20 cases and 30 equally good versions already give 96%.

## Lab 3: reproduce the numbers of this chapter and measure one trap

### Required steps

1. Save the two programs below as `lab07.py` and `lab03.py` and run each with `python3 -I`. They need only the standard library and call no model.
2. Check that both outputs match the expected output.
3. In `lab07.py`, change the loss from a missed audit to \$100 and observe how the break-even condition and the probabilities change.
4. In `lab03.py`, change the spot-check rate `r` to 0.2, try three seeds and record how much the miss rate estimate moves.
5. Rewrite `cost` with the FP and FN costs of your own project and write a one-page release report.
    It states the point estimate, the interval or probability, and the reasons for the sample size and review effort.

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

`lab07.py`:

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

`lab03.py`:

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
| [MCP Authorization specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) | Token requirement |
| [OWASP LLM01](https://genai.owasp.org/llmrisk/llm01-prompt-injection/), [LLM06](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/) | Injection and excessive agency |
| [Stripe, Idempotent requests](https://docs.stripe.com/api/idempotent_requests) | Idempotency |
| [Google SRE Workbook, Canarying Releases](https://sre.google/workbook/canarying-releases/) | Traffic teeing |
| [Lakkaraju et al., The Selective Labels Problem](https://cs.stanford.edu/~jure/pubs/contraction-kdd17.pdf) | Label bias |
| [Begg and Greenes, Biometrics 1983](https://pubmed.ncbi.nlm.nih.gov/6871349/) | Verification bias |
| [Vaccaro et al., When Combinations of Humans and AI Are Useful](https://www.nature.com/articles/s41562-024-02024-1) | Meta-analysis of human and AI collaboration |
| [Bansal et al., Does the Whole Exceed its Parts?](https://arxiv.org/abs/2006.14779) | Explanations and reliance |

Further reading: [the overview](../forward-deployed-engineering.md) discusses the other skills of an FDE.
