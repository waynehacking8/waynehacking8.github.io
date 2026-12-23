---
description: "Step 01 of Anthropic's FDE method: rule out simpler solutions, check whether a use case is agent-shaped and ready to build, and price it before any prototype. Worked through a receipt audit case with a runnable lab."
date: "2026-12-23"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/forward-deployed-engineering/cover-anthropic.png"
tags:
  - Agents
  - Evals
---
# 1. Prioritize

A customer usually holds a long list of things they want to do with AI. A forward deployed engineer (FDE) works at the customer site and answers for the production result. The FDE's first job is to decide what each item on that list deserves:

1. A dedicated team.
2. A different solution.
3. A wait until conditions are in place.

The inputs of this chapter are the list of candidate use cases and the customer's statement of business goals. The outputs are a route for each item, a value estimate for the selected ones, and a dated list of gaps.

The main frame is step 01, "Prioritize the use case", of Anthropic's FDE team. It comes from [How Anthropic's engineers turn ideas into AI agents](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) (Abby Sticha, 2026-12-07). The arithmetic uses the receipt inspection case from the OpenAI Cookbook. [0. Foundations](0-foundations.md) covers the prerequisites, and the [overview](../forward-deployed-engineering.md) maps all chapters.

Three markers separate my additions from the sources:

1. **(my design)**: a practice this chapter proposes itself.
2. **(inference)**: a conclusion I draw from the sources.
3. **(assumption)**: a value set so that the case can be calculated.

## 0. Where this chapter sits in the workflow

This chapter covers step 01 of the method.

| Level | What you can do afterwards | Sections |
|---|---|---|
| Junior | Break a process into steps and decide whether each needs code, ML, a single model call or an agent | 1, 2, 3 |
| Mid | Run both checkpoints and compute the value ceiling, the break-even condition and the payback period | 4, 5, 6, 7 |
| Senior | Rank the whole list, state which assumptions the estimate rests on, and when to stop | 8, 9 |

??? info "How to read this chapter"
    Anthropic's article is one vendor's practice for agent projects. It is not an industry standard.
    Frame content without a marker comes from that article.
    Other sources are named in the sentence.
    The receipt audit is a public hypothetical case from OpenAI. It is not a real customer.

## 1. [Junior] The main frame

### 1.1 What the method says

Step 01 starts from a list that is too long. The article says:

> Most enterprises we work with have anywhere from tens to hundreds of proposed agentic use cases, and our FDE team's first job is to help them narrow that backlog down to the use cases that are high value and ready to build.

The method is two checkpoints:

> We put each use case through two checkpoints. Checkpoint 1 asks whether it is agent-shaped, through both a technical and a commercial lens. Checkpoint 2 asks whether it is ready to build.

The article also says that it mainly covers the work after the company's AI strategy and ambition are set. Leadership and the transformation office may not yet agree on how far and how fast to go. Item scores then have no basis for comparison, so settle that agreement first.

The two answers send each use case to one of four routes. The figure below redraws Figure 2 of the article. I added the number of readiness items.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/prioritize-routes.png" width="2000" height="921" alt="A use case passes the agent-shaped check and then the ready-to-build check, ending in Build, Delay, Redirect or Backlog" loading="eager" decoding="async">
  <figcaption><strong>Figure 1.</strong> Follow the yes and no branches: two checkpoints lead to four routes. Only a yes on both gives Build.<span class="pb-cap-src">Redrawn from Figure 2 of <a href="https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents">Sticha, 2026</a>.</span></figcaption>
</figure>

| Route | Agent-shaped | Ready to build | Next action |
|---|---|---|---|
| Build | Yes | Yes | Assign a dedicated team and go to step 02 ([2. Discover and design](2-discover-design.md)) |
| Delay | Yes | No | Keep it on the roadmap, with a short list of what must change |
| Redirect | No | Yes | Use other tooling |
| Backlog | No | No | Review again when model capability or readiness changes |

### 1.2 Terms

| Term | Definition | In this case |
|---|---|---|
| use case | A piece of business work that can ship on its own with a measurable result | Receipt audit |
| backlog | The list of use cases not yet scheduled | Proposals from the customer's departments |
| workflow | Models and tools follow a path fixed in code | Extract fields, then decide whether to audit |
| agent | A system where the model decides the steps and tool use at run time | Not needed here |
| SOP (standard operating procedure) | The written way of working and its decision rules | Four audit rules |
| DRI (directly responsible individual) | The single owner with authority to settle disputed cases | Accounting manager (assumption) |
| SME (subject matter expert) | A person who knows the details of the judgments | Senior accountant (assumption) |
| human-in-the-loop | A point in the process where a person still reviews | An accountant audits each flagged receipt |
| compensating control | Another control that can still stop an error when one check misses it | Month-end reconciliation (assumption) |
| ROI (return on investment) | The net benefit that the invested cost buys | Section 6 |
| payback period | The time until cumulative net benefit equals the build cost | Section 6 |

The split between workflow and agent follows Anthropic's [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents). [0. Foundations](0-foundations.md) has the details.

### 1.3 Where each item of step 01 appears here

| Item in the article | Section in this chapter |
|---|---|
| Rule out the other solutions first | 2, 3 |
| What makes a use case agent-shaped (technical and commercial shape) | 4, 5 |
| Value (the article lists it under commercial shape) | 6 |
| Ready to build | 7 |
| The four routes | 1.1, 8 |

## 2. [Junior] Rule out other solutions first

The article asks for this before anyone scopes an agent: check whether another solution would handle the work better. The table lists its pairings. The "Signal" column is my design.

| Solution | Work the article says it suits | Signal |
|---|---|---|
| Off-the-shelf product | Start there when an existing Claude product already covers the task | The need has no customer-specific data or rules |
| ML model | prediction | Historical labels exist and the output is a number or a class |
| OR solver (operations research solver) | optimization | A clear objective function and constraints exist |
| Plain code | Fully deterministic workflows | The same input must give the same output, and the rules can be written out |
| Single API call | One-pass classification or summarization | All inputs are present, with no lookup or action needed |
| Agent | Work that needs reasoning and judgment across several systems | The next step depends on the result of the previous one |

Other sources point the same way. In Building effective agents, Anthropic recommends looking for the simplest solution first:

> When building applications with LLMs, we recommend finding the simplest solution possible, and only increasing complexity when needed. This might mean not building agentic systems at all.

The same paragraph says that agentic systems often trade latency and cost for task performance.

OpenAI's [A practical guide to building agents](https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf) lists three situations that suit agents:

1. Decisions that need nuanced judgment and exception handling.
2. Systems whose rule sets have grown too large to maintain.
3. Work that relies heavily on unstructured data.

Where a use case does not meet these, the guide says "a deterministic solution may suffice".

Google's [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) gives the same kind of advice for ML. Rule #1 is "Don't be afraid to launch a product without machine learning".

I suggest ruling out in order from cheap to expensive (my design):

1. Off-the-shelf product.
2. Plain code.
3. ML or a solver.
4. Single model call.
5. Fixed workflow.
6. Agent.

Each step further down needs an explanation of why the one before is not enough. That reason goes into the design document in step 03.

## 3. [Junior] Judge the process step by step

The article points out that most real processes mix several kinds of solution:

> A claim review, for example, usually has deterministic steps, a few judgment calls, and a lot of fetching and formatting in between.

So judge one step at a time. Writing the rules down shows whether a step is fully deterministic. The article names a common failure: building an agent for work that turns out to be deterministic once the rules are written.

The input of the receipt audit is a receipt photo that an employee uploads. The output is whether it needs an audit. The Cookbook defines four rules, and any one of them triggers an audit:

1. The expense is not travel related.
2. The amount is over USD 50.
3. The total does not add up.
4. The receipt has a handwritten X.

Broken into steps, the judgment is as follows.

| Step | Nature | Solution | Reason |
|---|---|---|---|
| Photo to fields | Unstructured input | Vision model call | Layout and photo conditions vary |
| Is it travel related | Needs interpretation | Model call | A list cannot enumerate the categories |
| Amount over 50 | Deterministic | Code | One comparison |
| Is the total correct | Deterministic when the fields are correct | Code | Recompute it |
| Is there a handwritten X | Image recognition | Merge into field extraction | Output one boolean field |
| needs_audit | Deterministic | Code | OR of the four flags |

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/prioritize-steps.png" width="2000" height="931" alt="Receipt audit split into two model calls for field extraction and travel judgment, then code for the other checks and the final flag" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> Only the two shaded boxes call a model. The other checks and the final flag are code. This split is my design; the Cookbook prototype uses two model calls, one to extract and one to decide.</figcaption>
</figure>

The conclusion for this case is a fixed workflow. The path is known in advance, and the model does not need to decide the next step. The case is still worth taking through step 01, because model calls, evals and the go-live decision work the same way. That does not justify presenting it as an autonomous agent.

The condition *when the fields are correct* matters. Once the total check is code, the code itself does not miscalculate, so every error comes from extraction upstream. Moving deterministic steps out of the model shrinks what needs evals to extraction and the travel judgment (inference).

### [Junior] Example: letting the model infer the combination of rules

**Symptom.** The Cookbook prototype gives the four rules and the final verdict to one model call. In one case it describes, the model correctly found that an expense was not travel related. It then misread the meaning of the boolean field in its later reasoning and did not reach the verdict that follows.

**Cause (inference).** The field has a negated name, `not_travel_related`. The deterministic logic *audit if any flag is true* was left inside the model's reasoning.

**Fix (my design).** The model outputs only the judgment of a single fact and its grounds. Code computes `needs_audit` as an OR. Rename the field positively, for example `travel_related`.

## 4. [Mid] Technical shape

The article asks ten questions in two halves. The five technical ones are below. The "Evidence" column is my design.

| Item | Question in the article | Evidence to collect | This case |
|---|---|---|---|
| Orchestration | Does the work span multiple steps and systems, with reasoning needed between them? | A flow diagram with the system of each step | Partly |
| Judgment | Does each case need interpretation of context, ambiguity, or policy? Or does it follow fixed rules? | How many of ten real examples need interpretation | Partly |
| Steerability | Is there a written SOP, policy, or template to steer the agent? If not, could someone write one in days? | The SOP document itself | Yes |
| Verifiable output | Is the output structured and checkable, such as a report, filing, extraction, or decision memo? | Output field definitions and how right and wrong are decided | Yes |
| Definability | In one sentence each, can you name the trigger, the inputs, and what done looks like? | Three sentences | Yes |

The three sentences for this case are:

1. Trigger: an employee uploads a receipt photo.
2. Inputs: that photo and the four audit rules.
3. Done: every receipt gets its fields and audit flags, and low-confidence ones go to a person.

When definability cannot be written, none of the later items can be answered. *Make customer service more efficient* has no trigger and no definition of done. Return it to the proposer for rewriting.

Orchestration and judgment count only as partly met here. This matches section 3: a model fits, but the case does not need an agent's autonomy.

## 5. [Mid] Commercial shape

| Item | Question in the article | Evidence to collect | This case |
|---|---|---|---|
| Business value | Is there a measurable outcome the business cares about, such as cost, cycle time, capacity, revenue generation, or risk reduction? | Metric name, current value, data source | Yes: yearly cost |
| Volume and frequency | Are volume and frequency high enough that automation clears an ROI bar once cost per case is included? | Yearly volume and cost per item | Yes: 1 million receipts a year |
| Error tolerance | Can the workflow tolerate the agent's error mode and risk profile? If not, what human review and controls would it need? | Cost of each error type and the review design | Partly |
| Compensating controls | Are controls layered (for example, a human maker-checker process, reconciliations, attestations), so that one missed check does not always lead to an agent error reaching the final output? | List of control points | Partly (assumption) |
| Durability | Will this still be worth having in a year, or are new model capabilities likely to make it unnecessary in the short term? | Whether the value comes from model capability or from the customer's own process | Partly (inference) |

The [article's](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) pass mark is "yes, or mostly yes", with no scores. To make the list repeatable, I score yes as 1, partly as 0.5 and no as 0 (my design). A use case is agent-shaped when the technical and the commercial half each reach 3.5.

This case scores 4.0 on the technical half and 3.5 on the commercial half. The commercial half sits exactly on the threshold. If any "partly" becomes "no", the route changes from Build to Redirect. The report must say so and name the weakest piece of evidence.

The high and low combinations of the two halves match the four cells of Figure 4 in the article.

| Combination | Cell in the article | The article's warning |
|---|---|---|
| Both axes high | Highest priority builds | None |
| Commercial high, technical low | Agent candidate: prove the tech case | Confirm that reasoning and judgment beat rules or RPA (robotic process automation). The risk is over-engineering. |
| Technical high, commercial low | Agent candidate: prove the business case | Ensure appropriate human controls, and find repeatability before scaling |
| Both axes low | Deprioritize | None |

### [Mid] How to judge error tolerance

To answer whether errors are tolerable, split the question into three (my design):

1. The direction of the error.
2. The cost of one occurrence.
3. Whether it can be repaired afterwards.

The two directions in this case have unequal costs.

| Error | Definition | Cost | Repair |
|---|---|---|---|
| false positive | Sent to audit without needing it | USD 2 audit fee | The auditor dismisses it on the spot |
| false negative | Passed although it needed an audit | USD 30 on average | Depends on later reconciliation (assumption) |

One missed audit costs 15 times one wrong referral.

NIST's [AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) asks in MAP 1.5 for the organization's risk tolerances to be determined and documented. MAP 3.2 asks for the costs of AI errors, including non-monetary costs, to be examined. The customer decides the risk tolerance. The FDE's job is to get it stated and written down as numbers.

### [Mid] Example: the Air Canada chatbot

**Symptom.** Ars Technica [reported on 2024-02-16](https://arstechnica.com/tech-policy/2024/02/air-canada-must-honor-refund-policy-invented-by-airlines-chatbot/) on a chatbot on Air Canada's website. It told a passenger that a bereavement fare could be claimed as a refund within 90 days of ticketing. The actual policy did not allow this. Canada's Civil Resolution Tribunal awarded the passenger a partial refund of CAD 650.88, plus interest and fees. The report does not say what technology the chatbot used.

**Cause.** The [report](https://arstechnica.com/tech-policy/2024/02/air-canada-must-honor-refund-policy-invented-by-airlines-chatbot/) quotes the ruling: "Air Canada did not take reasonable care to ensure its chatbot was accurate". The airline argued that the chatbot was responsible for its own actions, and the tribunal did not accept this.

**Fix (my design).** Take a use case that faces customers, where an answer is read as a commitment. Its error tolerance defaults to "no". Changing that needs a named review method. For example, policy answers may only quote the original text with a link, and any conclusion about money goes to a person.

## 6. [Mid] Value estimate

At step 01 there is no prototype yet. Three things can still be computed:

1. The value ceiling.
2. The error rates needed to break even.
3. Which assumptions the estimate is sensitive to.

### 6.1 Cost function

The Cookbook gives these constants:

1. \(N = 10^6\) receipts a year.
2. \(p = 5\%\) of them need an audit.
3. One audit costs \(A = 2\) USD.
4. One missed audit costs \(M = 30\) USD.

The current manual process has a 2% false positive rate and a 3% false negative rate. It costs USD 0.20 to process each receipt.

Let \(f_p\) and \(f_n\) be the two error rates and \(c\) the processing cost per receipt. The number sent to audit is \(N[(1-p)f_p + p(1-f_n)]\). The number missed is \(N p f_n\). The yearly cost is therefore

$$
C = A N \left[(1-p) f_p + p (1-f_n)\right] + M N p f_n + N c
$$

With the constants inserted:

$$
C = 100{,}000 + 1{,}900{,}000\,f_p + 1{,}400{,}000\,f_n + 10^6 c
$$

The first term audits the 50,000 receipts that truly need it, which no system can avoid. The coefficient of \(f_n\) is the missed-audit loss of 1.5 million minus 100,000 of audit fees not spent.

The current cost is 100,000 + 38,000 + 42,000 + 200,000 = 380,000 USD. The Cookbook also notes that this function ignores development, maintenance and serving costs.

### 6.2 Value ceiling

A system with zero errors and zero processing cost still spends USD 100,000 on audits. Any solution saves at most USD 280,000 a year, or USD 840,000 over three years. You can compute this ceiling on the day of the proposal. A plan whose build cost plus three years of running cost exceeds the three-year ceiling can be rejected outright (inference).

### 6.3 Error rates needed to break even

Take an inference cost of \(c = 0.003\) USD per receipt, the Cookbook's figure for the model of the revised version. To be cheaper than today, the system must satisfy

$$
1.9 \times 10^6 f_p + 1.4 \times 10^6 f_n < 277{,}000
$$

| \(f_n\) | Upper limit of \(f_p\) |
|---|---|
| 0% | 14.58% |
| 3% (same as manual) | 12.37% |
| 12.5% | 5.37% |

This table is what step 01 can hand to the customer. The system's wrong referral rate can be several times the manual one and still pay off, provided missed audits do not get much worse. The table is also the starting point for the acceptance criteria in step 05 ([2. Discover and design](2-discover-design.md)).

### 6.4 Where the savings come from

The revised prototype used in [3. Build, evaluate, prove in production](3-build-evaluate.md) measured \(f_p = 1/12\) and \(f_n = 0\) on 20 samples. That gives USD 261,333, which is USD 118,667 less than today. The difference splits as follows.

| Source | Current | Revised | Saving |
|---|---|---|---|
| Error cost beyond the necessary audits | 80,000 | 158,333 | −78,333 |
| Processing cost | 200,000 | 3,000 | 197,000 |
| Total |  |  | 118,667 |

The system does worse than people on error cost. All of the saving comes from processing cost. The whole business case therefore depends on whether the USD 0.20 of labor per receipt can actually be recovered. If accountants' time merely spreads to other work and spending does not fall, the saving never shows in the books.

Let \(r\) be the recoverable share. The break-even condition is \(200{,}000\,r - 3{,}000 - 78{,}333 > 0\), so \(r > 40.7\%\). Subtract a further USD 40,000 a year of running cost (assumption), and \(r > 60.7\%\) is needed. Confirm this share with the executive sponsor face to face.

### 6.5 Payback period and sensitivity

The build cost \(B\) and the yearly running cost \(O\) (maintenance and sampled review included) are this chapter's assumptions. The payback period is \(B / (S - O)\), where \(S = 118{,}667\).

| Build cost | Running 20k | Running 40k | Running 80k |
|---|---|---|---|
| 60k | 0.6 years | 0.8 years | 1.6 years |
| 120k | 1.2 years | 1.5 years | 3.1 years |
| 240k | 2.4 years | 3.1 years | 6.2 years |

For the same system the payback period runs from 0.6 to 6.2 years. The whole spread comes from two costs that nobody has confirmed. A value report should therefore give the range and state its assumptions.

The saving per receipt is USD 0.1187. Spread a build cost of 120,000 over two years and add 40,000 of running cost. The yearly volume then has to be at least 842,697 receipts. The same system at a company with 100,000 receipts a year saves about USD 11,900 gross, which does not even cover running cost.

The missed-audit cost \(M\) also changes the result. If \(M\) falls from 30 to 10 USD, the manual missed-audit loss drops by 30,000. \(S\) then falls to about USD 88,667.

### 6.6 Uncertainty

The error rates above come from 8 samples that need an audit and 12 that do not. I sample from a Beta posterior to find the probability that the revised version really is cheaper than today. It is about 30% under a uniform prior and about 54% under a Jeffreys prior (part 6 of the lab). Attach this probability whenever prototype numbers are quoted at the ranking stage. [3. Build, evaluate, prove in production](3-build-evaluate.md) covers sample sizes and intervals.

### [Mid] Example: the first prototype costs more than today

**Symptom.** The Cookbook's first prototype measured \(f_p = 1/12\) and \(f_n = 1/8\) on the same samples, at USD 0.01 per receipt. Its yearly cost is USD 443,333, higher than the current 380,000.

**Cause.** \(f_n\) rose from 3% to 12.5%. Each percentage point is worth USD 14,000, far more than the inference cost saved. In the table of section 6.3, \(f_n = 12.5\%\) requires \(f_p\) to be below about 5%.

**Fix.** Use error analysis to find the step that causes wrong decisions, then change the prompt and add examples. [3. Build, evaluate, prove in production](3-build-evaluate.md) shows the process. For step 01 the lesson is that a low processing cost does not make a system pay off.

### [Mid] Example: a cost figure without a benefit figure

**Symptom.** Pauline Brunet leads forward deployed engineering at Cursor. The [summary of her talk](https://ai.engineer/talks/APqXGyCoGW4-forward-deployed-engineering-at-cursor) gives an example. An agent that helped send the right person to repair equipment reportedly cost USD 2,000 a day. The other party had not measured it against the reduction in dispatch cost.

**Cause.** Nobody took a baseline before launch, so there was nothing to compare with afterwards. The summary gives no saving amount.

**Fix.** Her advice is to connect the work to a KPI and measure results against a baseline. My design: write down the current value of the metric, and how to obtain it, in step 01. A use case that cannot do this scores "partly" at best on business value.

## 7. [Mid] Ready to build

The article points out that a use case can be agent-shaped and valuable and still not ready to start. The [article's](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) test is that each item is "in place or has a firm date".

| Item | What the article requires | My design: evidence of being in place | Weeks in this case (assumption) |
|---|---|---|---|
| Systems and environments | Name the source systems and APIs, confirm credentials and network paths, and have a test environment that mirrors production | One successful call with a test account | 2 |
| Process knowledge | Current SOPs, written decision logic, and the edge cases experienced people handle by instinct | SOP plus a list of edge cases | 1 |
| Data access | Read access to production data, ideally with a way to snapshot it | A snapshot received and opened | 3 |
| People | A business DRI with authority to decide, SMEs with fixed weekly time, an engineer who can deploy connectors, an executive sponsor, teams willing to change how they work | Names and weekly hours | 1 |
| Security and compliance | Find the review path, start it early, and run it in parallel with the build | Review ticket number and scheduled date | 4 |

The article treats this list as the main source of schedule risk:

> In our experience, most of the schedule risk in a build sits in this list.

It suggests sending access requests, environment setup and security review on day one. Arithmetic shows why. With all five in parallel, the earliest start is \(\max(2,1,3,1,4) = 4\) weeks. One after another, it is \(2+1+3+1+4 = 11\) weeks. Practice falls in between, because a test environment usually has to pass security review first (inference).

The data item needs a closer check than the others. A 2021 [study by Sambasivan and others](https://research.google/pubs/everyone-wants-to-do-the-model-work-not-the-data-work-data-cascades-in-high-stakes-ai/) interviewed 53 AI practitioners in high-stakes domains. Its abstract reports a 92% prevalence of data cascades, the chains of negative effects from data problems, which often surface late. The study covers ML systems in general and does not study agents specifically. At step 01, at least inspect actual data (inference). Confirm that the fields a decision needs exist and can be read, and that some records can serve as answers.

In the Cookbook, this case starts with receipt images and very little labelled data. That does not make it a Delay. It does add the hours of accountants correcting model drafts to the People item.

Microsoft ISE's guide to [feasibility studies](https://microsoft.github.io/code-with-engineering-playbook/ml-and-ai-projects/feasibility-studies/) offers another route. When feasibility is unclear, a study of 4 to 16 weeks checks the data and the problem. The outcome may be a narrower scope or a redefined problem. The article's two checkpoints do not include such a study. When a case is agent-shaped but nobody can tell whether the data suffices, list a time-boxed spike under Delay (my design). A spike is a small validation experiment.

### [Mid] Example: no customer-side team

**Symptom.** In the [same talk](https://ai.engineer/talks/APqXGyCoGW4-forward-deployed-engineering-at-cursor), Brunet screens with the question "Who will be the working team?". She says that an FDE working alone in the customer's office signals a problem.

**Cause.** Without a partner team on the customer side, nobody settles disputed cases and nobody takes over after the FDE leaves (inference).

**Fix.** When the People item has no names and hours, the route is Delay. The list states who is needed, how many hours a week, and which sponsor assigns them.

PostHog's [FDE engagement lifecycle](https://posthog.com/handbook/forward-deployed-engineering/fde-engagement-lifecycle) puts similar questions in its qualify stage. It asks whether a real problem with a measurable outcome exists, and whether the customer can self-serve. It also asks whether they want help and have a clear owner.

## 8. [Senior] Rank the whole list

The method produces four routes and sets no order among the Build items. The following is my design.

1. Filter by definability first, and return items whose three sentences cannot be written.
2. Apply the ruling-out order of section 2, and hand Redirect items to the right team.
3. Compute the value ceiling of the rest. Drop items whose three-year ceiling is below build cost plus three years of running cost.
4. Rank Build candidates by net yearly benefit divided by person-weeks. On a tie, pick the one that can reuse the same connectors and evals.
5. Review Delay and Backlog every quarter.

OpenAI's [Identifying and scaling AI use cases](https://cdn.openai.com/business-guides-and-resources/identifying-and-scaling-ai-use-cases.pdf) does something similar with a matrix of value and effort. It advises scoring again each quarter, because high-effort items may become easier as model capability advances.

The lab, run on five hypothetical proposals, gives the results below. All scores are assumptions.

| Proposal | Technical | Commercial | Route | Note |
|---|---|---|---|---|
| Receipt audit | 4.0 | 3.5 | Build | 4 weeks in parallel |
| Travel date rule check | 3.0 | 4.0 | Redirect | Write it as code |
| Vendor contract risk review | 4.0 | 4.0 | Delay | No date for the SOP or the people |
| Cash flow forecast | 2.5 | 2.5 | Redirect | A prediction task, use ML |
| Open-ended research assistant | 2.0 | 2.5 | Backlog | No definition of done |

The contract review has the highest scores and still ranks after the receipt audit. Scores describe potential. Dates describe whether work can start.

## 9. [Senior] Costs and limitations

1. The ten scores are judgments that nobody has measured. The 3.5 threshold is my own, so decide borderline cases from the evidence rather than the total.
2. The frame assumes that the company's AI strategy is set. Without a strategy, the list itself may be wrong.
3. The cost model holds only items that can be priced. List legal compliance, reputation and employee trust separately. NIST MAP 3.2 explicitly includes non-monetary costs.
4. Averages hide the tail. A missed audit costs USD 30 on average, but a single fraud case may be far larger (inference), so set a separate amount threshold.
5. Volume is a current value. It may rise or fall after the process changes, so keep a margin above the break-even volume.
6. Durability cannot be verified. All you can do is require the assumption in writing. Value from customer-specific rules, data and system integration is harder for general model capability to replace (inference).
7. Spending too long on step 01 is also a cost. When only an implementation can answer feasibility, run a time-boxed spike instead.
8. The method comes from a model vendor, and its examples of using an existing product are the vendor's own products. When ruling out solutions, include other vendors and non-AI tools (inference).

Signals to stop or send a case back (my design):

1. No definition of done after three meetings.
2. Nobody willing to be the DRI.
3. A value ceiling below the running cost.
4. A customer unable to provide any example data.

## Chapter summary

1. Step 01 uses two checkpoints to sort use cases into Build, Delay, Redirect and Backlog.
2. Choose the solution per step. Write the deterministic parts as code and let the model handle only what needs interpretation.
3. Agent-shaped has five technical and five commercial questions, and each needs evidence.
4. The value ceiling and the break-even error rates can be computed before any prototype exists.
5. The receipt audit has a ceiling of USD 280,000 a year. The revised version saves USD 118,667, all from processing cost.
6. Ready to build means each item is in place or has a firm date. Send access requests and reviews on day one.

## Exercises

1. Every decision in a process can be written as 30 if rules, and the proposer still wants an agent. What do you do?
2. A receipt audit system has \(f_p = 8\%\), \(f_n = 5\%\) and \(c = 0.01\). Is it cheaper than today?
3. The customer says the number of accountants will not fall, and there is no other measurable gain. What happens to the business case?
4. A use case scores 4.5 on both halves, but data access has no date. What is its route, and what do you deliver?
5. Why is a saving measured on 20 samples still not enough to support an ROI claim?

??? success "Answers"
    1. Use plain code (Redirect).
        When the rules can be written out and the same input must give the same output, an agent adds cost, latency and uncertainty.
        If the rules change often and become hard to maintain, review again against the conditions in OpenAI's guide.

    2. The cost is 100,000 + 152,000 + 70,000 + 10,000 = 332,000 USD.
        That is below 380,000 and saves 48,000.
        After 40,000 of running cost, only 8,000 remains.

    3. The recoverable share \(r\) is close to 0.
        The revised version spends USD 78,333 more than people on error cost, before inference and running cost.
        The business case fails, unless you can name a measurable output from moving the staff to other work.

    4. Delay.
        Deliver a gap list: which system lacks read access, whom to ask, who pushes it, and when to check back.

    5. The sample is too small, so the error rate intervals are wide.
        The probability that the revised version is really cheaper than today is only about 30% to 54%.

## Lab 1: route a backlog and price the receipt case

### Required steps

1. Save the script below as `lab01.py`. It needs only the Python standard library.
2. Run it.

    ```bash
    python3 -I lab01.py
    ```

3. Replace `BACKLOG` with five processes you know well, and write the evidence next to each score.
4. Replace the receipt constants with your own yearly volume and cost per occurrence, then recompute the ceiling and the break-even condition.

The routing logic is this.

```{ .python .wrap }
def route(tech, comm, weeks):
    shaped = sum(tech) >= THRESHOLD and sum(comm) >= THRESHOLD
    ready = all(w is not None for w in weeks)  # in place or has a firm date
    return {(True, True): "Build", (True, False): "Delay", (False, True): "Redirect", (False, False): "Backlog"}[shaped, ready]
```

??? note "The full script, lab01.py"
    ```{ .python .wrap }
    """Lab for FDE textbook chapter 1: route a use-case backlog and price the receipt case. Standard library only."""
    import random

    # Checklist of method step 01. Marks: 1 yes, 0.5 partly, 0 no. All marks are assumptions of the case.
    TECH = ["orchestration", "judgment", "steerability", "verifiable", "definability"]
    COMM = ["value", "volume", "error_tolerance", "controls", "durability"]
    READY = ["systems", "process", "data", "people", "security"]
    THRESHOLD = 3.5  # own design: "mostly yes" means at least 3.5 of 5 on each half

    # name: (technical marks, commercial marks, weeks until each readiness item is in place; None = no date)
    BACKLOG = {
        "receipt audit": ([.5, .5, 1, 1, 1], [1, 1, .5, .5, .5], [2, 1, 3, 1, 4]),
        "travel date check": ([0, 0, 1, 1, 1], [1, 1, 1, 1, 0], [1, 0, 1, 1, 1]),
        "contract risk review": ([1, 1, .5, .5, 1], [1, .5, .5, 1, 1], [3, None, 2, None, 6]),
        "cash flow forecast": ([.5, 0, 0, 1, 1], [1, 0, .5, .5, .5], [2, 2, 2, 1, 2]),
        "open ended research bot": ([1, 1, 0, 0, 0], [.5, 0, 1, 0, 1], [None, None, 2, None, 2]),
    }


    def route(tech, comm, weeks):
        shaped = sum(tech) >= THRESHOLD and sum(comm) >= THRESHOLD
        ready = all(w is not None for w in weeks)  # in place or has a firm date
        return {(True, True): "Build", (True, False): "Delay", (False, True): "Redirect", (False, False): "Backlog"}[shaped, ready]


    # Receipt case constants (OpenAI Cookbook)
    N, P_AUDIT, AUDIT, MISS = 1_000_000, 0.05, 2.0, 30.0


    def yearly(fp, fn, c):
        flagged = N * ((1 - P_AUDIT) * fp + P_AUDIT * (1 - fn))
        return AUDIT * flagged + MISS * N * P_AUDIT * fn + N * c


    def main():
        print("-- 1. routing")
        for name, (t, m, w) in BACKLOG.items():
            dated = all(x is not None for x in w)
            wait = f"parallel {max(w)} wk, serial {sum(w)} wk" if dated else "no date: " + ", ".join(
                READY[i] for i, x in enumerate(w) if x is None)
            print(f"{name:24s} tech {sum(t):.1f}  comm {sum(m):.1f}  {route(t, m, w):8s} {wait}")

        base = yearly(0.02, 0.03, 0.20)
        perfect = yearly(0, 0, 0)
        print("\n-- 2. value ceiling (USD per year)")
        print(f"current {base:,.0f}  perfect {perfect:,.0f}  ceiling {base - perfect:,.0f}")

        c = 0.003
        room = base - yearly(0, 0, c)
        print("\n-- 3. break-even error rates at c = 0.003")
        print(f"room {room:,.0f}")
        for fn in (0.0, 0.03, 0.125):
            print(f"fn {fn:6.1%} -> fp must be below {(room - 1_400_000 * fn) / 1_900_000:6.2%}")

        rev = yearly(1 / 12, 0.0, c)
        print("\n-- 4. return on the revised prompt (build and run costs are assumptions)")
        print(f"system errors + model {rev:,.0f}  gross saving {base - rev:,.0f}")
        for build in (60_000, 120_000, 240_000):
            cells = []
            for run in (20_000, 40_000, 80_000):
                net = base - rev - run
                cells.append(f"run {run // 1000:>2}k: net {net:>7,.0f} payback " + (f"{build / net:4.1f} y" if net > 0 else "never "))
            print(f"build {build // 1000:>3}k | " + " | ".join(cells))

        per_receipt = (base - rev) / N
        need = 40_000 + 120_000 / 2
        print("\n-- 5. break-even volume (run 40k, build 120k recovered in 2 years)")
        print(f"saving per receipt {per_receipt:.4f}  minimum receipts per year {need / per_receipt:,.0f}")

        print("\n-- 6. chance that the true rates really beat the current cost (20 labelled receipts)")
        for label, a in (("uniform prior", 1.0), ("Jeffreys prior", 0.5)):
            rng = random.Random(7)
            draws = 1_000_000
            hit = sum(yearly(rng.betavariate(1 + a, 11 + a), rng.betavariate(a, 8 + a), c) < base for _ in range(draws))
            print(f"{label:15s} {hit / draws:.0%}")


    if __name__ == "__main__":
        main()
    ```

### Expected output (from a real run)

```{ .text .wrap }
-- 1. routing
receipt audit            tech 4.0  comm 3.5  Build    parallel 4 wk, serial 11 wk
travel date check        tech 3.0  comm 4.0  Redirect parallel 1 wk, serial 4 wk
contract risk review     tech 4.0  comm 4.0  Delay    no date: process, people
cash flow forecast       tech 2.5  comm 2.5  Redirect parallel 2 wk, serial 9 wk
open ended research bot  tech 2.0  comm 2.5  Backlog  no date: systems, process, people

-- 2. value ceiling (USD per year)
current 380,000  perfect 100,000  ceiling 280,000

-- 3. break-even error rates at c = 0.003
room 277,000
fn   0.0% -> fp must be below 14.58%
fn   3.0% -> fp must be below 12.37%
fn  12.5% -> fp must be below  5.37%

-- 4. return on the revised prompt (build and run costs are assumptions)
system errors + model 261,333  gross saving 118,667
build  60k | run 20k: net  98,667 payback  0.6 y | run 40k: net  78,667 payback  0.8 y | run 80k: net  38,667 payback  1.6 y
build 120k | run 20k: net  98,667 payback  1.2 y | run 40k: net  78,667 payback  1.5 y | run 80k: net  38,667 payback  3.1 y
build 240k | run 20k: net  98,667 payback  2.4 y | run 40k: net  78,667 payback  3.1 y | run 80k: net  38,667 payback  6.2 y

-- 5. break-even volume (run 40k, build 120k recovered in 2 years)
saving per receipt 0.1187  minimum receipts per year 842,697

-- 6. chance that the true rates really beat the current cost (20 labelled receipts)
uniform prior   30%
Jeffreys prior  54%
```

### How to check

1. Your output matches the block above line by line. Part 6 uses a fixed seed.
2. Recompute part 2 by hand: \(100{,}000 + 1{,}900{,}000 \times 0.02 + 1{,}400{,}000 \times 0.03 + 200{,}000 = 380{,}000\).
3. Change any 0.5 of the receipt audit's commercial half to 0. The route should change from Build to Redirect.

## References

| Source | What this chapter uses |
|---|---|
| Abby Sticha, [How Anthropic's engineers turn ideas into AI agents](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents), 2026-12-07 | All of step 01, Figure 2 and Figure 4 |
| OpenAI Cookbook, [Eval Driven System Design](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection), 2025-06-02 | Case constants, the four rules, prototype error rates |
| Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) | Workflow and agent distinction, the simplest-solution principle |
| OpenAI, [A practical guide to building agents](https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf) | The three situations that suit agents |
| OpenAI, [Identifying and scaling AI use cases](https://cdn.openai.com/business-guides-and-resources/identifying-and-scaling-ai-use-cases.pdf) | Value and effort matrix |
| Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) | Rule #1 |
| NIST, [AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) | MAP 1.5, MAP 3.2 |
| Sambasivan and others, [Data Cascades](https://research.google/pubs/everyone-wants-to-do-the-model-work-not-the-data-work-data-cascades-in-high-stakes-ai/), CHI 2021 (abstract page only) | Prevalence of data problems |
| Microsoft ISE, [Feasibility Studies](https://microsoft.github.io/code-with-engineering-playbook/ml-and-ai-projects/feasibility-studies/) | Time-boxed feasibility studies |
| PostHog, [FDE engagement lifecycle](https://posthog.com/handbook/forward-deployed-engineering/fde-engagement-lifecycle) | Qualify questions |
| Pauline Brunet, [Forward Deployed Engineering at Cursor](https://ai.engineer/talks/APqXGyCoGW4-forward-deployed-engineering-at-cursor) (text summary of the talk page) | Working team, baseline example |
| Ars Technica, [Air Canada report](https://arstechnica.com/tech-policy/2024/02/air-canada-must-honor-refund-policy-invented-by-airlines-chatbot/), 2024-02-16 (I did not read the ruling itself) | Error tolerance example |

Further reading: [2. Discover and design](2-discover-design.md), [3. Build, evaluate, prove in production](3-build-evaluate.md), [4. Go live](4-go-live.md).
