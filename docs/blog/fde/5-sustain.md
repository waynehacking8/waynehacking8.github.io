---
description: "Stage five of an FDE engagement: roll the agent out, reduce human review on evidence, define rollback triggers, hand over ownership, monitor, handle incidents, upgrade models and retire. Includes sample-size formulas and a runnable lab."
date: "2026-12-23"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/forward-deployed-engineering/cover-anthropic.png"
tags:
  - Agents
  - Evals
---
# 5. Sustain

After the go-live decision is signed, the system starts to handle real cases. The FDE's work turns to keeping it correct over time. The customer must also be able to run it without the team that built it.

This chapter covers Sustain, the fifth stage of the main framework. It contains step 12 (plan the rollout) and step 13 (maintain the agent).

The inputs are the decision record and rollback conditions from [4. Go live](4-go-live.md), and the eval set from [3. Build, evaluate, prove in production](3-build-evaluate.md). The outputs are:

- a plan for rollout and for reducing review
- a rollback procedure
- handover documents
- monitoring rules
- an incident procedure
- a model change procedure

The [overview](../forward-deployed-engineering.md) introduces the series.

## 0. Where this chapter sits in the workflow

This chapter is the last stage of the workflow. Each of the first four stages has an end point. The fifth stage lasts until the system is retired.

| Level | What you can do after reading | Sections |
| --- | --- | --- |
| Junior | Describe the two steps, write rollback conditions, onboard reviewers, record incidents | 1,&nbsp;2,&nbsp;4,&nbsp;5&nbsp;and&nbsp;8 |
| Mid | Compute a canary sample, design sampled review, set alerts, complete a handover | 2, 3, 6, 7 |
| Senior | Decide when review goes down, manage model and policy changes, plan retirement | 3, 9, 10 |

??? info "How to read this chapter"
    The main framework is [How Anthropic's engineers turn ideas into AI agents](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) (Abby Sticha, 2026-12-07), from Anthropic's FDE team. It describes how one vendor builds agents. It is not a standard.

    Where the method gives no formula or threshold, this chapter adds them from papers, regulatory documents and engineering posts by operators.

    The running case comes from the OpenAI Cookbook's [Eval Driven System Design](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection). The source states that the business scenario is hypothetical.

    Three markers show where a statement comes from:

    - "(my design)": a practice I designed for this chapter.
    - "(inference)": an inference of mine.
    - "(assumption)": a number set so that the case can be computed.

    All simulations and intervals come from the Lab 5 program at the end.

## 1. [Junior] The main framework

### 1.1 What the method says

The [method](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) defines the fifth stage this way: "Once the agent is signed off, the last phase is to roll it out and keep it working. Unlike Phases 1 to 4, this phase does not end until the agent is retired."

Step 12, Plan the rollout, has [five parts](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents):

1. Decide between a full rollout, opening some case types first, or a time-boxed pilot. In a staged rollout, start with the case types that did best in shadow mode.
2. Reduce human review in the same staged way. Agree in advance on the evidence needed, as [the method](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) puts it, "an agreement with the business and risk teams on the evidence that lets them move to reviewing smaller samples".
3. Plan the cutover before launch, including cases in progress. Define rollback triggers that the person on call can execute without a meeting.
4. Train users so that they know that overriding the system is expected behavior.
5. Manage the change. Tell each user group what they gain, how their working day changes and what they remain responsible for.

Step 13, Maintain the agent, requires a named owner before launch. This is usually the tech lead of the use case and the manager of the domain experts. The owner maintains the runbook, the eval set, the prompt and the rollback procedure.

After launch the owner has two duties: measure the agent, and keep the agent and the SOP (standard operating procedure) consistent. The [method](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) says this about measurement: "They should run sampled QA on live output and regression evals on every change, including model upgrades, and set alerts on drift and on cost per case."

### 1.2 Framework items and this chapter

| Step | Framework item | Section | Added beyond the framework |
| --- | --- | --- | --- |
| 12 | Rollout shape | 2 | Canary sample and exposure calculations |
| 12 | Reducing review | 3 | Zero-failure sample size, continuous sampling, automation bias |
| 12 | Cutover and rollback triggers | 4 | Version unit, trigger table |
| 12 | Training and change management | 5 | Research on algorithm aversion and on the effect of assistance |
| 13 | Owner, runbook, SOP sync | 6 | Handover acceptance |
| 13 | Spot checks and drift alerts | 7 | False alarms and detection days of alert rules |
| 13 | Feedback into the golden dataset | 8 | Incident severity and postmortems |
| 13 | Model upgrades and release process | 9 | Deprecation timelines, revalidation |
| Stage 5 definition | Retirement | 10 | NIST and MAS requirements |

### 1.3 Terms

| Term | Meaning |
| --- | --- |
| rollout | Letting the system take on production work step by step |
| canary | Sending a small share of production traffic to the new version first, then deciding whether to expand |
| shadow mode | The system processes real cases, but its output does not affect operations |
| cutover | The moment and steps at which work moves from the old process to the new system |
| rollback | Returning to the last known good state |
| runbook | A procedure that the person on call looks up by symptom and runs step by step |
| drift | The distribution of inputs or outputs moves away from the baseline over time |
| postmortem | A written record of an incident's impact, actions, causes and follow-ups |
| automation bias | The human tendency to rely too much on automated systems |

The case constants carry over from earlier chapters:

- 1,000,000 receipts a year (about 2,739 a day), of which 5% should be audited.
- An audit costs 2 USD. A missed audit loses 30 USD on average.
- After the revision, the prototype's false positive (FP) rate is 1/12 and its false negative (FN) rate is 0/8.

The decision in chapter 4 was HOLD. On the evidence available, expected cost was higher than the current process, and the sample was too small. This chapter discusses operations after the missing evidence is collected and the go-live gate is passed (assumption).

## 2. [Junior] Rollout order

### 2.1 Three rollout shapes

| Shape | How | When it fits | Main risk |
| --- | --- | --- | --- |
| All at once | All cases move to the new system together | The old system is about to shut down, or cases are uniform and errors can be corrected later | A defect affects all traffic |
| By case type | Open the best performing types first, then expand | Difficulty differs a lot between types | Types opened later have not been verified |
| Time-boxed pilot | A named unit, a set period and success conditions | You need to observe how people behave and how the process adapts | No criteria are written in advance, and the pilot runs on indefinitely |

The MAS Guidelines on AI Risk Management were issued on 2026-10-07. A footnote says that policies for partial deployment can include limits on time and users, and clear success criteria.

The receipt case can be split by rule (my design):

- Amount and total rules can be rechecked by code, so open them first.
- The travel rule needs judgment, and the handwritten X depends on image extraction. Open these two later.

The reason is that the errors left after the source's revision were a missed handwritten X and an unreadable 0.35 USD fee. Both happened in the extraction step.

### 2.2 [Mid] Canary share and sample

Google's [SRE Workbook](https://sre.google/workbook/canarying-releases/) defines canarying as "a partial and time-limited deployment of a change in a service and its evaluation". The share limits exposure. In the book's example, a new version with a 20% error rate that receives 5% of traffic gives a 1% overall error rate. In general, the added overall error rate equals the traffic share times the extra error rate of the new version.

Besides the share, you must decide how many cases to observe. A disagreement means that the system's decision differs from the reviewer's decision. Let $p_0$ be the baseline disagreement rate and $p_1$ the unacceptable one. Review all of $n$ cases, and stop when disagreements reach $k$. Choose the smallest $n$ such that

$$\Pr(X\ge k\mid p_0)\le 0.05,\qquad \Pr(X\ge k\mid p_1)\ge 0.80,\qquad X\sim\mathrm{Binomial}(n,p)$$

The first condition limits the probability of a false stop. The second demands detection power. With $p_0=8\%$ and $p_1=14\%$ (assumption), Lab 5 computes $n=167$ and $k=20$.

The number of extra errors before detection is about $(p_1-p_0)\cdot n$. It does not depend on the traffic share, because a verdict needs $n$ reviewed results. Delayed review results change this. During a delay of $L$ days the new version keeps taking traffic, and the extra errors are

$$\Delta E=(p_1-p_0)\,(n+s\cdot D\cdot L)$$

Here $s$ is the traffic share and $D=2{,}739$ is the daily volume.

| Canary share | Days to collect 167 cases | Extra errors (immediate review) | Extra errors (review delayed 3 days) |
| --- | --- | --- | --- |
| 1% | 6.10 | 10 | 15 |
| 5% | 1.22 | 10 | 35 |
| 25% | 0.24 | 10 | 133 |
| 100% | 0.06 | 10 | 503 |

The longer the review delay, the more a small share is worth. With only immediate automatic metrics, a larger share reaches a conclusion sooner without adding damage.

Two more limits apply:

- For batch-like systems, the SRE Workbook says the canary duration should at minimum span the duration of a single work unit. Separately, if receipts have a month-end job, a two-day run never sees the month-end receipt mix (inference).
- The [book](https://sre.google/workbook/canarying-releases/) also "strongly advise running only one canary deployment at a time". With two at once, you cannot tell which one produced a signal.

A direct comparison of metrics before and after launch is unreliable. The [book](https://sre.google/workbook/canarying-releases/) notes that "time is one of the biggest sources of change in observed metrics". So the old and new versions should each handle part of the traffic in the same period.

### 2.3 What shadow mode can and cannot show

Shadow mode lets the system process real cases without any effect. It is the safest way to collect labeled data, and [3. Build, evaluate, prove in production](3-build-evaluate.md) describes the method. It cannot measure two things:

1. How users behave after they see the system's output, for example whether reviewers accept it without checking.
2. Stateful side effects, such as downstream processing after a write to the audit queue.

The SRE Workbook also says that traffic teeing is not enough to identify risk in stateful systems.

## 3. [Mid] Reducing human review

### 3.1 Stages of review

In her AI Engineer talk [The agent works. Does anyone trust it?](https://ai.engineer/talks/-a2oTS9J67U-agent-works-does-anyone-trust-it), practitioner Michele Grant splits review into four stages:

1. Shadow mode.
2. Review of every draft.
3. Review of flagged cases plus a random sample of clean cases.
4. Review of high-risk cases only, with periodic independent sampling.

Figure 1 rewrites this order as a rollout path for the receipt case (my design). Every gate needs evidence agreed in advance.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_fde_ch05_rollout.png" width="2000" height="850" alt="Four gated review stages, with an alarm path to a rollback trigger and the last good state" class="pb-diagram" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> Review reduction and rollback. See that each cut in review passes a gate, while an alarm goes straight back to the last good state.</figcaption>
</figure>

The AI Engineer write-up of that talk says: "Reviewing only the flagged set cannot reveal those omissions." Missed audits sit among the cases the system did not flag. So every stage must keep a random sample of clean cases.

### 3.2 Evidence needed to reduce review

Let $p_{max}$ be the highest acceptable FN rate. Suppose the system catches all of $n$ cases that should be audited, while its true miss rate is $p_{max}$. The probability of that is $(1-p_{max})^n$. Require this probability to be at most $\alpha$:

$$n\ge\frac{\ln\alpha}{\ln(1-p_{max})}$$

With $p_{max}=3\%$ (the FN rate of the current manual process) and $\alpha=0.05$, you need 99 should-audit cases with zero misses. The should-audit share is 5%, so this takes about 1,980 receipts reviewed one by one, under one day of traffic. Tolerating more misses needs a larger sample:

| Misses tolerated | Should-audit cases | Receipts | Days of traffic |
| --- | --- | --- | --- |
| 0 | 99 | 1,980 | 0.7 |
| 1 | 157 | 3,140 | 1.1 |
| 2 | 208 | 4,160 | 1.5 |
| 5 | 348 | 6,960 | 2.5 |

Reviewer time is what limits progress. One day of traffic supplies enough cases, but a person must judge and record each receipt independently.

A zero-failure gate also blocks systems that are good enough:

| True FN rate | Probability of passing 99 cases with zero misses |
| --- | --- |
| 0.1% | 90.6% |
| 0.5% | 60.9% |
| 1.5% | 22.4% |
| 3.0% | 4.9% |

A system whose true FN rate is half the limit passes with only 22.4% probability. So the agreed gate must also say what happens after a failure. One option is to resample under the 208-case plan that tolerates 2 misses. You must choose the plan before you see the data. Relaxing it afterwards makes $\alpha$ meaningless.

### 3.3 [Senior] Continuous sampling

A gate is a one-time verdict, and quality changes after launch. Continuous sampling plans from manufacturing address this problem. H. F. Dodge proposed the CSP-1 rule in 1943. I quote it from [Hryniewicz's review](https://www.wit.edu.pl/dokumenty/wydawnictwa_naukowe/zeszyty_naukowe_WITZ_04/002_Hryniewicz-WITZ-jwo.pdf):

1. Inspect every item until $i$ items in a row are good.
2. Then inspect only a random fraction $f$.
3. When a sampled item is bad, return to step 1.

Let $p$ be the probability that one item is wrong, $q=1-p$, and let items be independent. The expected number of items in the full inspection phase is $u=(1-q^i)/(pq^i)$. The sampling phase needs $1/p$ sampled items to meet one bad item. The number of items that pass meanwhile is $v=1/(fp)$. The average fraction inspected (AFI) and the average outgoing quality (AOQ, the outgoing error rate) are

$$\mathrm{AFI}=\frac{u+fv}{u+v},\qquad \mathrm{AOQ}=p\,(1-\mathrm{AFI})$$

The maximum of AOQ over all $p$ is called AOQL (average outgoing quality limit). It is the long-run ceiling on the outgoing error rate, however bad the system is. The results for $i=50$ and $f=10\%$ are:

| System error rate | Fraction inspected (formula) | Fraction inspected (simulation) | Outgoing error rate (formula) | When reviewers catch only 70% |
| --- | --- | --- | --- | --- |
| 0.5% | 12.5% | 12.6% | 0.44% | 0.45% |
| 2% | 23.4% | 23.4% | 1.53% | 1.73% |
| 4% | 46.1% | 46.8% | 2.16% | 3.12% |
| 8% | 87.8% | 87.9% | 0.98% | 4.26% |
| 14% | 99.5% | 99.4% | 0.07% | 4.67% |

The rule saves effort when quality is good and returns to full inspection when quality is bad. The AOQL is 2.16% (at $p=4.08\%$), provided that reviewers catch every error. When reviewers catch only 70%, the simulated outgoing error rate at $p=14\%$ is 4.67%, and the guarantee no longer holds. So the reviewers' catch rate is an input to the sampling design, and you must measure it.

### 3.4 Reviewer behavior

The [systematic review](https://pmc.ncbi.nlm.nih.gov/articles/PMC3240751/) by Goddard, Roudsari and Wyatt defines automation bias as "the tendency to over-rely on automation". It splits the bias into two kinds:

- Commission: following wrong advice.
- Omission: failing to act because the system gave no prompt.

The review reports a meta-analysis of four clinical decision support studies. When the system was wrong, the risk of a wrong user decision rose by 26% (risk ratio 1.26, 95% CI 1.11 to 1.44).

The mitigating factors it lists include:

- training
- stressing user accountability
- the position of the advice
- showing confidence levels
- providing information instead of a direct recommendation

These are clinical studies. Applying them to accounting review goes beyond the studies (inference).

Rare targets cause another problem. The visual search experiments of [Wolfe et al. (2005)](https://doi.org/10.1038/435439a) found that observers often miss a target when they seldom meet it. Missed audits appear very rarely in the receipt review queue (inference). Section 5.9 of the MAS guidelines also asks financial institutions to consider automation bias and decision fatigue as AI use grows in speed and scale.

To measure the catch rate, mix cases with known errors into the review queue (my design). The number planted sets the precision of the conclusion. [3. Build, evaluate, prove in production](3-build-evaluate.md) gives the catch rate intervals for 20, 50 and 100 cases.

Get the review team manager's consent before planting. Planted cases must never enter the official accounting or audit records.

## 4. [Junior] Cutover and rollback

### 4.1 Cases in progress at cutover

At the cutover moment some cases are already in the old process. The method requires the cutover plan to cover them. This table shows the handling for the receipt case (my design).

| State at cutover | Handling | Reason |
| --- | --- | --- |
| Uploaded, not yet decided | The old process finishes it | Avoids two records for one case |
| Sent to audit or under audit | Keep the original decision | Do not re-decide cases whose employee was already told |
| Uploaded after cutover | New system | Upload time is the only dividing line |
| Returned for more documents, then resubmitted | Decide by resubmission time | The form must keep the original case number |

Record which system version or which reviewer decided each receipt. Without this field, a rollback cannot find the cases that need a second check.

### 4.2 Version unit and off switch

The thing you roll back is a set of versions: model name and snapshot, prompt, audit rule text, extraction schema and all thresholds. Rolling back only one of them can produce a combination that was never tested (inference).

The MAS guidelines and the NIST AI RMF (AI Risk Management Framework) set these expectations:

- MAS §5.25 lists the ability to roll back to a previous version as part of change management.
- MAS §5.23 advises considering a kill switch or override mechanism for high-risk AI.
- MAS §5.3 says high-risk use cases should have a contingency plan (such as a manual process), and the activation procedure of any kill switch should be tested regularly.
- [NIST AI RMF](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) MANAGE 2.4 requires a way to stop systems that stray from intended use, with responsibility assigned and communicated: "Mechanisms are in place and applied, and responsibilities are assigned and understood, to supersede, disengage, or deactivate AI systems that demonstrate performance or outcomes inconsistent with intended use."

A rollback has two destinations:

1. The previous version, when this change introduced the defect.
2. The manual process, when the cause is unknown or the previous version is also affected.

The second destination has a precondition that is easy to miss: the manual capacity must still exist. Months after the reviewers have moved to other work, nobody can take over 2,739 receipts a day (inference). The handover document should state how many people are available and how many cases they can process per day.

### 4.3 Rollback triggers

The method requires triggers specific enough for the person on call to act without a meeting. An executable condition has a metric, a threshold, an observation window, an action and an actor. These are the conditions for the receipt case (my design, thresholds are an assumption).

| Metric | Trigger | Action | Coverage |
| --- | --- | --- | --- |
| Rules code can recheck | Any receipt with an extracted amount over 50 USD that was not flagged | Switch to the previous version, list the day's cases for rechecking | All traffic |
| Extraction failures | Parse failures above 2% within one hour | New cases go to manual | All traffic |
| Flag rate | Daily flag rate outside 11.0% to 14.8% | Stop expanding the share, find the cause within one working day | All traffic |
| Spot-check disagreement | CUSUM (cumulative sum) over the threshold (section 7.2) | Switch to the previous version | Sample |

The baseline flag rate is $0.05\times1+0.95\times1/12=12.9\%$. The band is three standard deviations at 2,739 receipts a day. The metric needs no labels, but it cannot detect a small worsening in missed audits. An FN rate rising from 0 to 6% lowers the flag rate by only 0.3 percentage points, inside normal noise.

### [Senior] Example: OpenAI rolled back a GPT-4o update

The facts below come from OpenAI's [Expanding on what we missed with sycophancy](https://openai.com/index/expanding-on-sycophancy/) (2025-05-02).

Symptom: A model update made answers noticeably more eager to please the user. OpenAI began rolling it back on April 28, 2025. The post says: "The full rollback took around 24 hours to manage stability and avoid introducing new issues across the deployment."

Cause: Offline evals "generally looked good", and a small set of users in A/B tests also said they liked it. Some expert testers reported that the behavior "felt" slightly off, and the team launched anyway. The post admits: "We also didn't have specific deployment evaluations tracking sycophancy."

Lessons for this case (my design):

1. A rollback takes time, so the trigger must count that time into exposure.
2. Qualitative human doubts must be written into the go-live verdict and must be able to block a release on their own.
3. Behavior that no metric covers will not raise an alert.

For an incident caused by the deployment step itself (Knight Capital), see [4. Go live](4-go-live.md).

## 5. [Junior] Training users and changing the way of working

### 5.1 Training content

The method lists four things users must know: what the system does, what it does not do, how to escalate and how to override. The receipt case fits on one training page (my design):

1. The system recommends whether to audit, based on four rules. It does not handle expense categories or payment.
2. It is known to miss handwritten notes and small fees that are hard to read. When there is handwriting, look at the original image.
3. To override a recommendation, pick a reason code and submit. No manager approval is needed.
4. When the same kind of error appears three times in one day, notify the person on call directly.

### 5.2 Reading the override rate

Overriding is expected behavior, and the method requires the training to say so plainly. A falling override rate has two explanations. The same [AI Engineer write-up](https://ai.engineer/talks/-a2oTS9J67U-agent-works-does-anyone-trust-it) notes that "fewer overrides may reflect better output, or they may reflect shallower human review."

To tell them apart, read the planted-error catch rate of section 3.4 together with review time per case:

- Override rate falls and catch rate holds: the output got better.
- Override rate and catch rate fall together: the review got shallower.

### 5.3 [Mid] Resistance to adoption

The method notes that explaining how the system works often does not change how people work.

The experiments of [Dietvorst, Simmons and Massey (2015)](https://doi.org/10.1037/xge0000033) found that people who saw an algorithm err were especially likely to abandon it. They did so even when it outperformed human forecasters. A [follow-up study by the same authors (2018)](https://doi.org/10.1287/mnsc.2016.2643) let participants modify the algorithm's forecasts, even slightly. They were then clearly more willing to use it, and they performed better.

For the receipt case, the review screen should let a reviewer change the decision directly. Offering only accept or return is too little (inference).

An assistive tool affects people of different experience differently. [Brynjolfsson, Li and Raymond](https://arxiv.org/abs/2304.11771) studied 5,172 customer support agents. With a generative AI assistant, issues resolved per hour rose 15% on average. Less experienced agents improved in both speed and quality. The most experienced gained a little speed and lost a little quality.

The study concerns customer support. It suggests separating training and outcome measurement by user group. That is also why the method asks for a message per group (inference).

## 6. [Mid] Handover and owner

### 6.1 Owner and deliverables

The method requires a named owner before launch. The goal is that people outside the original team can run and change the system. These are the deliverables and how to accept them (my design).

| Deliverable | Content | Acceptance test |
| --- | --- | --- |
| Version manifest | Model, prompt, rules, schema, thresholds and their commits | Rebuild the same version from the manifest |
| Eval set and graders | Stored in the customer's repository, with run commands | The new owner reproduces the same scores alone |
| Runbook | Steps organized by symptom | A person who did not build it completes one rollback by following it |
| Monitoring and alerts | Metric definitions, thresholds, recipients | Send a test alert and confirm receipt |
| Permissions and credentials | Service accounts, expiry dates, how to rotate | Customer staff rotate them once |
| Deprecation list | External services depended on and their shutdown dates | Check against official announcements each quarter |

Google SRE uses a Production Readiness Review as the precondition for an SRE team to take on operational responsibility for a service. The people taking over are trained during the review. The same principle applies to handover to a customer. Handover passes when the new owner can do the task. Reading the documents does not pass it.

Cohere's [engineering post](https://cohere.com/blog/forward-deployed-engineers-capability-building) (2026-08-27) describes the failed outcome as "the enterprise may end up owning the deployment but not the capability to operate it."

### 6.2 Handing over temporary fixes

In [a talk](https://ai.engineer/talks/1OMHGsUZiqA-forward-deployed-engineering-is-done-kepler), Vinoo Ganesh of Kepler gives an example. A temporary Groovy script written to preserve data had spread 12 months later to several deployments inside a customer of nearly 100,000 people. He advises three questions when you set support boundaries:

1. Could it cause a 2 a.m. call six months from now?
2. Does the immediate mitigation add maintenance cost that accumulates?
3. Who takes over when the engineer leaves?

So the handover checklist should list every temporary fix, with its removal condition and its owner (my design).

### 6.3 Keeping the SOP in sync

The method requires the agent's instructions to change when the procedure changes, so that nobody follows old and new rules at once. The reverse also holds: rulings that domain experts make during the build go back into the SOP. In the receipt case, one ruling is whether a snow brush counts as a travel expense. That ruling belongs in the accounting department's rules, and a copy in the prompt alone is not enough.

Sandipan Bhaumik gives a field case in an AI Engineer [talk](https://www.ai.engineer/talks/ObTPqBGsEbA-production-ai-playbook-deploying-agents). In week 6 after launch, a policy update never reached the knowledge base, and accuracy fell from 87% to 81%. The dashboard flagged the drop within four hours. The team recovered within two days and added three test cases.

To prevent this kind of problem, give the rule text a single source (my design). Store the audit rules as a versioned file. Generate both the prompt and the SOP document from it. A change to the file triggers the regression evals.

## 7. [Mid] Monitoring

### 7.1 What to measure

| Metric | Data source | Needs labels | Question answered |
| --- | --- | --- | --- |
| Parse failure rate, latency, error codes | All traffic | No | Is the service running? |
| Flag rate, missing rate per field, input type mix | All traffic | No | Are inputs or outputs drifting? |
| Spot-check disagreement rate | Sampled review | Yes | Are decisions still correct? |
| Regression eval pass rate | Fixed eval set | Labeled in advance | Did a change break an existing ability? |
| Cost per case | Bills and token usage | No | Does it exceed the cost model? |

The drift and cost-per-case alerts that the method names are in the second and fifth rows. With the source's constants, processing after the revision costs 0.003 USD per receipt, or 3,000 USD a year. A doubled cost per case is small money, but it is often an early sign of a retry loop or a growing prompt (inference).

Some degradation escapes a fixed eval set and needs signals from production traffic. The example after section 7.3 shows this.

### 7.2 False alarms and detection days of alert rules

Four quantities describe an alert rule. The SRE Workbook defines precision as the share of detected events that are significant. It defines recall as the share of significant events that are detected. It adds detection time and reset time.

Assume 100 random spot checks a day, a normal disagreement rate of 8% and a degraded rate of 14% (assumption). The first rule fires when the disagreements of a single day exceed a fixed count. The second is CUSUM: add up the log likelihood ratio day by day, and reset to zero when it goes negative:

$$s_t=\max\left(0,\;s_{t-1}+x_t\ln\frac{p_1}{p_0}+(n-x_t)\ln\frac{1-p_1}{1-p_0}\right)$$

Here $x_t$ is the number of disagreements on day $t$ and $n=100$. The alert fires when $s_t>h$. CUSUM keeps the evidence of several slightly high days in a row, which a single-day threshold throws away.

| Rule | False alarms per year | Mean days to detect after degradation |
| --- | --- | --- |
| Single day ≥ 13 | 20.4 | 1.5 |
| Single day ≥ 15 | 4.9 | 2.3 |
| Single day ≥ 17 | 0.9 | 4.3 |
| CUSUM $h=3$ | 3.26 | 2.3 |
| CUSUM $h=5$ | 0.44 | 3.2 |

At a similar detection time, CUSUM with $h=3$ raises fewer false alarms than the single-day threshold of 15. With $h=5$ false alarms come about once every two years, and detection is one day faster than the threshold of 17. The choice of threshold depends on the cost of handling a false alarm and the damage of each extra day.

### 7.3 What random sampling cannot see

With 100 random receipts a day and a 3% FN rate, you expect to see 0.15 missed audits a day, about one every 6.7 days. If the FN rate doubles to 6%, you see about one every 3.3 days. At this sample size, detecting a worsening in missed audits takes weeks. Three additions can help (my design):

1. Recheck amount and total rules by code, covering all traffic.
2. Sample more heavily from high-risk strata such as handwritten notes, blurry images and new suppliers. Weight by stratum share when you estimate overall rates.
3. Take in downstream signals, such as later audit findings and employee complaints.

### [Senior] Example: quality degradation that evals did not catch

The facts below come from Anthropic's [A postmortem of three recent issues](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues) (2025-09-17).

Symptom: Users reported that Claude's answer quality had dropped. The first of three infrastructure bugs affected 0.8% of Sonnet 4 requests from August 5. After a load balancing change on August 29, it affected 16% in the worst hour on August 31.

Cause: The company relied on benchmarks, safety evals, performance metrics and canaries. The post says: "The evaluations we ran simply didn't capture the degradation users were reporting, in part because Claude often recovers well from isolated mistakes."

Response: The company added quality evals that run continuously on the live production system, and improved its tools for tracing problems from user feedback.

For an FDE this means that fixed eval sets and offline evals cannot replace measurement on production traffic. User reports need an intake channel and an owner.

## 8. [Junior] Incident handling

### 8.1 Definitions set in advance

The SRE Book advises declaring an incident early, and gives three questions:

- Do you need to involve a second team?
- Is the outage visible to customers?
- Is it still unsolved after an hour of concentrated analysis?

A yes to any one of them means you declare. The book also requires that only the operations team modify the system during an incident. At a shift change, the next commander explicitly confirms the handover.

Severity levels for the receipt case (my design):

| Level | Condition | Response |
| --- | --- | --- |
| S1 | Personal data leak, or many receipts wrongly passed and already paid | Stop the system at once, notify the customer's manager and security |
| S2 | Any rollback condition is met | The person on call rolls back and notifies the owner the same day |
| S3 | A single wrong case, or a performance drop | Queue it for the next release |

### 8.2 Writing the runbook

A runbook is for people under pressure, so organize it by symptom. Each entry contains:

1. how to confirm the symptom
2. the first action to stop the damage
3. the full commands
4. how to confirm that the damage has stopped
5. when to escalate

The first entry for the receipt case:

- Symptom: a spot-check alert.
- First freeze any expansion of the share. Pull the day's disagreement cases and see whether they cluster on one field.
- If you cannot attribute the cause within 30 minutes, switch to the previous version.
- After switching, run the fixed eval set once to confirm the version. List the cases from the affected period for rechecking.

### 8.3 Postmortem and feedback

The SRE Book defines a postmortem as a written record of an incident. It covers the impact, mitigation actions, root causes and follow-ups that prevent recurrence. It requires defining when one must be written before any incident happens. Reviews are blameless and assign no fault to people or teams.

The method requires errors found by reviewers to enter the golden dataset, so that the next change is tested against them. Figure 2 shows this loop.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_fde_ch05_loop.png" width="2000" height="782" alt="Operations loop from the live agent through sampled QA, evals and release, then back" class="pb-diagram" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> The operations loop. See that a live error becomes a case in the fixed eval set, and every later change must pass it.</figcaption>
</figure>

An incident closes (my design) only with at least one new test case, plus an alert or check that would catch it earlier. An incident without a test case can recur unchanged in the next revision.

## 9. [Senior] Model upgrades and change management

### 9.1 The role of regression evals

Anthropic's [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) separates capability evals from regression evals. A regression eval answers "Does the agent still handle all the tasks it used to?" Its pass rate should be near 100%. The method holds that with an eval set, a model upgrade can be treated as a routine change instead of a project.

### 9.2 Upgrading is not optional

Providers retire models. Anthropic's [deprecation policy](https://platform.claude.com/docs/en/about-claude/model-deprecations) gives at least 60 days of notice for publicly released models, and requests fail after retirement. Use through Bedrock or Google Cloud follows each platform's own schedule.

A remote model can also change behavior while it is still available. [Chen, Zaharia and Zou](https://arxiv.org/abs/2307.09009) measured GPT-4 under the same service name on a prime number task. Accuracy fell from 84% in March 2023 to 51% in June.

### [Senior] Example: the case's models and tools all have shutdown dates

Symptom: According to OpenAI's [deprecations page](https://developers.openai.com/api/docs/deprecations) (accessed 2026-12-23):

- o4-mini, used by the first prototype, was shut down on 2026-10-23.
- gpt-4.1-mini, used after the revision, was announced as deprecated on 2026-10-14. It shuts down on 2027-01-14, 22 days from now. The suggested replacement is gpt-6-luna.
- The Evals API and dashboard that the source used were shut down on 2026-11-30.

Cause: The provider decides the lifetime of models and hosted tools, and it is shorter than the life of an enterprise process system.

Response: For a receipt system handed over today, the first job is model migration (my design):

1. In the customer's repository, confirm that the golden dataset and graders run without the original eval platform.
2. Run the full eval set on the replacement model, and compare case by case with the current version.
3. Have domain experts rule on the cases that differ.
4. Pass the chapter 4 gate, then launch as a canary.
5. If it has not passed by the deadline, switch back to the manual process.

The [source](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) itself records what happened when it changed models. After it moved to a cheaper model, the audit decisions improved overall, but the regression on the snow brush case came back ("the snowbroom again"). A replacement model with a higher average score still needs a case-by-case check of what went from right to wrong.

### 9.3 Change classes

The method requires changes to prompts, tools or models to go through the company's existing release process. Different changes need different verification (my design):

| Change | Regression | Paired comparison on holdout set | Canary | Re-sign-off |
| --- | --- | --- | --- | --- |
| Monitoring threshold, text fix | Yes | No | No | Owner |
| Prompt, few-shot examples, tools | Yes | Yes | Yes | Owner and business |
| Model, audit rules, data source | Yes | Yes | Yes | Full sign-off per chapter 4 |

Grant's talk argues that any change to the prompt, base model or source APIs needs full revalidation before production use resumes. That is stricter than the table. Regulated customers should take the stricter of the two as their rules require. MAS §5.24 says alerts and significant changes may also trigger revalidation.

## 10. [Senior] Retirement

The fifth stage ends when the system is retired, and retirement needs a plan. NIST AI RMF GOVERN 1.7 requires procedures for safely decommissioning AI systems. MAS §5.26 also covers retirement.

The retirement checklist for the receipt case (my design):

- Confirm the capacity of the replacement process.
- Decide how long to keep decision records and receipt images.
- Revoke service accounts and API keys.
- Turn off schedules and alerts.
- Leave rulings and SOP updates to the process that takes over.

Write the retirement conditions at launch, for example two quarters in a row with actual annual cost above the manual process. With the source's cost formula, the revised version breaks even when $1.9f_p+1.4f_n\le0.277$. You can plug in the rates estimated by monitoring directly.

## Costs and limitations

1. Reducing review depends on human labels. Reviewer time is the main cost and must be scheduled in the rollout plan.
2. The sample size and sampling formulas assume independent cases and a stable distribution. Receipts from one employee or supplier are correlated, so the effective sample is smaller than the count.
3. CSP-1 was designed for manufacturing inspection. Using it for review of model output is my analogy. The independence assumption fails when errors come in bursts.
4. The alert simulation uses assumed rates of 8% and 14%. Shadow mode must measure the real baseline.
5. Every added alert adds on-call load. Delete alerts that have no recipient.
6. The regulatory citations cover only NIST and MAS. Check other jurisdictions and industries separately.

## Chapter summary

The rollout plan sets the order in which the new system takes on work, and the evidence on which human review goes down. Rollback conditions must be specific enough for the person on call to act alone, and manual capacity must be kept.

Handover is accepted when the new owner can actually do the tasks. The owner holds the versions, the eval set and the runbook. Monitoring has two layers: unlabeled metrics on all traffic, and sampled review. Rare errors such as missed audits need extra means. Model retirement makes upgrades inevitable. Whether an upgrade is routine depends on whether the customer holds the eval set.

## Self-check

1. If the FN limit changes to 2% at the same confidence level, how many should-audit cases with zero misses do you need?
2. Under what conditions does the CSP-1 AOQL guarantee fail?
3. The flag rate stays at 12.9%. Can you conclude that missed audits have not worsened?
4. When does the canary share affect the damage before detection?

??? success "Answers"
    1. $\ln0.05/\ln0.98=148.3$, so you need 149.
    2. When reviewers cannot catch every error, or when errors are not independent. In the simulation with a 70% catch rate and a 14% error rate, the outgoing error rate is 4.67%, above 2.16%.
    3. No. An FN rate rising from 0 to 6% changes the flag rate by only 0.3 percentage points. Changes in FP and FN can also cancel out.
    4. When the review results needed for the verdict are delayed. With immediate review, the extra errors before detection stay at about $(p_1-p_0)n$.

## Lab 5: computing review reduction, alerts and canaries

### Required steps

1. Save the full `lab05.py` below and run it with `python3 -I lab05.py`. It needs only the Python standard library.
2. Check that the output matches the Expected output below.
3. Change `P1` from 0.14 to 0.11. Observe how detection days and canary sample size change, and explain the direction.
4. Rewrite the constants for your own project. Write a one-page rollout plan: review gates, a rollback condition table, alert rules and manual fallback capacity.

The core function is below.

```{ .python .wrap }
def csp1_theory(p, i, f):
    q = 1 - p
    u = (1 - q**i) / (p * q**i)          # items screened 100% per cycle
    v = 1 / (f * p)                      # items passing while sampling per cycle
    afi = (u + f * v) / (u + v)
    return afi, p * (1 - afi)
```

??? note "Full lab05.py"
    The script's `csp1_theory` uses an algebraically equal one-line form of the function above.

    ```{ .python .wrap }
    """Lab 5: sustaining the receipt audit agent. Standard library only.

    Canon (OpenAI Cookbook, Eval Driven System Design): 1,000,000 receipts a year,
    5% need an audit, an audit costs 2 USD, a missed audit 30 USD. Daily volume,
    review counts and alarm thresholds below are assumptions of this lab.
    """
    import math
    import random

    DAILY = 1_000_000 // 365          # receipts per day
    POS = 0.05                        # share of receipts that need an audit
    P0, P1 = 0.08, 0.14               # assumed reviewer disagreement: normal, degraded


    def pmf(k, n, p):
        return math.comb(n, k) * p**k * (1 - p) ** (n - k)


    def tail(k, n, p):
        """P(X >= k)."""
        return max(0.0, 1.0 - sum(pmf(i, n, p) for i in range(k)))


    def upper(x, n, conf=0.95):
        """One-sided Clopper-Pearson upper bound."""
        lo, hi = x / n, 1.0
        for _ in range(50):
            mid = (lo + hi) / 2
            if 1 - tail(x + 1, n, mid) > 1 - conf:
                lo = mid
            else:
                hi = mid
        return hi


    def gate():
        print("-- 1. Evidence needed to stop reviewing everything --")
        print("limit on miss rate 3% (95% one-sided upper bound)")
        print("misses  positives_needed  receipts_needed  days_of_volume")
        for x in (0, 1, 2, 5):
            n = max(x + 1, 1)
            while upper(x, n) > 0.03:
                n += 1
            print(f"{x:>6}  {n:>16}  {n / POS:>15.0f}  {n / POS / DAILY:>14.1f}")
        print("chance of passing the zero-miss gate (99 positives) by true miss rate:")
        for p in (0.001, 0.005, 0.015, 0.03):
            print(f"  true {p:>6.1%}: {(1 - p) ** 99:>6.1%}")


    def csp1_theory(p, i, f):
        q = 1 - p
        afi = f / (f + (1 - f) * q**i)
        return afi, p * (1 - afi)


    def csp1_sim(p, i, f, catch, n=1_000_000, seed=1):
        """catch = probability that a reviewer notices an error that is in front of them."""
        rng = random.Random(seed)
        run, screening, seen, out = 0, True, 0, 0
        for _ in range(n):
            bad = rng.random() < p
            look = screening or rng.random() < f
            found = look and bad and rng.random() < catch
            seen += look
            out += bad and not found
            if found:
                run, screening = 0, True
            elif look and screening:
                run += 1
                if run >= i:
                    screening = False
        return seen / n, out / n


    def csp1():
        i, f = 50, 0.10
        print("\n-- 2. CSP-1 continuous sampling, i=50, f=10% --")
        print("error_p  AFI_theory  AFI_sim  outgoing_theory  outgoing_sim  outgoing_sim_catch70")
        for p in (0.005, 0.02, 0.04, 0.08, 0.14):
            a, o = csp1_theory(p, i, f)
            a1, o1 = csp1_sim(p, i, f, 1.0)
            _, o7 = csp1_sim(p, i, f, 0.7)
            print(f"{p:>7.1%}  {a:>10.1%}  {a1:>7.1%}  {o:>15.2%}  {o1:>12.2%}  {o7:>20.2%}")
        worst = max((csp1_theory(k / 10000, i, f)[1], k / 10000) for k in range(1, 3000))
        print(f"AOQL (worst outgoing error over all p): {worst[0]:.2%} at p={worst[1]:.2%}")


    def cusum_run(p, h, n, rng, limit=100_000):
        up = math.log(P1 / P0)
        down = math.log((1 - P1) / (1 - P0))
        s = 0.0
        for day in range(1, limit + 1):
            x = sum(rng.random() < p for _ in range(n))
            s = max(0.0, s + x * up + (n - x) * down)
            if s > h:
                return day
        return limit


    def alarms():
        n = 100
        print(f"\n-- 3. Alarm rules on {n} reviewed receipts a day, normal {P0:.0%}, degraded {P1:.0%} --")
        print("rule               false_alarms_per_year  mean_days_to_detect")
        for k in (13, 15, 17):
            print(f"daily count >= {k:<3}  {365 * tail(k, n, P0):>21.1f}  {1 / tail(k, n, P1):>19.1f}")
        for h in (3.0, 5.0):
            rng = random.Random(2)
            a0 = sum(cusum_run(P0, h, n, rng) for _ in range(300)) / 300
            a1 = sum(cusum_run(P1, h, n, rng) for _ in range(2000)) / 2000
            print(f"CUSUM h={h:<4}        {365 / a0:>21.2f}  {a1:>19.1f}")
        print("missed audits seen by a random sample of 100 a day:")
        for fn in (0.03, 0.06):
            per_day = n * POS * fn
            print(f"  miss rate {fn:.0%}: {per_day:.2f} a day, one every {1 / per_day:.1f} days")


    def canary():
        n = 1
        while True:
            k = next(k for k in range(n + 2) if tail(k, n, P0) <= 0.05)
            if tail(k, n, P1) >= 0.80:
                break
            n += 1
        extra = P1 - P0
        print("\n-- 4. Canary share, every canary receipt reviewed --")
        print(f"smallest sample: n={n}, stop when disagreements >= {k} "
              f"(false stop {tail(k, n, P0):.1%}, detection {tail(k, n, P1):.1%})")
        print("share  days_to_fill  extra_errors_lag0  extra_errors_lag3days")
        for s in (0.01, 0.05, 0.25, 1.0):
            days = n / (s * DAILY)
            lag0 = extra * n
            lag3 = extra * s * DAILY * (days + 3)
            print(f"{s:>5.0%}  {days:>12.2f}  {lag0:>17.0f}  {lag3:>21.0f}")


    def planted():
        print("\n-- 5. Planted errors: share caught by reviewers, 95% Wilson interval --")
        for k, n in ((16, 20), (40, 50), (80, 100)):
            p, z = k / n, 1.96
            d = 1 + z * z / n
            mid = (p + z * z / (2 * n)) / d
            half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
            print(f"caught {k:>2} of {n:>3}: {mid - half:.0%} to {mid + half:.0%}")


    if __name__ == "__main__":
        gate()
        csp1()
        alarms()
        canary()
        planted()
    ```

### Expected output (from a real run)

```{ .text .wrap }
-- 1. Evidence needed to stop reviewing everything --
limit on miss rate 3% (95% one-sided upper bound)
misses  positives_needed  receipts_needed  days_of_volume
     0                99             1980             0.7
     1               157             3140             1.1
     2               208             4160             1.5
     5               348             6960             2.5
chance of passing the zero-miss gate (99 positives) by true miss rate:
  true   0.1%:  90.6%
  true   0.5%:  60.9%
  true   1.5%:  22.4%
  true   3.0%:   4.9%

-- 2. CSP-1 continuous sampling, i=50, f=10% --
error_p  AFI_theory  AFI_sim  outgoing_theory  outgoing_sim  outgoing_sim_catch70
   0.5%       12.5%    12.6%            0.44%         0.43%                 0.45%
   2.0%       23.4%    23.4%            1.53%         1.54%                 1.73%
   4.0%       46.1%    46.8%            2.16%         2.15%                 3.12%
   8.0%       87.8%    87.9%            0.98%         0.98%                 4.26%
  14.0%       99.5%    99.4%            0.07%         0.08%                 4.67%
AOQL (worst outgoing error over all p): 2.16% at p=4.08%

-- 3. Alarm rules on 100 reviewed receipts a day, normal 8%, degraded 14% --
rule               false_alarms_per_year  mean_days_to_detect
daily count >= 13                    20.4                  1.5
daily count >= 15                     4.9                  2.3
daily count >= 17                     0.9                  4.3
CUSUM h=3.0                          3.26                  2.3
CUSUM h=5.0                          0.44                  3.2
missed audits seen by a random sample of 100 a day:
  miss rate 3%: 0.15 a day, one every 6.7 days
  miss rate 6%: 0.30 a day, one every 3.3 days

-- 4. Canary share, every canary receipt reviewed --
smallest sample: n=167, stop when disagreements >= 20 (false stop 4.6%, detection 80.5%)
share  days_to_fill  extra_errors_lag0  extra_errors_lag3days
   1%          6.10                 10                     15
   5%          1.22                 10                     35
  25%          0.24                 10                    133
 100%          0.06                 10                    503

-- 5. Planted errors: share caught by reviewers, 95% Wilson interval --
caught 16 of  20: 58% to 92%
caught 40 of  50: 67% to 89%
caught 80 of 100: 71% to 87%
```

### How to check

1. The 99 in part 1 equals $\lceil\ln0.05/\ln0.97\rceil$.
2. In part 2, simulation and formula should differ by less than 1 percentage point.
3. The random seeds are fixed, so a rerun should give identical digits.

## Sources

| Source | Used here for |
| --- | --- |
| [Anthropic, How Anthropic's engineers turn ideas into AI agents](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) | Main framework: steps 12 and 13 |
| [OpenAI Cookbook, Eval Driven System Design](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) | Case, cost constants, observed errors |
| [Google SRE Workbook, Canarying Releases](https://sre.google/workbook/canarying-releases/) | Canary definition and limits |
| [Google SRE Workbook, Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/) | How to evaluate alerts |
| [Google SRE Book, Managing Incidents](https://sre.google/sre-book/managing-incidents/) | Incident declaration and command |
| [Google SRE Book, Postmortem Culture](https://sre.google/sre-book/postmortem-culture/) | Postmortems |
| [Google SRE Book, The Evolving SRE Engagement Model](https://sre.google/sre-book/evolving-sre-engagement-model/) | Production Readiness Review |
| [Hryniewicz, Acceptance sampling of discrete continuous processes](https://www.wit.edu.pl/dokumenty/wydawnictwa_naukowe/zeszyty_naukowe_WITZ_04/002_Hryniewicz-WITZ-jwo.pdf) | CSP-1 (I did not obtain Dodge's 1943 original) |
| [NIST AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) | MANAGE 2.4, GOVERN 1.7 |
| [MAS, Guidelines on AI Risk Management](https://www.mas.gov.sg/-/media/mas-media-library/regulation/guidelines/bd/guidelines-on-artificial-intelligence-risk-management-for-financial-institutions/guidelines-on-artificial-intelligence-risk-management.pdf) | Monitoring, rollback, revalidation, retirement (applies in phases from 2027-10-07) |
| [Goddard et al., Automation bias: a systematic review](https://pmc.ncbi.nlm.nih.gov/articles/PMC3240751/) | Automation bias |
| [Wolfe et al., Rare items often missed in visual searches](https://doi.org/10.1038/435439a) | Rare targets |
| [Dietvorst et al. 2015](https://doi.org/10.1037/xge0000033), [2018](https://doi.org/10.1287/mnsc.2016.2643) | Algorithm aversion |
| [Brynjolfsson et al., Generative AI at Work](https://arxiv.org/abs/2304.11771) | Experience and the effect of assistance |
| [OpenAI, Expanding on what we missed with sycophancy](https://openai.com/index/expanding-on-sycophancy/) | Rollback case |
| [Anthropic, A postmortem of three recent issues](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues) | Monitoring case |
| [Anthropic, Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) | Regression evals |
| [Claude Platform, Model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) | Deprecation policy |
| [OpenAI API, Deprecations](https://developers.openai.com/api/docs/deprecations) | Shutdown dates of the case's models |
| [Chen et al., How is ChatGPT's behavior changing over time?](https://arxiv.org/abs/2307.09009) | Behavior drift |
| AI Engineer talks ([Grant](https://ai.engineer/talks/-a2oTS9J67U-agent-works-does-anyone-trust-it), [Bhaumik](https://www.ai.engineer/talks/ObTPqBGsEbA-production-ai-playbook-deploying-agents), [Ganesh](https://ai.engineer/talks/1OMHGsUZiqA-forward-deployed-engineering-is-done-kepler)) | Practitioner experience |
| [Cohere, Forward deployed engineers and capability building](https://cohere.com/blog/forward-deployed-engineers-capability-building) | Handover |

Further reading in this series: [3. Build, evaluate, prove in production](3-build-evaluate.md) explains eval sets and shadow mode. [4. Go live](4-go-live.md) explains gates and sign-off. [Appendix. Product feedback and mentoring](appendix.md) discusses how field experience can reach beyond one customer.
