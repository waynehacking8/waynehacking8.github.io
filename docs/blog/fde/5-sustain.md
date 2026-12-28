---
description: "Stage five of an FDE engagement: roll the agent out, reduce human review on evidence, define rollback triggers, hand over ownership, monitor, handle incidents, upgrade models and retire. Includes sample-size calculations and a runnable lab."
date: "2026-12-23"
updated: "2026-12-28"
language: "en"
hero: watched
image: "https://wayne.is-a.dev/assets/blog/forward-deployed-engineering/cover-anthropic.png"
tags:
  - Agents
  - Evals
---
# 5. Sustain

After the go-live decision is signed, the system starts to handle real receipts, and the FDE's job changes from building it to keeping it right. That is hard because nobody sees the correct answer for most receipts, providers retire models, and the team that built the system moves on. This chapter shows how to widen the system's share of the work on evidence and notice when it goes wrong. It also shows how to hand it to a customer who can run it alone.

It covers Sustain, the fifth phase of Anthropic's method, which is step 12 (plan the rollout) and step 13 (maintain the agent). It starts from the decision record and rollback conditions of [4. Go live](4-go-live.md) and the eval set of [3. Build, evaluate, prove in production](3-build-evaluate.md). It ends with a rollout plan, a way back, handover documents, alerts, and procedures for incidents and model changes. The [overview](../forward-deployed-engineering.md) introduces the book.

After launch the system runs as a loop. The agent decides on receipts, while people review a random sample and every doubtful case. Their corrections show how often the agent is wrong, and alerts watch that rate. Each real error becomes a test case. A change to the prompt, model or policy must pass all the cases before it ships. It then reaches a small share of traffic first, with a way back.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_sustain_loop.svg" alt="Operations loop from the live agent through the human review queue, evals and release, then back">
  <figcaption><strong>Figure 1.</strong> The operations loop. See that a live error becomes a case in the fixed eval set, and every later change must pass it.</figcaption>
</figure>

The sections follow that loop. Sections 2 to 5 (step 12) widen the traffic, reduce review, cut over and train users. Sections 6 to 10 (step 13) hand over, watch for errors, handle incidents, change models and retire the system. Unlike the four stages before it, this one lasts until the system is retired.

All simulations and intervals in this chapter come from the Lab 5 program at the end.

## 1. [Junior] The method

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

### 1.2 Terms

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
| critical path | The chain of tasks that stops when one person is missing |

The numbers come from [the running case](../forward-deployed-engineering.md#the-running-case): about 2,739 receipts a day, of which 5% need audit.

[Chapter 4](4-go-live.md) ended at HOLD. This chapter follows the branch of [its illustration](4-go-live.md#illustration-how-the-hold-could-end) in which the system passes (assumption).

## 2. [Junior] Rollout order (step 12)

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

Those two come later because no recheck by code can catch their errors. The source's revised prompts still missed one handwritten X, and its cheaper model misjudged the snow brush again. A 0.35 USD fee also went unread, but the sum check caught the gap and only added an audit.

### 2.2 [Mid] Canary share and sample

Google's [SRE Workbook](https://sre.google/workbook/canarying-releases/) defines canarying as "a partial and time-limited deployment of a change in a service and its evaluation". The share limits exposure. In the book's example, a new version with a 20% error rate that receives 5% of traffic gives a 1% overall error rate. In general, the added overall error rate equals the traffic share times the extra error rate of the new version.

The share limits the damage, but the number of reviewed cases decides whether you can reach a verdict. A disagreement is a receipt where the reviewer decides differently from the system. Suppose 8 in 100 disagree normally and 14 in 100 is too many (assumption).

Lab 5 looks for the smallest review that separates the two. It finds 167 canary cases, with a stop at 20 disagreements. That rule stops a healthy version less than 5% of the time and catches a bad one more than 80% of the time.

A bad version makes 6 extra errors per 100 cases, so about 10 by the time 167 verdicts are in. A smaller share only takes longer to collect them. Late reviews are different, because the new version keeps taking traffic while you wait. At a 25% share and a 3-day delay, it handles 2,054 more receipts after the 167. Together that is 2,221 receipts, and 6 in 100 of them is 133 extra errors.

| Canary share | Days to collect 167 cases | Extra errors (immediate review) | Extra errors (review delayed 3 days) |
| --- | --- | --- | --- |
| 1% | 6.10 | 10 | 15 |
| 5% | 1.22 | 10 | 35 |
| 25% | 0.24 | 10 | 133 |
| 100% | 0.06 | 10 | 503 |

So the longer reviews take, the more a small share is worth. When the verdict arrives at once, a larger share reaches it sooner without adding damage.

Two more limits apply:

- For batch-like systems, the SRE Workbook says a canary should last at least as long as one work unit. If receipts have a month-end job, a two-day run never sees the month-end mix (inference).
- The [book](https://sre.google/workbook/canarying-releases/) also "strongly advise running only one canary deployment at a time". With two at once, you cannot tell which one produced a signal.

Comparing metrics from before and after a launch is unreliable, because the [book](https://sre.google/workbook/canarying-releases/) notes that "time is one of the biggest sources of change in observed metrics". The old and new versions should therefore each handle part of the traffic in the same period.

### 2.3 What shadow mode can and cannot show

Shadow mode lets the system process real cases without any effect, which makes it the safest way to collect labeled data. [3. Build, evaluate, prove in production](3-build-evaluate.md) describes the method. Because nothing acts on the output, it cannot measure two things:

1. How users behave after they see the system's output, for example whether reviewers accept it without checking.
2. Stateful side effects, such as downstream processing after a write to the audit queue.

The SRE Workbook also says that traffic teeing is not enough to identify risk in stateful systems.

## 3. [Mid] Reducing human review (step 12)

### 3.1 Stages of review

In her AI Engineer talk [The agent works. Does anyone trust it?](https://ai.engineer/talks/-a2oTS9J67U-agent-works-does-anyone-trust-it), practitioner Michele Grant splits review into four stages:

1. Shadow mode.
2. Review of every draft.
3. Review of flagged cases plus a random sample of clean cases.
4. Review of high-risk cases only, with periodic independent sampling.

Figure 2 rewrites this order as a rollout path for the receipt case (my design), where every gate needs evidence agreed in advance.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_sustain_rollout.svg" alt="Four gated review stages, with an alarm path to a rollback trigger and the last good state">
  <figcaption><strong>Figure 2.</strong> Review reduction and rollback. See that each cut in review passes a gate, while an alarm goes straight back to the last good state.</figcaption>
</figure>

The AI Engineer write-up of that talk says: "Reviewing only the flagged set cannot reveal those omissions." Missed audits sit among the cases the system did not flag, so every stage must keep a random sample of clean cases.

### 3.2 Evidence needed to reduce review

The question for this gate is how many receipts that need audit the system must catch before you believe it misses few of them. Suppose the highest miss rate you accept is 3%, the rate of the current manual process. A system that truly misses 3% would still catch 99 such receipts in a row only 4.9% of the time. So 99 catches with no miss show, with 95% confidence, that the miss rate is below 3%. [Chapter 1](1-prioritize.md#66-uncertainty) explains why no misses is not a miss rate of zero.

Since 5% of receipts need audit, finding 99 of them means reviewing about 1,980 receipts one by one, under one day of traffic. A gate that tolerates some misses needs a larger sample.

| Misses tolerated | Should-audit cases | Receipts | Days of traffic |
| --- | --- | --- | --- |
| 0 | 99 | 1,980 | 0.7 |
| 1 | 157 | 3,140 | 1.1 |
| 2 | 208 | 4,160 | 1.5 |
| 5 | 348 | 6,960 | 2.5 |

Reviewer time is what limits progress, because one day of traffic supplies enough cases but a person must judge and record each one independently.

A zero-failure gate also blocks systems that are good enough:

| True FN rate | Probability of passing 99 cases with zero misses |
| --- | --- |
| 0.1% | 90.6% |
| 0.5% | 60.9% |
| 1.5% | 22.4% |
| 3.0% | 4.9% |

A system whose true FN rate is half the limit passes only 22.4% of the time. So choose a plan with more room before you see any data, such as the 208-case plan that tolerates 2 misses. Do not run it as a retry after the zero-miss gate fails. At a 3% miss rate, the retry raises false passes from 4.9% to about 9.6%. A rule relaxed after seeing the data no longer gives 95% confidence.

### 3.3 [Senior] Continuous sampling

A gate is a one-time verdict, while quality keeps changing after launch. Manufacturing answers this with continuous sampling plans. H. F. Dodge proposed the rule called CSP-1 in 1943. I quote it from [Hryniewicz's review](https://www.wit.edu.pl/dokumenty/wydawnictwa_naukowe/zeszyty_naukowe_WITZ_04/002_Hryniewicz-WITZ-jwo.pdf):

1. Inspect every item until a set number in a row are good.
2. Then inspect only a random fraction.
3. When a sampled item is bad, return to step 1.

Here the rule asks for 50 clean receipts in a row and then samples 10%. The table shows the share that people end up inspecting, and the share of bad decisions that still gets through.

| System error rate | Fraction inspected (formula) | Fraction inspected (simulation) | Outgoing error rate (formula) | When reviewers catch only 70% |
| --- | --- | --- | --- | --- |
| 0.5% | 12.5% | 12.6% | 0.44% | 0.45% |
| 2% | 23.4% | 23.4% | 1.53% | 1.73% |
| 4% | 46.1% | 46.8% | 2.16% | 3.12% |
| 8% | 87.8% | 87.9% | 0.98% | 4.26% |
| 14% | 99.5% | 99.4% | 0.07% | 4.67% |

The rule saves effort when quality is good and returns to full inspection when quality is bad. So the share that gets through has a ceiling: at most 2.16%, reached when the system errs on 4.08% of items. That assumes reviewers catch every error. When they catch only 70%, a system that errs on 14% of items lets 4.67% through. The catch rate of your reviewers is therefore an input to the design, and you must measure it.

The picture below runs the rule. Change how often the system is wrong and how many errors the reviewers catch.

<!-- scene: sampling -->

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

Rare targets cause another problem, because the visual search experiments of [Wolfe et al. (2005)](https://doi.org/10.1038/435439a) found that observers often miss a target they seldom meet. Missed audits appear very rarely in the receipt review queue (inference). Section 5.9 of the MAS guidelines also asks financial institutions to consider automation bias and decision fatigue as AI use grows in speed and scale.

To measure the catch rate, mix cases with known errors into the review queue (my design). The number planted sets the precision of the conclusion. [3. Build, evaluate, prove in production](3-build-evaluate.md) gives the catch rate intervals for 20, 50 and 100 cases.

Get the review team manager's consent before planting. Planted cases must never enter the official accounting or audit records.

## 4. [Junior] Cutover and rollback (step 12)

### 4.1 Cases in progress at cutover

At the cutover moment some cases are already in the old process. The method requires the cutover plan to cover them. This table shows the handling for the receipt case (my design).

| State at cutover | Handling | Reason |
| --- | --- | --- |
| Uploaded, not yet decided | The old process finishes it | Avoids two records for one case |
| Sent to audit or under audit | Keep the original decision | Do not re-decide cases whose employee was already told |
| Uploaded after cutover | New system | Upload time is the only dividing line |
| Returned for more documents, then resubmitted | Decide by resubmission time | The form must keep the original case number |

Record which system version or which reviewer decided each receipt, because without that field a rollback cannot find the cases to check again.

### 4.2 Version unit and off switch

The thing you roll back is a set of versions: model name and snapshot, prompt, audit rule text, extraction schema and all thresholds. Rolling back only one of them can produce a combination that was never tested (inference).

Both regulators and standards expect this ability, and want it assigned and tested.

??? note "What MAS and NIST ask for"
    - MAS §5.25 lists the ability to roll back to a previous version as part of change management.
    - MAS §5.23 advises considering a kill switch or override mechanism for high-risk AI.
    - MAS §5.3 says high-risk use cases should have a contingency plan (such as a manual process), and the activation procedure of any kill switch should be tested regularly.
    - The [NIST AI RMF](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) (AI Risk Management Framework), MANAGE 2.4, requires a way to stop systems that stray from intended use, with responsibility assigned and communicated: "Mechanisms are in place and applied, and responsibilities are assigned and understood, to supersede, disengage, or deactivate AI systems that demonstrate performance or outcomes inconsistent with intended use."

A rollback has two destinations:

1. The previous version, when this change introduced the defect.
2. The manual process, when the cause is unknown or the previous version is also affected.

The second destination has a precondition that is easy to miss: the manual capacity must still exist. Months after the reviewers have moved to other work, nobody can take over 2,739 receipts a day (inference). The handover document should state how many people are available and how many cases they can process per day.

### 4.3 Rollback triggers

The method requires triggers specific enough for the person on call to act without a meeting. Such a condition has a metric, a threshold, an observation window, an action and an actor. These are the conditions for the receipt case (my design, thresholds are an assumption).

| Metric | Trigger | Action | Coverage |
| --- | --- | --- | --- |
| Rules code can recheck | Any receipt with an extracted amount over 50 USD that was not flagged | Switch to the previous version, list the day's cases for rechecking | All traffic |
| Extraction failures | Parse failures above 2% within one hour | New cases go to manual | All traffic |
| Flag rate | Daily flag rate outside 11.0% to 14.8% | Stop expanding the share, find the cause within one working day | All traffic |
| Spot-check disagreement | A running total of disagreements passes its limit (CUSUM, section 7.2) | Switch to the previous version | Sample |

The revised prototype flags all of the 5% that need audit and 1 in 12 of the rest, so the normal flag rate is 12.9%. The band around it is three standard deviations at 2,739 receipts a day. The flag rate needs no labels, but it cannot see a small rise in missed audits. A miss rate rising from 0 to 6% lowers it by only 0.3 percentage points, which is inside normal noise.

### [Senior] Example: OpenAI rolled back a GPT-4o update

The facts below come from OpenAI's [Expanding on what we missed with sycophancy](https://openai.com/index/expanding-on-sycophancy/) (2025-05-02).

Symptom: A model update made answers noticeably more eager to please the user. OpenAI began rolling it back on April 28, 2025. The post says: "The full rollback took around 24 hours to manage stability and avoid introducing new issues across the deployment."

Cause: Offline evals "generally looked good", and a small set of users in A/B tests also said they liked it. Some expert testers reported that the behavior "felt" slightly off, and the team launched anyway. The post admits: "We also didn't have specific deployment evaluations tracking sycophancy."

Lessons for this case (my design):

1. A rollback takes time, so the trigger must count that time into exposure.
2. Qualitative human doubts must be written into the go-live verdict and must be able to block a release on their own.
3. Behavior that no metric covers will not raise an alert.

For an incident caused by the deployment step itself (Knight Capital), see [4. Go live](4-go-live.md).

## 5. [Junior] Training users and changing the way of working (step 12)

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

The customer's engineers may see an outsider as a threat. Put their names on the first result, so that they have a reason to own it later (inference).

An assistive tool affects people of different experience differently. [Brynjolfsson, Li and Raymond](https://arxiv.org/abs/2304.11771) studied 5,172 customer support agents. With a generative AI assistant, issues resolved per hour rose 15% on average. Less experienced agents improved in both speed and quality. The most experienced gained a little speed and lost a little quality.

The study concerns customer support. It suggests separating training and outcome measurement by user group. That is also why the method asks for a message per group (inference).

## 6. [Mid] Handover and owner (step 13)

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

Vinoo Ganesh, who ran a field program for engineers at Palantir, gives [an example](https://latent.space/p/forward-deployed-engineer-best-practices/). He wrote a small Groovy script in an afternoon, to cover a customer's data retention job for a few days. A year later it ran across a customer of nearly 100,000 people. In all it stayed in production for [eighteen months](https://nextplayso.substack.com/p/the-definitive-guide-to-forward-deployed). In [a talk](https://ai.engineer/talks/1OMHGsUZiqA-forward-deployed-engineering-is-done-kepler) he advises three questions when you set support boundaries:

1. Could it cause a 2 a.m. call six months from now?
2. Does the immediate mitigation add maintenance cost that accumulates?
3. Who takes over when the engineer leaves?

His rule is to build every fix as if it will run for those eighteen months. So give each temporary fix four things before it runs (my design): a repository, an owner, a way to notice that it failed, and a condition for removing it. The handover checklist lists every fix with those four.

### 6.3 Keeping the SOP in sync

The method requires the agent's instructions to change when the procedure changes, so that nobody follows old and new rules at once. The reverse also holds: rulings that domain experts make during the build go back into the SOP. In the receipt case, one ruling is whether a snow brush counts as a travel expense. That ruling belongs in the accounting department's rules, and a copy in the prompt alone is not enough.

Sandipan Bhaumik gives a field case in an AI Engineer [talk](https://www.ai.engineer/talks/ObTPqBGsEbA-production-ai-playbook-deploying-agents). In week 6 after launch, a policy update never reached the knowledge base, and accuracy fell from 87% to 81%. The dashboard flagged the drop within four hours. The team recovered within two days and added three test cases.

To prevent this kind of problem, give the rule text a single source (my design). Store the audit rules as a versioned file. Generate both the prompt and the SOP document from it. A change to the file triggers the regression evals.

### 6.4 Leaving the critical path

The deliverables of §6.1 show that the customer can run the system. Leaving also needs the daily tasks to move. The lead FDE of Tessera Labs, a company that moves customers between enterprise systems, defines success as [leaving the customer's critical path](https://x.com/ghanemzadeh/status/2135398913808973925) as fast as he can. The writer of that account turns it into an exercise: "list what you did for your customer this week. Next to each task, write the name of the person on their side who will do it next month."

A name alone is weak evidence. A task counts as handed over when three things hold (my design):

1. It has a named owner at the customer.
2. The owner has done it once alone.
3. Somebody has used the result in the last 30 days.

For five tasks of the receipt case, part 6 of the lab applies the rule (assumption):

| Task | Owner | Done alone | Last used | What is missing |
| --- | --- | --- | --- | --- |
| Review the daily sample | audit lead | yes | 1 day ago | nothing |
| Update the travel rule | audit lead | no | 12 days ago | one run alone |
| Read the drift alert | platform team | yes | 3 days ago | nothing |
| Restore the previous version | none | no | 20 days ago | an owner, and one run alone |
| Send the weekly cost report | finance | yes | 45 days ago | a reader |

Two of the five are handed over, so the FDE cannot leave yet. The cost report has an owner who can produce it, and nobody reads it. Ask whether to stop it before you train anyone.

Either of two signs is a reason to go to your manager (my design). The customer expects you to operate the system for good, or a reported security or legal problem gets no action.

### 6.5 Installed and used

NHS England listed 137 NHS trusts as benefiting from a data platform that Palantir supplies. Medact, a group that campaigns against the contract, asked the trusts. [Twenty-nine answered](https://www.theregister.com/public-sector/2026/11/03/nhs-counts-palantir-benefits-at-trusts-that-say-theyre-not-using-it/5307222) that they were not using it. NHS England maintains that 137 trusts have reported benefits.

Whichever count is right, the dispute shows what a handover has to settle. Agree on what counts as use, and measure it from the system's own records (my design).

## 7. [Mid] Monitoring (step 13)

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

Assume 100 random spot checks a day, 8 disagreements in 100 normally and 14 after a degradation (assumption). The simplest rule fires when one day's disagreements reach a fixed count. It forgets yesterday, so several slightly bad days in a row can pass unnoticed.

CUSUM (cumulative sum) keeps that evidence. Add up how far each day leans towards the bad rate, never below zero, and alert when the total passes a limit. With these rates, a day with 11 or more disagreements pushes the total up and a quieter day pulls it down. Lab 5 scores each day by how much better 14 in 100 explains its count than 8 in 100 does. This log likelihood ratio is the standard CUSUM score. The limits 3 and 5 are totals of that score, and a higher limit asks for more evidence.

| Rule | False alarms per year | Mean days to detect after degradation |
| --- | --- | --- |
| Single day, 13 or more | 20.4 | 1.5 |
| Single day, 15 or more | 4.9 | 2.3 |
| Single day, 17 or more | 0.9 | 4.3 |
| CUSUM, limit 3 | 3.26 | 2.3 |
| CUSUM, limit 5 | 0.44 | 3.2 |

Both CUSUM with limit 3 and the single-day threshold of 15 detect in 2.3 days. CUSUM raises 3.3 false alarms a year against 4.9. With limit 5, false alarms come about once every two years, and detection is one day faster than with the threshold of 17. The choice of threshold depends on the cost of handling a false alarm and the damage of each extra day.

### 7.3 What random sampling cannot see

A random sample is weak at seeing rare errors. With 100 random receipts a day and a 3% miss rate, a missed audit shows up about once every 6.7 days. If the miss rate doubles to 6%, it shows up about every 3.3 days, so telling the two apart takes weeks. Three additions can help (my design):

1. Recheck amount and total rules by code, covering all traffic.
2. Sample more heavily from high-risk strata such as handwritten notes, blurry images and new suppliers. Weight by stratum share when you estimate overall rates.
3. Take in downstream signals, such as later audit findings and employee complaints.

### [Senior] Example: quality degradation that evals did not catch

The facts below come from Anthropic's [A postmortem of three recent issues](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues) (2025-09-17).

Symptom: Users reported that Claude's answer quality had dropped. The first of three infrastructure bugs affected 0.8% of Sonnet 4 requests from August 5. After a load balancing change on August 29, it affected 16% in the worst hour on August 31.

Cause: The company relied on benchmarks, safety evals, performance metrics and canaries. The post says: "The evaluations we ran simply didn't capture the degradation users were reporting, in part because Claude often recovers well from isolated mistakes."

Response: The company added quality evals that run continuously on the live production system, and improved its tools for tracing problems from user feedback.

For an FDE this means that fixed eval sets and offline evals cannot replace measurement on production traffic. User reports need an intake channel and an owner.

## 8. [Junior] Incident handling (step 13)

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

The method requires errors found by reviewers to enter the golden dataset, so that the next change is tested against them. This is the return path of the loop in Figure 1.

In my design an incident closes only with at least one new test case, plus an alert or check that would catch it earlier. Without the test case, the next revision can repeat the incident unnoticed.

## 9. [Senior] Model upgrades and change management (step 13)

### 9.1 The role of regression evals

Anthropic's [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) separates capability evals from regression evals. A regression eval answers "Does the agent still handle all the tasks it used to?" Its pass rate should be near 100%. The method holds that with an eval set, a model upgrade can be treated as a routine change instead of a project.

### 9.2 Upgrading is not optional

Providers retire models. Anthropic's [deprecation policy](https://platform.claude.com/docs/en/about-claude/model-deprecations) gives at least 60 days of notice for publicly released models, and requests fail after retirement. Those dates cover the platforms Anthropic operates, including its managed offering on Google Cloud. Amazon Bedrock and the Google-managed offering on Google Cloud set their own.

A remote model can also change behavior while it is still available. [Chen, Zaharia and Zou](https://arxiv.org/abs/2307.09009) measured GPT-4 under the same service name on a prime number task. Accuracy fell from 84% in March 2023 to 51% in June.

### [Senior] Example: the case's models and tools all have shutdown dates

Symptom: According to OpenAI's [deprecations page](https://developers.openai.com/api/docs/deprecations) (accessed 2026-12-23):

- o4-mini, used by the first prototype, was shut down on 2026-10-23.
- gpt-4.1-mini, used after the revision, was announced as deprecated on 2026-10-14. It shuts down on 2027-01-14. The suggested replacement is gpt-6-luna.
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

### 9.4 Sites without a network connection

At an air-gapped site, one with no network connection to the outside, a fix cannot ship the same day. Each update is a planned delivery. The documentation of Apollo, Palantir's deployment product, shows what to check. Updates travel as a [bundle](https://www.palantir.com/docs/apollo/export-import/overview). Some [settings are not exported](https://www.palantir.com/docs/apollo/export-import/guidelines-for-export-and-import) with it and must be made at the destination. A bundle can also be [checked for vulnerabilities](https://www.palantir.com/docs/apollo/export-import/bundle-security) before it leaves.

Settle four points before you travel (my design):

1. What the package contains.
2. What is missing from it and must be set up on site.
3. Where the scan report is.
4. How to return to the previous version.

I found almost no first-hand account of FDE work at such sites, so this section rests on product documentation.

## 10. [Senior] Retirement (step 13)

The fifth stage ends when the system is retired, and retirement needs a plan. NIST AI RMF GOVERN 1.7 requires procedures for safely decommissioning AI systems. MAS §5.26 also covers retirement.

The retirement checklist for the receipt case (my design):

- Confirm the capacity of the replacement process.
- Decide how long to keep decision records and receipt images.
- Revoke service accounts and API keys.
- Turn off schedules and alerts.
- Leave rulings and SOP updates to the process that takes over.

Write the retirement conditions at launch, for example two quarters in a row with actual annual cost above the manual process. With the [yearly cost of chapter 2](2-discover-design.md#82-derive-the-threshold-from-the-yearly-cost), the revised version stays cheaper while its errors cost less than 277,000 dollars a year. Each point of good receipts wrongly flagged costs [19,000 dollars](1-prioritize.md#61-cost-function) and each point of missed audits 14,000, so the monitored rates plug in directly.

## Costs and limitations

1. Reducing review depends on human labels. Reviewer time is the main cost and must be scheduled in the rollout plan.
2. The sample size and sampling calculations assume independent cases and a stable distribution. Receipts from one employee or supplier are correlated, so the effective sample is smaller than the count.
3. CSP-1 was designed for manufacturing inspection. Using it for review of model output is my analogy. The independence assumption fails when errors come in bursts.
4. The alert simulation uses assumed rates of 8% and 14%. Shadow mode must measure the real baseline.
5. Every added alert adds on-call load. Delete alerts that have no recipient.
6. The regulatory citations cover only NIST and MAS. Check other jurisdictions and industries separately.
7. The rules of §6.2 and §6.4 for scripts and handed-over tasks are my design and have not been tested on a project. I read the Tessera exercise in a written account of an interview.

## Where this leaves the case

The system widens its share of receipts only as evidence comes in, and the person on call can take it back alone. The customer owns the eval set, the runbook and the versions, so a model shutdown is a planned change.

## Self-check

1. If the FN limit changes to 2% at the same confidence level, how many should-audit cases with zero misses do you need?
2. When does the 2.16% ceiling of the sampling rule fail?
3. The flag rate stays at 12.9%. Can you conclude that missed audits have not worsened?
4. When does the canary share affect the damage before detection?
5. A script runs every night, its owner has left, and users depend on its output. Which conditions of §6.4 does it meet?

??? success "Answers"
    1. 149. A system that misses 2% still catches 148 in a row slightly more than 5% of the time, and 149 in a row slightly less.
    2. When reviewers cannot catch every error, or when errors are not independent. In the simulation, reviewers who catch 70% let 4.67% through at a 14% error rate, above the 2.16% ceiling.
    3. No. An FN rate rising from 0 to 6% changes the flag rate by only 0.3 percentage points. Changes in FP and FN can also cancel out.
    4. When the review results needed for the verdict are delayed. With immediate review, the extra errors before detection stay at about 10, which is 6 extra errors per 100 times the 167 cases reviewed.
    5. Only recent use. It needs a named owner, and that owner has to run it once alone.

## Lab 5: computing review reduction, alerts, canaries and the handover

### Required steps

1. Save the full `lab05.py` below and run it with `python3 -I lab05.py`. It needs only the Python standard library.
2. Check that the output matches the Expected output below.
3. Change `P1` from 0.14 to 0.11. Observe how detection days and canary sample size change, and explain the direction.
4. In `REGISTER`, set the owner of "Restore the previous version" to "platform team" and its second value to `True`. Observe whether you can leave.
5. Rewrite the constants and the register for your own project. Write a one-page rollout plan: review gates, a rollback condition table, alert rules and manual fallback capacity.

??? note "Full lab05.py"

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
    MAX_IDLE_DAYS = 30                # a result nobody used for longer counts as unused

    # task: (owner at the customer, has the owner done it alone, days since somebody used the result)
    REGISTER = {
        "Review the daily sample": ("audit lead", True, 1),
        "Update the travel rule": ("audit lead", False, 12),
        "Read the drift alert": ("platform team", True, 3),
        "Restore the previous version": (None, False, 20),
        "Send the weekly cost report": ("finance", True, 45),
    }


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


    def handover():
        print("\n-- 6. Handover register --")
        done = 0
        for task, (owner, alone, idle) in REGISTER.items():
            gaps = [text for text, holds in (("no owner", owner is None), ("not done alone", not alone),
                                             (f"unused for {idle} days", idle > MAX_IDLE_DAYS)) if holds]
            done += not gaps
            print(f"{task:<30} {', '.join(gaps) or 'handed over'}")
        print(f"{done} of {len(REGISTER)} tasks handed over: "
              f"{'you can leave' if done == len(REGISTER) else 'you are still on the critical path'}")


    if __name__ == "__main__":
        gate()
        csp1()
        alarms()
        canary()
        planted()
        handover()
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

-- 6. Handover register --
Review the daily sample        handed over
Update the travel rule         not done alone
Read the drift alert           handed over
Restore the previous version   no owner, not done alone
Send the weekly cost report    unused for 45 days
2 of 5 tasks handed over: you are still on the critical path
```

### How to check

1. The 99 in part 1 is the first count at which 0.97, multiplied by itself that many times, drops below 0.05.
2. In part 2, simulation and formula should differ by less than 1 percentage point.
3. The random seeds are fixed, so a rerun should give identical digits.
4. After the change to the register, three tasks are handed over and two stay open, so you still cannot leave.

## Tools

??? note "Tools that run parts of the loop"
    Several tools run parts of this loop, and none of them decides your thresholds.

    | Tool | What it does here |
    | --- | --- |
    | [OpenTelemetry GenAI conventions](https://github.com/open-telemetry/semantic-conventions-genai) | A shared format for traces and metrics, so the tool that reads them can be replaced |
    | [Langfuse](https://langfuse.com/docs), [Phoenix](https://arize.com/docs/phoenix), [LangSmith](https://docs.langchain.com/langsmith/evaluation-concepts) | Record traces of live traffic and score them |
    | [Argo Rollouts](https://argo-rollouts.readthedocs.io/en/stable/) | Canary and blue-green releases on Kubernetes, with promotion or rollback driven by metrics |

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
| Ganesh, [guide](https://nextplayso.substack.com/p/the-definitive-guide-to-forward-deployed) and [interview](https://latent.space/p/forward-deployed-engineer-best-practices/) | Life of a temporary script |
| [Ghanemzadeh on Tessera Labs](https://x.com/ghanemzadeh/status/2135398913808973925) | Leaving the critical path |
| [The Register on the NHS platform](https://www.theregister.com/public-sector/2026/11/03/nhs-counts-palantir-benefits-at-trusts-that-say-theyre-not-using-it/5307222) | Installed and used |
| [Palantir documentation, Apollo](https://www.palantir.com/docs/apollo/export-import/overview) | Updates without a network |

Further reading in this book: [3. Build, evaluate, prove in production](3-build-evaluate.md) explains eval sets and shadow mode. [4. Go live](4-go-live.md) explains gates and sign-off. [Appendix. Product feedback and mentoring](appendix.md) discusses how field experience can reach beyond one customer.
