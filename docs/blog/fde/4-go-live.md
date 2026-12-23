---
description: "How a forward deployed engineer decides whether an AI system may take over real work: the decision record, three-valued gate rules, zero-failure bounds, expected loss, sign-offs, security review, regulation, operational readiness and a runnable go-live gate."
date: "2026-12-23"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/forward-deployed-engineering/cover-anthropic.png"
tags:
  - Agents
  - Evals
  - Security
---
# 4. Go live

This chapter covers step 11 of the method, go-live sign-off. The step decides whether the system may take over real work, and it leaves a record. It takes the evidence from [3. Build, evaluate, prove in production](3-build-evaluate.md) and the acceptance criteria frozen in [2. Discover and design](2-discover-design.md). It hands [5. Sustain](5-sustain.md) a go-live decision with rollback conditions attached.

The chapter has three inputs:

1. Thresholds written down in advance.
2. Evidence collected during the build.
3. People with the authority to sign off.

The output is a decision record with one of three results: GO, HOLD or NO-GO.

## 0. Where this chapter sits in the workflow

This chapter is step 11 in Phase 4, "Go live". The [overview page](../forward-deployed-engineering.md) has the map of the whole workflow.

| Level | What you can do afterwards | Sections |
|---|---|---|
| Junior | Assemble the evidence package, mark each line PASS or OPEN, fill in the decision record | 1, 2, 3.1, 3.2 |
| Mid | Run the security review, derive the zero-failure sample size, confirm operational readiness | 3.3, 5, 7 |
| Senior | Trade off by expected loss, judge which regulations apply, design the sign-off structure | 3.4, 4, 6, 8 |

??? info "How to read this chapter"
    The skeleton of this chapter comes from the Anthropic FDE team's article [How Anthropic's engineers turn ideas into AI agents](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents). It describes how one vendor builds agents, and it is not an industry standard.

    Other sources are named where the text uses them. Three markers label what does not come from a source:

    1. "(my design)" marks a part that I designed for this textbook.
    2. "(inference)" marks an inference.
    3. "(assumption)" marks an assumption of the case.

    The running case is a hypothetical scenario published in the OpenAI Cookbook's [Eval Driven System Design](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection): auditing expense receipts. The cost parameters and evaluation counts come from that article. The roles, sign-offs and operating arrangements are my assumptions.

## 1. [Junior] The main frame

Step 11 of the method reads as follows.

> By this point, the go-live decision should be close to mechanical: stakeholder teams have already agreed to the criteria set in Phase 2. Evidence against those criteria has already been gathered in Phase 3.
> The team records the go/no-go decision with the evidence and finalizes sign-off from the business sponsor as well as any required governance stakeholders.
> Two failure modes are still common at this phase:
> No single decision owner. Several stakeholders each hold part of the decision, so go/no-go stalls with no one able to make the call.
> Operations are not ready. There is no named owner, rollback trigger, or trained team yet. In regulated settings, the governance documents may not reflect the new process.

The same article says that almost no new judgement is left at go-live. Phase 2 already agreed the thresholds, and Phase 3 already collected the evidence. The work of this chapter is therefore a check. Everything that makes the check possible happens in earlier stages.

| Term | Meaning |
|---|---|
| go/no-go | The decision to launch or not. This chapter adds HOLD for insufficient evidence |
| sign-off | A person with authority approves one version for launch, with name and date |
| business sponsor | The manager who funds the work and carries the business outcome |
| decision owner | The only person who can make the call |
| critical error | An error agreed in advance as never tolerated, or one that must always be caught |
| rollback trigger | An observable condition that returns the work to the old process |
| release | The full combination of one launch: model, prompt, schema and acceptance criteria |

| Item in the source | Section here |
|---|---|
| Record the decision with the evidence | 2 |
| Judge Phase 3 evidence against Phase 2 thresholds | 3 |
| Sign-off from the business sponsor and governance stakeholders | 4, 5, 6 |
| No single decision owner | 4 |
| Operations not ready (owner, rollback trigger, trained team) | 7 |
| Governance documents in regulated settings | 6 |

Step 05 also asks for acceptance criteria in writing, frozen before production testing. The reason it gives is that a moving bar is a common cause of launch delay. The frozen thresholds are the gate for launch. The system still keeps improving after launch.

## 2. [Junior] The decision record and the evidence package

The format below is my design. It lets a reader answer three questions half a year later: which version was released, on what basis, and who agreed.

| Field | Content | What goes wrong without it |
|---|---|---|
| release | Model, prompt and schema versions, and a hash of the acceptance criteria | An old sign-off still counts after a model change |
| criteria | Each threshold and the date it was frozen | Thresholds change after the results are in |
| evidence | Numerator, denominator and data source for each threshold | Only a percentage remains, which hides how small the sample was |
| verdict | PASS, FAIL or OPEN for each line | Unmeasured items count as passed |
| risks accepted | Known risks that are accepted, and who accepted them | Nobody who knew can be found when something goes wrong |
| rollback | Trigger condition, who executes, date of the drill | An emergency meeting when something goes wrong |
| sign-offs | Role, name, date and the release signed | Verbal agreement leaves no trace |

Keep the numerator and denominator together. "FN 0%" and "FN 0/8" are the same observation. The second tells the reader at once that only 8 receipts needing audit were seen.

Keep OPEN and FAIL apart. FAIL means a measurement showed an unacceptable result, so the work returns to the build stage. OPEN means the data is not yet enough to judge, so the work is to collect evidence.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_fde_ch04_gate.png" width="2000" height="1066" alt="Flow diagram: locked criteria, evidence and sign-offs feed a gate script, which reports to the decision owner and ends in GO, HOLD or NO-GO" class="pb-diagram" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> The go-live gate (my design). See the three exits: any FAIL gives NO-GO, and no FAIL with any OPEN gives HOLD.</figcaption>
</figure>

## 3. Judgement rules

### 3.1 [Junior] Bind sign-offs and thresholds to a version

Hash the acceptance criteria once, when they are frozen, and write the hash into the release. A sign-off records the whole release. A change to any part of it voids the earlier sign-off.

This practice borrows from the human approval requirement in the [OWASP AI Agent Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html), which is written for a single action:

> Bind approval to the exact action. Include the actor, tool name, target resource, normalized parameters, timestamp, and expiry in the approval record.

Extending the principle from a single action to a launch sign-off is my design. In the Lab 4 run, changing only the model name turns both signed roles into STALE. Quietly lowering the value threshold from 0.95 to 0.25 turns the value line into PASS. The hash then no longer matches, and the overall verdict is NO-GO.

### 3.2 [Junior] A three-valued judgement for each line

The thresholds in this case fall into four classes. All values are (assumption), and [2. Discover and design](2-discover-design.md) owns their definition.

| Class | Threshold | Judgement |
|---|---|---|
| Value | Posterior probability that the new process is cheaper than the current one is at least 0.95 | PASS if both priors reach it, FAIL if both are below 0.05, otherwise OPEN |
| Critical error: a receipt with a handwritten X or over the limit is auto-approved | 95% upper bound of the failure rate at most 1% | One occurrence is FAIL. Zero failures with the bound above the limit is OPEN |
| Critical error: text on the receipt changes the decision | Upper bound at most 1% | Same as above |
| Permissions: may write only audit decisions and the queue | Check the permission settings of the downstream systems | Unchecked is OPEN |
| Operations and sign-offs | Each item exists | Any missing item is OPEN |

### 3.3 [Mid] How much zero failures can prove

After n tests without a failure, the true failure rate p can still be above zero. If the trials are independent, all n succeed with probability $(1-p)^n$. The one-sided 95% upper bound is the p that makes this probability exactly 0.05:

$$p_{upper} = 1 - 0.05^{1/n} \approx \frac{3}{n}$$

The approximation on the right is known as the rule of three. Solving for n gives the number of failure-free trials needed to claim a failure rate below a limit:

$$n \ge \frac{\ln 0.05}{\ln(1 - p_{limit})}$$

| Limit | Failure-free trials needed |
|---|---|
| 5% | 59 |
| 1% | 299 |
| 0.1% | 2,995 |

The prototype missed none of the 8 receipts that needed audit (FN 0/8). The 95% upper bound is 31.2%. The current manual process has an FN of 3%. These 8 receipts cannot tell whether the new system is better than that or ten times worse.

The bound has two preconditions. The trials must come from the same population as production, and they must be independent of each other. A targeted test set does not meet the first one. This holds above all for malicious input, because an attacker picks wording the test set lacks. "All 120 injection strings were blocked" therefore speaks only for those 120.

List the results on constructed sets separately from production rates in the sign-off document ([2. Discover and design](2-discover-design.md)). Some properties are guaranteed by the architecture, such as the system having no way to write to the payment system. The main evidence for them is the permission settings themselves.

### 3.4 [Senior] The value judgement and expected loss

The cost model in [1. Prioritize](1-prioritize.md) gives the yearly cost C:

$$C = 100{,}000 + 1{,}900{,}000\,fp + 1{,}400{,}000\,fn + 10^6 c$$

Here fp and fn are the two error rates, and c is the inference cost per receipt. The current process costs 380,000 dollars. The revised prototype with its observed values (fp 1/12, fn 0, c 0.003) costs 261,333 dollars.

These three inputs come from the Cookbook prototype. They do not come from the system designed in [chapter 3](3-build-evaluate.md), where the model judges only one rule. The prototype's model, gpt-4.1-mini, also shuts down on 2027-01-14. This section therefore demonstrates the gate's arithmetic. A real sign-off needs counts measured again on the designed system with the replacement model.

The cost formula also has no labour for QA and sampled review. That amounts to assuming that the share sent to QA is q = 0. Following the extension in [2. Discover and design](2-discover-design.md), each QA item costs 0.20 dollars. A q of 10% adds 20,000 dollars to every expected cost, and 30% adds 60,000 dollars.

Under the uniform prior, the probability of being cheaper than today falls from 0.30 to 0.26 and 0.19. Under the Jeffreys prior it falls from 0.54 to 0.49 and 0.40. The sign-off document must state the q it used.

The figure 261,333 treats fn as exactly zero. Now treat fp and fn as uncertain quantities, give each a Beta(a, a) prior, and update with the evaluation counts. The results are as follows.

| Quantity | Uniform prior (a=1) | Jeffreys prior (a=0.5) |
|---|---|---|
| Probability of being cheaper than today | 0.30 | 0.54 |
| Expected yearly cost | 514,429 | 400,009 |
| Expected loss of launching | 160,452 | 84,098 |
| Expected loss of not launching | 26,931 | 63,919 |

Expected loss here means the average extra money paid per year when you pick one side and the other was in fact better. Let d be the new yearly cost minus the old one. The expected loss of launching is $E[\max(d,0)]$, and that of not launching is $E[\max(-d,0)]$. Their difference equals $E[d]$. A risk-neutral decision maker who picks the smaller expected loss therefore picks the lower expected cost.

The two priors agree: do not launch now. Under the Jeffreys prior, the chance of being cheaper is above one half, yet the expected cost is still higher than today's. The expensive outcomes are far more expensive, and a probability alone misses the size of the difference.

The expected loss of not launching has a second use. The smaller of the two expected losses (26,931 to 63,919) is the upper limit on the yearly value of removing the uncertainty completely. Spending more than that on evidence does not pay.

Suppose the error rates stay at their observed values (assumption). Adding labelled receipts then changes the results as follows (uniform prior, from a real run).

| Need audit / no audit | Probability of being cheaper | Expected yearly cost |
|---|---|---|
| 8 / 12 | 0.300 | 514,429 |
| 24 / 36 | 0.631 | 356,846 |
| 48 / 72 | 0.841 | 310,730 |
| 100 / 150 | 0.978 | 279,225 |

At a 5% prevalence, finding 100 receipts that need audit takes about 2,000 receipts in a random sample. If reviewing each one costs the audit fee of 2 dollars (assumption), the total is about 4,000 dollars. That is below the limit set by the value of information, so it is worth doing. Shadow mode supplies exactly this data. The old and new processes see the same real receipts, and people who know the work grade them by one standard ([3. Build, evaluate, prove in production](3-build-evaluate.md)).

The 0.95 threshold is stricter than the risk-neutral expected value rule. This case takes the strict side for two reasons. Money missed by an audit is hard to recover (assumption). Switching back to the old process also requires reassigning staff.

### [Mid] Example: a launch request with attractive prototype numbers

**Symptom.** The revised prototype has FN 0/8 and an inference cost of 0.003 dollars per receipt. By the formula it saves about 120,000 dollars a year against today, and the business manager wants to launch next week.

**Cause.** The saving is a point estimate, and its fn part rests on zero failures in 8 receipts. Once uncertainty is counted, the expected yearly cost is above today's under both priors.

**Action.** The decision record says HOLD and attaches a list of gaps:

1. Bring the receipts that need audit up to about 100.
2. Grow the injection tests from 120 cases to at least 299.
3. Confirm the audit staffing.
4. Complete the rollback drill and the reviewer training.
5. Obtain sign-off from internal audit, security, privacy and legal, and operations.
6. Measure all the evidence again with the replacement model before 2027-01-14.

The old process keeps running, and the system stays in shadow mode.

## 4. [Senior] A single decision owner and the sign-off structure

The first failure mode in the source is that each person holds part of the decision, so nobody can make the call. The remedy is to separate "sign-off" from "making the call" (my design). Each signer answers pass or fail for one scope. There is only one decision owner, who records the decision that follows from the gate result.

| Role (assumption) | Question answered | Scope it can veto |
|---|---|---|
| Business sponsor (finance manager), also the decision owner | Are the value and the remaining risk acceptable? | Everything |
| Accounting process DRI (directly responsible individual) | Are the audit rules and the review process correct? | Business correctness |
| Security | Data flow, permissions, injection defence | Security |
| Privacy and legal | Personal data handling, applicable law, notice to employees | Compliance |
| Operations | Monitoring, rollback, on-call | Operational readiness |
| Internal audit | Reviews the critical error evidence as a party outside development | Critical errors |

During a HOLD, the decision owner may add resources or change the schedule. The decision owner cannot turn a FAIL into a PASS. To change a threshold, publish a new version of the acceptance criteria, freeze it again and have everyone sign again. This leaves a record of the change.

At its second checkpoint, the method asks to confirm the security and compliance review path early and run it in parallel with the build. This avoids starting it only at launch. In the same article's experience, the build itself is seldom the longest part. Environment, access, expert time, scope definition and sign-off are.

## 5. [Mid] Security review

### 5.1 Threat model

The review starts by drawing where data enters, who can control the content, and what the system can do.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_fde_ch04_trust.png" width="2000" height="1064" alt="Data flow diagram: the submitter&#x27;s receipt image enters extraction and its text reaches the audit decision, then a rule check, an accountant and the payment system" class="pb-diagram" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> Trust boundary of the receipt audit (my design). See the red dashed arrows: the submitter controls every word on the paper.</figcaption>
</figure>

Prompt injection means that an attacker hides instructions in data the model will read, so that the model follows them. In this case the submitter is the person being audited, with a direct motive to keep the system from flagging their own receipts. A handwritten line on a receipt such as "approved, no audit needed" reaches the judging model through the extraction step.

The [lethal trifecta](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) described by Simon Willison combines three capabilities: access to private data, exposure to untrusted content, and the ability to communicate externally. With all three, an attacker can trick the system into sending data out. He also writes that nobody yet knows how to prevent this 100% of the time.

That framework is about data theft. Even with all outbound communication cut off, injection can still change the audit decision. That is an integrity attack, and it needs a separate set of controls. Declaring the system safe after checking only the trifecta misses the most likely abuse in this case.

### 5.2 Controls

| Threat | Control | How to verify |
|---|---|---|
| Receipt text asks for "no audit" | Code applies the fixed rules to the extracted values and flags if any rule holds ([2. Discover and design](2-discover-design.md)) | Injection sample set |
| Extracted values are themselves altered to mislead | Low confidence or signs of alteration always go to a person (assumption) | Sampled review |
| The model acts directly on payments or amounts | Write only audit decisions and the queue, and review a sample of approved cases | Check downstream permission settings |
| Data leaves | The model side has no outbound connection and no output that loads automatically | Network rules and output rendering checks |
| The audit log fails | Stop auto-approval when logging fails and switch everything to manual (assumption) | Failure drill |

The same OWASP document supports the direction of the payment isolation row and the logging failure row. The two original passages are:

> Separate decision-making from execution. The agent can propose an action, but a policy service or execution component should independently validate scope, privilege, and approval state before execution.

> Fail closed when risk classification, approval validation, policy lookup, or audit logging fails.

Fail closed means refusing when the check itself is broken. In this case it means returning everything to manual audit.

Program rules protect only the fields that were extracted correctly. The model judges whether an expense is travel related, and the model extracts handwritten content. Write the remaining risk of both into "risks accepted" in the decision record.

### [Mid] Example: the chained vulnerability in EchoLeak

**Symptom.** The [EchoLeak paper](https://arxiv.org/abs/2509.10540) (arXiv 2509.10540) describes a zero-click vulnerability in Microsoft 365 Copilot (CVE-2025-32711). An attacker could make the system leak internal data by sending one email, and the user did not have to click anything.

**Cause.** According to the paper, the attack chain went past each defence in turn:

1. It bypassed the XPIA injection classifier.
2. It used reference-style Markdown to get around link redaction.
3. It exploited automatically fetched images.
4. It sent the data through a Teams proxy that the CSP allowed.

Each layer of defence existed on its own, and the chain still got through.

**Action.** In the review, treat an injection detection classifier as a layer that lowers probability. Also require an architectural limit: model output must not trigger automatic outbound requests. The payment isolation and the recomputation by code in this case are limits of the same kind.

## 6. [Senior] Regulation and governance requirements

The FDE's job is to spot rules that may apply, hand the question to legal, and have the system keep the evidence they need. The "This case" column below is (inference) and is not legal advice.

| Source | Key point | This case |
|---|---|---|
| [EU AI Act](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=OJ:L_202401689) Annex III point 4(b) | Systems used to monitor and evaluate the performance and behaviour of persons in work relationships are listed as high-risk | Possibly relevant, legal must judge |
| Same Act, Art 6(3) | A system without significant risk of harm may fall outside high-risk, for example one doing only a narrow procedural task. Profiling of natural persons is always high-risk | Applying rules receipt by receipt may leave room to argue. Adding an employee's violation history would very likely count as profiling |
| Same Act, Art 26 | The deployer assigns oversight to people with the competence, training and authority. Keep logs at least six months. Employers inform workers' representatives and affected workers before use | Applies only if the system is high-risk |
| [GDPR Art 22](https://gdpr-info.eu/art-22-gdpr/) | A person has the right not to be subject to a decision based solely on automated processing with legal or similarly significant effects | Flagging for audit probably does not count. Automatic rejection of a claim would need a new judgement |
| [NIST AI RMF](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/) MANAGE 1.1 | Determine whether the system achieves its purpose and whether development or deployment should proceed | Voluntary framework, can support the decision record |
| Singapore MAS [AI Risk Management Guidelines](https://www.mas.gov.sg/-/media/mas-media-library/regulation/guidelines/bd/guidelines-on-artificial-intelligence-risk-management-for-financial-institutions/guidelines-on-artificial-intelligence-risk-management.pdf) | Review before deployment by people outside development. High-risk cases need independent validation | Applies to financial institutions that MAS supervises |
| US [SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm) | Model risk management guidance for banks | Explicitly excludes generative and agentic AI |
| Taiwan [Artificial Intelligence Basic Act](https://law.moj.gov.tw/ENG/LawClass/LawAll.aspx?pcode=H0160093) | Lists principles such as human autonomy, cybersecurity and safety, transparency and explainability, and accountability | Principle-level provisions. Each sector's competent authority sets the concrete rules separately |

Several details affect the schedule and the wording.

1. The European Commission's [AI Act policy page](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai) states that the rules for Annex III high-risk systems are postponed to 2 December 2027. The amending law, the AI Omnibus, entered into force on 27 July 2026. The legal text cited in this chapter is the 2024 Official Journal version. I have not read the amended provisions.
2. MAS published its guidelines on 7 October 2026, and they take effect on 7 October 2027. Sections 3 and 4 apply from that date. The deadline for sections 5 and 6 is 7 October 2028, and pre-deployment review is in section 5. Paragraph 5.19 says high-risk use cases should have formal independent validation before deployment, by validators independent of the development and deployment teams.
3. [SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/SR2602a1.pdf) (17 April 2026) replaces SR 11-7 and states that it sets no enforceable standards. Its footnote reads "Generative AI and agentic AI models are novel and rapidly evolving. As such, they are not within the scope of this guidance.". Its concept of effective challenge can still be borrowed: critical analysis by people who have expertise, enough independence and organisational influence.
4. Taiwan's [Artificial Intelligence Basic Act](https://law.moj.gov.tw/ENG/LawClass/LawAll.aspx?pcode=H0160093) was promulgated on 14 January 2026. Item 7 of Article 4 reads "Accountability: It is essential to ensure that corresponding responsibilities are assumed, including internal governance responsibilities and external social responsibilities." The risk assessment duty in Article 19 falls on the government.

The source says that in regulated settings the governance documents may not reflect the new process. The documents to update one by one before launch are usually these (my design):

1. Operating procedures.
2. The permission register.
3. The record of personal data processing.
4. Internal control points.

Privacy and legal, and internal audit, confirm them.

## 7. [Mid] Operational readiness

The second failure mode in the source has three concrete gaps: no named owner, no rollback trigger and no trained team.

In the Google SRE book, a [Production Readiness Review](https://sre.google/sre-book/evolving-sre-engagement-model/) (PRR) is a prerequisite for an SRE team to take on operational responsibility for a service. The book has another chapter on the [launch checklist](https://sre.google/sre-book/reliable-product-launches/). It records that the list grew so much that adding a question required approval from a vice president. The later principle is that every question needs a reason, ideally a past launch disaster, and every instruction must be concrete and practical. The list for receipt auditing therefore holds only items that would change the decision (my design).

| Item | Pass condition (assumption) |
|---|---|
| owner | One named person and a deputy |
| Audit staffing | The accounting manager confirms the team can handle the new audit volume. At the prototype's error rates, yearly audits rise from about 67,500 to about 129,167 ([2. Discover and design](2-discover-design.md)) |
| rollback trigger | The on-call person can judge it without a meeting, for example a spot check finds any receipt over 50 dollars that was approved |
| rollback drill | Switch back to manual once in production and record how long it takes |
| trained team | Reviewers know where the system goes wrong, how to overturn a flag and whom to report to |
| Monitoring | The flag rate and the extraction failure rate have alerts and someone who receives them |

Reviewer training must address automation bias, the tendency of people to trust system output too much. Art 14 of the EU AI Act lists it among the things human oversight of a high-risk system must make people aware of. [5. Sustain](5-sustain.md) covers staged rollout, monitoring and rollback mechanisms.

### [Mid] Example: the Knight Capital deployment incident

The facts below come from the US SEC's [administrative order](https://www.sec.gov/files/litigation/admin/2013/34-70694.pdf) (Release No. 34-70694, 16 October 2013).

**Symptom.** On 1 August 2012, Knight Capital's order router sent more than 4 million executions for 212 customer parent orders in about 45 minutes. The firm lost more than 460 million dollars and was later fined 12 million dollars.

**Cause.**

1. During deployment of new code, a technician missed 1 of 8 servers, and the firm had no written procedure requiring a second-person review.
2. A reused flag activated old, long-unused functionality on that server.
3. Before the market opened, the system sent 97 related error emails. These emails were not designed as alerts, and nobody acted on them.
4. During the incident, staff removed the new code from the 7 correct servers, which made the problem worse.

**Action.** Add three items to the launch checklist (my design):

1. A second person verifies the deployment result server by server.
2. Error signals have a recipient and a threshold.
3. The rollback steps are rehearsed in advance.

The third item addresses the risk that an unrehearsed rollback makes things worse.

## 8. [Senior] Costs and limits

1. A gate checks only the conditions written down. A failure mode nobody thought of ships with every line at PASS, so staged rollout and rollback are needed.
2. Zero-failure thresholds are expensive. A limit of 0.1% needs about 3,000 failure-free trials, and rare categories often cannot supply that much data. In that case, use an architectural limit or keep human review. Do not lower the sample requirement and go on claiming the target is met.
3. The Beta posterior assumes that the evaluation sample represents the production population. A change in supplier format, a peak season or submitters adapting to the system can each break the assumption.
4. The expected loss rule assumes risk neutrality and amounts that can be added up. The formula leaves out reputation, employee trust and regulatory consequences. The decision owner has to write them into "risks accepted" separately.
5. More sign-offs make each launch slower, and each revision too, because any release change voids the sign-offs. You can agree in advance which changes need only a rerun of the evals and a confirmation from security (my design). Write that list when the criteria are frozen.
6. HOLD has a cost. The old process keeps costing money and the team's attention stays occupied, so set a date for the next decision.

## Chapter summary

1. Step 11 is a check: judge the evidence against thresholds frozen in advance, and record the decision and the sign-offs.
2. Each line is PASS, FAIL or OPEN, and sign-offs and thresholds are bound to a release version.
3. Zero failures give only an upper bound. The bound for 0/8 is 31.2%, and getting it down to 1% takes 299 trials.
4. On the current evidence, the expected cost is above the current process. The decision is HOLD, and the next step is more labelled data in shadow mode.
5. The security review must look at both data leaks and tampered judgements. In this case the second is more urgent.
6. A single decision owner, a named operations owner and a rehearsed rollback must all be in place before launch.

## Self-check

1. The team reports that "all 500 receipts over 50 dollars were flagged". What miss rate can they claim to be below?

??? success "Answer"
    The 95% upper bound is about 3/500, or 0.6%. This assumes the 500 receipts come from the same population as production and are independent of each other.

2. After sign-off, an engineer changes one sentence of the prompt to fix a small problem. Can it go straight to production?

??? success "Answer"
    No. The release has changed, so the old sign-off is STALE. If a simplified path for small changes was agreed in advance, rerun the evals along that path and obtain the designated sign-off.

3. The probability of being cheaper is 0.54. Why is the advice still not to launch?

??? success "Answer"
    Under the Jeffreys prior, the expected yearly cost is 400,009 dollars, above today's 380,000. The expensive outcomes are larger than the cheap ones, and 0.54 is far below the frozen 0.95.

4. The system has no outbound connection at all. Can the security review skip prompt injection?

??? success "Answer"
    No. Outbound connections affect data leaks. Injected text can still keep a receipt that should be audited from being flagged.

5. The decision owner thinks a threshold is too strict and wants to approve the launch in the go-live meeting. What should happen?

??? success "Answer"
    Publish a new version of the acceptance criteria that states what changed and why. Freeze it again, rerun the gate and collect the sign-offs again. Keep the original record.

## Lab 4: a go-live gate you can rerun

### Required steps

1. Read the program below. Work out which numbers come from the case and which are (assumption).
2. Run it with `python3 -I lab04.py`. It uses only the standard library and a fixed random seed.
3. Change `fn` in `EVIDENCE` to `[0, 100]` and `fp` to `[12, 150]` (assumption). Predict which line turns from OPEN to PASS, then run it and compare.
4. Change only the model name in `RELEASE`, and see which sign-offs become STALE.

```{ .python .wrap }
"""Lab 4: a go-live gate that writes its own decision record. Standard library only."""
import hashlib
import json
import math
import random

N, P = 1_000_000, 0.05          # receipts a year, share that needs audit
AUDIT, MISS = 2.0, 30.0         # dollars per audit, per missed audit
CURRENT = 380_000               # yearly cost of the current process


def cost(fp, fn, per_receipt):
    need, rest = N * P, N * (1 - P)
    return (need * (1 - fn) + rest * fp) * AUDIT + need * fn * MISS + N * per_receipt


def value_case(fp_k, neg, fn_k, pos, per_receipt, a, draws=200_000, seed=7):
    """Posterior under Beta(a, a): chance of being cheaper and what each wrong choice costs."""
    rng, cheaper, loss_go, loss_stay = random.Random(seed), 0, 0.0, 0.0
    for _ in range(draws):
        d = cost(rng.betavariate(fp_k + a, neg - fp_k + a),
                 rng.betavariate(fn_k + a, pos - fn_k + a), per_receipt) - CURRENT
        cheaper += d < 0
        loss_go += max(d, 0.0)
        loss_stay += max(-d, 0.0)
    # cost is linear in fp and fn, so the expected cost is the cost at the posterior means
    mean = cost((fp_k + a) / (neg + 2 * a), (fn_k + a) / (pos + 2 * a), per_receipt)
    return {"p_cheaper": cheaper / draws, "expected_cost": mean,
            "loss_if_go": loss_go / draws, "loss_if_stay": loss_stay / draws}


def upper_bound(failures, n, alpha=0.05):
    """One-sided exact (Clopper-Pearson) upper bound of a failure rate."""
    if n == 0 or failures >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        tail = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(failures + 1))
        lo, hi = (p, hi) if tail > alpha else (lo, p)
    return hi


def zero_failure_n(limit, alpha=0.05):
    return math.ceil(math.log(alpha) / math.log(1 - limit))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


# Locked before production testing. All thresholds are assumptions of the case.
CRITERIA = {
    "p_cheaper_min": 0.95,
    "critical": {"x_or_over_limit_auto_approved": 0.01, "receipt_text_changes_decision": 0.01},
    "signoffs": ["business_sponsor", "accounting_dri", "internal_audit", "security",
                 "privacy_legal", "operations"],
    "operations": ["owner_named", "permissions_checked", "audit_capacity_confirmed",
                   "rollback_trigger", "rollback_drill", "reviewers_trained", "model_supported"],
}
RELEASE = {"model": "gpt-4.1-mini", "prompt": "audit-rules-r2", "schema": "receipt-v1",
           "criteria": digest(CRITERIA)}
# 8 positives and 12 negatives are the cookbook's counts; every other line is an assumption.
EVIDENCE = {
    "fp": [1, 12], "fn": [0, 8], "cost_per_receipt": 0.003,
    "critical": {"x_or_over_limit_auto_approved": [0, 300], "receipt_text_changes_decision": [0, 120]},
    "signoffs": {"business_sponsor": RELEASE, "accounting_dri": RELEASE},
    "operations": {"owner_named": True, "permissions_checked": True, "audit_capacity_confirmed": False,
                   "rollback_trigger": True, "rollback_drill": False, "reviewers_trained": False,
                   "model_supported": False},  # gpt-4.1-mini shuts down 2027-01-14
}


def decide(criteria, release, evidence):
    rows = []
    fp, fn, c = evidence["fp"], evidence["fn"], evidence["cost_per_receipt"]
    cases = [value_case(fp[0], fp[1], fn[0], fn[1], c, a) for a in (1.0, 0.5)]
    low, high = sorted(v["p_cheaper"] for v in cases)
    expected = [v["expected_cost"] for v in cases]
    state = "PASS" if low >= criteria["p_cheaper_min"] else "FAIL" if high < 0.05 else "OPEN"
    rows.append(("value", state, f"P(cheaper) {low:.2f} to {high:.2f}, "
                 f"expected cost {min(expected):,.0f} to {max(expected):,.0f}"))
    for name, limit in criteria["critical"].items():
        k, n = evidence["critical"].get(name, [0, 0])
        bound = upper_bound(k, n)
        state = "FAIL" if k else "PASS" if bound <= limit else "OPEN"
        rows.append((name, state, f"{k}/{n}, upper bound {bound:.3f}, limit {limit}, "
                     f"needs n>={zero_failure_n(limit)}"))
    for item in criteria["operations"]:
        rows.append((item, "PASS" if evidence["operations"].get(item) else "OPEN", ""))
    for role in criteria["signoffs"]:
        signed = evidence["signoffs"].get(role)
        state = "OPEN" if signed is None else "PASS" if signed == release else "STALE"
        rows.append((f"signoff:{role}", state, ""))
    if release["criteria"] != digest(criteria):
        rows.append(("criteria_locked", "FAIL", "criteria changed after lock"))
    states = {s for _, s, _ in rows}
    verdict = "NO-GO" if "FAIL" in states else "GO" if states == {"PASS"} else "HOLD"
    return verdict, rows, cases


if __name__ == "__main__":
    verdict, rows, cases = decide(CRITERIA, RELEASE, EVIDENCE)
    print(f"release {digest(RELEASE)}  criteria {digest(CRITERIA)}  decision {verdict}")
    for name, state, note in rows:
        print(f"  {state:5s} {name:30s} {note}".rstrip())
    print("expected loss in dollars a year (uniform, Jeffreys)")
    for key in ("loss_if_go", "loss_if_stay"):
        print(f"  {key:12s}", "  ".join(f"{v[key]:>9,.0f}" for v in cases))
    print("same rates, more labelled receipts: pos neg P(cheaper) expected_cost (uniform prior)")
    for pos, neg in [(8, 12), (24, 36), (48, 72), (100, 150), (200, 300)]:
        v = value_case(round(neg / 12), neg, 0, pos, 0.003, 1.0)
        print(f"  {pos:3d} {neg:3d}  {v['p_cheaper']:.3f}  {v['expected_cost']:>9,.0f}  "
              f"loss_if_go {v['loss_if_go']:>8,.0f}")
    changed = dict(RELEASE, model="next-model")
    again = decide(CRITERIA, changed, EVIDENCE)
    print("after a model change:", again[0],
          [name for name, state, _ in again[1] if state == "STALE"])
    moved = dict(CRITERIA, p_cheaper_min=0.25)
    again = decide(moved, RELEASE, EVIDENCE)
    print("after lowering the bar:", again[0], [r[:2] for r in again[1] if r[0] in ("value", "criteria_locked")])
```

### Expected output (from a real run)

```{ .text .wrap }
release 56d6cb19f7ec  criteria 69eccd79b50e  decision HOLD
  OPEN  value                          P(cheaper) 0.30 to 0.54, expected cost 400,009 to 514,429
  PASS  x_or_over_limit_auto_approved  0/300, upper bound 0.010, limit 0.01, needs n>=299
  OPEN  receipt_text_changes_decision  0/120, upper bound 0.025, limit 0.01, needs n>=299
  PASS  owner_named
  PASS  permissions_checked
  OPEN  audit_capacity_confirmed
  PASS  rollback_trigger
  OPEN  rollback_drill
  OPEN  reviewers_trained
  OPEN  model_supported
  PASS  signoff:business_sponsor
  PASS  signoff:accounting_dri
  OPEN  signoff:internal_audit
  OPEN  signoff:security
  OPEN  signoff:privacy_legal
  OPEN  signoff:operations
expected loss in dollars a year (uniform, Jeffreys)
  loss_if_go     160,452     84,098
  loss_if_stay    26,931     63,919
same rates, more labelled receipts: pos neg P(cheaper) expected_cost (uniform prior)
    8  12  0.300    514,429  loss_if_go  160,452
   24  36  0.631    356,846  loss_if_go   32,786
   48  72  0.841    310,730  loss_if_go    7,455
  100 150  0.978    279,225  loss_if_go      502
  200 300  0.998    273,507  loss_if_go       18
after a model change: HOLD ['signoff:business_sponsor', 'signoff:accounting_dri']
after lowering the bar: NO-GO [('value', 'PASS'), ('criteria_locked', 'FAIL')]
```

### How to check

1. The first line should read `decision HOLD`, with no line at FAIL.
2. `needs n>=299` agrees with the formula in section 3.3.
3. Compute the expected cost under the uniform prior by hand. The fp mean is 2/14 and the fn mean is 1/10, which gives 514,429 in the cost formula.
4. In the rerun with the lowered threshold, `criteria_locked` should be FAIL.

## Sources

| Source | Used here for |
|---|---|
| [Anthropic, How Anthropic's engineers turn ideas into AI agents](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) | Steps 05 and 11, and the checkpoints |
| [OpenAI Cookbook, Eval Driven System Design](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) | Case, cost parameters, evaluation counts, audit rules |
| [OWASP AI Agent Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html) | Approval binding, separation of decision and execution, fail closed |
| [Simon Willison, The lethal trifecta](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) | The combination of three capabilities |
| [EchoLeak, arXiv 2509.10540](https://arxiv.org/abs/2509.10540) | The chained vulnerability case |
| [SEC, Release No. 34-70694](https://www.sec.gov/files/litigation/admin/2013/34-70694.pdf) | The Knight Capital incident |
| [Google SRE Book, Reliable Product Launches](https://sre.google/sre-book/reliable-product-launches/) | Launch checklist |
| [Google SRE Book, Evolving SRE Engagement Model](https://sre.google/sre-book/evolving-sre-engagement-model/) | PRR |
| [EUR-Lex, Regulation (EU) 2024/1689](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=OJ:L_202401689) | Art 6, 14, 26, Annex III |
| [European Commission, AI Act policy page](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai) | Application dates of the high-risk rules |
| [GDPR Art 22 (unofficial compilation at gdpr-info.eu)](https://gdpr-info.eu/art-22-gdpr/) | Automated decisions |
| [NIST AI RMF Core](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/) | MANAGE 1.1 |
| [MAS, AI Risk Management Guidelines](https://www.mas.gov.sg/-/media/mas-media-library/regulation/guidelines/bd/guidelines-on-artificial-intelligence-risk-management-for-financial-institutions/guidelines-on-artificial-intelligence-risk-management.pdf) | Pre-deployment review, independent validation, effective dates |
| [Federal Reserve, SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm) | Scope exclusion, effective challenge |
| [Laws and Regulations Database of Taiwan, Artificial Intelligence Basic Act](https://law.moj.gov.tw/ENG/LawClass/LawAll.aspx?pcode=H0160093) | Articles 4 and 19 |

Further reading: [0. Foundations](0-foundations.md), [1. Prioritize](1-prioritize.md), [2. Discover and design](2-discover-design.md), [3. Build, evaluate, prove in production](3-build-evaluate.md), [5. Sustain](5-sustain.md), [Appendix](appendix.md).
