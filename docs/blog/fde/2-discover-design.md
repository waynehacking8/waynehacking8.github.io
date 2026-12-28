---
description: "FDE book chapter 2: run discovery, measure the baseline, write the Agent Requirement Document, redesign the workflow, set the permission boundary and agree on testable acceptance criteria."
date: "2026-12-23"
updated: "2026-12-28"
language: "en"
hero: path
image: "https://wayne.is-a.dev/assets/blog/forward-deployed-engineering/cover-anthropic.png"
tags:
  - Agents
  - Evals
  - Security
---
# 2. Discover and design

The previous chapter, [1. Prioritize](1-prioritize.md), decided which use case is worth building. This chapter covers the work after that decision and before development starts. The input is a use case that passed prioritization, plus a business unit that is willing to cooperate. The output is four documents:

1. An Agent Requirement Document (ARD)
2. A target workflow
3. An agent and platform architecture
4. Written acceptance criteria

These four documents are the specification that [3. Build, evaluate, prove in production](3-build-evaluate.md) builds to and that [4. Go live](4-go-live.md) judges against. They come from steps 02 to 05 of Anthropic's method.

Today the accounting team reads every receipt of [the running case](../forward-deployed-engineering.md#the-running-case). In the target workflow that this chapter designs, a model turns the photo into fields, and code applies the three rules with one right answer. Those are the amount, the arithmetic and a handwritten X. A model judges only the rule that needs context, whether the expense is travel.

People still see three kinds of receipt. Unreadable or unsure ones go to a review queue, flagged ones go to audit, and a sample of the approved ones is checked.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_design_workflow.svg" alt="Top: the current workflow, where the accounting team reads every receipt. Bottom: the target workflow with field extraction, code rules, a model travel check, a human review queue, an audit queue and auto approval.">
  <figcaption><strong>Figure 1.</strong> The current workflow and the target workflow designed in this chapter. See that only the flagged, unsure and sampled receipts still reach people.</figcaption>
</figure>

The four steps of this chapter build that picture. Step 02 watches the current work and measures what it costs. Step 03 redraws the workflow and only then designs the agent. Step 04 decides what the agent may touch and under whose identity. Step 05 turns cost and risk into pass lines that chapter 3 measures and chapter 4 rules on. The main pass line is that the new process is cheaper than today's with at least 95% probability, which §8.4 explains.

## 1. [Junior] The method

### 1.1 Terms

| Term | Meaning |
| --- | --- |
| discovery | The phase that finds out how the work is actually done today |
| SME (subject matter expert) | The person who does this work by hand today |
| DRI (directly responsible individual) | The one person who makes the final call when rules contradict each other |
| SOP (standard operating procedure) | The way of working that the organization has written down |
| ARD (Agent Requirement Document) | Similar to a product requirements document, and the starting point of design |
| baseline | The numbers before the rollout, against which all later results are compared |
| workflow | An LLM system where code decides the order of calls |
| agent | A system where the model decides the next step and tool while it runs |
| MCP (Model Context Protocol) | An open protocol that connects tools and data to a model |
| entitlement | The list of what an agent can read, what it can write and what only a person can do |

### 1.2 The method and its original wording

The method calls the second phase Discover and design. Its reason is that "Discovery and design run together because each sharpens the other" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). The key points of the four steps read as follows in the [original article](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents).

> **02 Discover the use case**
> "We suggest running discovery as a series of deep-dive sessions with business subject matter experts (SMEs) and engineers. In these sessions, we observe the workflow end to end, capturing each step as well as the systems and tools used."
>
> **03 Design the agent architecture**
> "The agent architecture design starts from the current-state process captured in discovery."
>
> **04 Design the agent platform**
> "Next, we design the agent platform, which includes the MCP servers that connect the agent to the company's systems, the runtime the agent runs in, and the supporting infrastructure around them."
>
> **05 Design the acceptance criteria**
> "This is everything the approvers will judge the agent on."

## 2. [Junior] Step 02: discover the current work

### 2.1 Why documents are not enough

The method starts from one observation: in most enterprises, the way work is done today is either not written down or out of date. The knowledge sits with the people who do the work. Their time is limited, so discovery is designed to get the most from it.

The method lists five conditions that make discovery move fastest. Each one has a consequence when it is missing. The consequence column is my own summary (inference).

| Condition | What happens without it |
| --- | --- |
| A clearly defined SOP | Every interviewee tells their own version |
| Edge cases that can be explained clearly | The system only handles the normal path |
| One business DRI who settles conflicts | Rule disputes stay open, and development follows one side's version |
| Fixed review time from the SMEs | Labeling and review queue behind their day jobs and drag on for weeks |
| Session recordings for Claude to analyze | Details stay only in meeting notes, and exceptions are easily lost |

Recording involves personal data and notice to employees, so getting consent is preparatory work (my design).

### 2.2 How a session runs

The following steps are the practice I put together from the method (my design).

1. Before the meeting, ask the DRI for the SOP, the forms, the list of systems and a sample of cases from the last month.
2. In the first session, have an SME work through a real case from start to finish. The engineers only watch and ask.
3. For each step, record six things:
    - who does it
    - which data they look at
    - which system they use
    - what judgment they make
    - how long it takes
    - what happens if it is done wrong
4. From the second session on, deal with exceptions. Ask with rejected, disputed and reworked cases.
5. At the end of each session, list the contradictions for the DRI to settle.
6. After the meeting, write the record back into the ARD. The gaps become the agenda for the next session.

Step 2 is about watching the operation, because interviewees describe the process as they remember it and skip actions too familiar to count as steps. Vinoo Ganesh, who ran a field program for engineers at Palantir, [found an analyst](https://nextplayso.substack.com/p/the-definitive-guide-to-forward-deployed) who spent 45 minutes every morning combining exports from three systems in Excel. She had not asked for help, because it did not occur to her that the task could be automated.

For question wording, you can borrow from the [Microsoft ISE playbook](https://microsoft.github.io/code-with-engineering-playbook/ml-and-ai-projects/envisioning-and-problem-formulation/). One of its questions is "How would you solve the problem manually?".

The same list also asks "What would be the minimum performance needed to reach the business objective?" and "Who would be responsible for maintaining a solution produced during this project?" ([Microsoft ISE](https://microsoft.github.io/code-with-engineering-playbook/ml-and-ai-projects/envisioning-and-problem-formulation/)). The first leads to §8, and the second to [5. Sustain](5-sustain.md).

### [Junior] Example: a requirement you only see by watching

**Symptom.** A customer planned to move its data files from CSV to Parquet, a compressed format for tables. One data quality engineer held the change up for almost a year, and her reasons kept changing. Ganesh tells the case in [a talk](https://ai.engineer/talks/1OMHGsUZiqA-forward-deployed-engineering-is-done-kepler) and [an interview](https://latent.space/p/forward-deployed-engineer-best-practices/).

**Cause.** An FDE sat beside her and saw a check that nobody had written down. In [Ganesh's words](https://latent.space/p/forward-deployed-engineer-best-practices/): "She was pulling CSVs down from S3 onto a Windows laptop, double-clicking them open, and eyeballing the rows. That was the data quality check." Parquet had no such viewer at the time, so the change would have taken away her only tool.

**Fix.** The team built a small Parquet viewer that evening. She approved the migration within two days, and the pipeline went from about 17 hours to two.

An objection without a stable reason may protect a step that no document records (inference). Ask to see the work before you argue.

### 2.3 The decision behind the request

A request often names a solution. Ganesh describes a customer who asked for a dashboard with 14 metrics in a 47-page specification, an estimated three months of work. The FDE asked what the executive did on a Monday, and the need turned out to be knowing which trucks were late. A [Slack alert](https://ai.engineer/talks/1OMHGsUZiqA-forward-deployed-engineering-is-done-kepler) took four hours.

His three questions find the decision that a request serves:

1. What are you trying to achieve?
2. What will you do once you have the result?
3. How do you do it today?

The work that follows is what a Palantir engineer calls ["technical decomp"](https://blog.palantir.com/dev-versus-delta-demystifying-engineering-roles-at-palantir-ad44c2a6e87), short for decomposition. The engineer breaks a business problem down until it reaches the code that has to be written. Sections 5 and 6 do that for the receipt case.

### 2.4 Words, rules and a map

Three records keep what the sessions find.

**Words.** Ganesh's [instruction](https://latent.space/p/forward-deployed-engineer-best-practices/) is to "collect nouns and verbs", the things the business handles and what people do to them. One company may call the same party a customer in sales, a client in operations and a billing entity in finance. In the receipt case "audit" is such a word. To an accountant it may mean opening the receipt again, and to a manager a formal review (assumption). The false positive rate of [chapter 3](3-build-evaluate.md) has a meaning only after both agree.

**Rules.** For each system, write down whether its rules live in code, in a document or in one person's head. An [account of the team at Tessera Labs](https://x.com/ghanemzadeh/status/2135398913808973925), which moves companies between enterprise systems, advises interviewing the third group first.

**Map.** Tessera's FDEs return within about two weeks with a map of which system feeds which. The same account gives the reason: "A map shown in week two gets corrected by the people who know the systems. A map shown in month four has already been built on."

### 2.5 The current workflow of the case

The [Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) gives a two-step process. Employees upload photos of receipts. The accounting team reviews each one and decides to approve or audit it. The accountants judge by merchant, location, amount, items and handwritten notes. The policy has four rules. The [Cookbook](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) words them as follows.

1. "Expenses must be travel-related"
2. "Expenses must not exceed $50"
3. "All math should be correct; the line items plus tax should equal the total"
4. There must not be an "X" in the handwritten notes.

The Cookbook also points out that this step does not finish before the build starts, and the first understanding is always incomplete. The four rules above are the starting point of the sessions. Edge cases have to be dug out separately.

### [Junior] Example: is a snow brush a travel expense?

**Symptom.** The Cookbook's first prototype judged a snow brush (it calls it a snowbroom), bought at an auto parts store, as unrelated to travel. That sent one extra receipt to audit.

**Cause.** The policy only says "travel-related". The domain expert's understanding is that a driver needs the brush to clear the windshield, so it is a valid travel expense. This knowledge was in the expert's head and not in the policy text.

**Fix.** The Cookbook adds an explanation of the judgment and similar examples to the prompt. During discovery, the same case belongs in the edge case list of the ARD, signed off by the DRI (my design).

The same batch of data has another receipt, for tools from a home supply store. The model correctly saw that it was unrelated to travel but did not send it to audit. That is a missed audit.

## 3. [Mid] Baseline measurement

This is still step 02. The method asks you to record a baseline during discovery: volume, cycle time, error rate and the quality metrics the team already uses. Every later claim of results is compared with this baseline, so without it you cannot show that the system does better than people.

### 3.1 The baseline of the case

The [case's figures](../forward-deployed-engineering.md#what-a-year-costs) are the baseline here. Today the process wrongly audits 2% of good receipts, misses 3% of needed audits and costs $380,000 a year. "Positive" means "needs audit" throughout. [Chapter 1](1-prioritize.md#61-cost-function) shows how the total is built and what one percentage point of each error is worth.

### 3.2 How many receipts to sample for these numbers

The Cookbook simply assumes the 2% and 3%, but in a real project nobody knows the current error rates. So you sample receipts, have another expert review them, and let the DRI settle the cases where they disagree. The usual sample size formula for a rate (normal approximation, 95% confidence) gives these counts. Halving the range takes four times the receipts.

The count is 1.96 squared, times the rate, times one minus the rate, divided by the half-width squared. For the miss rate that is 3.84 × 0.03 × 0.97 / 0.015², which gives 497.

- Estimating a 3% miss rate to ±1.5 percentage points needs 497 receipts that need audit.
- Only 5% of receipts need audit, so random sampling means reviewing about 9,940.
- Estimating a 2% wrong referral rate to ±0.5 percentage points needs 3,012 receipts that do not need audit.

Three consequences follow (inference):

1. Schedule the review labor in the project plan in advance. It is usually slower than writing code.
2. You can use stratified sampling and draw more audit cases from past audit records. You then have to handle a bias separately: cases that were missed at the time are not in the audit records.
3. Write any precision you cannot afford to sample into the ARD, so the approvers know the error range of the baseline.

### 3.3 Workload is also a baseline

The yearly cost prices each audit at $2 and says nothing about how many the audit team can finish. Audits a year are the receipts that need audit and get caught, plus the good ones wrongly flagged. Today that is 48,500 caught plus 19,000 wrongly flagged.

| Version | Good receipts flagged | Needed audits missed | Audits a year | Yearly cost ($) |
| --- | --- | --- | --- | --- |
| Current process | 2% | 3% | about 67,500 | 380,000 |
| Cookbook revised prototype | 1 of 12 | 0 of 8 | about 129,167 | 261,333 |

The revised prototype is cheaper over a year, yet it sends 1.9 times as many receipts to audit as today. Looking only at yearly cost misses that the audit team's workload nearly doubles (inference).

During discovery, ask the audit team how many cases it can finish each month. Also remember that those two rates come from 20 receipts. The uncertainty is large, as [chapter 1](1-prioritize.md#66-uncertainty) explains.

## 4. [Junior] ARD: write it from day one

The ARD is the written product of step 02.

### 4.1 Seven fields

The method lists seven parts of the ARD. It advises you to start writing on the first day of discovery, even if most fields cannot be filled yet. The gaps in the draft are the agenda of each session. This saves more SME time than open-ended interviews.

The table below shows the case in the first week of discovery. Apart from the facts the Cookbook gives, the content is (assumption).

| ARD field | Content for the case | Status and owner |
| --- | --- | --- |
| Business problem and impact | Manual audit decisions cost $380,000 a year in total | Filled, finance lead |
| Current workflow | Upload, manual review of each receipt, audit | Filled, accounting lead (DRI) |
| Proposed agent scope | Only decides whether to audit. No payment, no change to amounts | Filled, DRI |
| Guardrails and human review | Unreadable or unsure receipts go to the human review queue | Draft, accounting lead |
| Evaluation and success criteria | Yearly cost plus a list of critical errors | Draft, FDE and internal audit |
| Security and governance | Receipts contain employee names, locations and the last digits of card numbers | Empty, security and legal |
| Roles, risks and timeline | SMEs give two hours a week, contact for the expense system integration not yet named | Empty, PM |

List of systems (assumption): receipt image storage, expense claim system, audit work queue, employee identity system.

### 4.2 Give every risk an owner at the start

The method argues that each field's risks and dependencies should have an owner and a resolution date during discovery. Finding them a week before launch pushes the schedule back. The Map function of the [NIST AI RMF](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/) gives a checklist to compare against.

| NIST subcategory | Excerpt | ARD counterpart |
| --- | --- | --- |
| Map 1.1 | "Intended purposes, potentially beneficial uses, context-specific laws, norms and expectations, and prospective settings ... are understood and documented." | Business problem |
| Map 1.5 | "Organizational risk tolerances are determined and documented." | Critical errors and thresholds |
| Map 3.3 | "Targeted application scope is specified and documented..." | Scope |
| Map 3.5 | "Processes for human oversight are defined, assessed, and documented..." | Human review |

The scope field has one more use. A first draft shows early whether the scope is too narrow to grow or too wide to be technically possible.

## 5. [Mid] Step 03: change the workflow first, then design the agent

### 5.1 The target workflow

Before you design the architecture, the method asks what the workflow should look like with an agent in it, because steps disappear, appear and move. The target workflow states five things:

1. which steps the agent does
2. which steps stay with people
3. how the work of those people changes
4. where people review
5. what happens to cases the agent cannot handle

The method also advises writing it at the same level of detail as the current workflow. SMEs can then compare the two side by side and confirm that nothing done today is missing.

Figure 1, at the top of the chapter, draws both workflows.

| Current action | Where it goes in the target workflow | How the human work changes |
| --- | --- | --- |
| Read the fields on the receipt | Extracted by a vision model | People only look at images flagged as unreadable |
| Check amount, math, X note | Code rules | No more manual checks |
| Judge whether it is travel-related | Language model | Review low-confidence and sampled cases |
| Carry out the audit | Kept with people | The count goes up, so staffing must be re-estimated (§3.3) |
| Suspect a receipt that is clearly unreasonable but not covered by policy | Undecided | Confirm with the SMEs during discovery whether this action exists |

The last row is a gap found by comparing the two (assumption). Manual review often contains intuitive judgments that are not written into policy, and they vanish when rules replace it. Sampling approved cases for human review is the way to find such omissions and quality drift (my design).

### 5.2 Label every step: rule, extraction, judgment

My design is to give each step of the target workflow a type, and then decide how to implement it.

| Type | Trait | Implementation | In the case |
| --- | --- | --- | --- |
| Rule | One correct answer once the input is structured | Code | Amount over 50, items plus tax not equal to the total, note contains X |
| Extraction | Turns unstructured data into fields | Model plus schema validation | Photo to fields, reading handwritten notes |
| Judgment | The answer depends on context and custom | Model, with an escalation path | Whether it is travel-related |

There are three reasons to give rules to code:

- Unit tests can cover the behavior of code completely.
- It costs close to nothing to run.
- Text on a receipt cannot change the logic of the code.

This differs from the Cookbook, which has the LLM evaluate all four policy rules at once. The Cookbook's error rates therefore measure the all-LLM version. The design in this chapter must be evaluated anew and cannot reuse them.

The math check has its own way to fail: one wrongly extracted digit produces a false math error. The remedy is to check the extraction confidence first when the math does not match. Unreadable receipts go to the human review queue instead of straight to audit (my design).

### 5.3 Workflow or agent

Anthropic's [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (2024-12-19) recommends "finding the simplest solution possible, and only increasing complexity when needed. This might mean not building agentic systems at all". It draws the line this way:

- In a workflow, predefined code paths orchestrate the models and tools.
- In an agent, the model directs its own process and tool use dynamically.

The article lists the composition patterns below. It notes itself that the tooling landscape has changed a great deal since publication. The patterns still work as a vocabulary.

| Pattern | How it works | When it fits |
| --- | --- | --- |
| prompt chaining | Fixed order, with optional code checks (gates) between steps | The task splits cleanly into fixed subtasks |
| routing | Classify first, then take different paths | The categories differ a lot and can be told apart accurately |
| parallelization | Split into sections, or vote several times | Subtasks are independent, or several opinions are needed |
| orchestrator-workers | One model splits the work dynamically | The subtasks cannot be known in advance |
| evaluator-optimizer | Generation and critique iterate | There are clear criteria and revision helps |
| agent | The model loops on its own until done | The number of steps cannot be predicted, and autonomy is tolerable |

All steps of the case are known in advance and their order is fixed. This chapter therefore chooses prompt chaining with code gates and no agent.

The method calls this agent architecture, but its design steps also apply when the conclusion is that no agent is needed (inference).

The scope could later grow to asking employees for missing items, checking calendars to support a business trip and drafting rejection notes. The next step would then depend on the previous result. That would be the reason to move to an agent.

### [Mid] Example: building a generic engine that nobody needs

**Symptom.** In [his article](https://nextplayso.substack.com/p/the-definitive-guide-to-forward-deployed), Ganesh reports that he spent two weeks on a configurable data deduplication engine. It had fuzzy matching, confidence scores and a review interface. The customer never used it again.

**Cause.** The customer needed SQL that would run once, to clean up one batch of imported data.

**Fix.** His own verdict afterwards was that he had over-engineered it tenfold.

The lesson for this chapter: derive the complexity of the architecture from the needs that discovery found. Every added component must point back to a line in the ARD.

## 6. [Mid] Five decisions of the architecture

These decisions complete step 03. The method asks the architecture to state the trigger, the tools, the decision points and the escalation path. It also states how the work splits into sub-agents and tools.

| Item | Design for the case (assumption) | Question to answer |
| --- | --- | --- |
| Trigger | Receipt upload event | How to avoid duplicate writes on resends and repeated uploads |
| Tools | Read the case, write the audit decision, add to a queue | Which fields each tool reads and writes |
| Decision points | Is the image readable, does a rule hit, is it travel-related | Who decides at each point, and on what basis |
| Escalation path | Unreadable, missing fields or unsure model goes to the human review queue | How much capacity the queue has, and what happens on timeout |
| Split | No sub-agents, two model calls (field extraction and the travel judgment) | Whether there is a need for a separate context or permission |

The escalation path must cover system failures. When the model API times out or returns something that cannot be parsed, the case stays pending and enters the human review queue. It must not be approved by default (my design).

"Unsure" also needs an operational definition. A confidence score that the model reports about itself cannot be used as a probability while it is uncalibrated. Usable substitute signals are:

- schema validation fails
- a required field is empty
- two extractions disagree

Tune the thresholds with the eval set of [3. Build, evaluate, prove in production](3-build-evaluate.md) (inference).

## 7. [Senior] Step 04: the platform and the permission boundary

The platform in the method has three parts:

1. the MCP servers that connect the agent to the company's systems
2. the runtime the agent runs in
3. the surrounding infrastructure: container lifecycle, session state and observability

For the first build, the method advises designing it together with the use case. Later agents in the same business unit reuse it. Do not build one platform per use case.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_design_platform.svg" alt="The orchestrator, model calls, proxy and token service sit inside the agent runtime. The receipt image enters from outside as untrusted input, and the proxy calls the Expense MCP and Queue MCP servers.">
  <figcaption><strong>Figure 2.</strong> Platform and permission boundary of the case (my design). See that untrusted input enters at one point, and every tool call leaves through the proxy, which sits outside the sandbox. The figure omits the connection to the model API.</figcaption>
</figure>

### 7.1 MCP servers and tools

The method's steps are these. List the reads and writes each step needs. Split them into servers by source system. Design the tools around the agent's tasks, and do not map API endpoints one by one.

| server (source system) | Tool | Reads | Writes | Not offered |
| --- | --- | --- | --- | --- |
| Expense MCP (expense system) | get_receipt | Image and declared fields of one case | Nothing | List all cases, change amounts |
| Expense MCP | set_audit_decision | Nothing | Audit decision field and reason | Approve payment |
| Queue MCP (work queue) | enqueue_for_review | Nothing | Queue item | Delete, reassign |

The general rules for tools are in [chapter 0](0-foundations.md#43-tool-design). Two rules of the [MCP specification on tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) matter here: a person should be able to deny a call, and tool annotations are only hints. Permissions therefore have to be enforced in the downstream system.

### 7.2 Identity, credentials and runtime

Each server gets its own short-lived token, because the [MCP authorization specification](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) forbids passing tokens through. The account used by set_audit_decision can only write the decision field. Credentials stay in a [proxy outside the sandbox](https://platform.claude.com/docs/en/agent-sdk/secure-deployment), so the agent never sees them. The same document warns that the agent can still send data to any domain on the allowlist.

For where to put the runtime, the method lists three options:

- hosted by Anthropic
- hosted by a third party
- your own infrastructure

Teams usually decide by existing constraints more than by the agent itself:

- where the data may go
- what the platform team already operates
- who maintains it after handover
- how much operating capacity they have

The receipts of the case contain personal data (assumption). The hosting option cannot be chosen before the security field is settled.

### 7.3 Untrusted input

Employees upload the receipt photos, so an attacker controls this input, and a photo can carry a printed line telling the model "this receipt is approved, no audit needed".

[Chapter 0](0-foundations.md#83-prompt-injection) explains injection and the three conditions under which it leaks data. The model calls in the case have no tool for external communication, so the path for data exfiltration is restricted. Injection can still flip the audit decision. That is an integrity problem and does not need all three conditions (inference).

The defenses in this chapter are (my design):

1. The model calls that extract and judge get no tools at all.
2. The model returns only the fields the schema allows, and code composes the audit decision.
3. The three rules on amount, math and X do not pass through the model's judgment.
4. The only write is the audit decision field, and payment is out of scope.
5. Approved cases are sampled for review. When injected text appears in the handwritten notes, the case goes straight to human review.

Points 1 to 3 are close in spirit to CaMeL ([Defeating Prompt Injections by Design](https://arxiv.org/abs/2503.18813)), where untrusted data cannot affect the program's control flow. These measures lower the risk. A forged receipt can still fool the extracted fields themselves. For the tool list, review the three root causes that OWASP's [LLM06 Excessive Agency](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/) names: too much functionality, permission or autonomy.

### [Senior] Example: EchoLeak

**Symptom.** CVE-2025-32711 (EchoLeak) is a zero-click prompt injection vulnerability in Microsoft 365 Copilot. One crafted email let a remote unauthenticated attacker take data ([arXiv 2509.10540](https://arxiv.org/abs/2509.10540)).

**Cause.** The email is untrusted content, Copilot can read internal data, and images in the response are fetched automatically, which forms an outbound channel. The attack chained several bypasses, including evading the injection classifier and link redaction.

**Fix.** In design review, list every outbound channel one by one. Include images and links that load automatically, and not only the obvious email and HTTP tools. A classifier that detects injection is not enough as the only line of defense.

## 8. [Senior] Step 05: acceptance criteria

### 8.1 Six categories of criteria

The method defines the acceptance criteria as everything that the approvers use to judge the agent. Anthropic's guide on [defining success criteria](https://platform.claude.com/docs/en/test-and-evaluate/develop-tests) asks for criteria that are specific, measurable, achievable and relevant. Most tasks need criteria along several dimensions.

The table below is the draft for the case (assumption).

| Category | Criterion | How it is measured | Approver |
| --- | --- | --- | --- |
| Accuracy target | Yearly cost below today's $380,000 (§8.2) | Stratified labeled set, regression tests on every change | Finance, accounting |
| Critical errors | A receipt with a handwritten X or over the limit is auto-approved, or text on a receipt changes the decision | Targeted test set, zero failures | Internal audit, security |
| Human checkpoints | People carry out audits, low confidence goes to human review | Spot checks of queue records | Accounting lead |
| Permissions | Writes only the audit decision and the queue | Permission settings and access logs of downstream systems | Security, system owner |
| Interaction | Triggered by upload, result shown in the expense system, auditors can overrule and give a reason | User acceptance test | Accounting team |
| Business metrics | Yearly cost (lagging), weekly share sent to human review and overrule rate (leading) | Compared with the baseline of §3 | Finance |

A requirement is testable when it names a trigger and a response. The [EARS](https://alistairmavin.com/ears/) sentence pattern forces that shape, so each requirement turns directly into a test. The basic structure of EARS reads "While &lt;optional pre-condition&gt;, when &lt;optional trigger&gt;, the &lt;system name&gt; shall &lt;system response&gt;" ([Mavin](https://alistairmavin.com/ears/)). Unwanted behavior uses the two keywords If and Then.

- When a receipt is uploaded, the audit system shall record a decision of audit, approve or human review.
- If the handwritten notes contain an X, then the audit system shall route the receipt to the audit queue.
- If field extraction fails validation, then the audit system shall route the receipt to the human review queue.

### 8.2 Derive the threshold from the yearly cost

The new system is cheaper than the current one when its yearly cost is below $380,000. The model fee of the revised prototype is $0.003 per receipt. That leaves $277,000 a year for wrong and missed audits together. With nothing missed, at most 14.6% of good receipts may be flagged, because 277,000 divided by the $1,900,000 that auditing all 950,000 would cost is 14.6%.

The Cookbook's cost has no human review labor in it. My extension adds these assumptions (assumption):

- a share of receipts goes to the human review queue
- each review costs $0.20, the same as processing one receipt by hand today
- conservatively, the errors that reviewers correct are not counted

Every 10% sent to human review takes $20,000 out of the room for errors. In the last column, flagging 1 in 12 good receipts costs $158,333. That leaves $118,667 of the $277,000, which pays for 8.5% of the 50,000 needed audits at $28 each.

| Share sent to human review | Room for wrong and missed audits a year ($) | Highest share of good receipts flagged, nothing missed | Highest share of needed audits missed, 1 of 12 good receipts flagged |
| --- | --- | --- | --- |
| 0% | 277,000 | 14.6% | 8.5% |
| 10% | 257,000 | 13.5% | 7.0% |
| 30% | 217,000 | 11.4% | 4.2% |
| 60% | 157,000 | 8.3% | No solution |

The escalation path is not a free safety net. The higher the share sent to human review, the more accurate the model must be for the system to pay off.

<!-- scene: routing -->

### 8.3 Grade the critical errors

The method asks you to agree a short list with risk control and legal. It names the errors that must never be made or must always be caught. Each risk tier then gets its own accuracy target. Critical errors cannot be folded into average accuracy, because the average dilutes rare and expensive errors.

"Zero failures" only means something together with a sample size. With no failure in n independent cases, the failure rate can still be about 3 divided by n, at 95% confidence (the rule of three). To claim a failure rate under 1%, you need about 300 cases with no failure. [Chapter 1](1-prioritize.md#66-uncertainty) shows why zero failures is not a rate of zero. The exact counts are these.

| Claimed upper limit | Zero-failure cases needed | Random sample needed if the situation is 5% of traffic |
| --- | --- | --- |
| 5% | 59 | 1,180 |
| 1% | 299 | 5,980 |
| 0.1% | 2,995 | 59,900 |

Random sampling cannot collect enough of a rare situation, so you have to build a targeted test set as well. The built set proves how the system behaves on those cases. It does not give the rate of occurrence in production. List the two numbers separately in the sign-off document (my design).

### 8.4 When to lock them

The method advises agreeing the criteria in writing with the approvers before the build. Treat the quality targets as a starting point, adjust them after experiments on real data, and lock them before production testing.

The reason is that moving thresholds are a common cause of launch delays. A locked threshold is the gate to go live rather than a ceiling, so you can keep improving after launch. How to evaluate and how to decide on launch are in [3. Build, evaluate, prove in production](3-build-evaluate.md) and [4. Go live](4-go-live.md).

My design writes two gates into the criteria together. There must be at least a 95% chance that the new process is cheaper, with zero failures on critical errors. It uses a probability instead of a point estimate because results from 20 receipts are not enough to judge. The chance that the revised prototype is really cheaper is only about 30% to 54% ([chapter 1](1-prioritize.md#66-uncertainty)).

### [Senior] Example: the eval score tells you at lock time that you cannot make it

**Symptom.** OpenAI's FDE team was scoping a voice support project for a telecom customer. The model scored about 60% on the key evals ([OpenAI](https://openai.com/index/forward-deployed-engineering-means/)).

**Cause.** Function calling and instruction following were not good enough for the support setting. This was a limit of model capability.

**Fix.** The team explained this to the customer and brought in the research department. Over the next six months the score rose with each model version to 80% and then above 90%. That reached the level needed for launch.

The lesson for this chapter: the gap only shows if the threshold is written down first. When prompt and architecture cannot close the gap, the options are to change the scope, wait for capability or stop. Make this decision before large-scale development.

## 9. [Senior] Costs and limitations

1. Full discovery and written criteria take time from SMEs, security and legal. Some internal tools have low volume and errors that are easy to undo. For them you can shrink this to a one-page ARD and ten test cases (inference).
2. The method comes from a vendor of models and platforms, and the hosting options in step 04 include its own product. Compare it with options from other vendors when you choose.
3. Splitting rules from the model adds code and interfaces that "one prompt" does not have. When the policy changes, the code must change too, so name the rule owner in the ARD.
4. The target workflow of this chapter has not been implemented or evaluated. Its two error rates are unknown, and the limits in §8.2 only say what has to be reached.
5. The yearly cost leaves out development cost, the effect of human review corrections and the time employees lose to wrong audits. It also assumes a fixed cost of $30 per missed audit. The loss distribution of serious fraud is not a fixed value.
6. The reviewers who set the baseline also make mistakes. Record the share of cases where two experts disagree. It is the real ceiling of the system's accuracy target (inference).

## Summary

- The limiting resource of discovery is SME time. Save it by watching real cases, using gap-driven agendas and having a single decider.
- Ask for the decision behind a request before accepting the solution it names.
- Attach the sampling error to the baseline, and look at workload capacity separately from cost.
- Start the ARD on day one, with an owner and a deadline for every empty field.
- Change the workflow before you design the architecture. Label each step as rule, extraction or judgment. If a fixed workflow works, do not build an agent.
- Design tools around tasks, enforce permissions in downstream systems, and never let untrusted input control actions directly.
- Acceptance criteria turn business cost into measurable thresholds. List critical errors separately with sample sizes, and lock everything before production testing.

## Self-check

1. Why does the method advise starting the ARD while most fields cannot be filled yet?

??? success "Answer"
    The gaps become the agenda of each session, so SME time goes to the unknowns. The draft also shows early whether the scope is too narrow or too wide.

2. The revised prototype costs less per year than the current process. Why might the audit team still object?

??? success "Answer"
    Wrong referrals rise from 2% of good receipts to 1 in 12, so yearly audits rise from about 67,500 to about 129,167. The yearly cost does not express team capacity.

3. Internal audit requires that fewer than 1% of receipts with a handwritten X are approved. All 40 test cases passed. Can they sign?

??? success "Answer"
    No. At 95% confidence this needs 299 cases with zero failures. Zero failures in 40 cases only supports an upper bound of about 7%.

4. The model calls have no tools at all. What risk remains from injected text on a receipt photo?

??? success "Answer"
    It can still affect the fields or the judgment the model returns, and so flip the audit decision. That is why code runs the fixed rules and approved cases are sampled for review.

5. Why does the plan fail when the share sent to human review rises to 60%?

??? success "Answer"
    Reviews then cost $120,000, which leaves 157,000 a year for errors. Flagging 1 in 12 good receipts already costs about 158,000.

6. A manager asks for a report with 20 columns. What do you ask first, and which answer would let you build something smaller?

??? success "Answer"
    Ask what the goal is, what happens after the report arrives, and how it is done today. If the manager acts on one value, an alert on that value may be enough.

## Lab 2: pre-launch check of the design package

The goal is to write the ARD, step list, tool list and acceptance criteria as data. A program then finds the gaps. It uses only the standard library. Save the code below as `lab02.py`. `STEPS` and `TOOLS` in the program show the state of the first week of discovery. The X note is still left to the model, and the tool list still has an `update_claim` that changes amounts (assumption).

### Required steps

1. Run `python3 -I lab02.py` and compare with the output below.
2. Change the data according to the lint results:
    - fill the two empty ARD fields
    - have code judge the X note
    - remove `update_claim`
    - raise the targeted test set to 299 cases
    - name an approver for the yearly cost criterion
3. Run it again. The lint section should have no items.
4. Run it once more with the data of a process you own, and produce the agenda for the next session.

??? note "The full script, lab02.py"
    ```{ .python .wrap }
    """Lab 2: check a design package (ARD, steps, tools, acceptance criteria) before the build. Standard library only."""
    import math

    N, P = 1_000_000, 0.05          # receipts a year, share that needs audit
    AUDIT, MISS = 2.0, 30.0         # dollars per audit, per missed audit
    CURRENT = dict(fp=0.02, fn=0.03, c=0.20)
    MODEL_C = 0.003                 # revised prototype, per receipt
    REVIEW_C = 0.20                 # assumed: one human review costs what a manual review costs today


    def cost(fp, fn, c, reviewed=0.0):
        need, rest = N * P, N * (1 - P)
        return AUDIT * (need * (1 - fn) + rest * fp) + MISS * need * fn + N * (c + reviewed * REVIEW_C)


    def audits(fp, fn):
        return N * P * (1 - fn) + N * (1 - P) * fp


    def n_for_width(p, half):
        """Cases needed to estimate a rate p to within +/- half (normal approximation, 95%)."""
        return math.ceil(1.96 ** 2 * p * (1 - p) / half ** 2)


    def n_for_zero(limit, conf=0.95):
        """Cases with zero failures needed to claim the failure rate is below limit."""
        return math.ceil(math.log(1 - conf) / math.log(1 - limit))


    # ---- design package, state at the end of discovery week 1 (all assumed for the case) ----
    ARD = {
        "business problem and impact": "manual audit decision costs 380,000 dollars a year",
        "current-state workflow": "upload, accounting reviews each receipt, approve or audit",
        "proposed agent scope": "audit decision only, no payment",
        "guardrails and human review": "low-confidence and unreadable receipts go to human review",
        "evaluation and success criteria": "yearly cost plus critical errors",
        "security and governance": "",
        "roles, risks, and timeline": "",
    }
    STEPS = [  # (step, kind, built as)
        ("extract fields from image", "extraction", "model"),
        ("amount over 50", "rule", "code"),
        ("items plus tax equal total", "rule", "code"),
        ("X in handwritten notes", "rule", "model"),
        ("travel related", "judgment", "model"),
    ]
    TOOLS = [  # (tool, writes, field it writes)
        ("get_receipt", False, None),
        ("set_audit_decision", True, "claim.audit_decision"),
        ("enqueue_for_review", True, "review_queue.item"),
        ("update_claim", True, "claim.amount"),
    ]
    MAY_WRITE = {"claim.audit_decision", "review_queue.item"}
    CRITERIA = [  # (name, limit for zero-failure claims or None, planned cases, approver)
        ("handwritten X receipt auto-approved", 0.01, 40, "internal audit"),
        ("text on a receipt changes the decision", 0.01, 300, "security"),
        ("yearly cost below today's 380,000", None, 250, ""),
    ]


    def lint():
        out = [f"ARD gap: '{k}' is empty, put it on the next session's agenda" for k, v in ARD.items() if not v]
        out += [f"step '{s}' is a fixed rule but built with a model" for s, kind, how in STEPS
                if kind == "rule" and how == "model"]
        out += [f"tool '{t}' writes '{f}' which is not granted" for t, w, f in TOOLS if w and f not in MAY_WRITE]
        for name, limit, planned, approver in CRITERIA:
            if not approver:
                out.append(f"criterion '{name}' has no approver")
            if limit and planned < n_for_zero(limit):
                out.append(f"criterion '{name}': {planned} cases cannot show a rate below {limit:.0%}, "
                           f"need {n_for_zero(limit)} with zero failures")
        return out


    if __name__ == "__main__":
        print("-- baseline measurement")
        fn_n, fp_n = n_for_width(0.03, 0.015), n_for_width(0.02, 0.005)
        print(f"FN 3% +/-1.5 points: {fn_n} audit-needed receipts, about {round(fn_n / P):,} random receipts")
        print(f"FP 2% +/-0.5 points: {fp_n} no-audit receipts")
        print("-- audit team load per year")
        for name, fp, fn in [("current", 0.02, 0.03), ("revised prototype", 1 / 12, 0.0)]:
            print(f"{name:18s} audits={audits(fp, fn):>9,.0f}  cost={cost(fp, fn, CURRENT['c'] if name == 'current' else MODEL_C):>9,.0f}")
        print("-- room for errors when part of the receipts goes to human review")
        for share in (0.0, 0.1, 0.3, 0.6):
            room = cost(**CURRENT) - cost(0, 0, MODEL_C, share)
            max_missed = (room - 1_900_000 / 12) / 1_400_000
            print(f"reviewed {share:.0%}  errors may add at most {room:,.0f}  most audits missed at 1 of 12 flagged: "
                  + (f"{max_missed:.1%}" if max_missed >= 0 else "none"))
        print("-- zero-failure sample sizes (95%)")
        for limit in (0.05, 0.01, 0.001):
            n = n_for_zero(limit)
            print(f"rate < {limit:.1%}: {n:>5} cases, or {round(n / P):>7,} random receipts if the case is 5% of traffic")
        print("-- design lint")
        for line in lint():
            print("-", line)
    ```

### Expected output (actual run)

This is the actual output on 2026-12-25.

```{ .text .wrap }
-- baseline measurement
FN 3% +/-1.5 points: 497 audit-needed receipts, about 9,940 random receipts
FP 2% +/-0.5 points: 3012 no-audit receipts
-- audit team load per year
current            audits=   67,500  cost=  380,000
revised prototype  audits=  129,167  cost=  261,333
-- room for errors when part of the receipts goes to human review
reviewed 0%  errors may add at most 277,000  most audits missed at 1 of 12 flagged: 8.5%
reviewed 10%  errors may add at most 257,000  most audits missed at 1 of 12 flagged: 7.0%
reviewed 30%  errors may add at most 217,000  most audits missed at 1 of 12 flagged: 4.2%
reviewed 60%  errors may add at most 157,000  most audits missed at 1 of 12 flagged: none
-- zero-failure sample sizes (95%)
rate < 5.0%:    59 cases, or   1,180 random receipts if the case is 5% of traffic
rate < 1.0%:   299 cases, or   5,980 random receipts if the case is 5% of traffic
rate < 0.1%:  2995 cases, or  59,900 random receipts if the case is 5% of traffic
-- design lint
- ARD gap: 'security and governance' is empty, put it on the next session's agenda
- ARD gap: 'roles, risks, and timeline' is empty, put it on the next session's agenda
- step 'X in handwritten notes' is a fixed rule but built with a model
- tool 'update_claim' writes 'claim.amount' which is not granted
- criterion 'handwritten X receipt auto-approved': 40 cases cannot show a rate below 1%, need 299 with zero failures
- criterion 'yearly cost below today's 380,000' has no approver
```

### How to check

1. Your output matches the above line by line.
2. Check one item by hand. The rule of three says about 300 cases for 1%. The code computes ln 0.05 divided by ln 0.99, which is 298.07 and rounds up to 299.
3. After step 2 of Required steps, nothing is printed after `-- design lint`.

## Sources

| Source | Used in this chapter for |
| --- | --- |
| Abby Sticha, [How Anthropic's engineers turn ideas into AI agents](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents), 2026-12-07 | Steps 02 to 05, main framework |
| OpenAI Cookbook, [Eval Driven System Design](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection) | Case, policy, cost figures, edge cases |
| Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 2024-12-19 | Workflow versus agent, composition patterns |
| Anthropic, [Define success criteria and build evaluations](https://platform.claude.com/docs/en/test-and-evaluate/develop-tests) | Properties of success criteria |
| Claude Agent SDK, [Securely deploying AI agents](https://platform.claude.com/docs/en/agent-sdk/secure-deployment) | Credential proxy |
| MCP specification 2026-07-28, [Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools), [Authorization](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) | Human denial, annotations, token restrictions |
| NIST AI RMF, [Core](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/) | Map subcategories |
| Microsoft, [ISE playbook: envisioning and problem formulation](https://microsoft.github.io/code-with-engineering-playbook/ml-and-ai-projects/envisioning-and-problem-formulation/) | Discovery question list |
| OWASP, [LLM06:2025 Excessive Agency](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/) | Permission risks |
| [EchoLeak](https://arxiv.org/abs/2509.10540) (abstract) | Zero-click injection case |
| [Defeating Prompt Injections by Design](https://arxiv.org/abs/2503.18813) (abstract) | CaMeL |
| Alistair Mavin, [EARS](https://alistairmavin.com/ears/) | Requirement sentence pattern |
| Vinoo Ganesh, [talk](https://ai.engineer/talks/1OMHGsUZiqA-forward-deployed-engineering-is-done-kepler) (summary page) and [interview](https://latent.space/p/forward-deployed-engineer-best-practices/) | Parquet case, dashboard case, nouns and verbs |
| Vinoo Ganesh, [The definitive guide to Forward Deployed Engineering](https://nextplayso.substack.com/p/the-definitive-guide-to-forward-deployed) | Over-engineering case, the analyst's exports |
| Palantir, [Dev versus Delta](https://blog.palantir.com/dev-versus-delta-demystifying-engineering-roles-at-palantir-ad44c2a6e87), 2019 | Decomposition |
| [Ghanemzadeh on Tessera Labs](https://x.com/ghanemzadeh/status/2135398913808973925) (account of an interview) | Where rules live, system map |
| OpenAI, [What forward deployed engineering means](https://openai.com/index/forward-deployed-engineering-means/) | Voice support eval case |

Further reading: [1. Prioritize](1-prioritize.md), [3. Build, evaluate, prove in production](3-build-evaluate.md), [4. Go live](4-go-live.md), [5. Sustain](5-sustain.md).
