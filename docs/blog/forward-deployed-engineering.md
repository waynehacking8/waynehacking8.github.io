---
description: "A textbook for the forward deployed engineer, organized by the five phases of Anthropic's FDE method and worked through one case: a model-based system that audits expense receipts. Foundations, prioritization, design, evals, go-live, operation and handover."
date: "2026-12-15"
updated: "2026-12-28"
language: "en"
hero: climb
image: "https://wayne.is-a.dev/assets/blog/forward-deployed-engineering/cover-anthropic.png"
tags:
  - Agents
  - Evals
  - Security
---
# FDE: A textbook for the forward deployed engineer

A forward deployed engineer (FDE) is a software engineer who alternates between customer teams and their own company's core product teams ([Orosz, 2025](https://newsletter.pragmaticengineer.com/p/forward-deployed-engineers)). The role began at Palantir, whose engineers [describe its focus](https://blog.palantir.com/dev-versus-delta-demystifying-engineering-roles-at-palantir-ad44c2a6e87) as "one customer, many capabilities". This book follows the customer side, where the job runs from choosing a problem to handing the running system to the team that owns it.

An agent that works in a demo can still stall before a customer runs it. The method that Anthropic's FDEs use says where the time goes: "In our experience, the build itself is rarely the long pole. Environment setup, system access, expert availability, scope definition, and sign-off are." ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)) The long pole is the slowest part. This book follows the whole path on one case, where a working prototype is still far from approval to launch.

## The running case

Every chapter works on this one system, an audit of expense receipts. It comes from the OpenAI Cookbook [Eval Driven System Design](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection), which calls its business scenario hypothetical. Read this section first, because later chapters only link back to it.

### What happens to a receipt

An employee uploads a photo of a receipt. Somebody has to decide whether it needs an audit, which is a closer check by a person. Four rules decide that, and breaking any one of them is enough:

| Rule | The receipt goes to audit when |
| --- | --- |
| Travel | the expense is not travel-related |
| Amount | the amount is over $50 |
| Arithmetic | the line items plus tax do not equal the total |
| Handwriting | there is a handwritten X on it |

First a model reads the photo and writes down the fields: merchant, line items, tax, total and handwritten notes. Then the four rules are applied to those fields. In the Cookbook's prototype a second model applies all four. In the design of this book (my design), code does the sum, the $50 limit and the check for an X. A model judges only whether the expense is travel. A person decides the doubtful cases and also checks a sample of the approved receipts, because a missed audit only shows up when somebody looks.

The decision can be wrong in two ways. A **false positive (FP)** sends a good receipt to audit, so somebody audits for nothing. A **false negative (FN)** lets through a receipt that needed the audit.

### What a year costs

The Cookbook assumes 1,000,000 receipts a year, about 2,740 a day, and 5% of them need an audit. An audit costs $2, and a missed audit loses $30 on average. Today accounting does the job by hand. It audits 2% of the good receipts, misses 3% of those that need audit. It spends $0.20 handling each receipt.

The Cookbook tested its prototype on 20 receipts that people had labelled: 8 that needed audit and 12 that did not. The first version used OpenAI's o4-mini model. The Cookbook's text gives two counts for that version, two errors of each kind and one. This book follows its cost code, which uses one. The Cookbook then changed the prompts and moved to the cheaper gpt-4.1-mini. Here is one year under each of the three:

| Yearly cost | Today | First prototype | Revised prototype |
| --- | --- | --- | --- |
| Good receipts wrongly audited | 2% | 1 of 12 | 1 of 12 |
| Needed audits missed | 3% | 1 of 8 | 0 of 8 |
| The 50,000 needed audits, at $2 | $100,000 | $100,000 | $100,000 |
| Good receipts audited, out of 950,000, at $2 | $38,000 | $158,333 | $158,333 |
| Missed audits, out of 50,000, at $28 more each | $42,000 | $175,000 | $0 |
| Handling or model fee, 1,000,000 receipts | $200,000 | $10,000 | $3,000 |
| Total | $380,000 | $443,333 | $261,333 |

A missed audit adds $28 rather than $30, because the row of 50,000 needed audits already counts its $2.

On these figures the revised prototype saves $118,667, or about $119,000 a year. The figures rest on 20 receipts, and missing 0 of 8 does not show that the system never misses. The statistics that allow for this put the chance that the prototype is really cheaper at only 30% to 54%, depending on the starting assumption. [Chapter 1](fde/1-prioritize.md#66-uncertainty) explains how. So [chapter 4](fde/4-go-live.md) ends with HOLD, which means do not launch yet, and lists the missing evidence.

## The whole job

An FDE project turns one line on a customer's wish list into a system that the customer runs. It does that in five phases, and each one hands something to the next:

1. **Prioritize** picks a use case. It hands on a route, a value estimate and a list of gaps.
2. **Discover and design** records how the work is done today. It hands on the target workflow, the architecture and the acceptance criteria.
3. **Build and evaluate** tests a prototype on labelled cases, then beside people on live traffic. It hands on that evidence.
4. **Go live** weighs the evidence against the criteria and records GO (launch), HOLD (not yet) or NO-GO (stop).
5. **Sustain** rolls the system out, watches it and gives it an owner. Errors found there become new test cases.

## How to read it

Read the chapters in order for a first pass. Each one has a lab in standard-library Python with its real output, exercises with answers, and the limits of its claims. The tags [Junior], [Mid] and [Senior] on headings say how much FDE experience a section assumes.

| Chapter | Method phase (steps) | What you can do after it |
| --- | --- | --- |
| [0. Foundations](fde/0-foundations.md) | prerequisite, not part of the method | choose a control structure, design tools, limit what a model can do |
| [1. Prioritize](fde/1-prioritize.md) | Prioritize (01) | rank use cases and check that one is feasible |
| [2. Discover and design](fde/2-discover-design.md) | Discover and design (02 to 05) | map the process, set the target, design the system and its gates |
| [3. Build, evaluate, prove in production](fde/3-build-evaluate.md) | Build, evaluate and prove (06 to 10) | build evals, read their uncertainty, prove the system on live traffic |
| [4. Go live](fde/4-go-live.md) | Go live (11) | run a go or no-go decision with sign-offs |
| [5. Sustain](fde/5-sustain.md) | Sustain (12 and 13) | roll out, monitor, change models and hand over |
| [6. Field practice](fde/6-field-practice.md) | not part of the method | find the real problem on site, get access, report back and leave |
| [Appendix](fde/appendix.md) | not part of the method | turn field work into product and teach others |

Three marks separate sources from my own work, here and in every chapter:

- **(my design)**: a choice I made for the case.
- **(inference)**: a conclusion I drew from the data.
- **(assumption)**: a condition I added so the case can be worked.

API parameters, prices, model names and regulation dates reflect what I read on 2026-12-23. The pages on other methods and tools were read on 2026-12-25, and the sources of chapter 6 on 2026-12-28. Check them again before you use them.

## The method behind the chapters

The structure follows [How Anthropic's engineers turn ideas into AI agents](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) (Sticha, 2026), which describes five phases and 13 steps. The chapters call it "the method". That is one vendor's practice for building agents, so treat it as a well-documented method rather than an industry standard. Others draw the map differently:

| Who | How they cut the job |
| --- | --- |
| [Palantir](https://blog.palantir.com/dev-versus-delta-demystifying-engineering-roles-at-palantir-ad44c2a6e87) | By role: a Delta serves one customer with many capabilities, a Dev builds one capability for many customers |
| [OpenAI's FDE team](https://openai.com/index/forward-deployed-engineering-means/) | By principles: start with the outcome, make success repeatable, close intelligence gaps as they appear |
| [AWS](https://docs.aws.amazon.com/wellarchitected/latest/generative-ai-lens/generative-ai-lifecycle.html) | A generative AI lifecycle from scoping to continuous improvement, with model selection and model customization as phases of their own |
| [Microsoft](https://learn.microsoft.com/en-us/azure/cloud-adoption-framework/ai-agents/) | Agent adoption from the organization's side: readiness, architecture and governance, operational standards |
| [Google](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) | MLOps, the running of machine learning systems, for systems that retrain their own model, which this case does not do |

This book follows Anthropic's map because go-live and upkeep get numbered steps of their own, 11 to 13.
