---
description: "A textbook for the forward deployed engineer, organized by the five phases of Anthropic's FDE method and worked through one case: an agent system that audits expense receipts. Foundations, prioritization, design, evals, go-live, operation and handover."
date: "2026-12-15"
updated: "2026-12-23"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/forward-deployed-engineering/cover-anthropic.png"
tags:
  - Agents
  - Evals
  - Security
---
# FDE: A textbook for the forward deployed engineer

An agent that works in a demo can still stall before it reaches production at a customer. The method Anthropic's forward deployed engineers (FDEs) use says: "In our experience, the build itself is rarely the long pole. Environment setup, system access, expert availability, scope definition, and sign-off are." ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents))

An FDE is a software engineer who works inside a customer's organization and builds the real system there ([Orosz, 2025](https://newsletter.pragmaticengineer.com/p/forward-deployed-engineers)). The job runs from choosing a problem to handing a running system to the team that owns it. This textbook covers that whole path, one chapter for each phase.

![Map of the textbook: foundations at base camp, then prioritize, discover and design, build and prove, go live and sustain, with an appendix](../assets/blog/fde/fde_map.png)

*Figure 1. The route through the textbook. The five numbered stops are the phases of the method.*

## The backbone

The structure follows [How Anthropic's engineers turn ideas into AI agents](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) (Sticha, 2026). It describes five phases and 13 steps. It is one vendor's practice for building agents, so treat it as a well-documented method and not as an industry standard.

| Chapter | Method phase (steps) | What you can do after it |
| --- | --- | --- |
| [0. Foundations](fde/0-foundations.md) | prerequisite, not part of the method | choose a control structure, design tools, limit what a model can do |
| [1. Prioritize](fde/1-prioritize.md) | Prioritize (01) | rank use cases and check that one is feasible |
| [2. Discover and design](fde/2-discover-design.md) | Discover and design (02 to 05) | map the process, set the target, design the system and its gates |
| [3. Build, evaluate, prove in production](fde/3-build-evaluate.md) | Build, evaluate and prove (06 to 10) | build evals, read their uncertainty, prove the system on live traffic |
| [4. Go live](fde/4-go-live.md) | Go live (11) | run a go or no-go decision with sign-offs |
| [5. Sustain](fde/5-sustain.md) | Sustain (12 and 13) | roll out, monitor, change models and hand over |
| [Appendix](fde/appendix.md) | not part of the method | turn field work into product and teach others |

## The running case

Every chapter works on the same system: an audit of expense receipts, taken from the OpenAI Cookbook [Eval Driven System Design](https://developers.openai.com/cookbook/examples/partners/eval_driven_system_design/receipt_inspection). The Cookbook states that the business scenario is hypothetical. It assumes 1,000,000 receipts a year, of which 5% need an audit. An audit costs $2, and a missed one costs $30.

The case shows why the order of the chapters matters. The current manual process costs $380,000 a year in the Cookbook's model. The revised prototype reaches $261,333 on 20 labelled receipts. That sample is too small to carry the decision: the chance that the prototype is cheaper is 30% to 54%, depending on the prior. [Chapter 4](fde/4-go-live.md) therefore ends with a HOLD and a list of the missing evidence.

## How to read it

Read the chapters in order for a first pass. Each one has a lab in standard-library Python with its real output, exercises with answers, and the limits of its claims.

Three marks separate sources from my own work:

- **(my design)**: a choice I made for the case.
- **(inference)**: a conclusion I drew from the data.
- **(assumption)**: a condition I added so the case can be worked.

API parameters, prices, model names and regulation dates reflect what I read on 2026-12-23. Check them again before you use them.
