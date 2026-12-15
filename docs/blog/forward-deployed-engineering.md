---
description: "The skills a forward deployed engineer needs, in the order an engagement uses them: how the model fails, the agent loop, tools and skills, choosing the problem, defining done, infrastructure, evals, security review and handover. Built from Anthropic's FDE curriculum and practitioners' accounts."
date: "2026-12-15"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/forward-deployed-engineering/cover-anthropic.png"
tags:
  - Agents
  - Evals
  - Security
---
# FDE: What a forward deployed engineer needs to know

An agent that works in a demo can still stall before it reaches production at a customer, and the model is seldom what holds it up. The method Anthropic's FDEs use says: "In our experience, the build itself is rarely the long pole. Environment setup, system access, expert availability, scope definition, and sign-off are." ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)) Getting past each of these takes skills the model does not supply: choosing a problem the customer will sign off on, getting access to its systems, defining what done means, proving the agent with evals, passing security review, and handing the result to the team that will run it.

Covering all of them is the job of the forward deployed engineer (FDE). Those skills are hard to learn from outside. Anthropic's training for the role is not public, and job postings name the outcomes they expect without the skills behind them.

An FDE is a software engineer who works inside a customer's organization and builds the real system there. Selling the product and supporting it from a distance are other roles. Palantir made the role known, and AI vendors now hire for it too ([Orosz, 2025](https://newsletter.pragmaticengineer.com/p/forward-deployed-engineers)).

In October 2026 Anthropic announced the Claude Frontier Academy, which aims to train "10,000 Frontier Deployed Engineers (FDEs) by the end of 2027" ([Anthropic, 2026](https://www.anthropic.com/news/claude-frontier-academy)). The Academy writes frontier where Anthropic's own job postings and the rest of the industry write forward. This post uses FDE for both.

The program page describes the job in one sentence: "They choose the problems worth solving, build on the company’s own systems and data, get the work through security review, and change how the teams around them work." The next sentence is "Then they teach others" ([Anthropic, 2026](https://claude.com/programs/frontier-academy)).

That sentence lists outcomes. This post works out the skills behind each outcome, in the order you need them. For each skill it explains how it works, why it holds and what it costs.

The Residency is the Academy's first program: a multi-day in person course, then 12 weeks leading a real use case at the participant's own organization. Its material is not public. A participant's video shows the session titles and the final exam scenario ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs)), and that is all I take from it. The rest comes from four public sources:

1. The free courses on [Anthropic Academy](https://academy.claude.com/) that third-party summaries list in Anthropic's FDE learning path (I could not reach the path page itself), plus its introduction to evals.
2. Anthropic's [Notes from the Field](https://claude.com/resources/collections/notes-from-the-field) articles, written by its FDEs and technical deployment leads.
3. Anthropic's FDE job postings, which say what an FDE is expected to deliver.
4. Write-ups and talks by people who did the job at Palantir, OpenAI, Sierra, Ramp and smaller companies.

The courses and articles describe how the work should go. The practitioners describe where it actually breaks. When a claim rests on one person's story, I say so.

Product tutorials are out of scope. Claude products appear only as examples of a mechanism. One running example ties the sections together. Veridian Global Bank, a fictional bank in Singapore, has a backlog of overdue periodic know-your-customer (KYC) reviews that its regulator flagged at the last inspection. The bank wants an FDE. This is the scenario of the Residency's final practical ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=95s)).

Four terms recur. A periodic review re-checks an existing customer's file. A customer risk rating sets how deep that check goes and how often it comes round. Screening matches customers and the people connected to them against sanctions lists, politically exposed persons (PEPs) and adverse media. Maker-checker means one person prepares a decision and another approves it.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/fig_fde_skill_map.png" width="2000" height="2029" alt="The skills in this post. Foundations come first. The six steps of one engagement run in order, while infrastructure requests and the security review run alongside them from week one. The text covers each where its details are first needed. Each box names its main public source, and the mapping is mine." class="pb-diagram" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> The skills in this post. Foundations come first. The six steps of one engagement run in order, while infrastructure requests and the security review run alongside them from week one. The text covers each where its details are first needed. Each box names its main public source, and the mapping is mine.<span class="pb-cap-src">Image source: drawn by me from the Anthropic Academy courses, <a href="https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents">Sticha, 2026</a> and <a href="https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build">Bricken, 2026</a>.</span></figcaption>
</figure>

## Foundations

Three things come before the first customer meeting: what the model can and cannot do, how an agent runs, and how you extend it. Without them you cannot judge a demo, let alone a design.

### Know the model you are deploying

Anthropic's course *AI capabilities and limitations* describes a model by four properties: next token prediction, knowledge, working memory and steerability ([Anthropic Academy](https://academy.claude.com/courses/ai-capabilities-and-limitations)). Each property is a range, and the same mechanism produces both the capability and the limit. The course argues that the properties stay stable as models improve. Only the boundaries move.

**Next token prediction.** A model is autocomplete at a very large scale. It is strong on well-worn patterns such as summarizing and reformatting, and weak wherever it has to tell "true" from "sounds true". The course is specific about where this bites: "Fabrication concentrates in specificity: names, dates, statistics, citations, URLs, quotes." ([Anthropic Academy](https://academy.claude.com/courses/ai-capabilities-and-limitations/next-token-prediction))

**Knowledge.** What the model knows is frozen at its training cutoff and uneven across topics, thinner where the training data was thin. Web search, retrieval and tools exist to patch those gaps.

**Working memory.** This is the context window, and "This property has a cliff rather than a gradient." Past the limit, content is lost, and "Silent truncation is the failure mode, and you won't always be warned." ([Anthropic Academy](https://academy.claude.com/courses/ai-capabilities-and-limitations/working-memory)) Facts buried in the middle of a long input get lost more often than facts at the start or end. The model does not learn from your corrections.

**Steerability.** Short, concrete instructions that can be checked hold up. Long chains of reasoning drift, and a model can follow the letter of an instruction while missing its point. When an output is literally correct and useless, restating the goal usually fixes it.

The skill the course trains is diagnosis. Its stated objective is to "Diagnose real-world AI failures by naming which properties are colliding and choose a targeted fix". Most failures are two properties meeting. Invented specifics come from next token prediction meeting a gap in knowledge, so the fix is to verify specifics or hand the model the source.

Drift in a long conversation comes from working memory meeting steerability, so the fix is to supply the context again. The course's other standard fixes are to move arithmetic into code execution and to invite pushback when the model agrees too easily with a wrong premise.

An FDE needs this because customers judge the whole technology by the first failure they see. Naming the cause turns "the AI is unreliable" into a specific fix with an owner, and it lets you set expectations before the demo. The Residency had a session called Diagnosing AI Problems, and this course is the closest public material I found.

Every fix has a price. Asking for a supporting quote behind every claim makes answers longer and slower. Supplying context again costs tokens on every call. Moving work into code means someone writes and maintains that code.

**In the bank case.** A review agent drafts a memo that cites a paragraph of Notice 626 from the Monetary Authority of Singapore (MAS) for the review frequency rule. The paragraph says something else. The number looks right because paragraph numbers in regulations look alike.

That is next token prediction meeting a gap in knowledge. Telling the agent to "be accurate" does nothing. Giving it a tool that returns the text of the Notice, and requiring it to quote the paragraph it relies on, lets a reviewer check the claim in seconds.

### The agent loop and where it runs

Start from what changes when a model becomes an agent. A single call takes an input and returns an output you can compare with an expected one. A workflow chains calls along a path written in code, so each step can still be tested the same way.

An agent decides its own next step, calls tools against real systems, and repeats. Testing it therefore needs "tools to call, data behind those tools, and a way to check what changed" ([Bricken, 2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build)). Much of the infrastructure and eval work later in this post follows from that sentence.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/ext_call_workflow_agent.png" width="2280" height="1662" alt="A single call, a workflow and an agent. Only the agent needs an environment of tools and the systems behind them, and its grader has to check the final state of those systems and the steps that led there." loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> A single call, a workflow and an agent. Only the agent needs an environment of tools and the systems behind them, and its grader has to check the final state of those systems and the steps that led there.<span class="pb-cap-src">Image source: <a href="https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build">Bricken, 2026</a>.</span></figcaption>
</figure>

The loop itself is simple. You describe each tool with a name, a description and a JSON schema for its input. When the model wants a tool, it stops with `stop_reason: "tool_use"`. Your code runs the tool and sends the output back as a `tool_result`, and you repeat until the model stops for another reason, usually `end_turn`.

"The model never runs anything on its own" ([Claude Docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works)). *Claude Platform 101* has you write this loop by hand first and only then switch to the SDK's Tool Runner, which runs the same loop for you ([Anthropic Academy](https://academy.claude.com/courses/claude-platform-101)). Writing it once by hand is worth it: every later question about logging, permissions or cost is a question about one line of that loop.

Who runs the loop is the first architecture decision. Claude offers three answers.

| Option | Who runs the loop | Pick it when |
|---|---|---|
| Messages API | Your code | You need full control, or the task is one call |
| Agent SDK | Claude Code's loop, as a library in your process | The customer must be able to audit what the agent may do |
| Managed Agents | Anthropic, in a hosted container | The work is long or asynchronous and nobody wants to run the infrastructure |

The Agent SDK "gives you the same tools, agent loop, and context management that power Claude Code" ([Claude Docs](https://code.claude.com/docs/en/agent-sdk/overview)). Its control surface is what makes it auditable: allow and deny rules, permission modes, limits on turns and spend, and hooks that "run in your application process, not inside the agent's context window" ([Claude Docs](https://code.claude.com/docs/en/agent-sdk/agent-loop)).

Managed Agents moves the loop and the sandbox to Anthropic. You work with four primitives. An agent is the model, system prompt and tools. An environment covers where it runs and its network settings. A session is one run of the agent in that environment. Events are what you send and read while it runs ([Anthropic Academy](https://academy.claude.com/courses/claude-platform-101)).

Credentials sit in vaults, and the sandbox only holds a placeholder that "is substituted with the real secret at egress" ([Claude Docs](https://platform.claude.com/docs/en/managed-agents/vaults)). A self-hosted version "keeps the managed harness while the agent runs on premises" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). The harness is the code that runs the agent's loop and tools.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/fig_agent_runtimes.png" width="2000" height="924" alt="Three ways to run the same agent loop. The options differ in who runs the loop, where the tools execute and where the session history is kept." class="pb-diagram" loading="lazy" decoding="async">
  <figcaption><strong>Figure 3.</strong> Three ways to run the same agent loop. The options differ in who runs the loop, where the tools execute and where the session history is kept.<span class="pb-cap-src">Image source: drawn by me from the Claude Docs pages on tool use, the Agent SDK and Managed Agents.</span></figcaption>
</figure>

The second decision is what goes into the context window on each turn, because you pay for it in and out and a full window fails the request. *Claude Platform 101* teaches four patterns:

1. **Just-in-time context.** Load what is needed now and let tools pull in the rest. A compliance agent calls a tool for the one section of a building code it needs and keeps the rest of the code out of its system prompt. You build this pattern yourself, because the API has no switch for it.
2. **Compaction.** The API summarizes older turns once the input crosses a threshold. One trap: the output limit applies to the summary too, and a summary cut short still replaces the old turns, so whatever was cut is gone.
3. **Prompt caching.** Mark the stable parts of a request (the system prompt, the tool definitions, a long document) and reuse them across calls at a fraction of the cost. The lesson's example is a 4,000-token system prompt called 100 times an hour.
4. **Memory.** A memory tool keeps notes across sessions in storage you implement on your side.

Production agents usually layer all four.

The third decision is the platform, and it limits the other two. *Claude Platform 101* warns that Amazon Bedrock does not support code execution, Agent Skills or the MCP connector. MCP is the Model Context Protocol, an open standard for connecting AI applications to external systems. The course adds that Managed Agents on Bedrock is operated by AWS with a different client. Check the feature list on the customer's cloud before you design around a feature.

The trade-off across all three options is control against operations. The more of the loop you own, the more you can log and restrict, and the more you have to run.

**In the bank case.** The bank's security team wants to see and limit every action, so the Agent SDK, running inside the bank's environment, fits best. Read tools are allowed, the only write is saving a draft note, and a hook logs every tool call to the bank's own store. Managed Agents would suit long reviews that wait on documents, but its sessions are stored, which turns into a retention question for the security section.

### Tools, skills and MCP

An agent is only as useful as what it can reach and what it knows how to do. Claude has three ways to extend it, and *Claude Platform 101* gives a rule of thumb: "tools are for your stuff, skills are for your processes, and MCP is for everyone else's stuff." ([Anthropic Academy](https://academy.claude.com/courses/claude-platform-101/mcp))

The rule is about who maintains the integration. You maintain a tool you write. A skill is a set of instructions and may connect to nothing at all. An MCP server is maintained by whoever publishes it, so when their API changes, they update the server and you change nothing.

Inside a large company the rule bends in a useful direction. To the team building one agent, the bank's case system is someone else's system. Its owner can wrap it in an MCP server that every agent in the company shares.

Anthropic's method groups the reads and writes each step needs into servers, "usually one per source system", and asks you to "design tools around the agent's tasks rather than mirroring every API endpoint" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). One tool called `get_overdue_reviews` beats twenty thin wrappers around REST endpoints, because every tool description takes context and every extra choice is a chance to pick the wrong one.

MCP gives a server three primitives, and the course *Introduction to Model Context Protocol* sorts them by who controls them: "tools (model-controlled), resources (app-controlled), and prompts (user-controlled)" ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-model-context-protocol)). A tool is an action the model decides to call. A resource is read-only data the application decides to attach, much like a GET handler. A prompt is a prepared instruction a user picks. The choice decides who triggers a read: the model on its own, the application, or a person.

Servers often expose more tools than an agent should have. The platform course's answer is to "disable everything by default, then enable only the specific tools you want" ([Anthropic Academy](https://academy.claude.com/courses/claude-platform-101/mcp)). The enterprise course applies the same idea to connectors: read-only by default, with write access phased in after the risk owner signs off ([Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence)).

A skill is a folder with a `SKILL.md` file: instructions, and optionally scripts and reference files. It loads in stages: "until a Skill is triggered, only its name and description occupy context" ([Claude Docs](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)). The body loads only when the description matches the task.

Two consequences follow. A skill that never fires almost always has a description problem, which is where *Introduction to agent skills* tells you to look first. And one agent can carry many skills without a huge prompt, which matters in the design section below.

Skills written for a customer need governance. Anthropic's enterprise guide says to "Maintain Skill source files in Git as the single source of truth." and that "Skill authors should not be their own reviewers" ([Claude Docs](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/enterprise)). The skills course adds the gotchas: when names collide, enterprise skills win over personal ones and personal over project ones, and subagents do not inherit skills ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-agent-skills)).

Finally, separate guidance from enforcement. A `CLAUDE.md` file or a system prompt is guidance, read every session and followed most of the time. A hook is code that runs at a fixed point in the loop and can block an action. *Claude Code in action* puts it in one line: "If a rule can't bend, make it a hook." ([Anthropic Academy](https://academy.claude.com/courses/claude-code-in-action/a-claude-md-that-follows)). The same holds for any agent: a rule that must never break belongs in code, a permission or an entitlement, never only in the prompt.

These pieces are what an FDE ships. Anthropic's FDE posting asks candidates to "Deliver technical artifacts for customers like MCP servers, sub-agents, and agent skills that will be used in production workflows." ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5391016008)).

**In the bank case.** The review procedure becomes a skill: what to check for each risk rating and which documents each customer type needs. The case system and the customer master sit behind an MCP server that the bank's platform team owns. The screening vendor's data comes through the vendor's server, read-only. The rule that the agent never closes a case lives in an entitlement and a hook, where the model cannot argue its way past it.

## One engagement, step by step

Anthropic's FDEs run an engagement with a method of "five phases and 13 steps", from choosing a use case to keeping the agent working after launch ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). This part follows the method with two changes I made for teaching.

Defining done comes straight after discovery: the method writes acceptance criteria after the architecture, but they decide much of it. Infrastructure and security get sections of their own, drawn from other Notes from the Field articles. Figure 1 draws them beside the steps: both start in week one and run alongside everything else. The method's step 04, designing the agent platform, covers the MCP servers, the runtime and the supporting infrastructure, so the infrastructure section starts from it.

The table maps the method's steps to the sections below.

| Method step | Section here |
|---|---|
| 01 Prioritize the use case | Choose the problem worth solving |
| 02 Discover the use case | Run discovery and write the scope |
| 03 Design the agent architecture | Design one agent first |
| 04 Design the agent platform | Ask for the infrastructure in week one |
| 05 Design the acceptance criteria | Define done before you build |
| 06 Build the agent prototype, 07 Create the evals, 08 Hillclimb on the evals, 10 Run in production shadow mode | Prove it with evals |
| 09 Set up the prod environment, 11 Finalize go-live sign-off, 12 Plan the rollout, 13 Maintain the agent | Go live and hand over |

### Choose the problem worth solving

Most enterprises Anthropic works with have "anywhere from tens to hundreds of proposed agentic use cases", and the FDE's first job is to narrow that list ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). The method uses two checkpoints: whether the work is agent-shaped and whether the organization is ready to build it.

Before scoring a use case, rule out the other solutions. "An ML model is often better for prediction, an OR solver for optimization, plain code for fully deterministic workflows, and a single API call for a one-pass classification or summarization task."

Real processes mix these, so the method judges a process step by step and writes code wherever rules are enough. It names the classic mistake: "A common failure is building an agent for work that turns out to be fully deterministic once someone writes the rules down."

What is left goes through a checklist with two halves.

1. **Technical shape: can an agent do this well?** The checklist has five parts:
    - Orchestration: several steps and systems, with reasoning between them.
    - Judgment: context, ambiguity or policy to interpret.
    - Steerability: a written procedure exists or could be written in days.
    - Verifiable output: a report, an extraction or a decision memo that can be checked.
    - Definability: the trigger, the inputs and "done" each fit in one sentence.
2. **Commercial shape: should we build it?** The checklist has five parts:
    - Business value: a measurable outcome.
    - Volume and frequency: enough cases to clear an ROI bar once cost per case is included.
    - Error tolerance.
    - Compensating controls: such as a maker-checker process, so that one missed check does not always lead to an agent error reaching the final output.
    - Durability: still worth having in a year.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/ext_use_case_grid.png" width="2040" height="1500" alt="Technical fit against commercial fit. The top right gets built first. Each off-diagonal square has one case left to prove: the technical case, or the business case." loading="lazy" decoding="async">
  <figcaption><strong>Figure 4.</strong> Technical fit against commercial fit. The top right gets built first. Each off-diagonal square has one case left to prove: the technical case, or the business case.<span class="pb-cap-src">Image source: <a href="https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents">Sticha, 2026</a>.</span></figcaption>
</figure>

A use case can be agent-shaped and valuable and still not be ready. The readiness checkpoint asks for five things:

1. Named systems with confirmed credentials and network paths.
2. Written procedures and known edge cases.
3. Read access to live data.
4. The right people: a business decision owner who can settle disputed cases, experts with weekly time for review, an engineer for the connectors and an executive sponsor.
5. A security review path that has already started.

"In our experience, most of the schedule risk in a build sits in this list." A use case that fails here is delayed with a short list of what has to change.

The checkpoints have a cost. Scoring tens of use cases and chasing readiness takes weeks before anything is built, and the checklist says no, or not yet, to sponsors who expected a yes. What they buy is a first agent on work where both the technical and the business case are already made. A first success is what earns the second engagement.

**In the bank case.** Overdue periodic KYC reviews pass the technical half:

1. The work spans the case system, screening results and documents (orchestration).
2. Deciding whether a screening hit is the same person, or whether a source of wealth is plausible, takes judgment.
3. The bank's review procedure is written.
4. The output is a disposition memo (the written outcome of reviewing one file, such as clear or escalate) with evidence.
5. The trigger (a review past its due date), the input (the customer file) and "done" (a drafted disposition a reviewer can accept or reject) each fit in a sentence.

Commercially, the backlog carries regulatory pressure, and the return can be estimated before any data arrives. Take illustrative numbers that I chose. If 300 files are overdue and a manual periodic review takes about three hours, clearing the backlog by hand costs about 900 reviewer hours. If the agent assembles each file and drafts the disposition, a reviewer needs about one hour to decide. The same backlog then costs about 300 reviewer hours plus the agent's run cost.

The saving repeats, because higher-risk customers come up for review again. MAS's guidelines give yearly review as an example. Error tolerance is low for sanctions and PEPs, which is acceptable only because the bank already has maker-checker review and QA sampling. The readiness questions are sharper: who settles a disputed case, and do the reviewers have weekly hours for the project while the backlog is still growing?

### Run discovery and write the scope

Discovery fills in what the checkpoints need to know, and it is hard because the knowledge of how the work is done "is not written down, and where it is, it is often out of date." ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). The method runs deep-dive sessions with subject matter experts (SMEs) and watches the workflow end to end. It records baseline metrics: volume, cycle time, error rate and whatever quality measure the team already uses.

The output is an agent requirements document (ARD), which covers the business problem, the current workflow, the proposed scope, guardrails and human review, success criteria, security, and roles, risks and timeline. The method's advice is to open the ARD on day one, before most sections can be filled, so that its gaps set the agenda for each session. An expert's hour spent on a gap is worth more than an hour of open questions.

Practitioners say the same thing in their own words. Nabeel Qureshi, an FDE at Palantir for about eight years, wrote: "Your effectiveness directly correlates to how quickly you can learn to speak the customer's language" ([Qureshi, 2024](https://nabeelqu.substack.com/p/reflections-on-palantir)). Vinoo Ganesh, who trained Palantir engineers for the role, puts it as "your job as an FDE should be to collect nouns and verbs": the objects and actions of the business ([Ganesh](https://latent.space/p/forward-deployed-engineer-best-practices)).

At Ramp, the warning is about what happens without scoping: the build turns into a "token-maxxing slop cannon." ([Mehr, 2026](https://ai.engineer/talks/how-forward-deployed-engineering-is-done-at-ramp)). Cheap code raises the cost of building the wrong thing, because more of it gets built before anyone checks the direction.

Each section of the ARD has an owner on the customer's side, and a stakeholder map is that list with names on it. The sponsor states the business problem and the measure that will count as success. The operations lead owns the current workflow and is often the person who settles disputed cases.

Risk and compliance own the critical errors and the actions that must stay with people. The data and platform owners decide access, the gateway and where the agent may run. The people who do the work show how it is really done, which is rarely how the procedure says it is done. QA knows how quality is measured today, which becomes the baseline.

Order the sessions by what blocks the rest. Access and security take longest to arrange, so their owners come early, before you understand the workflow in detail. Watching the work comes next, because it changes the questions you ask everyone else.

When two stakeholders disagree, for example a sponsor who wants throughput and a compliance lead who wants every file reviewed by a person, do not settle it yourself. Write both positions into the ARD as an open decision and take it to the decision owner the readiness checkpoint asked for. An FDE who quietly picks a side builds an agent that one of the approvers will reject.

Discovery ends in a scope that someone signs. At Anthropic that document belongs to a technical deployment lead who works beside the FDEs. The posting for that role asks for SOWs (statements of work) "with clear scope, milestones, dependencies, success criteria, and value hypotheses", and for leading discovery to "define MVP scope" ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5017903008)).

A value hypothesis is a sentence that can turn out false. One example: drafting cuts reviewer time per periodic review from three hours to one, with no rise in QA findings. Its baseline is the number measured during discovery, and the KPI is the same measurement after launch. The scope lists what is out as plainly as what is in, because anything left unsaid is what each stakeholder assumes is included.

The Residency's final practical tested exactly this step. The participant called it the hardest part: about ten hours of interviews with AI-played stakeholders, where Claude could not yet tell which questions were worth digging into ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=149s)). *AI Fluency for builders* starts its running project the same way, with a lesson in which you write no code at all. You decompose the customer's problem first, then decide what AI does at each step ([Anthropic Academy](https://academy.claude.com/courses/ai-fluency-for-builders)).

The trade-off is expert time. Thorough discovery uses hours of the same people who keep the business running. The ARD-gap agenda is how you spend those hours well. A scope signed too early has the opposite cost: it fixes whatever you misunderstood, and the eval later measures the wrong thing precisely.

**In the bank case.** The practical's nine stakeholders map onto the ARD almost one to one ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=108s)):

1. The COO, as sponsor.
2. The Head of Financial Crime Operations, who owns the review workflow and is the natural decision owner.
3. The Deputy MLRO (deputy to the money laundering reporting officer), who owns the critical errors and what must stay human.
4. The Head of Data Platform Engineering, who owns the bank's AI gateway.
5. Vendor management, for the screening vendor's contract and limits.
6. A senior KYC analyst, who shares the KYC system on screen.
7. A second KYC analyst.
8. The QA lead, whose sampling becomes the baseline.
9. A platform engineer.

With a limited number of conversations, I would start with the Head of Financial Crime Operations (problem, workflow, decision owner). Then I would watch the senior analyst's screen, and after that talk to the Deputy MLRO, the QA lead and the data platform head. I would keep the COO for signing the scope.

### Define done before you build

Acceptance criteria are "everything the approvers will judge the agent on" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). The method lists six parts:

1. **Accuracy targets**, with how they are measured, sampled and regression-tested.
2. **Critical errors**: a short list, agreed with risk and compliance, of mistakes the agent must never make or that must always be caught. Tiering risks lets you set a target per tier.
3. **Human-in-the-loop checkpoints** on high-risk or irreversible actions.
4. **Entitlements**: what the agent may read, what it may write, and what stays human-only.
5. **Interaction**: how the agent is triggered, where users see its output, how they escalate or override it.
6. **Business metrics**, leading and lagging, each with a baseline.

When you agree them matters as much as what they say. The method agrees them "in writing, with the teams who will sign off on them, before the build starts." Numbers are a starting point that you adjust once you have run real experiments on real data. Then you lock them before production testing, "because a bar that keeps moving is a common reason a go-live is delayed". The bar is the gate for go-live, and the agent may exceed it.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/ext_acceptance_bar.gif" alt="An acceptance bar set after the results keeps moving. A bar agreed at design time turns go-live into a go/no-go decision." loading="lazy" decoding="async">
  <figcaption><strong>Figure 5.</strong> An acceptance bar set after the results keeps moving. A bar agreed at design time turns go-live into a go/no-go decision.<span class="pb-cap-src">Image source: <a href="https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents">Sticha, 2026</a>.</span></figcaption>
</figure>

*Introduction to evals* derives the accuracy number from a rule: "Set an accuracy floor from what one wrong answer would cost you" ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-evals)). Its example is Meridian, a fictional consultancy that extracts three fields from 50 project reports a month. A wrong answer means about five minutes of checking a report by hand, and the engineers can absorb five such checks a month.

Five of 50 is 10%, so the floor is 90%. If one wrong answer cost $1,000 because it reached a client, the floor would be 100% and the price of the model would hardly matter. The course compares this to buying a ladder: measure the wall before you compare prices, because a ladder that is too short is useless at any price.

*AI Fluency for builders* brings the same discipline down to individual requirements. One objective is to "Write acceptance tests that define done before a single line of code exists" ([Anthropic Academy](https://academy.claude.com/courses/ai-fluency-for-builders)). Each test must be concrete enough that a stranger could say pass or fail, as in "A patient with a basic smartphone can find the current wait time in under 30 seconds without creating an account." ([Anthropic Academy](https://academy.claude.com/courses/ai-fluency-for-builders/delegation-the-builder-s-toolkit))

The course then traces a "Description Chain" from the user's voice to a requirement, a technical spec, an instruction to the AI and the tests. When the code works and the product does not, the break is upstream of the prompt. Finished work is judged through five lenses, correctness, quality, fit, experience and responsibility, and someone makes the call to ship it, fix it or stop it.

The Residency's final practical forced this step into a form. Before seeing any data, the participant had to say what he would build first, what he would leave out and why, and how he would test it ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=176s)). That form is a small acceptance-criteria document. "Leave out" is the scope decision, and "how to test" is the first draft of the eval.

The trade-off is between locking too early and never locking. A bar agreed before any experiment may be wrong. A bar that is never locked lets every stakeholder move it. Adjusting once on real data and then locking is the compromise.

**In the bank case.** The critical errors, written as things the agent could do:

1. Drafting a "clear" disposition on a true sanctions match.
2. Failing to escalate a hit on a PEP.
3. Recommending closure while a required document is missing.

None of them gets a percentage target, because a percentage admits some misses.

They are enforced by design. The agent can only draft, a person decides every disposition, and code checks that every sanctions or PEP hit in the screening results appears in the draft as an escalation. Entitlements: read the case system and the screening results, save draft notes, nothing else.

The eval then checks that design, but it cannot prove a rate. With zero misses in n independent cases, the 95% upper bound on the true miss rate is about 3/n, the "rule of three" ([Hanley and Lippman-Hand, 1983](https://doi.org/10.1001/jama.1983.03330370053031)). Thirty seeded cases without a miss show only that the rate is probably below 10%. Showing below 1% takes about 300.

Routine fields on low-risk files get a floor the Meridian way. With illustrative numbers, suppose the agent drafts 60 low-risk files a week and the QA team can rework 6 wrong drafts a week. Then 6 of 60 is 10%, so the floor is 90%.

### Ask for the infrastructure in week one

The longest delays come from outside the agent. When Anthropic asked 15 of its FDEs about recent deployments, "14 said the infrastructure the agent needed wasn't in place when work began." On one project data access took about five months, and on another production MCP servers took about two ([Bricken, 2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build)).

The same article offers an explanation for why agents spread fastest in software engineering. Software teams already have "code it can read, a place to run, and tests that show whether the work is right." Most other enterprise teams start without any of the three. It also gives a test for when the gap is closed: "An agent is production-ready when it reaches systems through one governed route, records a transcript of every run, and has quality eval results on realistic business data."

The production-ready stack has seven parts. Each is easiest to understand through what goes wrong without it.

1. **Backend access and capacity.** Without an API there is no tool to call. Capacity is the part people forget: internal systems are rate-limited for people clicking, and an agent makes many concurrent calls. Estimate the agent's peak load and load-test a replica before the first production run.
2. **A test case schema and data intake.** Experts can rarely put years of judgment into words on request. They can, though, look at one case and say what is wrong with it, as in "that's wrong, a small overage from this supplier is always the freight surcharge." Agree a schema for test cases with them first, and open an approved channel for submitting cases. Then use the business's own records. Every closed case already holds an input and a human decision, so a frozen copy of closed cases becomes ground truth before the agent exists. Hide each case's resolution from the agent during evals.
3. **An MCP gateway.** Without one, every system is a separate integration with its own credential, security review and audit log. A gateway gives the agent one endpoint. It checks identity, authorizes each tool and logs every call. It routes eval traffic to the frozen copy and production traffic to the live systems, based on which credential the agent uses.
4. **An agent runtime.** A laptop is fine for a demo. One hundred test cases with five trials each is already 500 runs, and a score from an environment you will not deploy means little. The runtime pins the harness in a container with a network policy, and both evals and production run there.
5. **An observability platform.** Every run leaves a transcript: each tool call, what came back and what the agent decided next. Stored with the versions that produced it, a transcript is how you explain a failure. Experts need it too, as one page showing the case, the agent's answer, the expected answer and the transcript.
6. **An evaluation harness.** One command runs every case, grades the results and reports a score. During an eval, the agent's writes go to a log, and the real systems stay untouched.
7. **A release pipeline.** New agent versions run against the regression set and are promoted only if they pass.

Security, governance and compliance requirements sit around all seven. The article leaves them aside because most enterprises settle them when they first adopt Claude. The security section below covers what is specific to one agent.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/ext_production_stack.png" width="2280" height="1590" alt="The production-ready stack. Closed cases from a frozen snapshot become test cases (1). The harness runs them through the runtime (2, 3), tool calls go through the gateway to the snapshot (4), and transcripts go to the observability platform (5), where experts review them (6) and add new cases and rule fixes for the next run (7)." loading="lazy" decoding="async">
  <figcaption><strong>Figure 6.</strong> The production-ready stack. Closed cases from a frozen snapshot become test cases (1). The harness runs them through the runtime (2, 3), tool calls go through the gateway to the snapshot (4), and transcripts go to the observability platform (5), where experts review them (6) and add new cases and rule fixes for the next run (7).<span class="pb-cap-src">Image source: <a href="https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build">Bricken, 2026</a>.</span></figcaption>
</figure>

Observability earns its place in a story from the article. An agent kept getting cases wrong, and its summaries only said that some data was not available. The transcripts showed that the tool fetching that data failed on every call because an input key needed trimming. It was a one-line fix, and without transcripts nobody would have looked at that tool.

The practical skill is turning this list into requests on day one, each with an owner. The article's table does exactly that:

| Request | Usually owned by |
|---|---|
| Read-only access to the input and output data of the workflow | Business unit IT or the central platform team |
| API access, rate limits and a replica for load testing | System owners |
| A test case schema and five cases written by experts | Business sponsor, experts, data governance, system owners |
| One gateway endpoint with separate identities for evals and production | Platform and security |
| A sandboxed place to run the agent | Platform and security |
| Approved storage and retention for transcripts | Compliance and platform |
| A named engineer with time to build the harness | The team building the agent |
| Written security, privacy and audit requirements | Security, compliance, audit |

The article also says when to skip most of this. If you are still deciding whether the use case is worth it, build a prototype on mock data, because a live demo persuades more than an architecture diagram. A single model call with no tools needs only a spreadsheet of inputs and expected outputs.

An agent that only reads static documents can often use an existing product. On one engagement the customer asked for platform infrastructure first, and the FDEs agreed instead to pick a few real use cases and let them decide the platform work.

Practitioners have the same scars. Qureshi recalls teams that would "spend all 8-12 weeks just getting data access", and says elsewhere: "The obstacles were mostly political." ([Qureshi, 2024](https://nabeelqu.substack.com/p/reflections-on-palantir)). Infrastructure here is a negotiation as much as engineering. The FDE's job is to find the person who can say yes and to give them a request specific enough to approve.

The trade-off is between asking for everything before the use case has shown value, which can stall a project, and asking too late, which stalls it later. Starting with a few real use cases is the article's way through.

**In the bank case.** The week-one list:

1. Read-only access to the periodic reviews closed in the last two quarters, as a frozen copy.
2. The screening vendor's rate limits.
3. A test case schema agreed with the KYC QA team, with five cases written by its reviewers.
4. A decision that customer data stays inside the bank's network. One of the article's engagements made the same call for eval data holding personal information.
5. The security team's requirements in writing.

### Design one agent first

Design starts from the process. The method first asks what the end-to-end workflow should look like with an agent in it: some steps disappear, some are added, and some move to people ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)).

The target state is written at the same level of detail as the current state. SMEs can then lay the two side by side and confirm that nothing they do today has been dropped. Only then comes the agent architecture: triggers, tools, decision points, escalation paths, and how the work splits into subagents and tools.

Where the path is known in advance, a workflow written in code is simpler and easier to test than an agent. Anthropic's catalog of patterns (prompt chaining, routing, parallelization, orchestrator and workers, evaluator and optimizer) starts from that point and recommends the simplest pattern that works ([Anthropic, 2024](https://www.anthropic.com/engineering/building-effective-agents)).

For the agent part, the default is one agent. The Residency's multi-agent session listed five reasons to break that default: a capability you need now, speed, a high accuracy bar, too much context, and different owners ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=27s)).

Anthropic's post on coordination patterns describes the shapes several of them lead to, such as a generator with a verifier, or an orchestrator with subagents ([Anthropic, 2026](https://claude.com/blog/multi-agent-coordination-patterns)). The cost is tokens: multi-agent systems "typically use 3-10x more tokens than single-agent approaches for equivalent tasks" ([Anthropic, 2026](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them)).

Anthropic's Applied AI team found that many enterprise systems had split too early. In its comparisons, "a single agent with skills frequently outperformed both" a single-prompt design and a set of subagents ([Sarkis, 2026](https://claude.com/blog/building-agents-when-to-fold-subagents-into-your-main-agent-loop)).

The article names the usual cause: enterprises "give each team or problem type its own subagent, with the agent architecture becoming a copy of their org chart (Conway’s law at work)." Each handoff between agents loses context. A subagent that writes tests does not know why the code it is testing was written that way.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/ext_subagents_by_problem.png" width="2024" height="980" alt="Splitting by problem type loses context at every handoff. Splitting by context keeps the work with the agent that already knows it and hands only a self-contained task, such as running the tests, to a separate verifier." loading="lazy" decoding="async">
  <figcaption><strong>Figure 7.</strong> Splitting by problem type loses context at every handoff. Splitting by context keeps the work with the agent that already knows it and hands only a self-contained task, such as running the tests, to a separate verifier.<span class="pb-cap-src">Image source: <a href="https://claude.com/blog/building-agents-when-to-fold-subagents-into-your-main-agent-loop">Sarkis, 2026</a>.</span></figcaption>
</figure>

Subagents still earn their place in three situations, by the same article:

1. Context bloat measurably degrades the single loop.
2. Several tasks need fresh context windows in parallel that can be thrown away afterwards.
3. One agent struggles to choose among its tools or holds conflicting instructions.

Its recipe for existing systems is to "Fold subagents into the main agent one at a time by turning each one's prompts into skills and API calls into MCP tools." This is why the previous sections matter: skills that load on demand are what let one agent cover many case types.

One agent has a cost of its own. It needs every permission that any of its steps needs. When two steps belong to owners who must not share access, that is a sound reason to split. It is the one reason on the list that a better model will not remove.

**In the bank case.** One review agent carries skills per risk tier and for screening dispositions. The due-date calculation and the document checklist are plain code. Adverse media searches across every connected party run as parallel subagents with fresh contexts, each returning a short summary. High-risk files get a separate verifier that checks the draft against the evidence, because the accuracy bar there is the highest.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/fig_bank_review_agent.png" width="2000" height="1008" alt="The bank&#x27;s review agent. One agent loads the skill for the file&#x27;s risk tier and calls plain code for the due date and document checks, parallel subagents for adverse media, and a verifier for high-risk drafts. Every tool call goes through the bank&#x27;s gateway, which allows reads and draft notes only and logs each call. A person decides every disposition." class="pb-diagram" loading="lazy" decoding="async">
  <figcaption><strong>Figure 8.</strong> The bank's review agent. One agent loads the skill for the file's risk tier and calls plain code for the due date and document checks, parallel subagents for adverse media, and a verifier for high-risk drafts. Every tool call goes through the bank's gateway, which allows reads and draft notes only and logs each call. A person decides every disposition.<span class="pb-cap-src">Image source: drawn by me.</span></figcaption>
</figure>

### Prove it with evals

Evals need something to run against. In the method, the build starts with a day zero prototype: "Here we build the day zero prototype, using the SOP and the ARD as the basis of the first agent spec" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). An SOP is a standard operating procedure, the written steps for doing a job. The prototype does not have to be good. It has to run end to end against the test cases, because the first eval score is the starting point for everything that follows.

An eval is a test for an agent, and it has a vocabulary worth learning precisely. A task is one problem with a defined success. A trial is one attempt at it. The transcript is the full record of a trial. A grader scores some part of the result, and the outcome is the final state of the systems the agent touched ([Anthropic, 2026](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)). Graders come in three kinds: code, a model, and a person.

*Introduction to evals* explains the three graders as an exam ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-evals)). The teacher writes the exam and its answer key before anyone sits it. A machine grades the multiple-choice part from the key. A teaching assistant grades the essays from a grading guide, and the teacher grades a few essays first before trusting the assistant with the rest.

In eval terms, code checks every field it can check exactly. A model judge with a written rubric grades the free text. People grade a sample before you trust the judge. Anthropic's evals guide adds that "LLM-as-judge graders should be closely calibrated with human experts" ([Anthropic, 2026](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)).

You can start small: "20-50 simple tasks drawn from real failures is a great start." Because agents are not deterministic, you also need to decide what a pass means across several trials.

The guide defines two measures. The first, pass@k, is the chance that at least one of k trials succeeds. The second, pass^k, is the chance that all k succeed. With a per-trial success rate of 75% and three trials, pass@3 is 1 − 0.25³ ≈ 98%, while pass^3 is 0.75³ ≈ 42%. The guide's rule: "pass@k for tools where one success matters, pass^k for agents where consistency is essential." An agent that drafts compliance decisions belongs in the second group.

The data matters more than the grader. Anthropic's method builds a golden dataset from snapshots of the production systems the agent reads, for every case in a period. Mock MCP servers shaped like production serve it ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). It sets six rules for the set:

1. Freeze inputs as the agent will see them. If production data is messy, the eval data stays messy.
2. Match production proportions of common paths, edge cases and hard variants.
3. Keep the rationale with the label, so a failure tells you what to fix.
4. Version and lock the set. New cases go into the next version.
5. Keep a held-out set that is never used for tuning, and check it before each release.
6. Agree on handling sensitive data before any of it moves.

Graders are weighted by what an error costs, because in regulated work "a missed error matters far more than a false alarm". Synthetic data is acceptable for first prototypes, but the method advises against relying on it beyond that. Masked historical data keeps the structure and the mess.

Improving the agent against the set is called hillclimbing, and it runs as a loop of four steps. Run the full set, with several trials per case. Read the traces with the SMEs. Cluster the failures and fix the most common failure mode first. The most recent case is rarely the most common one.

Patch the system prompt, tools or skills, then rerun the full set to confirm that the fix helped and nothing else broke. Sometimes the label is what is wrong: a reviewer marked a claim "approve" while the agent correctly denied it, because the policy had changed last quarter. Since every round costs a full run, set a budget and a stop rule before you start.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/ext_hillclimb_loop.gif" alt="The hillclimb loop (run, read traces, cluster failures, patch) and the versioned releases it produces, rising toward the acceptance bar." loading="lazy" decoding="async">
  <figcaption><strong>Figure 9.</strong> The hillclimb loop (run, read traces, cluster failures, patch) and the versioned releases it produces, rising toward the acceptance bar.<span class="pb-cap-src">Image source: <a href="https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents">Sticha, 2026</a>.</span></figcaption>
</figure>

The evals course adds a rule that saves money: sort the failures and "fix the prompt before you pay for a bigger model" ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-evals/iterate-the-prompt-before-you-upgrade-the-model)). In its example, Claude Haiku 4.5 scored 84% against Meridian's 90% floor. Five of its eight failures were reports with no risk section, all in the `top_risk` field: the model named a risk where the answer should have been null.

A line or two in the prompt fixed it: what to return when the report holds no answer, and a supporting quote before each answer. Haiku then scored 100%. Models that clear the floor are compared by cost per completed task, the run cost divided by the tasks done right. "You divide by completed tasks, not by calls", because wrong answers are billed too ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-evals/when-to-use-what-model)).

After launch the eval keeps working in three places. A smoke eval of 10 of the 50 cases, chosen to cover every kind of report, runs on every pull request. An 88% threshold is set as a required check, so a prompt edit that breaks cases cannot merge.

The full suite runs through the Batch API, which costs half as much because nobody waits for it. A judge grades a nightly sample of live traffic. An alert fires when a night scores more than two standard deviations below the recent average, and each failure becomes a new case ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-evals/evals-in-production)).

The last step before go-live is shadow mode. The agent runs on live cases alongside the current process without acting on its output, and SMEs grade both on the same rubric ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). Shadow mode measures cost and latency on real work and surfaces integration problems that never appear in a test environment.

The trade-off is realism against time. The most realistic data is the slowest to get, which is why the previous section asks for it in week one.

**In the bank case.** The golden set is every periodic review closed in one quarter, frozen, with the final decision hidden. Code grades the fields: the risk rating, whether the required documents are present, and whether every sanctions or PEP hit was escalated.

Missing an escalation fails the case whatever else it got right. A model judge grades the rationale, calibrated against the QA team's grades on a sample. Results on the critical-error cases are reported as pass^k, and the number of seeded cases is set with the rule of three from the section on defining done.

### Get through security review

Security review sinks projects when it starts late. The method's readiness list asks for "the review path identified and started early enough to run in parallel with the build, rather than at go-live" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). Anthropic's Staff FDE posting asks candidates to "anticipate security and procurement gates" ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5449229008)). The skill, then, is knowing the questions before the reviewers ask them. Four come up every time.

**Where does inference run?** The first-party Claude API can pin inference only to "us" or "global" ([Claude Docs](https://platform.claude.com/docs/en/manage-claude/data-residency)). Cloud providers offer regional endpoints, but the fine print matters. The Residency slide on inference providers read: "Nothing in the docs keeps it in Switzerland." I checked three providers' documentation, and it holds for them.

Google's EU endpoint says that "Geographies outside the European Union political boundary, including the United Kingdom and Switzerland, are excluded from this endpoint" ([Google Cloud](https://docs.cloud.google.com/gemini-enterprise-agent-platform/resources/data-residency)). AWS's EU inference profile includes Zurich, but in AWS's own example a request from Zurich was served in Spain ([Schnidrig et al., 2025](https://aws.amazon.com/blogs/alps/unlocking-ai-flexibility-in-switzerland-a-guide-to-cross-region-inference-for-eu-data-processing-and-model-access)).

**What is stored, and for how long?** Anthropic states that "retained data is never used for model training without your express permission", and zero data retention (ZDR) is available by contract ([Claude Docs](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention)). ZDR does not cover every feature: "Claude Managed Agents is a stateful resource; session transcripts persist until you delete them."

Your own transcripts count as well. They contain whatever the agent read, so compliance decides where they are stored, who can open them and how long they are kept. The expert review page has to be hosted inside the customer's network with single sign-on ([Bricken, 2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build)).

**What can the agent touch?** Asking a person before every action protects less than it seems. In Anthropic's measurements, "users approved roughly 93% of permission prompts." Its answer is to contain the environment first: an OS-level sandbox that allows writes only inside the workspace and denies network access by default brought "an 84% reduction in permission prompts" ([Anthropic, 2026](https://www.anthropic.com/engineering/how-we-contain-claude)).

The entitlements from the acceptance criteria become identities and permissions here. Connectors also inherit the user's own access: if a person cannot open a record in the source system, Claude cannot open it through that person's connector either ([Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence)). An agent that reads outside text, such as news articles or customer emails, can also read instructions planted in it. Treat retrieved text as data and keep its write access narrow ([Claude Docs](https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/mitigate-jailbreaks)).

**Who controls the deployment?** *Deploying Claude Enterprise with confidence* frames the company-wide settings as five decisions taken in order: structure and identity, access, governance of customizations, spend, and visibility ([Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence)). The order matters because each decision scopes the next.

Groups come first because every other control attaches to them: which surfaces and connectors a group gets, who may build and share customizations, and where spend caps sit ([Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence/five-decisions-and-the-frame)). An FDE usually inherits these settings from the customer's administrators, but an agent that does not fit them will not pass review.

The trade-off is capability against exposure. Every restriction removes something the agent could have done, and read-only first delays the value of writes. To argue for a wider permission, bring eval evidence.

**In the bank case.** The bank is regulated by the Monetary Authority of Singapore (MAS). In the first meeting I would ask whether customer data may leave Singapore for inference. Then I would check the bank's cloud and the provider's documentation on where a request may be served, as the Swiss example shows. Transcripts hold personal data, so they stay in the bank's store. The agent writes only draft notes, and the list of human-only actions comes straight from the critical errors.

### Go live and hand over

Going to production is mostly repointing. The team deploys the MCP servers, containers and runtime from the test environment and points each tool at the production systems with production credentials. It connects the agent to the systems around it and builds the trigger and the user interface. It also implements the identities and entitlements from the acceptance criteria ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). A smoke test confirms that the agent reaches every tool and can complete one case.

If the earlier steps were done, the go/no-go decision is "close to mechanical": the approvers confirm a bar they set, with evidence they asked for. The method names the two ways it still stalls: no single decision owner, and operations that are not ready, meaning no named owner, no rollback trigger and no trained team.

Rollout can happen all at once, by case type, or as a time-boxed pilot. A phased rollout starts with the case types where the agent did best in shadow mode. Human review comes down the same way, against evidence agreed in advance. The rollback trigger should be "specific enough for whoever is on call to act on without a meeting." The people working beside the agent need to know what it does and what it does not do. They also need to know how to escalate, how to override it, and that overriding it is expected.

Maintenance has an owner, named before go-live, usually the use case's tech lead together with the SME lead. The owner keeps the runbooks, eval suite, prompts and rollback procedure current, so people other than the original builders can run and change the agent.

Changes to prompts, tools or the model go through the company's normal release process. Live output gets sampled QA, every change gets a regression eval, and alerts watch drift and cost per case. When the procedure changes, the agent's instructions change with it, and decisions made during the build go back into the procedure.

Models change under you too. Anthropic gives "at least 60 days' notice before retirement" for public models ([Claude Docs](https://platform.claude.com/docs/en/about-claude/model-deprecations)). New models can also reject old requests: Claude Opus 5.5 rejects requests that disable thinking, force a tool choice or prefill the answer. Sampling parameters have to be removed ([Claude Docs](https://platform.claude.com/docs/en/models/opus-5-5/migration-guide)). With an eval suite in place, "the team can treat a model upgrade as a routine change rather than a project" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)).

Practitioners are blunt about this phase. Milos Mandic, an FDE at a startup, writes: "A PoC is a magic trick. Production is plumbing." ([Mandic, 2025](https://www.fdehub.org/p/what-fdes-actually-do-all-week)). Natalie Meurer, who leads agent engineering at Sierra after five years at Palantir, traces how the job description kept changing. The write-up of her talk sums up what stays: "Customer accountability is the continuity beneath the changing job description." ([Meurer, 2026](https://ai.engineer/talks/the-dirty-secret-of-forward-deployed-engineering)).

Handover is a trade-off you accept on purpose. You give up control so that the customer can run the system without you, which is what Anthropic's Staff FDE posting asks for: "deliver production systems the customer can operate" ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5449229008)). The cost arrives later: a team that owns the agent will change it in ways you would not. The runbook and the eval suite are what keep those changes safe.

**In the bank case.** The agent drafts for every tier from day one, because the higher-risk files are what the regulator flagged, but review comes down tier by tier. At first a reviewer checks every draft. Sampled QA starts with low-risk individual customers once the evidence agreed with the risk team is in, and every high-risk draft keeps a full review. The rollback trigger is concrete: any critical error found in QA sampling pauses the agent. The owners are the tech lead of KYC operations and the QA lead.

## Changing how teams work

The program sentence ends with changing "how the teams around them work" and teaching others ([Anthropic, 2026](https://claude.com/programs/frontier-academy)). An agent that works but that nobody uses, or that only its builder can change, has not been delivered. This part covers three skills: putting agents into the customer's software delivery, driving adoption, and leaving something reusable behind.

### Agents inside the delivery loop

At Anthropic, Claude "authors about 80% of the code merged into our codebase today" ([Clinton, 2026](https://claude.com/blog/how-anthropic-secures-its-ai-native-software-development-lifecycle)). Its playbook describes six stages, plan, design, build, test, deploy and maintain, where "human attention concentrates at the gates" between stages ([Claxton, 2026](https://claude.com/resources/articles/the-ai-native-sdlc-playbook)).

The Residency drew this as background agents, each scoped to one job. A trigger (a pull request event, a schedule, a production alert) starts an agent with its own sandbox and credentials. A gate, a person or CI, decides what happens next ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=30s)). Products now ship this shape: Claude Ship's agents "take a pull request through review, fixes, and an approval decision", while its Steward agent "is designed not to approve or merge pull requests" ([Claude Docs](https://code.claude.com/docs/en/claude-ship)).

*Claude Code in action* teaches the verification habit that goes with it: verify an unattended run in proportion to how little you watched it ([Anthropic Academy](https://academy.claude.com/courses/claude-code-in-action)). Start from the diff, because the agent's summary can be tidy and still hide a change to a file outside the plan. Make the tests a hook, so the agent cannot skip them or only claim to have run them. Have a fresh session with no memory of the work review the change.

Faster code does not speed up delivery by itself. The write-up of a talk by Cognition's deployed engineering lead puts it plainly: "Faster code generation does little for a backlog stuck in review or waiting on tests nobody writes." ([Wu, 2026](https://ai.engineer/talks/how-forward-deployed-engineering-is-done-at-cognition)).

Anthropic's guide to code modernization makes the same point as a method with three parts:

1. Define the target.
2. Define the "certificate" a change must pass to count as correct.
3. Set a promotion policy for how certified changes reach production at the rate agents produce them.

The bottleneck moves from producing changes to getting the organization to review and approve them ([Ezekiel and Tonelli, 2026](https://claude.com/resources/articles/how-to-prepare-for-ai-driven-code-modernization-projects)).

The trade-off is review capacity. Every agent that opens pull requests adds work at a gate that people staff. Adding agents without moving checks into code, as required checks, hooks or a fresh reviewing session, only lengthens the queue at the gate.

**In the bank case.** The bank's engineers own the agent's repository. A change to a skill goes through a pull request with the smoke eval as a required check, and the background review agent comments but cannot merge.

### Adoption is its own project

Training is not enough. The method's advice is that "Explaining how the agent works often does not change how people work." ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). For each group of users, explain why they should use it: what gets easier, what changes in their day, and what stays with them.

A course titled *Driving enterprise adoption of Claude* is readable on Anthropic's public Skilljar site. Third-party summaries list a course with the same title as partner-only in the FDE path. The course structures adoption as three phases ([Anthropic](https://anthropic.skilljar.com/driving-enterprise-adoption-of-claude)). "Activation establishes technical foundations and organizational readiness". Acceleration scales through governance and a Center of Excellence, and Expansion moves to more advanced uses.

Its toolkit includes a champions program and train-the-trainer sessions, and it treats the productivity J-curve, a dip before the gain, as an expected part of the change. The page does not say why. My reading is that people slow down while they learn a new way of working and before they trust it. The first weeks cost time that later weeks repay.

Measuring adoption needs care. The enterprise course splits signals into breadth, how many people use it, and depth, how much they rely on it, and treats both as diagnostics. "The month you turn a diagnostic into a quota, members optimize for the number instead of the work." ([Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence/adoption-signals)).

The course's example: one department sat flat at about ten percent active. The settings were fine. Most of that department was field staff who had not been trained yet.

The trade-off is speed against depth. Mandates and quotas push breadth up fast and teach people to perform usage. Champions and visible wins spread more slowly, and the use they create lasts.

**In the bank case.** The reviewers' job changes from assembling files to deciding on drafts. Before launch, each review team hears what gets easier (no more chasing documents across three systems), what stays with them (every disposition) and that overriding the agent is part of the job. Adoption is read per team, and a flat team gets a visit before anyone changes a setting.

### Leave something reusable behind

Anthropic's method ends on this point: "A repeatable process is as valuable an output as the agent" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). Besides the agent, an engagement leaves the prioritization checkpoints, MCP servers, the runtime, the eval suite, the acceptance criteria framework, runbooks, and a team that has been through the loop once. The method recommends one agent platform per enterprise or business unit: "a new platform for each use case does not" work.

The job postings ask for the same. Anthropic's FDEs are expected to "identify and codify repeatable deployment patterns" and feed them back to product and engineering ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5391016008)).

Practitioners treat this as the line between an FDE team and consulting. Kevin Bai, now at Anthropic and earlier the first FDE at Rippling, says that if each FDE builds entirely from scratch, "you do not have an FDE function, you have a dev shop." ([Bai, 2026](https://ai.engineer/talks/forward-deployed-engineering-101)). Ganesh calls the same failure "a services/consulting team with a better title" ([Ganesh](https://latent.space/p/forward-deployed-engineer-best-practices)).

Teaching others closes the loop. Skills, runbooks and the review UI are teaching material as much as software: the customer's next team learns the method by using them.

The trade-off is the oldest argument in the field: solve this customer's problem fast, or build something general. Qureshi describes the Palantir answer: "Your job was to solve the problem, and not worry about overfitting; PD's job was to take whatever you'd built and generalize it" ([Qureshi, 2024](https://nabeelqu.substack.com/p/reflections-on-palantir)).

Bai's talk argues the other way for an AI platform. FDEs assemble shared platform pieces and keep each customer's unique needs in that customer's build. What repeats goes back into the platform ([Bai, 2026](https://ai.engineer/talks/forward-deployed-engineering-101)). Which answer fits depends on whether someone is paid to generalize later. Palantir had a product team for that. An FDE team without one piles up one-off code that it then has to maintain.

**In the bank case.** What stays behind is the MCP server for the case system, the review skills, the eval suite with its review page, and the runbook. The next use case, perhaps transaction monitoring alerts, reuses the same gateway and runtime.

## Putting it together: the bank practical

The Residency's final practical runs over 48 hours. It opens with a handover note from an account executive: Veridian Global Bank, a fictional bank in Singapore, has a backlog of overdue KYC reviews and wants an FDE. Discovery means chatting with nine AI-played stakeholders, from the sponsor to an analyst who shares their screen, with a limited number of conversations. A plan is due before any data is released ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=95s)). The bank is fictional, but the rules behind it are real.

In Singapore, MAS Notice 626 requires banks to keep customer due diligence (CDD) current by "undertaking reviews of existing CDD data, documents and information, particularly for higher risk categories of customers" ([MAS, 2025](https://www.mas.gov.sg/-/media/amld-amendments---30-june-2025/mas-notice-626.pdf)). The Notice sets no fixed interval. Its guidelines give an example: "Higher risk customers should be subject to more frequent periodic review (e.g. on an annual basis)" ([MAS, 2025](https://www.mas.gov.sg/-/media/amld-amendments---30-june-2025/guidelines-to-mas-notice-626.pdf)).

Read the earlier sections as the plan this exam asks for. Discovery comes first and fixes the scope. The problem is the overdue periodic reviews, with higher-risk files first because those are the regulator's concern. The Head of Financial Crime Operations settles disputed cases. MAS has already criticized generic reasons for dismissing screening alerts, such as "profile differs" ([MAS, 2022](https://www.mas.gov.sg/-/media/mas-media-library/publications/monographs-or-information-paper/imd/2022/strengthening-aml-cft-name-screening-practices.pdf)), so the quality of each written rationale is part of the bar. Then come the plan form's three questions.

1. **What you will build first.** One review agent assembles each overdue file, checks it against the bank's risk policy and drafts a disposition with its evidence for a reviewer to decide. It covers every risk tier, with a verifier on high-risk drafts (Figure 8). It runs on the Agent SDK inside the bank, reaches the case system and the screening vendor through the bank's gateway, and can only save draft notes.
2. **What you will leave out, and why.** The final call on true sanctions matches, PEP approvals and keeping a high-risk customer, because those carry reporting duties or need senior management approval. Also out for now: any write to the case system beyond draft notes, and transaction monitoring, which can come later on the same platform.
3. **How you will test that it works.** Closed reviews from one quarter, frozen with the decision hidden. Code checks the fields and every escalation. A model judge calibrated against QA grades scores the rationale. Seeded critical-error cases run several trials each and are reported as pass^k. The QA team's existing sample of closed reviews gives the human baseline.

Rollout follows the go-live section: drafts for every tier from day one, a full human review of every high-risk draft throughout, and sampled QA first on low-risk individual customers.

Anthropic's own financial services agents use the same division of labor: a KYC screener "assembles entity files, reviews source documents, and packages escalations for compliance review" ([Anthropic, 2026](https://www.anthropic.com/news/finance-agents)).

MAS's 2026 guidelines on AI risk add the human side: in designing human oversight, a financial institution should "take into account automation bias and decision fatigue" ([MAS, 2026](https://www.mas.gov.sg/-/media/mas-media-library/regulation/guidelines/bd/guidelines-on-artificial-intelligence-risk-management-for-financial-institutions/guidelines-on-artificial-intelligence-risk-management.pdf)). A reviewer who approves fifty clean drafts in a row stops reading the fifty-first. The review screen and the QA sample should be designed with that in mind.

The participant's own lesson was that communication is the core of the job. His other lesson was that the plan-before-data order felt backwards to an engineer but matches how real projects are sold. An architect talks to the customer, writes a statement of work, and the build starts on real data after the signature ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=183s)).

## Where practitioners disagree

The public accounts agree on most of the above, and disagree in four places.

**Is it consulting with a better title?** Some practitioners say so. One Hacker News commenter, who took what they thought was a site reliability role, calls it "Sales Recovery Engineering (lol), or realistically, consulting while someone else negotiates" ([Hacker News, 2026](https://news.ycombinator.com/item?id=48903682)).

Former Palantir FDEs answer that the difference is whether the field work flows back into the product, the line drawn in the section on leaving something reusable. Which side is right depends on the company: where field work never changes the product, the critics describe it accurately.

**Hack fast, or build general?** Qureshi's Palantir FDEs solved the problem and left generalizing to the product team. Bai argues that an FDE function that builds each customer from scratch is a dev shop. Both speak from the vendor's side about the vendor's product, so they do disagree. The condition that decides it is whether someone is paid to generalize later (see "Leave something reusable behind").

**On site, or remote?** Palantir alumni push for sitting with users and watching them work. Some startup FDEs handle about ten clients at once ([Mandic, 2025](https://www.fdehub.org/p/what-fdes-actually-do-all-week)). In an interview about OpenAI's FDE team, led by Colin Jarvis, the team would "rather spend 2 or 3 impactful days instead of 4-5 less impactful" on site ([Ojstersek, 2026](https://newsletter.eng-leadership.com/p/inside-openais-forward-deployed-engineer)). My reading is that the phase decides it: discovery and adoption need people in the room, while build and eval work travels well.

**One generalist, or split roles?** Meurer's talk shows a satirical composite job ad: eight years as a staff engineer, six in direct sales and four as a solutions architect. The ad shows how many jobs the title has absorbed ([Meurer, 2026](https://ai.engineer/talks/the-dirty-secret-of-forward-deployed-engineering)).

Anthropic splits the work. Its postings pair FDEs with technical deployment leads, who own scope, baselines, KPIs and executive briefings ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5017903008)). Its FDE managers work with engagement managers who own delivery logistics and stakeholder management ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5099753008)). Splitting works when an engagement is large enough to pay for two people. A small one still needs one person who can do both.

A caveat on all of this: the practitioner evidence is stories and company-reported numbers. I found no data on how often engagements fail or which skills predict success.

## Learning this without the Residency

Most of the material is free. The table is my mapping of each skill to free material.

| Skill | Free material |
|---|---|
| Know the model | [AI capabilities and limitations](https://academy.claude.com/courses/ai-capabilities-and-limitations) |
| Agent loop and runtimes | [Claude Platform 101](https://academy.claude.com/courses/claude-platform-101) (needs an API key with credit) |
| Tools, skills and MCP | [Introduction to Model Context Protocol](https://academy.claude.com/courses/introduction-to-model-context-protocol), [Introduction to agent skills](https://academy.claude.com/courses/introduction-to-agent-skills) |
| Working in the customer's repository | [Claude Code 101](https://academy.claude.com/courses/claude-code-101), [Claude Code in action](https://academy.claude.com/courses/claude-code-in-action) |
| Choosing the problem, defining done | [AI Fluency for builders](https://academy.claude.com/courses/ai-fluency-for-builders), [Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) |
| Infrastructure | [Bricken, 2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build) |
| Evals | [Introduction to evals](https://academy.claude.com/courses/introduction-to-evals), [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) |
| Security and rollout settings | [Deploying Claude Enterprise with confidence](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence) |
| Adoption | [Driving enterprise adoption of Claude](https://anthropic.skilljar.com/driving-enterprise-adoption-of-claude) |

Third-party summaries list two more courses in the path as partner-only, Claude Platform and Model Foundations and Delivery Methodology. I could not reach the path page or a verified description of either. For readers of Chinese, Fan Bing's free book on the FDE role covers the business side (choosing problems, winning customers, renewals, scaling) with many case studies ([Fan, 2026](https://github.com/xdash/FDE-the-Guidance-Book-of-Forward-Deployed-Engineer)).

## Citation

Cited as:

> Chiu, Wayne. (Dec 2026). FDE: What a forward deployed engineer needs to know. wayne.is-a.dev. https://wayne.is-a.dev/blog/forward-deployed-engineering/

```bibtex
@article{chiu2026fde,
  title   = "FDE: What a forward deployed engineer needs to know",
  author  = "Chiu, Wayne",
  journal = "wayne.is-a.dev",
  year    = "2026",
  month   = "Dec",
  url     = "https://wayne.is-a.dev/blog/forward-deployed-engineering/"
}
```

## References

1. Anthropic. ["Claude Frontier Academy"](https://www.anthropic.com/news/claude-frontier-academy). 2 Oct 2026. Program page: [claude.com/programs/frontier-academy](https://claude.com/programs/frontier-academy).
2. Orosz, Gergely. ["What are Forward Deployed Engineers, and why are they so in demand?"](https://newsletter.pragmaticengineer.com/p/forward-deployed-engineers). The Pragmatic Engineer, 12 Aug 2025.
3. Zhang, Charles. ["I took part in the FDE training Anthropic is investing $100 million in"](https://www.youtube.com/watch?v=_ThJwnhdjEs) (video in Chinese, 4:02, title translated by me). YouTube, 12 Dec 2026.
4. Anthropic Academy. [AI capabilities and limitations](https://academy.claude.com/courses/ai-capabilities-and-limitations), [AI Fluency for builders](https://academy.claude.com/courses/ai-fluency-for-builders), [Claude Platform 101](https://academy.claude.com/courses/claude-platform-101), [Introduction to Model Context Protocol](https://academy.claude.com/courses/introduction-to-model-context-protocol), [Introduction to agent skills](https://academy.claude.com/courses/introduction-to-agent-skills), [Claude Code 101](https://academy.claude.com/courses/claude-code-101), [Claude Code in action](https://academy.claude.com/courses/claude-code-in-action), [Deploying Claude Enterprise with confidence](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence), [Introduction to evals](https://academy.claude.com/courses/introduction-to-evals). Read 15 Dec 2026.
5. Anthropic. ["Driving enterprise adoption of Claude"](https://anthropic.skilljar.com/driving-enterprise-adoption-of-claude). Anthropic Skilljar.
6. Sticha, Abby. ["How Anthropic's engineers turn ideas into AI agents"](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents). Claude, 7 Dec 2026.
7. Bricken, Alexander. ["Don't let infrastructure slow down your agent build"](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build). Claude, 14 Dec 2026.
8. Sarkis, Diane. ["Building agents: when to fold subagents into your main agent loop"](https://claude.com/blog/building-agents-when-to-fold-subagents-into-your-main-agent-loop). Claude, 22 Oct 2026.
9. Ezekiel, Jonah and Lexie Tonelli. ["How to prepare for AI-driven code modernization projects"](https://claude.com/resources/articles/how-to-prepare-for-ai-driven-code-modernization-projects). Claude, 23 Sep 2026.
10. Anthropic. Job postings: [Forward Deployed Engineer](https://job-boards.greenhouse.io/anthropic/jobs/5391016008) (17 Aug 2026) and [Staff Forward Deployed Engineer](https://job-boards.greenhouse.io/anthropic/jobs/5449229008) (14 Oct 2026), [Technical Deployment Lead](https://job-boards.greenhouse.io/anthropic/jobs/5017903008) (4 Dec 2025) and [Manager, Forward Deployed Engineering](https://job-boards.greenhouse.io/anthropic/jobs/5099753008) (5 Feb 2026). Greenhouse.
11. Claude Docs. ["How tool use works"](https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works), ["Agent SDK overview"](https://code.claude.com/docs/en/agent-sdk/overview), ["The agent loop"](https://code.claude.com/docs/en/agent-sdk/agent-loop) and ["Vaults"](https://platform.claude.com/docs/en/managed-agents/vaults).
12. Claude Docs. ["Agent Skills"](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview) and ["Skills for enterprise"](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/enterprise).
13. Anthropic. ["Building effective agents"](https://www.anthropic.com/engineering/building-effective-agents). Anthropic Engineering, 19 Dec 2024.
14. Anthropic. ["Multi-agent coordination patterns"](https://claude.com/blog/multi-agent-coordination-patterns). Claude, 10 Apr 2026.
15. Anthropic. ["Building multi-agent systems: when and how to use them"](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them). Claude, 23 Jan 2026.
16. Anthropic. ["Demystifying evals for AI agents"](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents). Anthropic Engineering, 9 Jan 2026.
17. Claude Docs. ["Data residency"](https://platform.claude.com/docs/en/manage-claude/data-residency) and ["API and data retention"](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention).
18. Google Cloud. ["Data residency"](https://docs.cloud.google.com/gemini-enterprise-agent-platform/resources/data-residency), Gemini Enterprise Agent Platform.
19. Schnidrig, Christoph, Margo Cronin and Valentin Fluor. ["Unlocking AI flexibility in Switzerland"](https://aws.amazon.com/blogs/alps/unlocking-ai-flexibility-in-switzerland-a-guide-to-cross-region-inference-for-eu-data-processing-and-model-access). AWS Alps blog, 21 Oct 2025.
20. Anthropic. ["How we contain Claude across products"](https://www.anthropic.com/engineering/how-we-contain-claude). Anthropic Engineering, 25 May 2026.
21. Claude Docs. ["Mitigate jailbreaks and prompt injections"](https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/mitigate-jailbreaks).
22. Claude Docs. ["Model deprecations"](https://platform.claude.com/docs/en/about-claude/model-deprecations) and ["Migrating to Claude Opus 5.5"](https://platform.claude.com/docs/en/models/opus-5-5/migration-guide).
23. Clinton, Jason. ["How Anthropic secures its AI-native software development lifecycle"](https://claude.com/blog/how-anthropic-secures-its-ai-native-software-development-lifecycle). Claude, 21 Jul 2026.
24. Claxton, Louis. ["The AI-native SDLC playbook"](https://claude.com/resources/articles/the-ai-native-sdlc-playbook). Claude, 21 Aug 2026.
25. Claude Docs. ["Claude Ship"](https://code.claude.com/docs/en/claude-ship).
26. Qureshi, Nabeel S. ["Reflections on Palantir"](https://nabeelqu.substack.com/p/reflections-on-palantir). 15 Oct 2024.
27. Ganesh, Vinoo. ["The rise of the forward deployed engineer, and how to do the job right"](https://latent.space/p/forward-deployed-engineer-best-practices). Latent Space.
28. Mehr, Leo. ["How forward deployed engineering is done at Ramp"](https://ai.engineer/talks/how-forward-deployed-engineering-is-done-at-ramp). AI Engineer World's Fair, 2026.
29. Bai, Kevin. ["Forward deployed engineering 101"](https://ai.engineer/talks/forward-deployed-engineering-101). AI Engineer World's Fair, 2026.
30. Meurer, Natalie. ["The dirty secret of forward deployed engineering"](https://ai.engineer/talks/the-dirty-secret-of-forward-deployed-engineering). AI Engineer World's Fair, 2026.
31. Wu, Jia. ["How forward deployed engineering is done at Cognition"](https://ai.engineer/talks/how-forward-deployed-engineering-is-done-at-cognition). AI Engineer World's Fair, 2026.
32. Mandic, Milos. ["What FDEs actually do all week"](https://www.fdehub.org/p/what-fdes-actually-do-all-week). FDE Hub, 9 Dec 2025.
33. Ojstersek, Gregor. ["Inside OpenAI's forward deployed engineer role"](https://newsletter.eng-leadership.com/p/inside-openais-forward-deployed-engineer), interview with Colin Jarvis. Engineering Leadership, 15 Aug 2026.
34. Monetary Authority of Singapore. [Notice 626](https://www.mas.gov.sg/-/media/amld-amendments---30-june-2025/mas-notice-626.pdf) and [Guidelines to Notice 626](https://www.mas.gov.sg/-/media/amld-amendments---30-june-2025/guidelines-to-mas-notice-626.pdf). Revised 30 Jun 2025.
35. Monetary Authority of Singapore. ["Strengthening AML/CFT name screening practices"](https://www.mas.gov.sg/-/media/mas-media-library/publications/monographs-or-information-paper/imd/2022/strengthening-aml-cft-name-screening-practices.pdf). 2022.
36. Monetary Authority of Singapore. ["Guidelines on Artificial Intelligence Risk Management"](https://www.mas.gov.sg/-/media/mas-media-library/regulation/guidelines/bd/guidelines-on-artificial-intelligence-risk-management-for-financial-institutions/guidelines-on-artificial-intelligence-risk-management.pdf). 7 Oct 2026.
37. Anthropic. ["Agents for financial services"](https://www.anthropic.com/news/finance-agents). 5 May 2026.
38. Fan, Bing. [Forward Deployed Engineer: The Playbook for Delivering Customer Value in the AI Era](https://github.com/xdash/FDE-the-Guidance-Book-of-Forward-Deployed-Engineer) (in Chinese, title translated by me). GitHub, 2026.
39. Hanley, J. A. and A. Lippman-Hand. ["If nothing goes wrong, is everything alright?"](https://doi.org/10.1001/jama.1983.03330370053031). JAMA 249(13), 1983.
40. bravetraveler. [Comment](https://news.ycombinator.com/item?id=48903682) on "What are Forward Deployed Engineers, and why are they so in demand?". Hacker News, Jul 2026.

## Appendix A: Check your understanding

Try each question before opening the answer.

??? question "1. A support agent tells a customer that their warranty covers water damage and quotes a clause number. The policy has no such clause. Which two properties collided, and what is the targeted fix?"

    Next token prediction met a gap in knowledge: the clause sounds plausible but is not grounded in the policy. Give the agent a tool that returns the policy text and require it to quote the clause it relies on, so the answer can be checked.

??? question "2. Why does testing an agent need more than comparing an output with an expected answer?"

    An agent acts on systems over many steps. A test needs tools to call, data behind those tools, and a way to check what changed: the final state of the systems and the steps that led there.

??? question "3. When do you pick the Messages API, the Agent SDK or Managed Agents?"

    The Messages API for full control or a single call. The Agent SDK when the customer must audit and restrict what the agent may do, in a process they run. Managed Agents for long or asynchronous work when nobody wants to run the infrastructure, after checking that stored sessions are acceptable.

??? question "4. Where does a bank's internal case system belong: a tool, a skill or an MCP server?"

    By the platform course's rule it is "your stuff", so a tool. Inside a large company, though, the system's owner can wrap it in an MCP server that every agent shares, which makes it "everyone else's stuff" for each agent team. The review procedure itself is a skill.

??? question "5. Name the two prioritization checkpoints, and one reason a valuable, agent-shaped use case still gets delayed."

    Is it agent-shaped (technical and commercial fit), and is it ready to build? It is delayed when readiness fails, for example no read access to live data, no SMEs with weekly time, or no decision owner for disputed cases.

??? question "6. A team can absorb 3 manual checks a week on 40 extractions. What accuracy floor follows, and what changes if one wrong answer could reach a regulator?"

    Three of 40 is 7.5%, so the floor is 92.5%. If a wrong answer could reach a regulator, the floor approaches 100% and the model's price hardly matters; those cases should also go to a person by design.

??? question "7. Why request infrastructure in week one, and what makes an agent production-ready?"

    14 of 15 Anthropic FDEs found it missing at the start, and each piece depends on another team. An agent is production-ready when it reaches systems through one governed route, records a transcript of every run, and has eval results on realistic business data.

??? question "8. When is splitting one agent into subagents justified?"

    When context bloat measurably degrades the single loop, when parallel tasks need fresh contexts that can be discarded, when one agent cannot choose among its tools or holds conflicting instructions, or when steps belong to owners who must not share permissions. Otherwise use one agent with skills.

??? question "9. An agent succeeds on 90% of trials. What are pass@5 and pass^5, and which matters for a KYC agent?"

    pass@5 = 1 − 0.1⁵ ≈ 99.999%; pass^5 = 0.9⁵ ≈ 59%. A KYC agent must be right every time, so pass^k is the measure that matters, and 59% shows how far a 90% per-trial rate is from reliable.

??? question "10. A Swiss bank wants Claude with zero data retention. What do you tell them?"

    In the three sets of docs I read, no option keeps inference inside Switzerland: the Claude API offers "us" or "global", Google's EU endpoint excludes Switzerland, and AWS's EU profile can serve a Zurich request in another country. ZDR is a contract and does not cover stored Managed Agents sessions, so the design has to avoid features outside its scope.

??? question "11. Which two failure modes stall a go/no-go decision?"

    No single decision owner, and operations that are not ready: no named owner, no rollback trigger, no trained team.

??? question "12. What separates an FDE team from a dev shop?"

    Whether field work flows back into the product and the platform: codified patterns, shared MCP servers, skills and runbooks that the next engagement reuses.

??? question "13. In discovery, the sponsor wants the agent to clear the backlog within a month, and the compliance lead wants every draft reviewed by a person. What do you do?"

    Do not settle it yourself. Record both positions in the ARD as an open decision, take it to the named decision owner, and bring numbers: review hours per draft, backlog size and the QA baseline. A plan in which the agent drafts every file and people still decide each one can satisfy both.

??? question "14. After a round of hillclimbing the score rises from 82% to 88%, but two cases that used to pass now fail. What do you check before keeping the change?"

    Whether the fix broke something. Rerun the full set and the held-out set, read the transcripts of the two regressions, and check whether their labels are still right, since a policy change can make the label the wrong part. Keep the change only if the regressions are explained and no critical-error case fails.

??? question "15. Your agent escalated every one of 50 seeded sanctions hits. What can you claim?"

    Only that the miss rate is probably below about 3/50 = 6%, by the rule of three at 95% confidence. That is why a never-clear rule is enforced by design, with a person deciding and code checking every escalation, and not by the eval alone.

??? question "16. Find the flaw in this plan: &quot;We will build the agent, measure its accuracy, and then agree the target with compliance.&quot;"

    The bar is set after the results, so it will move, and a bar that keeps moving is a common reason a go-live is delayed. Agree the acceptance criteria in writing before the build, adjust once on real data, then lock them.

??? question "17. Two months after launch, one team's usage is flat while the others grow. The sponsor wants a usage quota. What do you say?"

    A quota turns a diagnostic into a target, and people will optimize for the number instead of the work. Find the cause first: in the enterprise course's example, a flat department turned out to be field staff who had not been trained yet.
