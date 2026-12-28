---
description: "How a forward deployed engineer turns one engagement into team assets and product features, and teaches others to run a deployment: records, playbooks, a break-even model, work with product teams, and mentoring."
date: "2026-12-23"
updated: "2026-12-28"
language: "en"
hero: paved
image: "https://wayne.is-a.dev/assets/blog/forward-deployed-engineering/cover-anthropic.png"
tags:
  - Agents
---
# Appendix. Product feedback and mentoring

If what an FDE learns in a deployment stays in one person's head, the next customer starts from zero. This appendix covers two kinds of work that carry it beyond a single project:

1. Turning a field fix into team assets and product features.
2. Enabling other people to complete a deployment on their own.

The input is the deliverables and records of a project that is already live. The output is a list of reusable assets, a productization investment decision and a mentoring plan. Neither activity is part of the 13 steps of Anthropic's method.

The method mentions reusable outputs only at the end, and it has no productization or mentoring step. This appendix draws mainly on public articles and talks by people who run FDE teams, and on education research. Most of this is one company's experience, without controlled studies.

## 1. [Junior] The method

### 1.1 What the method itself says

The [method](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)'s closing heading is "A repeatable process is as valuable an output as the agent". It lists these outputs besides the agent:

- checkpoints for ranking use cases
- MCP servers
- an agent runtime
- an eval set
- an acceptance criteria framework
- a runbook
- a team that has been through the whole process once

Step 04 also requires that the platform stays in use: "the platform should carry over, so each new agent in the same business unit builds on it rather than redesigning it".

### 1.2 What carries over

| Output listed by the method | Reusable across customers |
| --- | --- |
| Ranking checkpoints, acceptance criteria framework | Reusable as is, with new thresholds |
| MCP server, agent runtime | Connectors to the same system are reusable |
| Eval set | The cases are customer data, while the structure and graders are reusable |
| Runbook | The skeleton of symptoms and steps is reusable |
| A team that has been through the process | Spreads through mentoring |

The reusability column is my judgment. The contract decides whether you may take customer data and customer-specific rules with you. Treat anything the contract does not state as not allowed.

### 1.3 Terms

| Term | Meaning |
| --- | --- |
| productization | Changing a solution built for one customer into a feature that most customers can use themselves |
| playbook | A fixed procedure for one class of problem, which gives team members similar results when they follow it |
| break-even | The number of users at which savings offset the investment cost |
| cognitive apprenticeship | A master and apprentice teaching model that makes the expert's thinking visible |
| scaffolding | Temporary support that the teacher provides |
| fading | Removing the support step by step as ability grows |

## 2. [Junior] What each case leaves behind

### 2.1 Minimum content of a record

PostHog is a software company with a public handbook. Its [FDE pages](https://posthog.com/handbook/forward-deployed-engineering/working-with-product-engineering) ask for this when reporting back to product teams: "what broke, who hit it, what it blocked, and how to reproduce it". The same page says "FDEs can often fix or extend things directly rather than waiting on a team". The same four items also work as the minimum for the team's internal records.

One record from the receipt audit case (my design):

| Field | Content |
| --- | --- |
| What happened | The X in a handwritten note was not extracted, so the receipt was not sent to audit |
| Who hit it | The extraction step of the receipt audit deployment |
| What it blocked | The handwriting rule could not be released, so this class of receipt stays in manual review |
| How to reproduce it | Case ID in the eval set, model version and prompt version |
| Action and result | The change made, and the scores before and after |
| Scope | The conditions under which this fix does not hold |

The last field stops others from applying a fix for specific conditions where it does not fit.

### 2.2 Removing customer information

Before sharing a record, remove customer names, people, data content and network information. Keep the structure of the problem (my design). Eval cases that contain real receipt images must not leave the customer environment. Use cases of the same type that you construct yourself instead.

## 3. [Mid] From one fix to a team practice

### 3.1 Levels of knowledge

In [What most forward deployed engineering teams get wrong](https://posthog.com/blog/what-fde-teams-get-wrong), PostHog points out two common mistakes:

- Every case is scoped from zero.
- Knowledge is scattered across personal computers and chat logs.

Its practice is a Git repo of Markdown files. Knowledge climbs five levels: question, reference, lesson, standard or playbook, agent skill. Only content that gets reused moves up.

This appendix condenses the ladder into three promotion gates and ends at a product feature (Figure 1).

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_appendix_ladder.svg" alt="Four boxes in a row: custom fix, written record, playbook and product feature, joined by three promotion arrows.">
  <figcaption><strong>Figure 1.</strong> From a field fix to a product feature. Note that each step has its own condition, and the last one needs an investment decision.</figcaption>
</figure>

| Promotion | Condition (my design) | Acceptance check |
| --- | --- | --- |
| Fix to record | Solved once | A colleague reproduces the problem from the record |
| Record to playbook | Used in a second case | A person who was not involved follows it and gets similar results |
| Playbook to product feature | Needed across customers and passes the test in §4 | The customer finishes the task without an FDE |

### [Mid] Example: the second data review of the same kind

This example comes from the same PostHog article.

**Symptom.** A customer asked for an audit of their data in PostHog, which has nothing to do with the receipt audit. The knowledge base had nothing usable.

**Cause.** The team was doing this kind of work for the first time.

**Action.** The team did the work from zero and then turned it into an agent skill. A month later a second customer asked for something similar, covering 12 projects. The article says the skill produced a complete plan in one pass, three times faster than the first time. It also caught five minor edge cases that the original skill had missed, and the team wrote them back into the knowledge base.

This is a single example that the company reports about itself. Do not treat it as a general benefit figure.

### 3.2 Structure of a playbook

A playbook must tell the next person when to use it and when to stop (my design):

1. Signals that it applies, and signals that it does not.
2. Access and people needed before starting.
3. The steps, with a completion criterion for each.
4. Known failures and how to recognize them.
5. The date of the last successful use, and the owner.

Mark a playbook that nobody has used for over a year as needing verification. Outdated steps are more dangerous than missing steps, because the reader will follow them (inference).

## 4. [Senior] The productization investment decision

### 4.1 Three approaches

An engineer on site can build something for this customer alone or something that every customer gets. A Palantir FDE [often has to decide](https://blog.palantir.com/dev-versus-delta-demystifying-engineering-roles-at-palantir-ad44c2a6e87) "whether to invest time building a feature your customer needs into the core platform, or to create something custom that we can deliver faster". The same post says that larger requests must be checked against the product team's roadmap.

Bob McGrew, an early Palantir executive, says he led its product and engineering teams. In [an interview](https://rosetta.to/u/ycombinator/the-fde-playbook-for-ai-startups-with-bob-mcgrew) he compares an FDE's field fix to a gravel road toward the goal. The product team's job is to generalize it into a paved road that can serve the next five to ten customers. He also points out that the paved road often looks different from the gravel road, because it must cover other customers' situations.

| Approach | Cost | Fits when |
| --- | --- | --- |
| Custom work | Full cost once per customer, each maintained separately | The need appears at only one customer |
| Configurable component | Built once, with a little configuration per customer | Same process, different parameters |
| Product feature | Build and long-term maintenance, customers serve themselves | Most target customers need it and the need is stable |

### 4.2 Break-even

A feature pays off once the days it saves across customers exceed the days to build and keep it. Suppose building it takes 40 engineer days and upkeep takes 10 days a year for two years (assumption). A custom version costs 8 days per customer, and switching the feature on costs 1. Each customer then saves 7 days against a total of 60, so the ninth customer pays it off. That ninth customer is the break-even customer count.

The picture below runs these numbers. Change how many customers come and how many the feature fits.

<!-- scene: roads -->

At decision time you do not know how many customers will come. Say 20 might ask within those two years. The demand share is how many of them need the feature, and the fit share is how many of those it actually serves. If customers decide independently, the number of users follows a binomial distribution, and the table comes from it.

| Demand share | Fit share | Expected users | Probability of passing break-even | Expected net engineer-days saved |
| --- | --- | --- | --- | --- |
| 20% | 100% | 4.0 | 1.0% | −32.0 |
| 20% | 60% | 2.4 | 0.0% | −43.2 |
| 40% | 100% | 8.0 | 40.4% | −4.0 |
| 40% | 60% | 4.8 | 3.2% | −26.4 |
| 60% | 100% | 12.0 | 94.3% | 24.0 |
| 60% | 60% | 7.2 | 26.8% | −9.6 |

People often overlook the effect of the fit share. At 60% demand the feature is well worth building. If it can handle only six in ten of those customers' cases, the conclusion reverses. So before investing, check the existing cases one by one for whether the feature would cover them (my design). That gives a real estimate of the fit share.

The model leaves out three things:

1. The feature makes some customers viable who were previously too costly to serve.
2. Custom code accumulates maintenance.
3. The feature occupies the product team and delays its other work.

The first two favor productization. The third counts against it.

### 4.3 Trigger points in practice

The numbers in public cases do not agree.

Ted Mabrey, who runs Palantir's commercial business, writes in [Sorry, that isn't an FDE](https://tedmabrey.substack.com/p/sorry-that-isnt-an-fde): "Many core products required 10-20 different custom implementations before they could be synthesized into a common load-bearing technology." The same passage says other core products were "created whole cloth by creative geniuses".

Decagon's Rekhi recalls in a [talk](https://ai.engineer/talks/7wu2hsRfvV0-forward-deployed-engineering-is-done-at-decagon) that the team decided to build a self-serve path at about the 25th custom integration.

These numbers reflect each company's cost structure. So put your own build and custom costs into §4.2 instead of reusing one company's count.

### [Senior] Example: replacing custom code with a shared platform

This example comes from OpenAI's [What forward deployed engineering means](https://openai.com/index/forward-deployed-engineering-means/) by Colin Jarvis.

**Symptom.** Several workflows had proven their value, but extending each one to another team needed a lot of custom integration.

**Cause.** Each use case had its own terminal interface and command line tools, so improvements could not be shared.

**Action.** An FDE tried rebuilding an application on Codex, whose abilities had grown. The team then moved each use case to a common execution framework, and the custom applications became plugins and skills. The article says each project removed about 90% of its custom code.

The condition in this example is that the platform itself had just become stronger. It is therefore worth checking regularly whether the platform can now replace old custom parts (inference).

### 4.4 Without Palantir's conditions

Palantir's way of working rests on a shared platform and on money for pilots that fail. Barry McCardel, almost five years at Palantir, [describes](https://www.barry.ooo/posts/fde-culture) pilots that mostly failed, with margins that were in many cases "literally negative infinity". Change what you copy when one of the two is missing:

| Condition | What breaks | What to do instead (my design) |
| --- | --- | --- |
| No shared platform | Every customer gets a separate system that nobody can maintain | Limit field work to configuration and small scripts. Send changes to the product back as requests |
| No money for failed pilots | Free pilots cost more than a small team can carry | Keep the visits and the field reports. Decline most custom work |

## 5. [Senior] Working with product teams

### 5.1 Division of work

The principle in [PostHog's handbook](https://posthog.com/handbook/forward-deployed-engineering/working-with-product-engineering) is that product teams own their scope: "Product teams own their areas, full stop." The FDE delivers evidence:

- who hit the problem
- what it blocked
- how to reproduce it
- the current workaround (this item is my design)

The product team decides what to do and when.

Evidence is specific enough when a product engineer can act on it. Jarvis gives [an example](https://newsletter.eng-leadership.com/p/inside-openais-forward-deployed-engineer): the model struggles with a certain type of COBOL-to-Java task, and more training data of that type is needed.

### 5.2 Content of a proposal

One page is enough for a productization proposal (my design):

1. The number of customers where the need appeared, with a link to each case.
2. The current engineer-days per custom implementation.
3. The minimum feature scope, and which existing cases it does and does not cover.
4. The break-even customer count, with estimates of the demand and fit shares.
5. The cost of not doing it, and the owner of the workaround.

The fifth item matters most when an FDE cannot order the other team to act (inference). Vinoo Ganesh [compares two ways](https://nextplayso.substack.com/p/the-definitive-guide-to-forward-deployed) of asking a product team for a bug fix. A plain request for priority did not work. The request that worked began: "This customer represents $4M in annual revenue and their renewal is in six weeks." He added the risk of waiting and offered a call with the customer. The fix arrived in two days.

### 5.3 Feeding back results

Palantir lists ["sharing technical expertise from the field"](https://blog.palantir.com/a-day-in-the-life-of-a-palantir-forward-deployed-software-engineer-45ef2de257b1) among the key responsibilities of its FDEs, and says that some of its most valuable product additions began there. Ganesh [says what is left without it](https://latent.space/p/forward-deployed-engineer-best-practices/): "An FDE function that solves last miles without ever sending that signal home is a services/consulting team with a better title."

The [OpenAI article](https://openai.com/index/forward-deployed-engineering-means/)'s goal for every case is a better starting point for the next customer: "if we raise the floor to the point our customers don't need FDEs to solve this class of problem the next time, we have done our job well".

A measurable indicator for this is the engineer-days spent on the next deployment of the same class of problem (my design). If the days do not fall, the assets exist but nobody uses them, or they do not fit.

### 5.4 Where practitioners disagree

| Question | One side | The other side |
| --- | --- | --- |
| Is custom work research or a cost of serving customers (cost of goods sold, COGS)? | McCardel: ["it's really R&D, not COGS"](https://www.barry.ooo/posts/fde-culture) | Marc Andrusko of a16z: most imitators risk becoming [expensive services businesses](https://a16z.com/the-palantirization-of-everything/) |
| Does a startup need FDEs? | Jake Stauch of Serval: with them, [small defects get looked at](https://review.firstround.com/so-you-want-to-hire-a-forward-deployed-engineer.md) | Jesse Zhang of Decagon: useful at the start for learning what to build, but without $20 million contracts it [should not become a crutch](https://x.com/thejessezhang/status/2083932465580917140) |
| Does field work reach the product? | Chad Wahlquist of Palantir: turning customer pain into product [is the point of the model](https://x.com/chadwahl/status/1937994139280551978) | Gergely Orosz, who writes about software engineering: ["In practice, most FDEs do not seem to contribute back to platforms."](https://newsletter.pragmaticengineer.com/p/forward-deployed-engineers) |

The first question depends on the third. The spending buys research only if the product keeps what was learned (inference), and the indicator of §5.3 shows whether it does.

## 6. [Mid] Mentoring

### 6.1 Cognitive apprenticeship

Many key FDE abilities are judgments, such as when to question a requirement or when to stop tuning a prompt. The finished work does not show the judgment process. The cognitive apprenticeship of [Collins, Brown and Holum (1991)](https://www.aft.org/ae/winter1991/collins_brown_holum) addresses this problem: "Cognitive apprenticeship is a model of instruction that works to make thinking visible."

The article names modeling, scaffolding, fading and coaching as aspects of traditional apprenticeship, and all four map to deployment work:

| Method | Original meaning | How an FDE does it (my design) |
| --- | --- | --- |
| modeling | The expert demonstrates, and the learner builds a conceptual model | The newcomer sits in on requirement interviews, and the lead explains the reason for each follow-up question afterwards |
| coaching | The teacher observes the learner and gives hints and feedback | The newcomer runs an interview or writes the eval design, with the lead present and giving feedback at the end |
| scaffolding | Support that helps the learner complete the task | Templates, checklists, review before sending |
| fading | Removing support step by step | Move from reviewing everything to spot checks, then to stepping in only when asked |

Fading has the same structure as the step-down in review in [chapter 5](5-sustain.md). Removing support must follow the evidence.

### 6.2 Delivery by stage

| Level | What the learner completes alone | Evidence of passing (my design) |
| --- | --- | --- |
| Junior | Reproduce a problem, write the record, run a runbook | Someone else uses the record successfully |
| Mid | Scope a project, design its evals, complete one launch | The customer signs off the acceptance criteria, and nobody relaxes them afterwards |
| Senior | Rank a use case list, handle go-live decisions and incidents, mentor | The person they mentor completes a case alone |

### 6.3 Assessment

Anthropic's [Frontier Academy](https://claude.com/programs/frontier-academy) is a publicly visible training design. Its Residency is modeled on medical education: learn from practitioners, practice on realistic cases, and work independently only after assessment.

The content has three parts:

1. Four days of practice. The first three go from the first requirement to security review and handover at a simulated company. The fourth is graded on a new scenario.
2. Twelve weeks leading one deployment project in the participant's own organization.
3. A final practical assessment that leads to certification.

The program is currently open only to some customers and partners. It expects to award the first certificates in early 2027, so no outcome data exists yet.

The design you can borrow is assessment on a new scenario. A team can set an unfamiliar mock case every six months. The trainee produces the scope, acceptance criteria and a go-live recommendation (my design).

### 6.4 Training the customer's people

Mentoring also covers the customer's engineers. The practice is to make the customer's staff the operators from the first week, while the FDE moves from doing the work to reviewing it. For the handover acceptance check, see [chapter 5](5-sustain.md), §6.

Amazon's [article announcing its FDE investment](https://www.aboutamazon.com/news/aws/aws-1-billion-forward-deployed-ai-engineers) describes AWS's practice with the same goal: "customer engineers move from observers to co-builders to autonomous operators".

## Costs and limitations

1. Time spent writing records and playbooks is not billed directly to customers. Budget it in team hours, or it will not happen.
2. The break-even model assumes that customers' needs are independent. Needs of customers in one industry are in fact highly correlated, so the real spread of outcomes is wider than the table suggests.
3. Productizing too early fixes the first customer's assumptions into the feature, and later customers have to adapt to it.
4. Mentoring takes senior people's time, so short-term delivery drops.
5. All cases in this appendix are self-reports by companies or individuals. There is no systematic data on failures.

## Summary

- A field fix is promoted to a record, a playbook and a product feature according to how much it is reused.
- Four things together decide the investment in a feature: build and maintenance cost, cost per custom implementation, demand share and fit share.
- Copying Palantir's model without a shared platform or its budget calls for less custom work.
- The FDE gives the product team evidence with the cost of not acting, and the product team holds the decision.
- Mentoring centers on making the judgment process visible and removing support step by step on evidence.

## Exercises

1. Building takes 60 engineer days, upkeep 10 days a year for two years, a custom version 12 days and switching the feature on 2. What is the break-even customer count?
2. Why can a feature still be a poor investment at a 60% demand share?
3. Why must a person who was not involved run the acceptance check that promotes a record to a playbook?

??? success "Solutions"
    1. The total is 80 days and each customer saves 10, so 8 customers only break even. A net saving needs at least 9.
    2. Actual users depend on the product of demand and fit. At 60% fit the effective share is only 36%, and the expected net saving is −9.6 engineer-days.
    3. The author fills in unwritten steps without noticing. Only a person who was not involved can show whether the document is enough.

## Lab A: break-even of productization

### Required steps

1. Save the program below as `labA.py` and run `python3 -I labA.py`. It needs only the Python standard library.
2. Check that the output matches the expected output below.
3. Change `UPKEEP` to 25. Observe whether the conclusion changes at 60% demand and 100% fit.
4. Estimate the five constants for a repeated fix that you have made yourself, and write a one-page proposal.

??? note "The program, labA.py"
    ```{ .python .wrap }
    """Appendix lab: build a product feature, or keep doing custom work? Standard library only.

    All inputs are assumptions of this lab. Unit: engineer-days.
    """
    import math

    BUILD = 40          # one reusable feature
    UPKEEP = 10         # per year, for YEARS years
    YEARS = 2
    CUSTOM = 8          # one custom implementation
    CONFIG = 1          # configuring the feature for one customer
    PROSPECTS = 20      # customers who could ask within YEARS years


    def break_even():
        return (BUILD + UPKEEP * YEARS) / (CUSTOM - CONFIG)


    def at_least(k, n, p):
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


    if __name__ == "__main__":
        need = math.ceil(break_even())
        print(f"break-even customers: {break_even():.2f} -> {need}")
        print("demand = share of prospects who need it; fit = share of those the feature covers")
        print("demand   fit  expected_users  P(users>=break_even)  expected_net_days")
        for demand in (0.2, 0.4, 0.6):
            for fit in (1.0, 0.6):
                p = demand * fit
                users = PROSPECTS * p
                net = users * (CUSTOM - CONFIG) - BUILD - UPKEEP * YEARS
                print(f"{demand:>6.0%}  {fit:>4.0%}  {users:>14.1f}  {at_least(need, PROSPECTS, p):>20.1%}  {net:>17.1f}")
    ```

### Expected output (from a real run)

```{ .text .wrap }
break-even customers: 8.57 -> 9
demand = share of prospects who need it; fit = share of those the feature covers
demand   fit  expected_users  P(users>=break_even)  expected_net_days
   20%  100%             4.0                  1.0%              -32.0
   20%   60%             2.4                  0.0%              -43.2
   40%  100%             8.0                 40.4%               -4.0
   40%   60%             4.8                  3.2%              -26.4
   60%  100%            12.0                 94.3%               24.0
   60%   60%             7.2                 26.8%               -9.6
```

### How to check

1. The total of 60 days (40 to build and 10 a year for two years), divided by the 7 days each customer saves, is 8.57.
2. Each row's expected net saving is its expected users times 7 days, minus 60.

## Sources

| Source | What this appendix uses |
| --- | --- |
| [Anthropic, How Anthropic's engineers turn ideas into AI agents](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) | Reusable outputs, platform carry-over |
| [PostHog, What most forward deployed engineering teams get wrong](https://posthog.com/blog/what-fde-teams-get-wrong) | Knowledge levels and the audit case |
| [PostHog Handbook, Working with product engineering](https://posthog.com/handbook/forward-deployed-engineering/working-with-product-engineering) | Report content and division of work |
| [Bob McGrew, The FDE Playbook for AI Startups](https://rosetta.to/u/ycombinator/the-fde-playbook-for-ai-startups-with-bob-mcgrew) (automatic transcript) | Gravel road and paved road |
| [Ted Mabrey, Sorry, that isn't an FDE](https://tedmabrey.substack.com/p/sorry-that-isnt-an-fde) | Custom implementations before abstraction |
| [Decagon talk](https://ai.engineer/talks/7wu2hsRfvV0-forward-deployed-engineering-is-done-at-decagon) | Timing of the self-serve path |
| [OpenAI, What forward deployed engineering means](https://openai.com/index/forward-deployed-engineering-means/) | Shared platform case |
| [Collins et al., Cognitive Apprenticeship](https://www.aft.org/ae/winter1991/collins_brown_holum) | Teaching method |
| [Anthropic, Frontier Academy](https://claude.com/programs/frontier-academy) | Training design |
| [Amazon, AWS invests $1 billion in forward deployed AI engineers](https://www.aboutamazon.com/news/aws/aws-1-billion-forward-deployed-ai-engineers) | Building customer capability |
| Palantir Blog, [Dev versus Delta](https://blog.palantir.com/dev-versus-delta-demystifying-engineering-roles-at-palantir-ad44c2a6e87) (2019) and [A day in the life](https://blog.palantir.com/a-day-in-the-life-of-a-palantir-forward-deployed-software-engineer-45ef2de257b1) (2020) | Custom or product, return path |
| [McCardel, FDE culture](https://www.barry.ooo/posts/fde-culture) | Conditions and cost of the model |
| Ganesh, [guide](https://nextplayso.substack.com/p/the-definitive-guide-to-forward-deployed) and [interview](https://latent.space/p/forward-deployed-engineer-best-practices/) | Asking a product team, services test |
| [Interview with Colin Jarvis of OpenAI](https://newsletter.eng-leadership.com/p/inside-openais-forward-deployed-engineer) | A specific report |
| Orosz, [Forward deployed engineers](https://newsletter.pragmaticengineer.com/p/forward-deployed-engineers), and Andrusko, [The Palantirization of everything](https://a16z.com/the-palantirization-of-everything/) | Criticism |

Further reading: [chapter 2](2-discover-design.md) covers platforms and permission boundaries. [Chapter 5](5-sustain.md) covers handover and the step-down in review.
