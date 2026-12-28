---
description: "How forward deployed engineers work at the customer's site: Palantir's Delta and Echo roles, finding the real problem, getting data access, building in days, sending what was learned back to the product, and leaving. With sources and a runnable lab."
date: "2026-12-28"
language: "en"
hero: pilot
image: "https://wayne.is-a.dev/assets/blog/forward-deployed-engineering/cover-anthropic.png"
tags:
  - Agents
---
# 6. Field practice

Chapters 1 to 5 follow a method through its steps. Much of an FDE's time goes to things that no step names. A permission does not arrive, a user resists without saying why, or a script meant for a week runs for a year. This chapter collects what practitioners report about that part of the job. It starts with Palantir, where the role began.

The input is a signed project and a customer you have not met. The output is a way of working from the first visit to the last, with a register that shows whether you can leave. The [overview](../forward-deployed-engineering.md) introduces the book.

One engagement is a loop with two halves. At the customer's site, the FDE watches the work, gets access, builds and hands over. Back home, a field report tells the product team what the customer needed. The product team turns what recurs into a feature, and the next engagement starts from there.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/fde/fig_field_loop.svg" alt="Loop from watching the work through access, building and handover at the customer, then through the field report and the product team to the next customer">
  <figcaption><strong>Figure 1.</strong> One engagement. The upper half happens at the customer. The lower half carries what was learned back to the product.</figcaption>
</figure>

Most of the evidence here is one person's account of one company. Many of the speakers sell a related product. Read it as experience to test, because none of it is a controlled comparison.

## 1. [Junior] Where the role comes from

### 1.1 Terms

| Term | Meaning |
| --- | --- |
| Delta | Palantir's internal name for its forward deployed software engineer (FDSE) |
| Echo | Palantir's Deployment Strategist, who works beside the Delta on the customer's business, users and organization |
| Dev | Palantir's software engineer on a product team |
| Foundry | Palantir's data platform for companies |
| gravel road, paved road | A fix built for one customer, and the product feature made from it for many |
| critical path | The chain of tasks that stops when one person is missing |

### 1.2 Two kinds of engineer

Palantir explains the split in [Dev versus Delta](https://blog.palantir.com/dev-versus-delta-demystifying-engineering-roles-at-palantir-ad44c2a6e87) (2019). A Dev's focus is "one capability, many customers", while a Delta's focus is "one customer, many capabilities". Of the Deltas it says: "They measure success in terms of impact on the customer's goal." The name goes back to the company's early days, when each team in Business Development had a letter of the NATO alphabet.

A second Palantir post, [A day in the life](https://blog.palantir.com/a-day-in-the-life-of-a-palantir-forward-deployed-software-engineer-45ef2de257b1) (2020), says that an FDSE "embeds directly with our customers to configure Palantir's existing software platforms to solve their toughest problems". So the FDSE starts from a platform that already exists.

The Delta has a partner. A former Deployment Strategist, at Palantir from 2017 to 2020, [describes the pair](https://x.com/earnings_watch/status/2045925363759436233) this way: "The engineers built the plumbing. We designed how the business would run on top of it." An FDE who arrives alone has to do both jobs (inference).

### 1.3 When it started

The sources disagree on the date. [Orosz](https://newsletter.pragmaticengineer.com/p/forward-deployed-engineers) puts the creation of the role in the early 2010s. [First Round Review](https://review.firstround.com/so-you-want-to-hire-a-forward-deployed-engineer.md) wrote in 2026 that Palantir devised it "nearly two decades ago", and [Andrew Ng](https://x.com/AndrewYNg/status/2061477558693384395) also says about two decades. The practice may be older than the job title (inference).

Orosz also reports the scale: until about 2016, Palantir had more FDEs than other software engineers.

### 1.4 What separates it from consulting

Nabeel Qureshi, a former Palantir FDE, [states the division of work](https://nabeelqu.substack.com/p/reflections-on-palantir): "Your job was to solve the problem, and not worry about overfitting; PD's job was to take whatever you'd built and generalize it, with the goal of selling it elsewhere." PD is product development.

Ted Mabrey, who runs Palantir's commercial business, [adds the responsibility](https://tedmabrey.substack.com/p/sorry-that-isnt-an-fde): "You must hold yourself accountable to the end results of the customers business and try to act as if you are the CEO, but with zero authority."

Those two statements give a test. An FDE answers for the customer's result, and the product improves because of the work. A team that does only the first is a services team (inference).

## 2. [Junior] The first days on site

### 2.1 Before you travel

Shilpa Balaji, a former Palantir FDE, [warns](https://review.firstround.com/so-you-want-to-hire-a-forward-deployed-engineer.md): "What you discover onsite is going to be so different from what was sold in the contract". Three preparations reduce the surprise (my design):

1. Rewrite each promise in the contract as a sentence that somebody can check.
2. List the accounts and permissions you need, and send the list to your contact.
3. Ask who takes over when you leave.

Gartner's Mukul Saha [gives buyers the third point](https://www.theregister.com/ai-and-ml/2026/10/22/vendors-asking-forward-deployed-engineers-to-make-good-on-trillion-dollar-ai-bet/5304366) from their side: "figure out the exit strategy".

### 2.2 Learn the customer's words

Qureshi [links effectiveness to language](https://nabeelqu.substack.com/p/reflections-on-palantir): "Your effectiveness directly correlates to how quickly you can learn to speak the customer's language".

Vinoo Ganesh ran Project Frontline, a Palantir program that sent software engineers into the field. His [instruction](https://latent.space/p/forward-deployed-engineer-best-practices/) is to "collect nouns and verbs". The nouns are the things the business handles, and the verbs are what people do to them. One company may call the same party a customer in sales, a client in operations and a billing entity in finance. A system that joins those departments breaks where the words meet.

This book follows one case, an agent that audits expense receipts ([overview](../forward-deployed-engineering.md#what-happens-to-a-receipt)). There, "audit" is such a word. To an accountant it may mean opening the receipt again, and to a manager a formal review (assumption). The false positive rate of [chapter 3](3-build-evaluate.md) has a meaning only after both agree.

### 2.3 Show a map in the second week

Tessera Labs moves companies between enterprise systems. An [account of an interview with its team](https://x.com/ghanemzadeh/status/2135398913808973925) says that its FDEs return within about two weeks with a map of which system feeds which. The writer gives the reason: "A map shown in week two gets corrected by the people who know the systems. A map shown in month four has already been built on."

## 3. [Mid] Finding the real problem

### 3.1 Watch the work

An interview collects what people can say about their work. Watching also shows what they no longer notice (inference). [Chapter 2](2-discover-design.md) describes the formal discovery sessions, and this section adds the hours beside a user.

Ganesh [found an analyst](https://nextplayso.substack.com/p/the-definitive-guide-to-forward-deployed) who spent 45 minutes every morning combining exports from three systems in Excel. She had not asked for help, because it did not occur to her that the task could be automated.

### [Mid] Example: the migration that one engineer kept blocking

**Symptom.** A customer planned to move its data files from CSV to Parquet, a compressed format for tables. One data quality engineer held the change up for almost a year, and her reasons kept changing.

**Cause.** An FDE sat beside her and saw the check that nobody had written down. In [Ganesh's words](https://latent.space/p/forward-deployed-engineer-best-practices/): "She was pulling CSVs down from S3 onto a Windows laptop, double-clicking them open, and eyeballing the rows. That was the data quality check." A Parquet file does not open with a double click, so the migration would have taken away her only tool.

**Fix.** The team built a small Parquet viewer that night. She approved the migration two days later, and the pipeline went from about 17 hours to two.

Somebody who objects without a stable reason may be protecting a way of working that is not documented (inference). Ask to see it before you argue.

### 3.2 Ask for the decision behind the request

A customer asked for a dashboard with 14 metrics in a 47-page specification, an estimated three months of work. The FDE asked what the executive did on a Monday, and the need turned out to be knowing which trucks were late. A [Slack alert](https://ai.engineer/talks/1OMHGsUZiqA-forward-deployed-engineering-is-done-kepler) took four hours.

Three questions find that decision:

1. What are you trying to achieve?
2. What will you do once you have the result?
3. How do you do it today?

Palantir calls the next step ["technical decomp"](https://blog.palantir.com/dev-versus-delta-demystifying-engineering-roles-at-palantir-ad44c2a6e87), short for decomposition. The engineer breaks a high-level business problem down until it reaches the code that has to be written.

[Chapter 2](2-discover-design.md) has the opposite case, where Ganesh built a general engine for a job that needed one SQL query.

### 3.3 Find where each rule lives

Greg Van Horn, who works in home services, [writes](https://x.com/gvh41/status/2056541498158481512) that "the documented process and the real process are almost never the same thing". The account of Tessera suggests a way to look. For each system, write down whether its rules live in code, in a document or in one person's head. [Interview the third group first](https://x.com/ghanemzadeh/status/2135398913808973925).

## 4. [Mid] Data access and people

### 4.1 Where the weeks go

A pilot has a fixed length, so each week of waiting is taken from building. Qureshi [reports the extreme case](https://nabeelqu.substack.com/p/reflections-on-palantir): "you'd have a company buying an 8-12 week pilot, and we'd spend all 8-12 weeks just getting data access, and the final week scrambling to have something to demo."

Faster coding leaves this part as it was. Clint Johnson runs a coding agent that connects new clients to his company's platform. One new client's site took about a day from credentials to a working scaffold, and [most of that day went to credentials and access](https://www.clint-johnson.com/articles/ai-forward-deployed-engineer-agent).

The picture at the top of this chapter shows the arithmetic. Its limit is a rule of this book: escalate when waiting reaches a third of the contract (my design). In a 12-week pilot that is the end of week 4, which still leaves eight weeks to build. Agree on the limit and on the person who receives the escalation before the pilot starts.

### 4.2 Gatekeepers often have a reason

Qureshi writes that some of the resistance was a real security concern. Palantir answered it by [building security controls into the data platform](https://nabeelqu.substack.com/p/reflections-on-palantir), which made the discussions easier. So bring an answer to these five questions along with the request (my design):

| Question | Answer for the receipt case (assumption) |
| --- | --- |
| Which data, and is it read or written? | Read receipt images and fields. Write only the audit decision |
| Who can see it? | The audit team and two named engineers |
| What is recorded? | Every read, with the user and the time |
| Where does it go? | It stays in the customer's account |
| When does access end? | On the date of handover |

### 4.3 Asking without authority

An FDE cannot order another team to fix something. Ganesh [compares two ways](https://nextplayso.substack.com/p/the-definitive-guide-to-forward-deployed) of asking his own product team for a bug fix. A plain request for priority did not work. The request that worked began: "This customer represents $4M in annual revenue and their renewal is in six weeks." He added the risk of waiting and offered a call with the customer. The fix arrived in two days.

The customer's engineers may see an outsider as a threat. Put their names on the first result. They then have a reason to own it later (inference).

## 5. [Mid] Building on site

### 5.1 Days instead of months

Balaji describes the pace as [prototyping what you hear one day and showing something the next](https://review.firstround.com/so-you-want-to-hire-a-forward-deployed-engineer.md). A former Deployment Strategist remembers Palantir projects with [a live prototype](https://x.com/earnings_watch/status/2045925363759436233) on the second day. The first full day went to mapping workflows with the client. The prototype combined data sets that had never been joined.

Speed has a price. Qureshi says that FDE code usually means ["technical debt and hacky workarounds"](https://nabeelqu.substack.com/p/reflections-on-palantir).

Milos Mandic, an FDE at a startup, [names the distance](https://www.fdehub.org/p/what-fdes-actually-do-all-week) between a demo and a system: "A PoC is a magic trick. Production is plumbing." A PoC is a proof of concept. [Chapter 3](3-build-evaluate.md) and [chapter 4](4-go-live.md) cover the evidence that lies between the two.

### 5.2 Temporary code stays

Ganesh wrote a data deletion script as a temporary measure, and it [ran in production for about eighteen months](https://nextplayso.substack.com/p/the-definitive-guide-to-forward-deployed). His rule since then is to build every fix [as if it will run that long](https://ai.engineer/talks/1OMHGsUZiqA-forward-deployed-engineering-is-done-kepler).

Give each field script four things before it runs (my design): a repository, an owner, a way to notice that it failed, and a condition for removing it.

### 5.3 Time on site

| Source | Time with the customer |
| --- | --- |
| Palantir, [Qureshi's account](https://nabeelqu.substack.com/p/reflections-on-palantir) | 3 to 4 days a week |
| Palantir, [Orosz in 2025](https://newsletter.pragmaticengineer.com/p/forward-deployed-engineers) | about 25% |
| Palantir, [Deployment Strategist job advert](https://jobs.lever.co/palantir/e0ab8226-b928-4e3a-bf87-08fe7b1ea595) | 25% to 75% travel |
| OpenAI, [interview with Colin Jarvis](https://newsletter.eng-leadership.com/p/inside-openais-forward-deployed-engineer) | about 50%, and around 80% in Japan and the UAE |

The figures cover different years and roles, so they give a range rather than a trend. Jarvis prefers two or three days with real effect to four or five with less.

## 6. [Senior] What goes back to the product

### 6.1 Custom or product

A Delta [often has to decide](https://blog.palantir.com/dev-versus-delta-demystifying-engineering-roles-at-palantir-ad44c2a6e87) "whether to invest time building a feature your customer needs into the core platform, or to create something custom that we can deliver faster". The same post says that larger requests must be checked against the product team's roadmap.

Bob McGrew, an early Palantir executive, [compares the two](https://rosetta.to/u/ycombinator/the-fde-playbook-for-ai-startups-with-bob-mcgrew) to a gravel road, built fast for one customer, and a paved road that the product team builds for many. The [appendix](appendix.md#4-senior-the-productization-investment-decision) works out when paving pays.

### 6.2 The return path

Palantir's own post lists ["sharing technical expertise from the field"](https://blog.palantir.com/a-day-in-the-life-of-a-palantir-forward-deployed-software-engineer-45ef2de257b1) with the product teams among the key responsibilities of an FDSE. It says that some of its most valuable product additions began in the field.

Ganesh [says what is left without it](https://latent.space/p/forward-deployed-engineer-best-practices/): "An FDE function that solves last miles without ever sending that signal home is a services/consulting team with a better title."

A useful report lets a product engineer act. Jarvis gives [an example](https://newsletter.eng-leadership.com/p/inside-openais-forward-deployed-engineer): the model struggles with a certain type of COBOL-to-Java task, and more training data of that type is needed. For the receipt case, a report has these parts (my design):

1. The version, the environment and the steps that reproduce the problem.
2. How many customers have it.
3. The workaround in use, and what it costs each week.

### 6.3 Where practitioners disagree

| Question | One side | The other side |
| --- | --- | --- |
| Is custom work research or a cost of serving customers (cost of goods sold, COGS)? | Barry McCardel, almost five years an Echo: ["it's really R&D, not COGS"](https://www.barry.ooo/posts/fde-culture) | Marc Andrusko of a16z: most imitators risk becoming [expensive services businesses](https://a16z.com/the-palantirization-of-everything/) |
| Does a startup need FDEs? | Jake Stauch of Serval: with them, [small defects get looked at](https://review.firstround.com/so-you-want-to-hire-a-forward-deployed-engineer.md) | Jesse Zhang of Decagon: useful at the start for learning what to build, but without $20 million contracts it [should not become a crutch](https://x.com/thejessezhang/status/2083932465580917140) |
| Does field work reach the product? | Chad Wahlquist of Palantir: turning customer pain into product [is the point of the model](https://x.com/chadwahl/status/1937994139280551978) | Orosz: ["In practice, most FDEs do not seem to contribute back to platforms."](https://newsletter.pragmaticengineer.com/p/forward-deployed-engineers) |

The first row depends on the return path. The spending buys research only if the product keeps what was learned (inference).

Isaiah Granet of Bland [proposes a check](https://x.com/zaygranet/status/2015334868478304736): "If your product isn't getting better as a result of your FDE work, you don't have FDEs." One way to measure it is to compare the engineer days that a second and a third similar customer need (my design).

## 7. [Senior] Leaving

### 7.1 Get off the critical path

Tessera's lead FDE, in the [same account](https://x.com/ghanemzadeh/status/2135398913808973925), defines success as leaving the customer's critical path as fast as he can. The writer turns that into an exercise: "list what you did for your customer this week. Next to each task, write the name of the person on their side who will do it next month."

A name alone is weak evidence. This book asks for three things per task (my design). It has a named owner, the owner has done it once alone, and somebody has used the result recently. The [lab](#lab-6-the-handover-register) applies that rule to the receipt case. [Chapter 5](5-sustain.md) covers the handover documents.

### 7.2 Installed is different from used

NHS England listed 137 NHS trusts as benefiting from a data platform that Palantir supplies. Medact, a group that campaigns against the contract, asked the trusts. [Twenty-nine answered](https://www.theregister.com/public-sector/2026/11/03/nhs-counts-palantir-benefits-at-trusts-that-say-theyre-not-using-it/5307222) that they were not using it. NHS England maintains that 137 trusts have reported benefits.

Whichever count is right, the dispute shows what a handover has to settle. Agree on what counts as use, and measure it from the system's own records (my design).

### 7.3 When to stop

Some engagements cannot succeed. Two of these signs together are a reason to go to your manager (my design):

1. Nobody at the customer is willing to use the system every week.
2. Nobody can decide a business rule.
3. Access has passed a third of the contract, and there is nobody left to escalate to.
4. The customer expects you to operate the system for good.
5. A security or legal problem was reported and nobody acts on it.

## 8. [Mid] After coding agents

Palantir now offers [AI FDE](https://www.palantir.com/docs/foundry/ai-fde/overview/), an agent that operates Foundry through conversation. Its documentation sets two limits that suit any agent in a customer's environment (inference). The agent works within the user's existing permissions, and by default it proposes changes on a branch for review.

What stays with people is the decision that nobody has made yet. Johnson [reports](https://www.clint-johnson.com/articles/ai-forward-deployed-engineer-agent) that his integration agent's riskiest output was "a confident default standing in for a decision nobody made". No test fails on such a default, because the code does what it says. In the receipt case, an agent could fill in what happens to a receipt in a foreign currency (assumption). List every business rule in generated code, and have a named person confirm each one (my design).

Natalie Meurer, who worked at Palantir and is now at Sierra, [has seen the tasks change](https://ai.engineer/talks/Byv311hdoHE-dirty-secret-forward-deployed-engineering) from stabilizing a platform to integrating data and teaching customers. What stayed the same, she says, is that every FDE is "accountable to the customer".

The title has spread faster than the practice. [Fortune](https://fortune.com/2026/09/03/forward-deployed-engineers-fast-growing-six-figure-silicon-valley-job-integrate-ai-with-customers-tech-careers-palantir/), citing Lightcast, reports that job postings from January to August 2026 rose more than 1,000% over the year before. To judge a posting, ask whether the person writes production code, can change the product, and answers for a result (my design).

## 9. [Senior] When the conditions differ

Palantir's way of working rests on a platform, large contracts and a tolerance for failed pilots. McCardel [describes](https://www.barry.ooo/posts/fde-culture) pilots that mostly failed and margins that were "literally negative infinity". Change what you copy when one of these is missing:

| Condition | What breaks | What to do instead (my design) |
| --- | --- | --- |
| No shared platform | Every customer gets a separate system that nobody can maintain | Limit field work to configuration and small scripts. Send changes to the product back as requests |
| Small team | Free pilots cost too much | Keep the visits and the field reports. Decline most custom work |
| Air-gapped site, with no network connection to the outside | A fix cannot ship the same day | Treat each update as a planned delivery with its own checklist |

For the third row, the documentation of Apollo, Palantir's deployment product, shows what to check. Updates travel as a [bundle](https://www.palantir.com/docs/apollo/export-import/overview). Some [settings are not exported](https://www.palantir.com/docs/apollo/export-import/guidelines-for-export-and-import) with it and must be made at the destination. A bundle can also be [checked for vulnerabilities](https://www.palantir.com/docs/apollo/export-import/bundle-security) before it leaves. So settle four points before you travel (my design):

1. What the package contains.
2. What is missing from it and must be set up on site.
3. Where the scan report is.
4. How to return to the previous version.

## Costs and limitations

1. People who speak in public mostly describe work that went well. Failed engagements are underrepresented.
2. Many speakers work for a vendor or invest in one.
3. I found almost no first-hand account of FDE work in air-gapped sites. Section 9 relies on product documentation there.
4. The Tessera material and two of the talks were read as summaries, so wording may differ from what was said.
5. The rule of one third, the signs for stopping and the three handover conditions are my own and have not been tested on real projects.

## Summary

- An FDE answers for the customer's result and brings what was learned back to the product.
- Watching a user work finds needs that an interview misses.
- Access can use up a whole pilot. Set a limit on the wait before it starts.
- Build in days, and treat each temporary script as a system that will stay.
- A task is handed over when its owner has done it alone and somebody uses the result.

## Exercises

1. A pilot lasts 9 weeks and access arrives at the end of week 5. How many weeks are left to build, and when should you have escalated under the rule in section 4.1?
2. A manager asks for a report with 20 columns. Which three questions do you ask first, and what answer would let you build something smaller?
3. A script runs every night, its owner has left, and users depend on its output. Which handover conditions does it meet?

??? success "Solutions"
    1. Four weeks are left. A third of 9 weeks is 3, so the escalation was due at the end of week 3, two weeks before access arrived.
    2. Ask what the goal is, what happens after the report arrives, and how it is done today. If the manager acts on one value, an alert on that value may be enough.
    3. Only recent use. It needs a named owner, and that owner has to run it once alone.

## Lab 6: the handover register

### Required steps

1. Save the program below as `lab6.py` and run `python3 -I lab6.py`. It needs only the Python standard library.
2. Check that the output matches the expected output below.
3. Set the owner of "Restore the previous version" to "platform team" and its second value to `True`. Observe whether you can leave.
4. Replace the tasks with what you did for a customer this week.

??? note "The program, lab6.py"
    ```{ .python .wrap }
    """Lab 6: can the FDE leave? Standard library only. The tasks and values are assumptions of this lab."""

    MAX_IDLE_DAYS = 30

    # task: (owner at the customer, has the owner done it alone, days since somebody used the result)
    REGISTER = {
        "Review the daily sample": ("audit lead", True, 1),
        "Update the travel rule": ("audit lead", False, 12),
        "Read the drift alert": ("platform team", True, 3),
        "Restore the previous version": (None, False, 20),
        "Send the weekly cost report": ("finance", True, 45),
    }


    def missing(owner, alone, idle):
        gaps = []
        if owner is None:
            gaps.append("no owner")
        if not alone:
            gaps.append("not done alone")
        if idle > MAX_IDLE_DAYS:
            gaps.append(f"unused for {idle} days")
        return gaps


    if __name__ == "__main__":
        open_tasks = 0
        for task, row in REGISTER.items():
            gaps = missing(*row)
            open_tasks += bool(gaps)
            print(f"{task:<30} {', '.join(gaps) or 'handed over'}")
        print(f"\n{len(REGISTER) - open_tasks} of {len(REGISTER)} tasks handed over")
        print("You can leave." if not open_tasks else "You are still on the critical path.")
    ```

### Expected output (from a real run)

```{ .text .wrap }
Review the daily sample        handed over
Update the travel rule         not done alone
Read the drift alert           handed over
Restore the previous version   no owner, not done alone
Send the weekly cost report    unused for 45 days

2 of 5 tasks handed over
You are still on the critical path.
```

### How to check

1. Each of the three open tasks fails for a different reason, or for two.
2. After step 3, three tasks are handed over and two stay open.
3. The cost report has an owner who can produce it, and nobody reads it. Ask whether to stop it before you train anyone.

## Sources

| Source | Used here for |
| --- | --- |
| Palantir Blog, [Dev versus Delta](https://blog.palantir.com/dev-versus-delta-demystifying-engineering-roles-at-palantir-ad44c2a6e87) (2019) and [A day in the life](https://blog.palantir.com/a-day-in-the-life-of-a-palantir-forward-deployed-software-engineer-45ef2de257b1) (2020) | Roles, decomposition, return path |
| [Qureshi, Reflections on Palantir](https://nabeelqu.substack.com/p/reflections-on-palantir) | Division of work, data access, time on site |
| [Mabrey, Sorry, that isn't an FDE](https://tedmabrey.substack.com/p/sorry-that-isnt-an-fde) | Responsibility |
| [McCardel, FDE culture](https://www.barry.ooo/posts/fde-culture) | Cost of the model |
| Ganesh, [guide](https://nextplayso.substack.com/p/the-definitive-guide-to-forward-deployed), [interview](https://latent.space/p/forward-deployed-engineer-best-practices/) and [talk](https://ai.engineer/talks/1OMHGsUZiqA-forward-deployed-engineering-is-done-kepler) | Field cases |
| [Orosz, Forward deployed engineers](https://newsletter.pragmaticengineer.com/p/forward-deployed-engineers) | History, scale, criticism |
| [First Round Review, So you want to hire a forward deployed engineer](https://review.firstround.com/so-you-want-to-hire-a-forward-deployed-engineer.md) | Pace, preparation |
| [Interview with Colin Jarvis of OpenAI](https://newsletter.eng-leadership.com/p/inside-openais-forward-deployed-engineer) | Time on site, reports |
| [Ghanemzadeh on Tessera Labs](https://x.com/ghanemzadeh/status/2135398913808973925) | System map, leaving |
| [Johnson, AI forward deployed engineer agent](https://www.clint-johnson.com/articles/ai-forward-deployed-engineer-agent) | Defaults, access |
| [The Register on the NHS platform](https://www.theregister.com/public-sector/2026/11/03/nhs-counts-palantir-benefits-at-trusts-that-say-theyre-not-using-it/5307222) | Installed and used |
| Palantir documentation, [AI FDE](https://www.palantir.com/docs/foundry/ai-fde/overview/) and [Apollo](https://www.palantir.com/docs/apollo/export-import/overview) | Agent limits, air-gapped delivery |

Further reading in this book: [2. Discover and design](2-discover-design.md) covers discovery and permission boundaries. [5. Sustain](5-sustain.md) covers handover and monitoring. The [appendix](appendix.md) covers product decisions and mentoring.
