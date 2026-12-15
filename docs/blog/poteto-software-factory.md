---
description: "My notes on Lauren Tan's (poteto) take on software factories, from her 2026-12-11 stream and her posts: fix the loop before you automate it, why prose and review cost the most, and where engineers move next."
date: "2026-12-14"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/poteto-software-factory/dont-automate-a-bad-loop.png"
tags:
  - Agents
  - Architecture
  - Evals
---
# poteto on software factories: fix the loop before you automate it

**Sources:** [her stream with Matt Palmer, 2026-12-11](https://www.youtube.com/watch?v=7_kbBlaCQ9k) (also [on X](https://x.com/mattyp/status/2131403649116979420)) | [her X posts, 2026-12-09 to 2026-12-14](https://x.com/poteto) | [her posts on "software factory", 2026-11-06 to 2026-12-08](https://x.com/poteto)

Lauren Tan posts as poteto on X. Her team builds the Grok Bot app and its client framework, Dune, and she wrote pstack, the plugin in the sister note. Matt Palmer hosted the stream. It has no captions, so every stream quote here comes from my Whisper transcript: I kept only words that two Whisper models heard the same way, dropped fillers and repeated words, and corrected misheard names in [square brackets]. Who is speaking is told apart by voice pitch. Each quote links to the place in the video where it starts, so you can listen.

## At a glance

1. "Software factory" is a vague name for an automation: a trigger that starts an agent loop. She objects to the term, not the idea.
2. Don't automate a bad loop. In a low trust loop the agent writes slop and a human checks it; after the pyramid the agent writes good code and checks its own work. Add the trigger only then.
3. The bottom of her pyramid costs the most: prose is paid in tokens on every conversation and in evals on every new model, and human review is paid in salary.
4. Her team has agents fuzz the real build before each release; property-based tests cover what clicking around cannot.
5. Wanting a factory before a product is the "buyhard" trap. Build the product, get feedback, and automate the loop you already run by hand.
6. Anyone with taste can now build a product, so an engineer's leverage moves to frameworks, libraries and languages that make good software the default.

How to read this: the main text runs from here to Check your understanding, about 10 minutes. The appendix keeps the X debate from November and December that led up to the stream. The stream's chapters on DevEx, Ira Glass and the Q&A barely touch factories; the post takes one quote each from Ira Glass (64:23) and the Q&A (88:27) and nothing from DevEx.

## The question

Vendors sell "software factories", and her posts called the term empty. What is the thing underneath, and when is it worth building?

## A factory is a trigger in a loop

**Source:** stream, 18:53 to 32:24 and 48:02

She opened by softening her earlier post: she did call it a weasel word, and "in hindsight that was a bit too harsh of a term" ([0:37](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=37s)), but she meant that "the word software factory i think is very ambiguous" ([0:46](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=46s)). Her position in one line: "it's not that I'm against the concept, I'm against the term" ([23:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1413s)). Her name for the thing: "I prefer to just call it what for what it is which is an automation" ([26:58](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1618s)), for example a routine that starts a cloud agent on every email, Slack message or schedule.

![dont-automate-a-bad-loop](/assets/blog/poteto-software-factory/dont-automate-a-bad-loop.png)

The slide has three loops:

1. **Low trust.** The agent writes slop code and a human verifies it. The slide labels it "most people get stuck here" ([22:06](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1326s)). Automate this loop and "all you've done is you've created a new problem for yourself, but you now have to review like a thousand pull requests that are all crap" ([23:03](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1383s)).
2. **High trust.** After the pyramid (next section), the agent writes good code and verifies its own work, "whether it's formally or at runtime" ([26:02](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1562s)).
3. **"Factory."** The same loop with an automated trigger on top. "you don't want to just automate a loop that produces slop" ([26:19](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1579s)). Her analogy is a T-shirt factory: you fix the shirts "before you even think about throughput, you think about quality" ([26:43](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1603s)).

How do you know the loop is good enough to automate? "If you are in a position where you can actually like one shot things" ([29:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1768s)), every project is low touch and the agent can merge its own pull request, "then that's a signal to you, right, that okay, my loop is actually really high quality" ([29:45](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1785s)), and "only at that point should you start to bring in like these triggers" ([29:54](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1794s)).

Her summary for people joining late: a factory is "really just an automated trigger" "that kicks off some kind of loop", and "if you don't have a good loop you should fix that right before you start automating it" ([48:05](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2885s)).

My reading: in the pstack note's terms, the high trust loop is Parts 2 to 4 (the seven layers, the loops that move rules up, and the task flow), and the trigger is only the last step, [run work while you sleep](../poteto-seven-layers/#run-work-while-you-sleep).

## Why the bottom of the pyramid costs the most

**Source:** stream, 39:25 to 47:40

![poteto-pyramid-v2](/assets/blog/poteto-software-factory/poteto-pyramid-v2.png)

The slices are the ones from her November thread (shown in the [appendix](#appendix-the-debate-on-x-november-and-december)). What is new is the title, "how do i trust my agents more?", a cost arrow down the left side, and "(formal, runtime)" under verification where the November slide had "(formal, empirical)". She said an older version "was missing one slice, which was verification" ([25:54](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1554s)). She spent most of the next eight minutes on why the bottom two slices are expensive, which "nobody tells you" ([40:00](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2400s)):

1. **Prose costs tokens on every conversation.** The harness injects `AGENTS.md` and every skill description into each new conversation, so "you start your conversation and you're like, why am I already at like 10% context window use?" ([40:57](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2457s)), "and not just for you, but everyone working in your code base is just wasting tokens" ([41:15](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2475s)).
2. **Prose costs evals on every model.** To know whether a skill helps you run evals, for example an LLM as a judge with a rubric, and "every time a new model comes out you should actually do the evals again" ([44:47](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2687s)).
3. **Review costs salary.** Divide an engineer's annual salary by the working hours in a year, and an hour of careful review on one pull request costs that much ([45:19](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2719s)): "chances are that's way higher than a bunch of tokens" ([45:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2733s)).

How the slices map to the seven layers of the sister note (my mapping, see [its Part 2](../poteto-seven-layers/#part-2-the-stack)): codebase is layer 1; static analysis covers layers 2, 3 and 6, since the slide lists tests and CI under it; verification is layers 4 and 5; prose is layer 7; human review sits outside the stack.

Why she drew it this way: "the reason I drew the pyramid again like this way is because I want you to save money" ([41:20](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2480s)). People push back that her advice assumes unlimited tokens, which her team has ("someone actually called me a token princess", [45:57](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2757s)), and her answer is to teach people to move checks "into determinism", which "doesn't cost tokens" ([46:23](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2783s)).

A deterministic check also binds everyone: "even if another co-worker were to ... like open a PR to my repo, I don't have to worry that they're not using the right skill", because "the CI will catch it" ([46:39](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2799s)). The same move works outside code. When an agent keeps redoing one job, such as a slide deck in a set template, a script or generator does it the same way every time and saves the tool calls ([42:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2548s)).

## Verification at scale

**Source:** stream, 32:24 to 39:25

Her team's release check is an agent fuzzer: "before we do a client release for [Grok Bot]" ([33:13](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1993s)), the bot spawns a project, "which is an orchestrator of agents", that boots the production build on its own virtual machine and clicks through the new features looking for crashes, "and only when it passes those fuzz tests do we actually roll the build out" ([33:45](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2025s)).

An agent uses the app like a person, so it cannot try every edge case. Property-based tests cover that gap: they assert that any input gives a sensible output and run thousands or millions of inputs ([36:01](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2161s)). For UIs she points to Bombadil from Antithesis, a test runner (not an agent) that clicks, types and tries every keyboard shortcut at random ([37:07](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2227s)). Matt Palmer's line on it: "given enough tokens, all bugs are shallow" ([38:10](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2290s)), his twist on the open source saying that with enough eyes on the code all bugs are shallow. They looked up its source on stream: Eric S. Raymond ([38:53](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2333s)).

## Buyhards: a factory before a product

**Source:** stream, 64:20 to 80:00

Her picture of the trap is the friend who takes up tennis and shows up with a five thousand dollar racket ([66:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=3988s)): they "geek out on the equipment", "they geek out on the factory" ([66:45](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4005s)), and "the people who want factories are the same" ([67:03](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4023s)). Someone in the chat named the type: buyhards ([68:20](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4100s)). Her order of work, as I put it together (steps 1 to 3 are from 74:56 to 79:41; step 4 is from earlier in the stream):

1. **Product first.** "if you're still trying to build your product, right, I would say don't even think about the factory at all. The factory is a distraction." ([77:35](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4655s)) And: "mute the word factory, right? If you're building your product, just mute that word." ([79:38](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4778s))
2. **You are the factory, by hand.** Ask users for feedback, take it to your agent, ship the fix: "in a way you can think of yourself, I'm the factory" ([78:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4713s)), and "you have a product factory right now" ([78:57](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4737s)). It is Paul Graham's "do things that don't scale" applied to agents ([74:56](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4496s)).
3. **Automate when velocity is the bottleneck.** Once you have some traction and find yourself "bottlenecked by velocity", start on the automation ([79:17](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4757s)).
4. **Grow it from its mistakes.** "you observe the mistakes that your factory is making your agents are making and you learn from that", and "the more mistakes you encounter, the better of a factory you can build" ([64:23](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=3863s)).

## Where the engineer moves

**Source:** stream, 2:54 to 18:50 and 88:20 | posts [2026-12-10](https://x.com/poteto/status/2130810986537885779), [2026-12-13](https://x.com/poteto/status/2131814953074192871)

![poteto-engineer-roles_2026-12-10](/assets/blog/poteto-software-factory/poteto-engineer-roles_2026-12-10.jpg)

Why this is in a post about factories (my reading): the checks in a high trust loop live in frameworks, libraries and languages, and that is where she says engineers are moving.

She tied the stream back to this picture, which came to her while watching the streamer xQc build a Roblox game with agents ([3:34](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=214s)): he could make a decent game because Roblox's own language, libraries and engine handle the hard parts. So for an engineer, "the amount of impact you can have really moves towards sort of this framework, library, and language layers where essentially you are now building a platform for other people" ([5:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=341s)).

Her team's example is Dune, the Grok Bot framework: it "encodes a lot of our engineering taste" into the framework ([7:46](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=466s)), so a designer or PM "can just go off with high confidence and just build a production quality feature end-to-end" ([8:05](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=485s)).

The same picture explains her new programming language. The post says "the language you choose is a form of agent harness" ([2026-12-10](https://x.com/poteto/status/2130810986537885779)), and on stream: "the language sort of shapes what the agent is able to do" ([88:34](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=5314s)), for example "in Rust, ... the language forces the agent to write memory safe code" ([88:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=5321s)).

Two months earlier she had named a trend "skill compression": what used to be "gatekept and prohibitive to experts becomes accessible to a new audience of creators" ([2026-10-10](https://x.com/poteto/status/2108697834581340358)). On 2026-12-13 she quoted that post with "we are seeing this happen in real time" ([2026-12-13](https://x.com/poteto/status/2131814953074192871)). I read the merging at the bottom of the picture as the same trend (my reading).

What the new builders bring is taste: "taste is becoming more and more of a differentiator", and "I would even want to say like your mastery of vocabulary" ([14:09](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=849s)), built by making mistakes: "if you want to learn anything you should build it a thousand times" ([17:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1053s)).

My reading: a framework or a language is layer 1 of the [seven layers](../poteto-seven-layers/#part-2-the-stack) (codebase shape) pushed as far as it goes. Dune banning `useEffect` ([from her talk](../poteto-seven-layers/#each-layer-with-her-examples)) and Rust forcing memory safety are the same move: make the wrong code impossible to write, for agents and people alike.

## When a factory is worth building

Two conditions come out of the stream (my summary; she gave them at different points):

1. **The loop is good.** The agent one shots the work and can merge its own pull request ([29:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1768s)).
2. **The product needs it.** You get "bug reports from actual users" and you are "inundated with feedback" ([75:30](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4530s)), and velocity is your bottleneck ([79:27](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4767s)). Without that, "what is the factory for?" ([75:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4541s))

Matt Palmer's example of a good first one: feedback comes in by email or webhook, an agent builds the fix and opens a pull request, a "really, really great factory use case" ([76:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4601s)). Whether to buy one: her answer is in [the appendix](#appendix-the-debate-on-x-november-and-december), build it from code you own.

## Check your understanding

1. Your team wants a nightly job that sends every new crash report to an agent. What do you check before you turn it on, and what signal says the loop is ready?
2. Two skills each add a few hundred tokens to every conversation. How do you decide whether to keep them, and when do you have to decide again?
3. A startup with no users asks you to design its software factory. What do you tell them to do first?
4. Why does she call a programming language a form of agent harness, and which of the seven layers does that put it in?

## Further reading

[poteto's method: pstack and agent-facing text](../poteto-seven-layers/) covers what goes inside the high trust loop: the seven layers, the loops that move rules up, the task flow, and her technique list for each layer.

## Appendix: the debate on X, November and December

This appendix was the section "The software factory debate" in [poteto's method: pstack and agent-facing text](../poteto-seven-layers/) until 2026-12-14, moved here unchanged apart from links and three references that only made sense in that note (the talk, post 24, her stack).

**Source:** [her posts on "software factory", 2026-11-06 to 2026-12-08](https://x.com/poteto) | [her 2026-12-06 post](https://x.com/poteto/status/2129382835240710394)

![eno-reyes-factory-diagram](/assets/blog/poteto-software-factory/eno-reyes-factory-diagram.jpg)

![poteto-inverse-pyramid](/assets/blog/poteto-software-factory/poteto-inverse-pyramid.png)

In November and December 2026 a debate ran on X over "software factories": systems, often sold by vendors, that turn signals into shipped code with agents. Her position, in her words:

1. **The term is empty.** An earlier post: "hot take: you don't need a software factory, and i don't love the term. it's just marketing" and "all you need is good software engineering and investing your tokens in the right places. the more deterministic the better (and token efficient)" ([2026-11-06](https://x.com/poteto/status/2118613050462728659)). A month later it is "a term that has been so semantically diffused to become a meaningless weasel word." ([2026-12-08](https://x.com/poteto/status/2130046873268334977)) Also: "it is the web 2.0 of the agentic era" ([2026-12-07](https://x.com/poteto/status/2129695258489590050)), and "so is vim a software factory?" ([2026-12-08](https://x.com/poteto/status/2130072941622677553))
2. **Talk about techniques instead.** "most of these techniques push agent judgment into determinism, leading to more predictable results, and much more token efficiency as your codebase governs itself. and it doesn't lock you into any vendor's proprietary products, since it's code you own yourself." Her list of those techniques, sorted into the seven layers, is in [the appendix of the pstack note](../poteto-seven-layers/#her-technique-list-layer-by-layer). She closes the post with: *the best "factories" are the ones you build and design yourself with your own code!* ([2026-12-08](https://x.com/poteto/status/2130046873268334977))
3. **Centralized factories carry old habits.** "centralized factories are for teams that want to bring their pre-agent bureaucracy into their agentic era". And "the floor is rising, but so is the ceiling" ([2026-12-07](https://x.com/poteto/status/2129698467220197418)). Her shortest version, 2026-12-06: "centralized software factories are planned economies" and "bet on individual excellence instead" ([2026-12-06](https://x.com/poteto/status/2129382835240710394)).
4. **Culture decides as much as tools.** "for example the idea that every engineer gets a strict $100 a month token budget, not giving them the best tools or severely restricting what those tools can do (IT jail) will only result in a failed AI transformation." And "true AI transformation imo is as much about this culture change as it is with adopting the technology" ([2026-12-08](https://x.com/poteto/status/2130176937515450725)).
5. **Receipts.** "the grok bot team (not just me) merged 11k PRs last month, and we release a new stable version of the client at least once a day." It is "not a dark factory with no humans involved, or a centralized one where the process is very structured." ([2026-11-07](https://x.com/poteto/status/2118904450106654888)) The description of her AIE talk, All Code Is Slop (Except Mine), gives "11,000 pull requests in one month, with a revert rate around 0.5%." ([talk description](https://www.youtube.com/watch?v=O_zcc6Xl12g))
6. **Old tools, new time.** "fundamentally these are tools we’ve had but never had the time to explore and deploy, until now!" ([2026-11-07](https://x.com/poteto/status/2118904450106654888))

How the two pictures line up (my reading, not hers): the vendor diagram is a pipeline, the order in which work moves. Her [seven layers](../poteto-seven-layers/#part-2-the-stack) say where the checks inside that pipeline should live, and that most of them should be code you own rather than a product you buy. The "Validate" column in the vendor picture is her layers 2 to 6 ([mapped to the pyramid above](#why-the-bottom-of-the-pyramid-costs-the-most)).

In an interview, this debate becomes a question of its own: see [build or buy a software factory](../agent-harness-design-frame/#follow-up-build-or-buy-a-software-factory).
