---
description: "My notes on Lauren Tan's (poteto) take on software factories, from her stream of 9 December 2026 and her posts: fix the loop before you automate it, why prose and review cost the most, and where engineers move next."
date: "2026-12-14"
updated: "2026-12-25"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/poteto-software-factory/dont-automate-a-bad-loop.png"
tags:
  - Agents
  - Architecture
  - Evals
hero: printshop
---
# poteto on software factories: fix the loop before you automate it

Vendors sell "software factories", systems that use agents to turn signals such as bug reports into shipped code. A factory runs whatever agent loop sits inside it, so a loop that writes bad code keeps writing it, now with nobody starting each job. Lauren Tan, who posts as poteto on X, argues that the name hides something simpler, an automated trigger on top of an agent loop. The trigger helps only when the loop underneath already writes good code and checks its own work, so that loop comes first.

The whole system is a line. A signal arrives, a trigger starts an agent, the agent builds a change, checks validate it, and the change ships. A factory is that line running without a person starting each job. Her argument is about the middle of the line, the loop that builds and checks, and the [seven layers note](../poteto-seven-layers/) covers its checks in detail.

Other companies run the same line and differ mainly in who judges a change. She wants the checks in code that you own. StrongDM's factory, by contrast, [has no human review](https://factory.strongdm.ai/) and tests the code with scenarios, often kept outside the codebase. Stripe's agents, called [Minions](https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents), often start from a Slack message, and humans review every pull request. OpenAI's [Symphony](https://openai.com/index/open-source-codex-orchestration-symphony/) starts agents from an issue tracker, and people review the results.

This post follows her stream with Matt Palmer, live on 9 December 2026 (US time), and her X posts. It answers what a factory is, why prose and human review cost the most, when one is worth building and where engineers go next.

**Sources:** [her stream with Matt Palmer, live 2026-12-09, posted 2026-12-11](https://www.youtube.com/watch?v=7_kbBlaCQ9k) (also [on X](https://x.com/mattyp/status/2131403649116979420)) | [her X posts, 2026-12-09 to 2026-12-14](https://x.com/poteto) | [her posts on "software factory", 2026-11-06 to 2026-12-08](https://x.com/poteto)

Her team builds the Grok Bot app and its client framework, Dune, and she wrote pstack, the plugin covered in [poteto's method: pstack and agent-facing text](../poteto-seven-layers/). Matt Palmer hosted the stream. It has only automatic captions. Every stream quote here comes from my Whisper transcript. I kept only words that two Whisper models heard the same way, dropped fillers and repeated words, and corrected misheard names in [square brackets]. Who is speaking is told apart by voice pitch. Each quote links to the place in the video where it starts, so you can listen.

## The argument in six points

1. "Software factory" is a vague name for an automation: a trigger that starts an agent loop. She is not against the idea. She objects to the name.
2. Don't automate a bad loop. In a low trust loop the agent writes slop and a human checks it. It becomes high trust after you build her pyramid of checks, so that the agent writes good code and checks its work. Add the trigger only then.
3. The bottom of her pyramid costs the most. Prose is paid in tokens on every conversation and in evals on every new model. Human review is paid in salary.
4. Her team has agents fuzz the real build before each release. Property-based tests cover what clicking around cannot.
5. Wanting a factory before a product is the "buyhard" trap. Build the product, get feedback, and automate the loop you already run by hand.
6. Anyone with taste can now build a product, so an engineer's impact moves to frameworks, libraries and languages that make good software the default.

The main text runs from here to Exercises and takes about 10 minutes. The appendix keeps the X debate from November and December that led up to the stream. The stream's chapters on DevEx, Ira Glass and the Q&A barely touch factories. This post takes one quote of hers from the Ira Glass chapter (64:23), two short ones from the Q&A (88:34, 88:41) and nothing from DevEx.

## A factory is a trigger in a loop

**Source:** stream, 18:53 to 32:24 and 48:02

She opened by softening her earlier post: she did call it a weasel word, and "in hindsight that was a bit too harsh of a term" ([0:37](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=37s)), but she meant that "the word software factory i think is very ambiguous" ([0:46](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=46s)). Her position in one line: "it's not that I'm against the concept, I'm against the term" ([23:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1413s)). Her name for the thing: "I prefer to just call it what for what it is which is an automation" ([26:58](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1618s)), for example a routine that starts a cloud agent on every email, Slack message or schedule.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/poteto-software-factory/dont-automate-a-bad-loop.png" width="1280" height="720" alt="The slide she showed on the stream (21:48). A low trust loop, where the agent writes slop code and a human verifies it, becomes a high trust loop, where the agent writes good code and verifies it. A &quot;factory&quot; is the same loop with an automated trigger on top. The slide ends with &quot;improve your loop before automating!&quot;" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> The slide she showed on the stream (21:48). A low trust loop, where the agent writes slop code and a human verifies it, becomes a high trust loop, where the agent writes good code and verifies it. A "factory" is the same loop with an automated trigger on top. The slide ends with "improve your loop before automating!"<span class="pb-cap-src">Image source: <a href="https://www.youtube.com/watch?v=7_kbBlaCQ9k&amp;t=1308s">her stream, 21:48</a>.</span></figcaption>
</figure>

The slide has three loops:

1. **Low trust.** The agent writes slop code and a human verifies it. The slide labels it "most people get stuck here" ([22:06](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1326s)). Automate this loop and "all you've done is you've created a new problem for yourself, but you now have to review like a thousand pull requests that are all crap" ([23:03](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1383s)).
2. **High trust.** First build her pyramid of checks (next section). Then the agent writes good code and verifies its own work, "whether it's formally or at runtime" ([26:02](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1562s)).
3. **"Factory."** The same loop with an automated trigger on top. "you don't want to just automate a loop that produces slop" ([26:19](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1579s)). Her analogy is a T-shirt factory: you fix the shirts "before you even think about throughput, you think about quality" ([26:43](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1603s)).

She gives a test for when a loop is good enough to automate. "If you are in a position where you can actually like one shot things" ([29:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1768s)), every project is low touch and the agent can merge its own pull request, "then that's a signal to you, right, that okay, my loop is actually really high quality" ([29:45](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1785s)), and "only at that point should you start to bring in like these triggers" ([29:54](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1794s)).

Her summary for people joining late: a factory is "really just an automated trigger" "that kicks off some kind of loop", and "if you don't have a good loop you should fix that right before you start automating it" ([48:05](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2885s)).

My reading, in the terms of [poteto's method](../poteto-seven-layers/): the high trust loop is Parts 2 to 4. They cover the seven layers, the loops that move rules up, and the task flow. The trigger is only the last step, [run work while you sleep](../poteto-seven-layers/#run-work-while-you-sleep).

In the picture below you set how often the trigger fires and who checks, and watch what waits for you.

<!-- scene: factory -->

## Why the bottom of the pyramid costs the most

**Source:** stream, 39:25 to 47:40

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/poteto-software-factory/poteto-pyramid-v2.png" width="1280" height="720" alt="The slide &quot;the poteto pyramid&quot; from the stream (39:47). Under the title &quot;how do i trust my agents more?&quot;, the slices from top to bottom are codebase, static analysis, verification, prose and human review. An arrow on the left marks cost, which grows toward the bottom. She drew the red arrow during the stream." loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> The slide "the poteto pyramid" from the stream (39:47). Under the title "how do i trust my agents more?", the slices from top to bottom are codebase, static analysis, verification, prose and human review. An arrow on the left marks cost, which grows toward the bottom. She drew the red arrow during the stream.<span class="pb-cap-src">Image source: <a href="https://www.youtube.com/watch?v=7_kbBlaCQ9k&amp;t=2387s">her stream, 39:47</a>.</span></figcaption>
</figure>

The slices are the ones from her November thread (Figure 5 in the [appendix](#appendix-the-debate-on-x-november-and-december)). What is new is the title, "how do i trust my agents more?", a cost arrow down the left side, and "(formal, runtime)" under verification where the November slide had "(formal, empirical)". She said an older version "was missing one slice, which was verification" ([25:54](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1554s)). From 39:47 she spent about eight minutes on why the bottom two slices are expensive, which "nobody tells you" ([40:00](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2400s)):

1. **Prose costs tokens on every conversation.** The harness is the program around the model that runs its loop and tools. `AGENTS.md` is a file of project instructions for coding agents. A skill description is the short text that tells the agent when to use a skill. The harness injects both into each new conversation, so "you start your conversation and you're like, why am I already at like 10% context window use?" ([40:57](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2457s)), "and not just for you, but everyone working in your code base is just wasting tokens" ([41:15](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2475s)).
2. **Prose costs evals on every model.** To know whether a skill helps, you run evals, for example an LLM as a judge with a rubric. Then "every time a new model comes out you should actually do the evals again" ([44:47](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2687s)).
3. **Review costs salary.** Divide an engineer's annual salary by the working hours in a year, and that is what an hour of careful review on one pull request costs ([45:19](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2719s)). In her words, "chances are that's way higher than a bunch of tokens" ([45:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2733s)).

My mapping of the slices to the seven layers of [poteto's method](../poteto-seven-layers/) (see [its Part 2](../poteto-seven-layers/#part-2-the-stack)):

1. Codebase is layer 1.
2. Static analysis covers layers 2, 3 and 6, since the slide lists tests and CI under it.
3. Verification is layers 4 and 5.
4. Prose is layer 7.
5. Human review sits outside the stack.

Why she drew it this way: "the reason I drew the pyramid again like this way is because I want you to save money" ([41:20](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2480s)). People push back that her advice assumes unlimited tokens, which her team has ("someone actually called me a token princess", [45:57](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2757s)). Her answer is to teach people to move checks "into determinism", which "doesn't cost tokens" ([46:23](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2783s)).

A deterministic check also binds everyone: "even if another co-worker were to ... like open a PR to my repo, I don't have to worry that they're not using the right skill", because "the CI will catch it" ([46:39](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2799s)). The same move works outside code. When an agent keeps redoing one job, such as a slide deck in a set template, a script or generator does it the same way every time and saves the tool calls ([42:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2548s)).

## Verification at scale

**Source:** stream, 32:24 to 39:25

This is the pyramid's verification slice at release time.

Her team's release check is an agent fuzzer: "before we do a client release for [Grok Bot]" ([33:13](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1993s)), the bot spawns a project, "which is an orchestrator of agents". The project boots the production build on its own virtual machine and clicks through the new features looking for crashes, "and only when it passes those fuzz tests do we actually roll the build out" ([33:45](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2025s)).

An agent uses the app like a person, so it cannot try every edge case. Property-based tests cover that gap: they assert that any input gives a sensible output and run thousands or millions of inputs ([36:01](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2161s)). For UIs she points to [Bombadil](https://github.com/antithesishq/bombadil) from Antithesis, a test runner (not an agent) that clicks, types and tries every keyboard shortcut at random ([37:07](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2227s)). Matt Palmer's line on it: "given enough tokens, all bugs are shallow" ([38:10](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2290s)), his twist on the open source saying that with enough eyes on the code all bugs are shallow. They looked up its source on stream: Eric S. Raymond ([38:53](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2333s)).

## Buyhards: a factory before a product

**Source:** stream, 64:20 to 80:00

This part is about when to add the trigger.

Her picture of the trap is the friend who takes up tennis and shows up with a five thousand dollar racket ([66:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=3988s)): they "geek out on the equipment", "they geek out on the factory" ([66:45](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4005s)), and "the people who want factories are the same" ([67:03](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4023s)). Someone in the chat named the type: buyhards ([68:20](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4100s)). Her order of work, as I put it together (steps 1 to 3 come from 74:56 to 79:41, and step 4 comes from earlier in the stream):

1. **Product first.** "if you're still trying to build your product, right, I would say don't even think about the factory at all. The factory is a distraction." ([77:35](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4655s)) And: "mute the word factory, right? If you're building your product, just mute that word." ([79:38](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4778s))
2. **You are the factory, by hand.** Ask users for feedback, take it to your agent, ship the fix: "in a way you can think of yourself, I'm the factory" ([78:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4713s)), and "you have a product factory right now" ([78:57](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4737s)). It is Paul Graham's ["do things that don't scale"](https://paulgraham.com/ds.html) applied to agents ([74:56](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4496s)).
3. **Automate when velocity is the bottleneck.** Once you have some traction and find yourself "bottlenecked by velocity", start on the automation ([79:17](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4757s)).
4. **Grow it from its mistakes.** "you observe the mistakes that your factory is making your agents are making and you learn from that", and "the more mistakes you encounter, the better of a factory you can build" ([64:23](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=3863s)).

## Where the engineer moves

**Source:** stream, 2:54 to 18:50 and 88:20 | posts [2026-12-10](https://x.com/poteto/status/2130810986537885779), [2026-12-13](https://x.com/poteto/status/2131814953074192871)

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/poteto-software-factory/poteto-engineer-roles_2026-12-10.jpg" alt="The picture from her 2026-12-10 post. From the top: language designer, library maintainer and framework author. Each box uses the work of the box above it (the arrows read &quot;uses stuff from&quot;). At the bottom, product engineer and consumer with taste sit in dashed boxes with the note &quot;anyone can build, so these are merging&quot;. The note on the right reads &quot;software engineers need to move up here to have more leverage/impact&quot;." loading="lazy" decoding="async">
  <figcaption><strong>Figure 3.</strong> The picture from her <a href="https://x.com/poteto/status/2130810986537885779">2026-12-10 post</a>. From the top: language designer, library maintainer and framework author. Each box uses the work of the box above it (the arrows read "uses stuff from"). At the bottom, product engineer and consumer with taste sit in dashed boxes with the note "anyone can build, so these are merging". The note on the right reads "software engineers need to move up here to have more leverage/impact".<span class="pb-cap-src">Image source: <a href="https://x.com/poteto/status/2130810986537885779">her post</a>.</span></figcaption>
</figure>

This part is about who builds the codebase layer of the pyramid (my reading). The checks in a high trust loop live in frameworks, libraries and languages. She says engineers are moving there.

She tied the stream back to this picture. It came to her while she watched the streamer xQc build a Roblox game with agents ([3:34](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=214s)). He could make a decent game because Roblox's own language, libraries and engine handle the hard parts. So for an engineer, "the amount of impact you can have really moves towards sort of this framework, library, and language layers where essentially you are now building a platform for other people" ([5:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=341s)).

Her team's example is Dune, the Grok Bot framework: it "encodes a lot of our engineering taste" into the framework ([7:46](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=466s)), so a designer or PM "can just go off with high confidence and just build a production quality feature end-to-end" ([8:05](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=485s)).

The same picture explains her new programming language. The post says "the language you choose is a form of agent harness" ([2026-12-10](https://x.com/poteto/status/2130810986537885779)), and on stream: "the language sort of shapes what the agent is able to do" ([88:34](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=5314s)), for example "in Rust, ... the language forces the agent to write memory safe code" ([88:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=5321s)).

Two months earlier she had named a trend "skill compression": what used to be "gatekept and prohibitive to experts becomes accessible to a new audience of creators" ([2026-10-10](https://x.com/poteto/status/2108697834581340358)). On 2026-12-13 she quoted that post with "we are seeing this happen in real time" ([2026-12-13](https://x.com/poteto/status/2131814953074192871)). I read the merging at the bottom of the picture as the same trend (my reading).

What the new builders bring is taste: "taste is becoming more and more of a differentiator", and "I would even want to say like your mastery of vocabulary" ([14:09](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=849s)), built by making mistakes: "if you want to learn anything you should build it a thousand times" ([17:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1053s)).

My reading: a framework or a language is layer 1 of the [seven layers](../poteto-seven-layers/#part-2-the-stack) (codebase shape) pushed as far as it goes. Dune banning `useEffect` ([from her talk](../poteto-seven-layers/#each-layer-with-her-examples)) and Rust forcing memory safety are the same move. Both make the wrong code impossible to write, for agents and people alike.

## When a factory is worth building

Two conditions come out of the stream (my summary, since she gave them at different points):

1. **The loop is good.** The agent one shots the work and can merge its own pull request ([29:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1768s)).
2. **The product needs it.** You get "bug reports from actual users" and you are "inundated with feedback" ([75:30](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4530s)), and velocity is your bottleneck ([79:27](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4767s)). Without that, "what is the factory for?" ([75:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4541s))

Matt Palmer's example of a good first one: feedback comes in by email or webhook, and an agent builds the fix and opens a pull request. In his words, that is a "really, really great factory use case" ([76:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4601s)). On whether to buy a factory, her answer is in [the appendix](#appendix-the-debate-on-x-november-and-december): build it from code you own.

## Exercises

1. Your team wants a nightly job that sends every new crash report to an agent. What do you check before you turn it on, and what signal says the loop is ready?
2. Two skills each add a few hundred tokens to every conversation. How do you decide whether to keep them, and when do you have to decide again?
3. A startup with no users asks you to design its software factory. What do you tell them to do first?
4. Why does she call a programming language a form of agent harness, and which of the seven layers does that put it in?

## Further reading

[poteto's method: pstack and agent-facing text](../poteto-seven-layers/) covers what goes inside the high trust loop. It has the seven layers, the loops that move rules up, the task flow, and her technique list for each layer.

## Appendix: the debate on X, November and December

This appendix was the section "The software factory debate" in [poteto's method: pstack and agent-facing text](../poteto-seven-layers/) until 2026-12-14. I moved it here and changed only the links and three references that made sense only in that note (the talk, post 24, her stack).

**Source:** [her posts on "software factory", 2026-11-06 to 2026-12-08](https://x.com/poteto) | [her 2026-12-06 post](https://x.com/poteto/status/2129382835240710394)

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/poteto-software-factory/eno-reyes-factory-diagram.jpg" alt="A vendor&#x27;s picture of a factory, posted by Eno Reyes (Factory) in the 2026-11-07 thread: signals, triage, build with Droid, validate, then ship and observe. People set the rules and the autonomy levels, L1 to L4, above the pipeline." loading="lazy" decoding="async">
  <figcaption><strong>Figure 4.</strong> A vendor's picture of a factory, posted by Eno Reyes (Factory) in the <a href="https://x.com/poteto/status/2118904450106654888">2026-11-07 thread</a>: signals, triage, build with Droid, validate, then ship and observe. People set the rules and the autonomy levels, L1 to L4, above the pipeline.<span class="pb-cap-src">Image source: <a href="https://x.com/poteto/status/2118904450106654888">that thread</a>.</span></figcaption>
</figure>

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/poteto-software-factory/poteto-inverse-pyramid.png" width="689" height="441" alt="Her inverted pyramid from the same thread: codebase, static analysis, verification, prose, and human review last." loading="lazy" decoding="async">
  <figcaption><strong>Figure 5.</strong> Her inverted pyramid from the same thread: codebase, static analysis, verification, prose, and human review last.<span class="pb-cap-src">Image source: <a href="https://x.com/poteto/status/2118904450106654888">the same thread</a>.</span></figcaption>
</figure>

In November and December 2026 a debate ran on X over "software factories": systems, often sold by vendors, that turn signals into shipped code with agents. Her position, in her words:

1. **The term is empty.** An earlier post: "hot take: you don't need a software factory, and i don't love the term. it's just marketing" and "all you need is good software engineering and investing your tokens in the right places. the more deterministic the better (and token efficient)" ([2026-11-06](https://x.com/poteto/status/2118613050462728659)). A month later it is "a term that has been so semantically diffused to become a meaningless weasel word." ([2026-12-08](https://x.com/poteto/status/2130046873268334977)) Also: "it is the web 2.0 of the agentic era" ([2026-12-07](https://x.com/poteto/status/2129695258489590050)), and "so is vim a software factory?" ([2026-12-08](https://x.com/poteto/status/2130072941622677553))
2. **Talk about techniques instead.** "most of these techniques push agent judgment into determinism, leading to more predictable results, and much more token efficiency as your codebase governs itself. and it doesn't lock you into any vendor's proprietary products, since it's code you own yourself." Her list of those techniques, sorted into the seven layers, is in [the appendix of poteto's method](../poteto-seven-layers/#her-technique-list-layer-by-layer). She closes the post with: *the best "factories" are the ones you build and design yourself with your own code!* ([2026-12-08](https://x.com/poteto/status/2130046873268334977))
3. **Centralized factories carry old habits.** "centralized factories are for teams that want to bring their pre-agent bureaucracy into their agentic era". And "the floor is rising, but so is the ceiling" ([2026-12-07](https://x.com/poteto/status/2129698467220197418)). Her shortest version, 2026-12-06: "centralized software factories are planned economies" and "bet on individual excellence instead" ([2026-12-06](https://x.com/poteto/status/2129382835240710394)).
4. **Culture decides as much as tools.** "for example the idea that every engineer gets a strict $100 a month token budget, not giving them the best tools or severely restricting what those tools can do (IT jail) will only result in a failed AI transformation." And "true AI transformation imo is as much about this culture change as it is with adopting the technology" ([2026-12-08](https://x.com/poteto/status/2130176937515450725)).
5. **Receipts.** "the grok bot team (not just me) merged 11k PRs last month, and we release a new stable version of the client at least once a day." It is "not a dark factory with no humans involved, or a centralized one where the process is very structured." ([2026-11-07](https://x.com/poteto/status/2118904450106654888)) The description of her talk at AIE (the AI Engineer conference), All Code Is Slop (Except Mine), gives "11,000 pull requests in one month, with a revert rate around 0.5%." ([talk description](https://www.youtube.com/watch?v=O_zcc6Xl12g))
6. **Old tools, new time.** "fundamentally these are tools we’ve had but never had the time to explore and deploy, until now!" ([2026-11-07](https://x.com/poteto/status/2118904450106654888))

How the two pictures line up (my reading, which she did not state): the vendor diagram is a pipeline, the order in which work moves. Her [seven layers](../poteto-seven-layers/#part-2-the-stack) say where the checks inside that pipeline should live, and that most of them should be code you own rather than a product you buy. The "Validate" column in the vendor picture is her layers 2 to 6 ([mapped to the pyramid above](#why-the-bottom-of-the-pyramid-costs-the-most)).

In an interview, this debate becomes a question of its own: see [build or buy a software factory](../agent-harness-design-frame/#follow-up-build-or-buy-a-software-factory).

## Citation

Cited as:

> Chiu, Wayne. (Dec 2026). poteto on software factories: fix the loop before you automate it. wayne.is-a.dev. https://wayne.is-a.dev/blog/poteto-software-factory/

```bibtex
@article{chiu2026softwarefactory,
  title = "poteto on software factories: fix the loop before you automate it",
  author = "Chiu, Wayne",
  journal = "wayne.is-a.dev",
  year = "2026",
  month = "Dec",
  url = "https://wayne.is-a.dev/blog/poteto-software-factory/"
}
```

## References

1. Tan, Lauren and Matt Palmer. ["Software factories, the future of engineering, and mindset with Lauren Tan"](https://www.youtube.com/watch?v=7_kbBlaCQ9k). Live stream hosted by Matt Palmer, 9 Dec 2026 (US time), posted 11 Dec 2026. Also posted [on X](https://x.com/mattyp/status/2131403649116979420).
2. Tan, Lauren (poteto). Posts on X: [2026-10-10](https://x.com/poteto/status/2108697834581340358), [2026-11-06](https://x.com/poteto/status/2118613050462728659), [2026-11-07](https://x.com/poteto/status/2118904450106654888), [2026-12-06](https://x.com/poteto/status/2129382835240710394), [2026-12-07](https://x.com/poteto/status/2129695258489590050), [2026-12-07](https://x.com/poteto/status/2129698467220197418), [2026-12-08](https://x.com/poteto/status/2130046873268334977), [2026-12-08](https://x.com/poteto/status/2130072941622677553), [2026-12-08](https://x.com/poteto/status/2130176937515450725), [2026-12-10](https://x.com/poteto/status/2130810986537885779) and [2026-12-13](https://x.com/poteto/status/2131814953074192871).
3. Tan, Lauren. ["All Code Is Slop (Except Mine)"](https://www.youtube.com/watch?v=O_zcc6Xl12g). Talk at AI Engineer.
4. Graham, Paul. ["Do Things that Don't Scale"](https://paulgraham.com/ds.html). July 2013.
5. Antithesis. [Bombadil](https://github.com/antithesishq/bombadil), a property-based testing tool for web and terminal UIs.
6. [poteto's method: pstack and agent-facing text](../poteto-seven-layers/) and [Agent harness interview prep](../agent-harness-design-frame/): my notes on the seven layers and on the build or buy question.
