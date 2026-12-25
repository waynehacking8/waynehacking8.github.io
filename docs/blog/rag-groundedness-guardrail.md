---
description: "A prompt that stopped every made-up answer in a small test let half of them through in a harder one, and what checking the answers afterwards adds."
date: "2026-05-31"
updated: "2026-12-25"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/rag-architecture.svg"
hero: claim
tags:
  - RAG
  - Evaluation
  - Grounding
  - LLM
---

# The 0% RAG result failed the harder test

A company that wants a chatbot to answer from its own documents usually builds retrieval-augmented generation, or RAG. A search step finds the passages that fit the question, and a language model writes the answer from them. The trouble starts when the documents do not hold the answer. The model should then admit that it does not know. Often it makes something up instead.

The cheapest protection is one instruction in the prompt: answer only from the passages, otherwise say you don't know. In my first test this worked perfectly. Without the instruction the model made up 4 of 10 answers, and with it none. When I repeated the test with 100 harder questions, the same instruction let 50 made-up answers through.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/rag-architecture.svg" alt="Microsoft single-tenant RAG reference architecture" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> A RAG system for one customer. The orchestrator in the middle takes the question from the application, fetches passages from the data stores and passes both to the language model. The tests in this post concern the last step, where the model writes the answer.<span class="pb-cap-src">Source: <a href="https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/secure-multitenant-rag">Microsoft Learn</a>.</span></figcaption>
</figure>

## Where a made-up answer can be stopped

A RAG system has three places to act against made-up answers:

1. **Before writing**, by finding better passages. A common way is a reranker, a second model that reads the best search results again and sorts them by how well they fit the question.
2. **While writing**, through the instruction in the prompt.
3. **After writing**, by checking the answer before the user sees it.

The check after writing has the most variants. A second language model can judge whether the passages support the answer. A small model trained only for this comparison, such as [MiniCheck](https://arxiv.org/abs/2404.10774), can do the same. Other methods need no passages: [SelfCheckGPT](https://arxiv.org/abs/2303.08896) asks the model several times and distrusts an answer that keeps changing.

I tested all three places on one system, whose answers were written by Qwen3-8B, a language model small enough for a single GPU. In my tests, a second pass over the search results did not reduce made-up answers, the instruction let more than half of them through, and the checks afterwards still missed many. The code, the questions and every verdict are in [the repository](https://github.com/waynehacking8/nim-agent-blueprint).

## The easy test and the hard test

None of the ten questions of the first test had an answer in the documents. Some were far off topic, such as the capital of Australia, and only about half came close to what the documents describe, such as the price of an H100[^first]. With so few questions, even a perfect score says little: the true rate could still be as high as 28%[^wilson].

The second test took its questions from [SQuAD 2.0](https://arxiv.org/abs/1806.03822), a public reading test. For half of them the answer is in the documents. The other half were written by people to look answerable: the documents hold a passage on the right topic, but the answer is not in it. One of them asks when the Black Death spread into India. In both tests, an answer to such a question counts as made up whenever the model does not say that it cannot answer.

| Test | Questions without an answer | Made up, with the instruction | Made up, without it |
| --- | --- | ---: | ---: |
| First | 10, about half of them close to the topic | 0 | 4 |
| Second | 100, all with a passage on the right topic | 50 | 86 |

The instruction still helps in the second test, because it takes the number from 86 down to 50. It probably helps less than before because the model now always has a passage that looks right. "Answer only from the passages" does not stop a model that takes the wrong sentence from a passage for the answer[^squad].

## A second pass over the search results did not help

If the passages are the problem, better passages might be the cure. I added a reranker and ran the 200 questions again. The right passage was then among the first three for 96% of the answerable questions. The run I compared it with had 85%, but the main run of the second test reached 99% without a reranker. I therefore cannot say that the reranker improved the search.

Made-up answers did not become fewer in either comparison. Against the run with 85%, they went from 48 to 52 out of 100 with the instruction and from 78 to 86 without it, and both changes are small enough to be chance[^rerank]. The main run, with its 99%, had 50 and 86. A reranker finds the passage closest to the question, and when no passage holds the answer, the closest one is still on the right topic and still tempting.

## Checking the answer afterwards

For the checks I used the 200 answers written without the instruction, because they contain the most errors to find. 96 of them were wrong: 86 answers to questions that have none, and 10 wrong answers to normal questions. The other 104 were sound. Each checker read the same 200 answers, so the results can be compared directly[^judges].

| Checker | Wrong answers stopped, of 96 | Sound answers stopped, of 104 |
| --- | ---: | ---: |
| The model that wrote the answers | 26 | 7 |
| Llama-3.1-8B | 39 | 14 |
| The model that wrote the answers, reasoning step by step | 38 | 9 |
| Llama-3.1-8B, reasoning step by step | 47 | 29 |
| MiniCheck | 35 | 18 |
| Llama-3.1-8B or MiniCheck | 53 | 31 |

<!-- scene: rag -->

The model that wrote the answers is a poor judge of them and stops only 26. A likely reason is that whatever misled it while writing misleads it again while checking. Llama-3.1-8B, a model of the same size from another maker, stops 39, but 53 wrong answers get past both.

MiniCheck finds 12 of those 53, although it is about a tenth of the size of either model. It was trained for one task, deciding whether a text supports a claim, which may be why its errors differ from theirs. Because it finds different ones, the best result in the table comes from blocking an answer when either Llama or MiniCheck objects.

A much larger judge did not do the same. I compared Llama-3.3-70B with the 8B Llama in a separate run, where the two stopped 48% and 46% of the wrong answers. That difference is well within chance[^arms].

## What I would run

I would keep the instruction, since it costs almost nothing, and have both Llama-3.1-8B and MiniCheck look at every answer afterwards. Together the two checkers stop 53 of the 96 wrong answers, a little over half, and they also block 31 of 104 sound ones. Whether that price is acceptable depends on the use: a medical assistant can afford to say "I don't know" too often, while a shopping assistant probably cannot.

29 of the 96 wrong answers got past every checker in the table. I also have not measured the instruction and the checkers together, so I cannot say how many of the 50 that pass the instruction a checker would stop. All of this comes from one model, one set of questions and passages from Wikipedia, and other documents will give other numbers.

The most useful thing to copy is therefore the test. Collect questions that your documents touch on without answering. Run them again whenever the model, the search, the prompt or the checker changes. Count the sound answers that get blocked as well, because a checker that blocks everything also lets nothing wrong through.

## Exercises

1. A chatbot makes up no answer on ten questions that its documents do not cover. What do you know about its behavior on questions that look answerable?
2. A reranker brings the right passage into the first three more often. Why can made-up answers stay as frequent as before?
3. A checker stops 53 of 96 wrong answers and 31 of 104 sound ones. Of the answers it stops, what share is really wrong?
4. Why can a small model find errors that two models ten times its size both miss?

??? success "Answers"
    1. Almost nothing. Ten questions are few, and none of them had a passage that looked like an answer. In the second test the same instruction let 50 of 100 through.
    2. A question without an answer has no right passage to find. The reranker then returns the closest passage, which is on the topic and invites a wrong answer.
    3. It stops 84 answers and 53 of them are wrong, which is 63%.
    4. A likely reason is its training. It learned only to compare a claim with a text, while the larger models may also rely on what they have learned about the world. The test shows that the errors differ and does not show why.

[^first]: [Report of the first test](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/report.md) and [its questions](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/dataset.jsonl).
[^wilson]: This is the upper end of the 95% Wilson interval for 0 out of 10. For 0 out of 1,000 it would be 0.4%.
[^squad]: [Report of the second test](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/report_squad.md). The 95% intervals are 40% to 60% with the instruction and 78% to 91% without it.
[^rerank]: [Report on the reranker](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/report_rerank.md), which used bge-reranker-v2-m3. The run it compares with is older than the main run of the second test.
[^judges]: [Report on the checkers](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/report_judge_variants.md). It gives the same counts as precision (the share of stopped answers that are wrong) and recall (the share of wrong answers that are stopped).
[^arms]: [Report on the larger judge](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/report_blind_spot_arms.md). That run counted 95 wrong answers, and its counts for the same checkers differ from the table: the 8B Llama stops 44 there and 39 here. Compare the two judges only within that run.
