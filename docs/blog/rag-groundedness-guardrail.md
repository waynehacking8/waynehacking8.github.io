---
description: "Why a 0% RAG hallucination result failed on adversarial near-misses and results from nine gates."
date: "2026-05-31"
updated: "2026-07-21"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/rag-architecture.svg"
tags:
  - RAG
  - Evaluation
  - Grounding
  - LLM
---

# The 0% RAG result failed the harder test

*2026-05-31 · updated 2026-07-21 · RAG / evaluation / grounding*

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/rag-architecture.svg" alt="Microsoft single-tenant RAG reference architecture" loading="eager" decoding="async">
  <figcaption><strong>Figure 1.</strong> Single-tenant RAG (retrieval-augmented generation) architecture. The orchestrator joins the application, the databases and vector stores that hold the corpus, and the foundation models that write the answer. The post tests the guard around that generation step.<span class="pb-cap-src">Source: <a href="https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/secure-multitenant-rag">Microsoft Learn</a>.</span></figcaption>
</figure>

My first evaluation made a tidy claim: a guarded prompt cut hallucination from **4/10 to 0/10** on unanswerable questions. The run was real, reproducible, and almost useless as a headline. Ten questions were too few, and “out of corpus” was the easy failure mode: the model had no relevant passage tempting it toward a plausible answer ([NIM Agent Blueprint](https://github.com/waynehacking8/nim-agent-blueprint)).

The scaled rerun used 100 answerable and 100 adversarially unanswerable questions from SQuAD 2.0, a reading-comprehension set that includes unanswerable questions. Each near-miss question retrieves an on-topic passage that does *not* contain the answer. Here the guarded generator hallucinated on **48/100** questions. Without the guard it failed on **78/100** ([SQuAD 2.0 report](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/report_squad.md)). The 0% result did not generalize. That reversal is the useful result.

This post covers why the headline failed, how to define the failure before reporting a rate, and which gates (answer checks) catch the errors that remain.

## The two evaluations were testing different problems

| Evaluation| Unanswerable set| Guarded| Unguarded| What it measures|
| --- | ---: | ---: | ---: | --- |
| Initial harness| 10 out-of-corpus questions| 0/10 | 4/10 | Can the model abstain when evidence is plainly absent?|
| Scaled rerun| 100 adversarial near-misses| 48/100 | 78/100 | Can it resist a relevant-looking passage that lacks the answer?|

The first result still describes those ten examples. It just cannot support “this guardrail solves hallucination.” The harder set changes both the point estimate and the mechanism. The context is no longer empty or irrelevant, so “answer only from context” can steer the model toward a wrong span instead of toward abstention.

## Define the failure before reporting the percentage

For the unanswerable slice, let $h_i=1$ when answer $i$ contains a claim unsupported by the retrieved passage. The reported hallucination rate is

$$
\widehat{H}_{\text{unanswerable}} =
\frac{1}{N_{\text{unanswerable}}}
\sum_{i=1}^{N_{\text{unanswerable}}} h_i.
\tag{1}
$$

That denominator must travel with the percentage. A zero from $N=10$ and a zero from $N=1{,}000$ are not the same amount of evidence. The scaled report therefore includes Wilson 95% confidence intervals, which stay sensible for rates near 0%. It also runs paired exact McNemar tests, which compare two gates scored on the same answers ([SQuAD 2.0 report](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/report_squad.md)).

Retrieval recall and hallucination rate also stay separate. An answer may retrieve the gold passage and still invent a claim. An unanswerable question may retrieve the intended near-miss perfectly and *still* require abstention.

## Same-model validation shares the generator’s blind spots

The original `validate()` step asked the same 8B model family to judge (grade as supported or not) its own unguarded answers. It caught only one of four hallucinations in the small run. At scale, the plain self-judge reached **27% recall**. Switching to an independent 8B model family raised recall to **41%**, but 53 of 96 hallucinations escaped both judges ([judge-variant report](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/report_judge_variants.md)).

| Gate on the same 200 answers| Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Same-family judge| 79% | 27% | 0.40 |
| Cross-family judge| 74% | 41% | 0.52 |
| Same-family judge + chain of thought| 81% | 40% | 0.53 |
| Cross-family judge + chain of thought| 62% | 49% | 0.55 |
| MiniCheck-FT5 770M | 66% | 36% | 0.47 |
| Cross-family judge **OR** MiniCheck| 63% | 55% | 0.59 |

The smallest model in that table gives the most interesting signal. MiniCheck is a 770M grounded NLI (natural language inference, whether evidence supports a claim) verifier. It compares the answer against evidence instead of deciding from its parametric memory, the knowledge stored in model weights. It recovered 12 of the 53 errors missed by both 8B judges, more blind spots than any generative-judge variant ([MiniCheck](https://arxiv.org/abs/2404.10774), [judge-variant report](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/report_judge_variants.md)).

This is why “use a bigger judge” is not the default answer. A separate 70B experiment found no meaningful recall advantage over the cross-family 8B judge on its paired set. The grounded verifier continued to catch errors the large parametric judge missed ([NIM Agent Blueprint](https://github.com/waynehacking8/nim-agent-blueprint)).

## Better retrieval did not make abstention safer

Adding a cross-encoder reranker (a model that rescores retrieved passages) improved retrieval recall@3 (the right passage is in the top three) from **85% to 96%**. Substring answer accuracy rose from **70% to 81%**. Hallucination did not improve: guarded answers moved from 48% to 52%, and unguarded answers from 78% to 86%. Neither change was statistically significant ([reranker ablation](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/report_rerank.md)).

That result is easy to misread. The reranker worked: it surfaced more relevant passages. On an adversarially unanswerable question, however, a more relevant *answerless* passage gives the generator a better near-miss. Retrieval quality and abstention safety are different axes.

## What I would deploy from these results

The measured gate with the best coverage is the union of two different failure detectors: block when either the cross-family judge or MiniCheck flags the answer. It reaches 55% recall on the common Phase-5 run, with 63% precision. That is not a solved system. 29 of 96 hallucinations still escaped every tested gate.

So the production contract is explicit:

1. **Generate with an abstention instruction**, because it still cuts the hard-set failure rate by 30 points.
2. **Verify against evidence**, in addition to any generative judge.
3. **Log the rejected and escaped cases** with retrieved spans so the next evaluation set is built from real failures.
4. **Report precision and recall** beside the residual hallucination rate. An aggressive gate can look safe by blocking correct answers.
5. **Keep a deterministic adversarial set** and rerun paired comparisons whenever the model, retriever, prompt, or judge changes.

The adversarial set changed the claim: the prompt guard reduced hallucination but did not eliminate it. Future evaluations should include relevant-looking passages that still lack the answer.

→ Reproduce the runs, inspect row-level verdicts, and read the statistical caveats:
[github.com/waynehacking8/nim-agent-blueprint](https://github.com/waynehacking8/nim-agent-blueprint)

## Exercises

1. A guarded prompt scores 0/10 hallucinations on ten out-of-corpus questions. What does that result support, and what does it not?
2. A report says the hallucination rate is 0%. Which numbers must travel with it?
3. A cross-encoder reranker lifts recall@3 from 85% to 96%. Should you expect fewer hallucinations on adversarial near-misses?
4. Gate A has higher precision and lower recall than gate B. Why report both?
5. Why can a 770M grounded verifier catch errors that two 8B generative judges missed?

??? success "Answers"
    1. It still describes those ten examples, where the model can abstain because the evidence is plainly absent. It cannot support "this guardrail solves hallucination".
    2. The denominator. A zero from N=10 and a zero from N=1,000 are not the same amount of evidence. The scaled report adds Wilson 95% confidence intervals and paired exact McNemar tests.
    3. No. In the reranker ablation, hallucination did not improve (guarded 48% to 52%, unguarded 78% to 86%, neither change significant). A more relevant answerless passage gives the generator a better near-miss.
    4. An aggressive gate can look safe by blocking correct answers. Precision shows that cost and recall shows what escapes.
    5. It compares the answer against the evidence. The judges decide from their parametric memory.

## References

1. [NIM Agent Blueprint](https://github.com/waynehacking8/nim-agent-blueprint), GitHub repository. The agent graph, datasets, committed row-level verdicts, reports, and reproduction commands.
2. [SQuAD 2.0 evaluation report](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/report_squad.md). The N=200 design, Wilson intervals, and paired comparisons.
3. [Judge-variant report](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/report_judge_variants.md). Same-family, cross-family, chain-of-thought, MiniCheck, and union gates on shared answers.
4. [Reranker ablation](https://github.com/waynehacking8/nim-agent-blueprint/blob/main/eval/report_rerank.md). Paired retrieval, accuracy, and hallucination results.
5. Tang, Laban and Durrett. [MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents](https://arxiv.org/abs/2404.10774). The grounded verifier used in the evaluation.
6. Microsoft Learn. [Design a Secure Multitenant RAG Inferencing Solution](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/secure-multitenant-rag). Source of Figure 1.
