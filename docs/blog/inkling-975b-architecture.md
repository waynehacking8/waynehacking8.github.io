---
description: "How Inkling, a 975B open-weight model, reads up to a million tokens: five of every six attention layers look back 512 tokens and one looks at everything. What that saves, and what still has to fit in memory."
date: "2026-07-20"
updated: "2026-12-25"
language: "en"
hero: inkling
image: "https://wayne.is-a.dev/assets/blog/inkling-cover.png"
tags:
  - Architecture
  - MoE
  - Multimodal
---

# Inkling 975B: How It Reads a Million Tokens

A language model that reads a very long text has a cost problem in its attention layers. In a plain Transformer, every new token is compared with every token before it, and every layer repeats that work. At a million tokens of context, that is a million comparisons per layer for each new word.

Inkling, the first open-weight model from Thinking Machines Lab, accepts up to a million tokens and avoids most of that work.[^inkling-release] In every six attention layers, five compare the new token only with the last 512 tokens, and one still looks at the whole text. At full length, the six layers together do about one sixth of the comparisons that six full layers would do.

The saving covers attention and leaves the rest of the bill in place. Inkling has 975 billion parameters, of which 41 billion work on any one token, and all 975 billion have to sit in GPU memory. The lab asks for at least 600 GB of it, even with weights stored in 4 bits.[^inkling-card]

<figure class="pb-article-hero">
  <img src="/assets/blog/inkling-cover.png" width="1200" height="630" alt="Official launch key visual for Thinking Machines Lab Inkling" loading="lazy" decoding="async">
  <figcaption>Official launch key visual<span class="pb-cap-inline"><span class="pb-cap-dot"> · </span><a href="https://thinkingmachines.ai/news/introducing-inkling/">Source: Thinking Machines Lab</a></span></figcaption>
</figure>

## The path of a token through the model

Text, images and audio all enter Inkling as a sequence of tokens, and the same 66 layers process them together. Each layer has two halves. The attention half lets a token collect information from earlier tokens. The second half then transforms each token by itself, and in all but the first two layers of Inkling it is a mixture of experts: a large set of small networks, of which only a few run for each token.

The two halves drive different costs. Attention grows with the length of the text, so it decides what a long conversation costs. The experts hold most of the parameters, so they decide how much memory the model needs before the first token arrives. Inkling changes both halves, and its larger departure from common practice is in attention.

## Three ways to make long contexts cheaper

Other open models face the same cost, and three ways to reduce it are common.

1. **Store less per token.** A model keeps two vectors, a key and a value, for every past token, and this store is the KV cache. DeepSeek-V2 compresses it into a smaller latent vector, which its authors say cuts the cache by [93.3%](https://arxiv.org/abs/2405.04434). Each layer still looks at every token.
2. **Look at selected tokens.** [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) uses sparse attention, in which a layer computes attention for only part of the past tokens.
3. **Look at everything less often.** Most layers see a short window of recent tokens, and a few layers see the whole text. [Gemma 3](https://arxiv.org/abs/2503.19786) has one global layer for every five local ones, with a local window of 1,024 tokens.

Inkling takes the third way with the same ratio as Gemma 3 and half its window. Its [configuration file](https://huggingface.co/thinkingmachines/Inkling/blob/main/config.json) lists 55 local layers with a window of 512 tokens and 11 global ones.

## What five local layers save

Take the newest token of a text that is 5,120 tokens long, ten times the window. A global layer compares it with all 5,120 tokens, while a local layer stops after 512. Five local layers and one global layer therefore make 7,680 comparisons, where six global layers would make 30,720. That is 25%.

The share falls as the text grows, because only the global layer has more to do.

| Length of the text | Share for the newest token | Share summed over all tokens |
| --- | --- | --- |
| 5,120 tokens (10 windows) | 25.0% | 32.5% |
| 51,200 tokens (100 windows) | 17.5% | 18.3% |
| 1,048,576 tokens (the maximum) | 16.7% | 16.7% |

The last column is higher because the first tokens of a text have little behind them. For them, a window saves nothing. Both columns approach one sixth and never go below it, since one layer in six still looks at everything.

These are counts of comparisons, which I calculated from the layer layout. They do not predict the speed of the whole model, because the experts, the communication between GPUs and the memory traffic are not in them. The lab has published no experiment that isolates the 5:1 layout, so its effect on speed or quality cannot be read from the release.

The layout also shrinks the KV cache, because a local layer never needs keys and values older than its window. From the configuration, I calculate about 47 GB for one text of a million tokens, stored in 16-bit numbers. If all 66 layers were global with the same settings, it would be about 283 GB.

## How an old fact still reaches the newest token

A window of 512 tokens sounds as if the model forgets everything older. Information can travel further than that, because each local layer builds on the output of the one below. Five local layers in a row can pass a fact along over 2,560 tokens.

Beyond that distance, the global layer has to fetch it. It is the only one of the six that can reach a sentence from the start of a long document in one step. The local layers then work with what it brought back.

## Position as a distance

Attention by itself does not know the order of the tokens, so a model has to add it. Most current open models use rotary embeddings (RoPE), which rotate the vectors of a token by an angle that depends on its position. In Inkling, each token instead works out a bonus or a penalty for every distance, and this is added when it is compared with the token at that distance. The lab reports that this [performs better than RoPE and extrapolates better](https://thinkingmachines.ai/news/introducing-inkling/) to longer sequences.

These values cover a limited range. They stop at a distance of 1,024 tokens, and beyond it a global layer [gets no position signal from them](https://www.lmsys.org/blog/2026-07-15-inkling-day0-support). A local layer never looks that far, so its whole window is covered. I read this as a sign that the exact distance matters mostly between neighbors, but the lab does not give its reason.

Neighbors also get a path of their own. Inkling runs a short convolution, a small filter over the current token and the three before it, at two places in each layer. One is on the keys and values inside attention. The other is at the end of the attention half and of the experts half, before the result is added back to the token.

## Six experts out of 256

The second half of a layer largely follows [DeepSeek-V3](https://arxiv.org/abs/2412.19437). A small router scores 256 experts for each token and picks six. Two more experts are shared, which means they run for every token.

Inkling differs in how it weighs the two groups. The usual design adds the shared experts on top at full strength, whatever the router says. Inkling scores them together with the six chosen experts and shares out one total weight among all eight. When a routed expert is a very good match, the shared ones therefore count for less. The [article by the SGLang team and the lab](https://www.lmsys.org/blog/2026-07-15-inkling-day0-support) calls this a shared-expert sink.

## All 975 billion parameters stay in memory

Running eight experts per token keeps the arithmetic small, at 41 billion active parameters, or 4.2% of the total. The next token may need other experts, however, so all of them have to be loaded.

| Weights stored as | Size of the weights | Memory the lab asks for |
| --- | --- | --- |
| 16-bit (BF16) | 1,905 GB | at least 2,000 GB |
| 4-bit (NVFP4) | 592 GB | at least 600 GB |

The sizes are those of the published files, in [16 bits](https://huggingface.co/thinkingmachines/Inkling/blob/main/model.safetensors.index.json) and in [4 bits](https://huggingface.co/thinkingmachines/Inkling-NVFP4/blob/main/model.safetensors.index.json), and the requirements come from the [model card](https://thinkingmachines.ai/model-card/inkling/). At half a byte each, 975 billion parameters would need only 487.5 GB. The 4-bit file is larger because it also holds the scales of the number format and keeps some layers in 16 bits.

Of the 600 GB that the lab asks for, the 4-bit weights leave only 8 GB free. The KV cache of one full-length text takes 47 GB, so whoever wants to use the full million tokens needs more memory than that minimum.

## Training and input

Inkling was pretrained on 45 trillion tokens of text, images, audio and video. The large weight matrices were trained with Muon and the remaining parameters with Adam, two rules for turning gradients into weight updates. Training also pulls the weights slightly towards zero at each step, which is called weight decay. The lab tied its strength to the square of the learning rate, which it says kept the size of the weights stable over training runs of different lengths.

Many multimodal models put a separate, pretrained network in front for images or sound. Inkling has only light preprocessing there. An image is cut into patches of 40 by 40 pixels that pass through four small layers, and audio enters as a spectrogram in discrete steps. The main model learns the rest.

After pretraining, the first round of fine-tuning used synthetic data from other open-weight models, Kimi K2.5 among them. The lab says this took a small fraction of the compute and that most of it went into reinforcement learning.

## How far the published scores go

The lab states that Inkling is [not the strongest overall model available](https://thinkingmachines.ai/news/introducing-inkling/), open or closed. It presents the model as a base for customization, with several kinds of input and an adjustable reasoning effort.

Its comparison tables mix sources. Scores of other models are self-reported where those exist and come from the lab's own test setup where they do not. Small differences between two models in those tables can therefore come from the setup.

## Exercises

1. A text is 51,200 tokens long and the window is 512. How many comparisons do one global and five local layers make for the newest token, and what share is that of six global layers?
2. What share of the 975 billion parameters is active for one token? How many of the experts in a layer take part?
3. How much memory do the weights need at 8 bits each? How much would the 41 billion active parameters need at 16 bits? Which of the two decides how many GPUs you need?
4. Suppose Inkling had one global layer in twelve. Which share would the newest token approach in a very long text, and what would become harder for the model?

??? success "Answers"
    1. The global layer makes 51,200 comparisons and the five local layers make 2,560, which is 53,760 together. Six global layers make 307,200, so the share is 17.5%.
    2. 41 of 975 billion is about 4.2%. Six routed experts and two shared ones take part, which is 8 of 258.
    3. About 975 GB for all weights at 8 bits, and about 82 GB for the active ones at 16 bits. The 975 GB decide, because any expert may be needed for the next token.
    4. It would approach one twelfth, about 8.3%. A distant fact would then have half as many layers that can fetch it in one step.

## Citation

> Chiu, Wayne. (Jul 2026, updated Dec 2026). Inkling 975B: How It Reads a Million Tokens. wayne.is-a.dev. https://wayne.is-a.dev/blog/inkling-975b-architecture/

## References

[^inkling-release]: [Thinking Machines Lab, “Introducing Inkling”](https://thinkingmachines.ai/news/introducing-inkling/), July 2026. The source for the architecture, the training and the statements about the benchmarks.
[^inkling-card]: [Inkling Model Card](https://thinkingmachines.ai/model-card/inkling/). The source for the layer count, the parameters and the memory requirements.
