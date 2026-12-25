---
description: "Most layers of Kimi K3 keep a memory of fixed size, where a plain transformer looks back at every token. What that changes in the model, and what it costs to serve."
date: "2026-07-20"
updated: "2026-12-25"
language: "en"
hero: kimi
image: "https://wayne.is-a.dev/assets/blog/kimi-k3-cover.webp"
tags:
  - Architecture
  - Linear Attention
  - MoE
---

# How Kimi K3 reads a million tokens

A language model reads and writes text in tokens, which are words or pieces of words. When it answers a question about a long document, it normally looks back at every earlier token for each new one it writes. The longer the text, the more there is to store and to read.

Kimi K3, an open model from Moonshot AI with 2.8 trillion parameters, takes another way. A model is a stack of layers that the text passes through, and three out of four layers in K3 never look back. They carry a memory of fixed size, update it with each token, and leave exact recall to the remaining layers. This keeps long texts affordable, but it moves a problem to the server, because the work done for one request is harder to reuse for the next.

<figure class="pb-article-hero">
  <img src="/assets/blog/kimi-k3-cover.webp" alt="Official Moonshot AI key visual for Kimi K3" loading="lazy" decoding="async">
  <figcaption>Official platform key visual<span class="pb-cap-inline"><span class="pb-cap-dot"> · </span><a href="https://www.kimi.com/blog/kimi-k3">Source: Moonshot AI</a></span></figcaption>
</figure>

## The whole model

Every token enters as a vector, a long list of numbers, and a small vision network turns images into vectors of the same kind. These vectors pass through a stack of 93 layers, and the next token comes out at the top. Each layer does two things:

1. **Attention** lets a token use what came before it.
2. **A feed-forward network** then works on each token alone. In all layers but the first, K3 uses a mixture of experts here: many small networks, of which a router picks a few for each token.

The [technical report](https://arxiv.org/pdf/2607.24653#page=3) changes this stack in three places, and each change answers a question that every large model has to answer:

| Question | Usual answer | K3 |
|---|---|---|
| How does a token use earlier tokens? | It looks at all of them, in every layer | Three layers out of four read a fixed-size memory, the fourth looks at all tokens |
| How does a layer use earlier layers? | It gets the sum of everything before it | It chooses which earlier layers to read |
| How does the model grow without more work per token? | More experts, a few of them active | 896 experts, 16 active, each working on a vector of half the length |

The report calls them Kimi Delta Attention (KDA), Attention Residuals and Stable LatentMoE. The first one matters most for long texts and for the server, so it gets the most room here.

## What others do about long context

With full attention, the model stores two vectors for every earlier token. The key says what the token can be found by, and the value says what it contributes. A new token sends out a query, compares it with all the keys, and takes most from the values whose keys fit best. The stored keys and values are the KV cache. All of it is read again for each new token, so both the space and the work grow with the text. Labs answer this in four ways:

| Approach | What a token can still see | Example |
|---|---|---|
| Keep full attention and store less per token | Everything | [DeepSeek-V2](https://arxiv.org/abs/2405.04434) |
| Look at a window of recent tokens in most layers | Recent tokens, and everything in a few layers | [Gemma 3](https://arxiv.org/abs/2503.19786), [Inkling](inkling-975b-architecture.md) |
| Pick the tokens worth reading | The tokens that a quick first comparison rates highest | [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) |
| Fold the past into a memory of fixed size in most layers | A summary, and everything in a few layers | [Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct), [Nemotron 3](https://arxiv.org/abs/2512.20856), Kimi K3 |

K3 belongs in the last row, and its few full layers also use the first. Its successor [K3.1 Pro](https://vllm.ai/blog/2026-11-04-kimi-k31-pro) adds the third, so that even those layers read only selected tokens.

Whether the last row is worth it is still open. The company MiniMax built [MiniMax-01](https://arxiv.org/abs/2501.08313) and [MiniMax-M1](https://arxiv.org/abs/2506.13585) this way, and then [went back to full attention](https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model) for M2. Its engineers write that at a larger scale such a mix had shown "clear deficits in complex, multi-hop reasoning tasks", which are questions that need several facts combined. They found a repair, but could not tell whether it would hold at a still larger scale.

## A memory of fixed size

A KDA layer has 96 heads, which are independent copies of the same mechanism, and each keeps one table of numbers. The table has 128 rows, called channels, of 128 numbers each, and it never grows. When a new token arrives, the layer [does four things](https://arxiv.org/pdf/2607.24653#page=4):

1. It fades each channel by its own amount, so one can forget within a few tokens while another holds on for thousands.
2. It looks up what the table already holds under this token's key.
3. It compares that with the token's value and writes the difference, with a strength that the token itself sets. An old entry for the same key is therefore corrected and does not pile up.
4. It reads the table with the token's query, and the result is what the layer passes on.

The third step is the "delta" in the name. [Gated DeltaNet](https://arxiv.org/abs/2412.06464) joined it with the fading of the first step. There, all channels of a head forget at the same rate. Moonshot gave each channel its own rate in [Kimi Linear](https://arxiv.org/abs/2510.26692), the smaller model that came before K3.

A token therefore costs these layers the same at position 100 and at position 1,000,000. The price is that a table of fixed size cannot hold everything, and a detail that no channel kept is gone.

### What K3 changed: a limit on forgetting

Each state of the table depends on the one before it, and a GPU is slow at work that must happen in order. KDA therefore cuts the text into short chunks. Inside a chunk it works in parallel, and only from one chunk to the next does it go in order.

Inside a chunk, an older token has faded more than a newer one. To handle all of them in one multiplication, the parallel part first [divides each key by what is left](https://arxiv.org/pdf/2607.24653#page=4) at its position. The fading is multiplied back in on the side of the query. If a channel has forgotten almost everything, that is a division by almost zero, and the result is too large for the number format. Kimi Linear avoided this with a separate, slower calculation for part of each chunk. K3 [limits the fading](https://arxiv.org/pdf/2607.24653#page=5) instead: in one step, every channel keeps at least about 0.7% of its value. The multiplication works on pieces of 16 tokens, and over 16 tokens at least e<sup>-80</sup>, about 10<sup>-35</sup>, is left. Dividing by that still fits into a common 16-bit format (bfloat16). Everything runs as ordinary matrix multiplication, which is what GPUs do best.

### Every fourth layer looks at everything

Because the memory can lose details, one layer of full attention follows every three KDA layers, and one more stands [at the very end](https://arxiv.org/pdf/2607.24653#page=4). That makes 69 KDA layers and 24 full ones. The full layers use the space-saving form from DeepSeek-V2, which stores one short vector for each token in place of all its keys and values.

Most models tell their attention layers where each token stands in the text. K3's full layers [are not told](https://arxiv.org/pdf/2607.24653#page=5), because the KDA layers between them already carry the order.

## Choosing which earlier layers to read

In a usual stack each layer adds its result to a running sum, and the next layer sees only that sum, so an early result is slowly buried. With [Attention Residuals](https://arxiv.org/abs/2603.15031), a layer gives a weight to each earlier result and reads the mixture. It is the idea of attention again, applied to layers in place of tokens.

Keeping the results of all 93 layers would take too much memory, so K3 [puts them in groups of twelve](https://arxiv.org/pdf/2607.24653#page=6) and keeps one sum for each group. A layer then chooses among the input, the finished groups and the running sum of its own group, which is at most nine things.

DeepSeek works on the same problem from another side. Its [mHC](https://arxiv.org/abs/2512.24880) keeps several running sums in place of one. Layers may mix them, but only in a way that keeps the signal from growing out of control in a deep stack.

## 16 of 896 experts

A mixture of experts lets a model know more without more work per token, because only a few experts run each time. K3 has 896 of them in a layer and uses 16 for each token, beside 2 shared ones that every token passes through. Its predecessor K2 [had 384 and used 8](https://arxiv.org/pdf/2607.24653#page=11).

The experts are spread over many GPUs, so using more of them for each token normally means sending more data between GPUs. Normally each of them would receive all 7,168 numbers of the token's vector. K3 halves the vector before the experts and widens it again afterwards. This is LatentMoE, which the two larger Nemotron 3 models [use too](https://arxiv.org/abs/2512.20856).

At this size two things [went wrong in training](https://arxiv.org/pdf/2607.24653#page=6), and "Stable" in the name stands for the repairs:

1. **Values exploded** inside the experts. K3 now brings the result to a normal size before widening it, and uses a function inside the experts whose output cannot exceed a limit.
2. **Some experts got too many tokens** while others got almost none. K3 looks at the router's scores for a whole group of texts and sets a bonus for each expert from them, so that each gets its fair share.

## What "2.5 times more efficient" means

Moonshot reports about 2.5 times better scaling efficiency than K2, and the number is easy to misread. The [curve behind it](https://arxiv.org/pdf/2607.24653#page=11) compares how much training compute each model needs to predict unseen text equally well, and K3 needs about 2.5 times less.

That gain comes from the architecture, the data and the training recipe together, and the report does not split it. It also says nothing about how fast the finished model answers.

## What it asks of a server

### Memory for the weights

The files on Hugging Face take [1.56 TB](https://huggingface.co/api/models/moonshotai/Kimi-K3). Nearly all of that is the routed experts, which hold 2.72 of the 2.78 trillion parameters. They are rounded to 4 bits, plus a small shared scale for every 32 of them, while the rest stays in 16 bits. K3 [went through its later training with this rounding](https://arxiv.org/pdf/2607.24653#page=14), so the 4-bit files are the intended model and not a compression made afterwards.

So the first question is how many GPUs hold the files. The recipe of [vLLM](https://recipes.vllm.ai/moonshotai/Kimi-K3), a widely used open program for running such models, starts with eight B300 GPUs, which together have about 2.1 TB of memory. That is enough to hold the model. Moonshot itself recommends [64 or more accelerators](https://www.kimi.com/blog/kimi-k3).

### A memory that cannot be cut

A new request often starts with text the server has already seen, such as a system prompt or the chat so far. With full attention the server keeps the KV cache of that text and reads it again, up to the point where the new request differs.

The fixed-size memory does not allow this. It is overwritten with every token, so its state in the middle of a text is lost unless the server [saved a copy](https://vllm.ai/blog/2026-07-27-k3) at exactly that point. And a copy is large. I worked out the sizes from the [published configuration](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) for vLLM 0.35. It keeps the KDA memory in 32-bit numbers by default, and its recipe keeps the KV cache in 8 bits:

| Kept for one conversation | Size |
|---|---|
| Full attention, 24 layers | 13.8 KB for every token |
| KDA, 69 layers | about 450 MB, once |

Those sizes are for the whole model. On the recipe's eight GPUs, every GPU [holds the full KV cache but only an eighth of the KDA memory](https://vllm.ai/blog/2026-09-13-kimi-k3-performance-optimization). For each GPU, one copy therefore takes as much space as the KV cache of about 4,000 tokens. A server that saved a copy every 4,000 tokens would need about twice the space for its cache.

vLLM therefore saves few copies. The cache is managed in blocks of tokens. It always keeps a copy at the last block boundary before the end of a prompt, because the next turn of a chat continues from there. When two prompts share a beginning and then differ, it notices this while it runs the second one. It then saves a copy at the end of the last block that both share. Version 0.35 also has an option to save copies at a fixed distance. It works only partly for models of this kind, and the main branch [no longer allows it](https://github.com/vllm-project/vllm/pull/72081) for them.

I think this is the main thing to know before you serve K3. With full attention, reuse comes almost for free, while here it depends on where your prompts end. Three habits follow:

1. Put what all users share at the start, and keep it identical to the byte.
2. Add to a conversation at its end. An edit in the middle loses everything after the last copy before it.
3. Measure with your own traffic how much of the cache is reused. Published speeds may not show it: in September, vLLM [turned this reuse off](https://vllm.ai/blog/2026-09-13-kimi-k3-performance-optimization) for its K3 speed comparison, because the older of the two versions it compared had a fault there.

The same holds for a store that keeps cache for days, like the one in [the 3FS post](deepseek-3fs.md). A stored piece of KV cache can start a K3 request only if a KDA copy was saved at its end.

## Which sources to trust for what

The sizes and the design come from the report and the configuration file, so anyone can check them. Most of the scores are Moonshot's own tests, and some come from outside evaluators such as Artificial Analysis. The report itself says that K3 [trails the strongest closed models](https://arxiv.org/pdf/2607.24653#page=2) overall.

I found no independent study of how much the fixed-size memory loses in long texts. Given what MiniMax saw, that is the test I would want before trusting K3 with a question that needs several exact details from far back.

## Exercises

1. How many of K3's layers can still find one exact word from 500,000 tokens ago, and why does the model need the others?
2. A server saves a KDA copy at the last block boundary before the end of each prompt, and another where it sees two prompts part. Three users send the same 20,000-token manual, each followed by a different question. What can the second and the third request reuse?
3. The routed experts hold 2.72 trillion parameters at 4 bits, plus one 8-bit scale for every 32 of them. The other 57 billion take 16 bits. How large are the files?
4. Someone writes: "K3 is 2.5 times more efficient, so it answers 2.5 times faster." What is wrong?

??? success "Answers"

    1. The 24 full attention layers store every token, so they can look it up. The 69 KDA layers may have lost it. They are there because their cost and memory do not grow with the text.
    2. It depends on the length of the first question. If the question is short, the last block boundary still lies inside the manual, so both later requests reuse nearly all of it. If the question is long, the first copy lies after its beginning, and the second request can reuse nothing. While that one runs, the server notices the shared manual and saves a copy at its last block boundary. The third request then reuses the manual up to there.
    3. The routed experts take 2.72 trillion times 4.25 bits, about 1.45 TB. The rest takes 0.11 TB. Together that is 1.56 TB, the size on Hugging Face.
    4. The number compares training compute at equal loss. It does not measure the speed of answers.

## Citation

> Chiu, Wayne. (Jul 2026, updated Dec 2026). How Kimi K3 reads a million tokens. wayne.is-a.dev. https://wayne.is-a.dev/blog/kimi-k3-architecture/

## References

1. Kimi Team. [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653), technical report, 2026.
2. Kimi Team. [Kimi Linear](https://arxiv.org/abs/2510.26692), 2025. The first model with KDA.
3. Kimi Team. [Attention Residuals](https://arxiv.org/abs/2603.15031), 2026.
4. Moonshot AI. [Kimi K3 on Hugging Face](https://huggingface.co/moonshotai/Kimi-K3), weights, configuration and code.
5. vLLM. [Kimi K3 Is Here: Efficient Day-0 Support on vLLM](https://vllm.ai/blog/2026-07-27-k3), July 2026.
6. SGLang. [Day-0 support for Kimi K3](https://www.lmsys.org/blog/2026-07-27-kimi-k3-day0-support), July 2026. Another design for the same cache problem.
7. MiniMax. [Why Did M2 End Up as a Full Attention Model?](https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model), October 2025.
