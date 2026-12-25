---
description: "Tokenize, encode, prefill, decode: what each stage of a multimodal request needs, how much data moves between them, why reading the prompt first can make encoding unnecessary, and at what load separate encoder GPUs start to pay."
date: "2026-12-25"
updated: "2026-12-25"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/tepd-disaggregation/cover-cloudflare.png"
hero: stages
tags:
  - Serving
  - Architecture
  - Multimodal
---

# TEPD: When to Split a Multimodal Request

A question about a scanned contract looks small to the person who asks it. The server has to turn every page into numbers with a vision model before the language model can start. In a simple deployment, both models share one GPU. A user who sends only text then waits behind somebody else's pages. The next question about the same contract may send every page through the vision model again.

The remedy has the name TEPD: tokenize, encode, prefill and decode each get their own machines. This post explains what each stage needs, what moves between the stages, and when the split is worth its GPUs. One idea runs through it. The server should find out what it can skip before it spends GPU time. Tokenizing first makes that possible. Whether extra encoders pay as well depends on how much work is left after the skipping.

The name comes from a [Cloudflare post](https://blog.cloudflare.com/tepd-disaggregation/) of December 23, 2026, which describes the design in production and prompted this one. The split itself is older. The earliest paper I found that separates encode, prefill and decode is [from December 2024](https://arxiv.org/abs/2501.05460). All measurements below belong to the teams named beside them. I have run none of them.

Here is the whole system in one pass. A router receives each request and asks a tokenizer for the token IDs. It sends the images that need reading to encoder GPUs, which turn them into numbers. A prefill GPU reads the prompt and builds its KV cache, the model's working memory of the prompt, taking stored parts from a shared KV store when it can. Cloudflare uses [Mooncake](https://blog.cloudflare.com/tepd-disaggregation/) as that store. The cache then moves to a decode GPU, which writes the answer.

Others split the same way. SGLang, served through NVIDIA Dynamo, has [flows with separate encode workers](https://docs.nvidia.com/dynamo/latest/knowledge-base/modular-components/backends/multimodal). The research system [HydraInfer](https://arxiv.org/abs/2505.12658) places encode, prefill and decode on separate instances and reallocates them.

## Four stages, four kinds of work

| Stage | What it does | What it needs most |
|---|---|---|
| Tokenize (T) | Turns the text into token IDs and reserves places for the images | CPU |
| Encode (E) | Turns each image into vectors, called embeddings | GPU compute, in short bursts |
| Prefill (P) | Reads the whole prompt and builds its KV cache | GPU compute |
| Decode (D) | Writes the answer, one token after another | GPU memory and its bandwidth |

If two prompts start in the same way, the second can reuse that part of the KV cache. [An earlier post](agentic-kv-cache-on-ssd.md) explains the cache and the reasons for separating prefill from decode.

Papers often write EPD or E/PD. The slash marks a split, so E/PD means separate encoders in front of machines that do prefill and decode together.

When all stages share a machine, they disturb each other in three ways:

1. **Waiting.** A long prompt can occupy the only tokenizer process, and the GPU can run out of work in the meantime. An image being encoded delays the text requests behind it.
2. **Memory.** The vision model, its intermediate results and its stored embeddings take GPU memory that the KV cache could use.
3. **Failure.** A crash in the vision model can take the language model down with it. Cloudflare writes that a prefill server can need [several minutes](https://blog.cloudflare.com/tepd-disaggregation/) to come back.

## One request to follow

The example is one image of 1024 × 768 pixels and 2,000 tokens of text, sent to DeepSeek-V4.1-Flash. The text length is my choice.

This model cuts an image into a grid of 19 rows and 25 columns. Each row ends with a separator, and the image has a start and an end mark. That makes 19 rows × (25 columns + 1 separator) + 2 marks = 496 places in the prompt, the same number that [Cloudflare gives](https://blog.cloudflare.com/tepd-disaggregation/). The whole prompt has 2,496 tokens.

The size of the grid depends on the width and height of the image, never on its content. The header of the file holds both numbers, and for a photo also its rotation. The server can therefore reserve the right number of places without looking at a single pixel. The whole design rests on this.

## Tokenize first, then decide

A server finds a stored KV cache by a fingerprint of the prompt. It cuts the token IDs into blocks and computes a hash for each. Every hash includes the one before it, so equal hashes mean equal beginnings. For an image, the hash of the file stands in for its content.

The router is the program that receives every request and sends it to a GPU server. In Cloudflare's design it works in this order:

1. The router reads the width and height of the image from the file and works out the 19 × 25 grid. It also computes the hash of the file.
2. It sends the text, the grid size and the hash to a tokenizer on a CPU. The answer is the full list of token IDs, with the 496 places reserved.
3. The router computes the block hashes and looks them up in an index of all stored blocks. The index says how much of this prompt each prefill GPU already holds.
4. It picks a prefill GPU from the cached part and the work already waiting there.
5. If a stored prefix covers an image completely, nobody encodes that image. The router sends only the others to an encoder, together with the address of the chosen GPU.
6. The prefill GPU receives token IDs, positions and hashes. The image itself never goes there.

No GPU has worked before step 5. In the usual order, the prompt reaches a GPU server first, and that server finds out what it has.

Skipping is safe because the KV cache already contains what the language model read from the image. The embeddings are needed only to compute that part. If the cache covers two of five pages, three are encoded.

<!-- scene: skip -->

The effect in production was large. Among multimodal requests whose beginning was already cached, Cloudflare reports [skipping 92.36% of image encodings](https://blog.cloudflare.com/tepd-disaggregation/).

The index can be wrong, because it learns of deleted blocks with a delay. The router may skip an image whose cache has just disappeared. The prefill server then finds nothing to work with, reports failure at once, and the router tries again with a newer view of the cache.

The price is a copy of the model's sizing rule in the router. It has to follow every change of the model. A model whose image size depends on the content would not allow this shortcut at all.

The tokenizer does not have to be a separate service for this. The router needs the token IDs early, and any process that delivers them will do. In Cloudflare's test of the whole API, a service of its own brought no speed. With prompts of 64,000 tokens it reached [the same 104 requests per second](https://blog.cloudflare.com/tepd-disaggregation/) as the tokenizer inside the engine. With prompts of a million tokens, the median wait for the first token was even longer, 1.43 seconds against 1.01.

## Encoders of their own

An encoder is a complete model with its own weights. It needs no KV cache and nothing from the language model. It can therefore run alone on a GPU, and several encoders can share the images of one request. The memory that the encoder used to take is then free for the language model.

The encoder sends its embeddings straight into the memory of the chosen prefill GPU. That GPU must keep room for them, because they can arrive before the request is scheduled. It also needs a rule for freeing embeddings that no request ever uses. Cloudflare found a leak of this kind in vLLM, the open-source engine it uses. When one image of a request never arrived, the others [stayed in the buffer](https://github.com/vllm-project/vllm/pull/72012) and slowly filled it.

## What moves between the stages

It is tempting to say that embeddings are small and the KV cache is large. The example shows that this depends on the model.

| Data for the 496 image places | Size | How |
|---|---|---|
| Embeddings, encoder to prefill | 5.08 MB | 496 places × 5,120 values, the width of this model, × 2 bytes |
| KV cache, prefill to decode | 0.44 MB | 496 × 890 bytes |

Per image place, the embeddings are more than 11 times as large. V4.1-Flash compresses its cache to about [890 bytes per token](https://arxiv.org/abs/2609.19969), with 4-bit numbers.

The real gap is smaller, because the decode server needs the cache of the whole prompt, text included. For 2,496 tokens that is 2.2 MB. The model also keeps a second cache of fixed size for the most recent tokens, which I estimate at a few MB per request. With it, the cache that goes to decode ends up close in size to the embeddings that go to prefill.

For Qwen2.5-VL-7B the ratio turns around. One token needs 7,168 bytes of embeddings and 57,344 bytes of KV cache, 8 times as much. Both numbers follow from the model's configuration, with 2 bytes per value.

Neither transfer is slow on a fast network. The 5.08 MB need about 0.1 ms on a 400 Gbps link. What costs time is waiting for the software around a transfer.

Cloudflare measured this on a third transfer, when prefill servers loaded stored KV cache from a shared pool. The read itself took [8 ms at the median](https://blog.cloudflare.com/tepd-disaggregation/). Yet the requests that needed one waited a median of 486 ms before they were scheduled. With the cache already on the GPU, it was 11 ms. The engine started a read only with its next batch of work and noticed the end of it in a later batch. The team has since changed that.

## Reading the headline number

Cloudflare compared its older design, with only prefill and decode separated, to TEPD on DeepSeek-V4.1-Flash. The test asked 512 questions about scanned documents of four to six pages, and each answer had only 8 tokens. The cache was warm: both designs reused 99.36% of the prompt tokens. At 32 simultaneous requests, TEPD completed [4.2 times as many requests per second](https://blog.cloudflare.com/tepd-disaggregation/). Two more details matter before anyone plans with that number.

First, TEPD used more hardware, 16 GPUs against 12. Per GPU the gain is 3.1 times at that load, as Cloudflare states. From the values in its chart I get 1.8 times at 4 simultaneous requests.

Second, TEPD encoded [278 images where the older design encoded 1,485](https://blog.cloudflare.com/tepd-disaggregation/). The skipping, the separate encoders and four CPU tokenizers are all in the result, and the test does not tell them apart. A third run would. It would keep the router, the tokenizers and the skipping, and put the encoders back into the prefill servers.

The production figures have the same limit. The slowest 5% of requests waited at least 10.31 seconds for the first token before the change and 4.96 seconds after it. The new router arrived at the same time, and the traffic and the number of servers [differed between the two periods](https://blog.cloudflare.com/tepd-disaggregation/). Prefill GPUs held 34% of the prompt tokens in their own memory before and 51% after. The shared pool covered 76% and then 86% of the rest.

By my arithmetic, the part that had to be computed fell from about 16% to about 7%. That alone would shorten the wait, with or without separate encoders.

## Where the split starts to pay

The vLLM project tested the split with [DeepSeek-V4.1-Flash and scanned documents as well](https://vllm.ai/blog/2026-11-11-encoder-disaggregation-epd). It used 8 GPUs for prefill and decode, then added 4 for encoding. The table counts every GPU.

| Simultaneous requests | Tokens/s per GPU, without and with encoders | Change | Wait for the first token, 90th percentile, without and with |
|---|---|---|---|
| 16 | 4,896 and 4,095 | −16% | 2.78 s and 2.01 s |
| 32 | 6,773 and 6,776 | 0% | 4.01 s and 2.36 s |
| 64 | 7,565 and 8,287 | +10% | 7.46 s and 4.05 s |
| 128 | 7,823 and 8,342 | +7% | 14.01 s and 7.79 s |

<!-- scene: breakeven -->

At low load, the four new GPUs probably wait most of the time. Each GPU then yields less than before. At 32 requests the split breaks even, and above that it wins by up to 10%. The wait for the first token is shorter at every load, but 4 more GPUs also help with that. The authors conclude that the benefit "depends on load and resource allocation, rather than separation alone".

These thresholds may not carry over to Cloudflare's design. In vLLM, an encoder can start before the prefill server finds that its cache already covers the image. Preventing that is [still under discussion](https://github.com/vllm-project/vllm/issues/55639).

Splitting gains so little at low load probably because encoding is a small share of the work. Take an example with round numbers: 20 images per second really need encoding, at 12 ms each. That is 0.24 seconds of work per second, so a dedicated GPU would stand idle three quarters of the time. Every skipped image makes it worse. Skipping and dedicated encoders compete with each other.

NVIDIA therefore recommends another arrangement when all GPUs are of one type. The encoder runs as a separate process on the same GPU as the language model. Its engineers write that dedicated encoders on identical GPUs [always do worse](https://developer.nvidia.com/blog/when-to-use-encode-prefill-decode-disaggregation-to-accelerate-multimodal-model-serving/) than this. They do not show the data. This does not contradict the vLLM table, which has no run with encoders in a process of their own on the same GPU. In NVIDIA's tests, dedicated encoders paid off on cheaper GPUs.

## An order of decisions

1. **Route by cache first.** Exact matching needs the token IDs, from any tokenizer the router can call. It needs no new GPUs. In a test by the llm-d team on 16 GPUs, many requests shared their beginnings. Compared with sending requests to the servers in turn, cache-aware routing raised throughput [by 44% at the highest load](https://llm-d.ai/blog/serving-multimodal-at-scale-in-llm-d). Up to 25 requests per second it changed throughput by less than 5%. The wait for the first token was shorter at every rate.
2. **Skip what the cache covers.** Count the images that still need encoding afterwards. Only those justify encoders.
3. **Measure the encoder's share of the wait.** Many images, short answers and a small language model make it large. With long answers, the first token still comes sooner, but the time to the full answer gains little.
4. **Try a separate process on the same GPU.** It separates the queues and needs no new GPU. The two still compete for that GPU, and in one of NVIDIA's tests, with a 27B model, it did worse than no split at all.
5. **Add encoder GPUs** if they stay busy or if cheaper GPUs are at hand. A strict need to contain crashes is a third reason.
6. **Give the tokenizer machines of its own** when requests queue for the CPU while GPUs wait.

This order is my reading of the sources. No single one of them tested it from start to end.

## Exercises

1. An image has a grid of 30 rows and 40 columns in DeepSeek-V4.1-Flash. How many places does it take in the prompt, and how large are its embeddings?
2. In the vLLM test at 16 simultaneous requests, suppose an encoder GPU is cheaper than the others. At what price, as a share of another GPU's price, do both designs give the same number of tokens per unit of cost?
3. A router skips 92% of 100 images per second, and an encoding takes 12 ms. How many encoder GPUs are busy? How many without skipping?
4. Design the run that is missing in Cloudflare's comparison. What stays the same, what changes, and which result would show that the separate GPUs matter?

??? note "Answers"

    1. 30 rows × (40 columns + 1) + 2 = 1,232 places, and 1,232 × 5,120 × 2 bytes is 12.6 MB.
    2. The totals are 8 × 4,896 = 39,168 tokens/s and 12 × 4,095 = 49,140 tokens/s. With encoders, the cost in ordinary GPUs may grow only as fast as the tokens do: 8 × 49,140 / 39,168 ≈ 10.04. That leaves about 2.04 GPUs' worth for the 4 encoders. So an encoder GPU at about half the price breaks even.
    3. With skipping, 8 images per second × 12 ms is about 0.1 GPU. Without it, 1.2 GPUs.
    4. Compare with the TEPD run on 16 GPUs. Keep the router, the tokenizers, the skipping and the number of GPUs. Put the encoders on the prefill GPUs, and use the 4 freed GPUs for more prefill. If TEPD still serves clearly more requests over several runs, the separate GPUs matter.

## Citation

> Chiu, Wayne. (Dec 2026). TEPD: When to Split a Multimodal Request. wayne.is-a.dev. https://wayne.is-a.dev/blog/tepd-disaggregation/

## References

1. Kaushik Chatterjee and Kevin Flansburg. [Beyond prefill-decode: scaling open-weight multimodal LLMs with TEPD disaggregation](https://blog.cloudflare.com/tepd-disaggregation/). Cloudflare, December 23, 2026.
2. vLLM project. [Encoder Disaggregation in vLLM: Scaling Multimodal Serving with EPD](https://vllm.ai/blog/2026-11-11-encoder-disaggregation-epd). November 11, 2026.
3. Jesse Gu, Ryan McCormick and Akshatha Kamath. [When to Use Encode-Prefill-Decode Disaggregation to Accelerate Multimodal Model Serving](https://developer.nvidia.com/blog/when-to-use-encode-prefill-decode-disaggregation-to-accelerate-multimodal-model-serving/). NVIDIA, September 2026.
4. llm-d project. [Serving multimodal at scale in llm-d](https://llm-d.ai/blog/serving-multimodal-at-scale-in-llm-d). August 2026.
5. Gursimran Singh et al. [Efficiently Serving Large Multimodal Models Using EPD Disaggregation](https://arxiv.org/abs/2501.05460). ICML 2025.
6. DeepSeek-AI. [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969). arXiv, 2026.
7. vLLM pull request [72012](https://github.com/vllm-project/vllm/pull/72012), the fix for the buffer leak. Merged December 17, 2026.
