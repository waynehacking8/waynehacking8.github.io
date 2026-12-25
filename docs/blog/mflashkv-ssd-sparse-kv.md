---
description: "MiniMax's MFlashKV keeps sparse attention KV on a remote SSD pool at close to all-HBM speed. A walk through the chain of problems it solves, from KV size to GPU-driven NVMe reads, with every number checked against the paper."
date: "2026-12-08"
updated: "2026-12-25"
language: "en"
hero: mflashkv
image: "https://wayne.is-a.dev/assets/blog/mflashkv/cover-minimax.png"
tags:
  - Architecture
  - KV Cache
  - LLM Serving
---

# MFlashKV: two-layer lookahead and KV on remote SSDs

A coding agent sends the model its whole history again on every turn, plus a little new text. To avoid rereading it, the serving system keeps what it computed for every earlier token, called the KV cache (attention's keys and values). The cache grows with each turn, until it no longer fits in GPU memory or even in the server's main memory.

Flash drives (SSDs) have room for it and are cheap, but they are slow to read. MiniMax's sparse attention makes them worth trying, because each layer of the model looks at only a few small blocks of the history. The GPU that writes the answer still needs hundreds of those blocks at every layer. One read from another machine's drive takes tens of microseconds.

This post is about MFlashKV, MiniMax's way of keeping the KV cache on such remote SSDs at close to the speed of GPU memory. Its model picks each layer's blocks two layers early, so the read can happen while the GPU computes. Its GPU also sends the read commands to the remote drive itself, so no CPU in either machine handles a read. Every number about MFlashKV here follows the paper[^paper].

**Follows:** [the animated walkthrough by 轩辕的编程宇宙](https://www.youtube.com/watch?v=jlzn0KLOFik) (Chinese, 22 min)[^video]

**Sources:** the MFlashKV paper and repo[^paper][^repo] | the Janus paper[^janus] | SGLang (LLM serving engine) HiCache[^hicache] | HiSparse[^hisparse] | LMCache docs[^lmcache] | SPDK (user-space NVMe toolkit) docs[^spdk]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_window.svg" alt="Decode timeline for layer 20: without lookahead the SSD read sits before attention; with a two-layer lookahead layer 20's indexer runs beside layer 18's MoE block and the read overlaps layer 19" loading="lazy" decoding="async">
  <figcaption>Where the KV read lands, with and without lookahead<span class="pb-cap-inline"><span class="pb-cap-dot"> · </span>Wayne, after Figure 8 of the MFlashKV paper</span></figcaption>
</figure>

## Who else works on this

Many systems move the KV cache out of GPU memory. They differ in where they put it and when they learn what to read back. The second choice decides how slow the storage may be.

| System | Its idea |
|---|---|
| [LMCache](https://github.com/LMCache/LMCache) | A KV cache layer beside the serving engine, which stores KV outside GPU memory and reuses it |
| [Mooncake](https://arxiv.org/abs/2407.00079) | Pools the spare host memory and SSDs of a GPU cluster into one shared KV cache |
| [HiSparse](https://arxiv.org/abs/2608.07009) | Keeps the full sparse KV in host memory, with a small GPU cache filled layer by layer |
| [Janus](https://arxiv.org/abs/2609.36938) | Keeps sparse KV on SSDs and guesses the reads early, without retraining the model |
| [NVIDIA CMX](https://developer.nvidia.com/blog/introducing-nvidia-bluefield-4-powered-inference-context-memory-storage-platform-for-the-next-frontier-of-ai/) | Adds a flash tier on the network, between GPU memory and shared storage |
| MFlashKV | Trains the model to pick early, and lets the GPU drive the remote SSD |

## The whole chain at a glance

MFlashKV is easiest to follow as a chain, because each fix leaves a new problem that the next part of the design has to solve. The sections below follow these rows in order.

| Row | Problem | Fix |
|---|---|---|
| 1 | Agent sessions keep 9.4 to 21.9 TB of KV. GPU memory and host memory cannot hold it. | Put the full history on a remote SSD pool. Sparse attention reads only a few blocks per step. |
| 2 | An SSD read takes tens of microseconds, and a layer needs hundreds of them. | Fetch early, so the read overlaps compute. |
| 3 | A layer knows what it needs only when it starts. Guessing from an earlier layer misses blocks. | Train the model to pick each layer's blocks two layers early, and use that pick as final. |
| 4 | Picking scans the whole history, and the table it scans, one short key per token, takes much of each request's GPU memory. | Merge four index keys into one with learned weights, and store them as 4-bit numbers. |
| 5 | An SSD reads whole pages of 4 KiB. | Shape the KV so 16 tokens fill exactly one page. |
| 6 | Every read still costs time. | Keep one cache per GPU for recently used blocks. Fill it first with the blocks prefill already picked. |
| 7 | A CPU that issues a flood of tiny reads becomes the bottleneck. | The GPU writes the read commands to the remote SSD itself. Neither CPU touches a read. |

## How much KV agent sessions keep

The first problem is size. Every token stores a key and a value at every layer, so the KV cache grows as long as the conversation does. Sparse attention does not shrink that store, but it keeps each step cheap. A small indexer in each layer scores the history, and attention reads only the top blocks.

A coding agent reasons, calls a tool, appends the output and repeats. While it waits for the tool its KV must be kept, or the next turn recomputes everything. In MiniMax's traces of such sessions (DeepSWE), the median session holds 5.48 GB. Since one serving unit of two machines keeps thousands of sessions at once, it needs 9.4 to 21.9 TB. That is several times the unit's main memory (DRAM), and GPU memory (HBM, high-bandwidth memory) is far smaller still.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/cost-capacity.png" width="1329" height="523" alt="Per-token speed against KV storage capacity: all-HBM at about 100 GB, HiSparse and ECHO in host DRAM at about 4 TB, Janus on local SSDs at about 10 TB, MFlashKV on a disaggregated SSD pool at PB scale, with cost per GB for each tier" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> Each design sits at a different point of capacity and cost. MFlashKV aims for PB-scale KV at close to HBM speed.<span class="pb-cap-src">Source: MFlashKV paper, Figure 1.</span></figcaption>
</figure>

| Number | What it measures |
|---|---|
| 1,700&nbsp;to&nbsp;4,000 | Sessions a two-node serving unit hosts at once, estimated with Little's law from queueing theory |
| 2.4 to 5.5× | How many times those 9.4 to 21.9 TB exceed the unit's 4 TB of host DRAM |
| about 100 GB | KV capacity of the all-HBM design (paper Figure 1). Weights take most of the HBM |
| about 3 trillion | Parameters in MiniMax-M4, the model in the paper (M4 below) |

## Storage tiers: capacity, price and read latency

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_tiers.svg" alt="Three storage tiers against 9.4 to 21.9 TB of KV: GPU HBM holds about 100 GB of KV at 220 dollars per GB and does not fit; host DRAM 4 TB per unit at 10 to 34 dollars per GB is 2.4 to 5.5 times too small; an SSD pool at PB scale and 1.25 dollars per GB fits, but a remote read takes about 66 microseconds" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> Only the SSD pool fits, and it is the cheapest tier. Its cost is read latency.<span class="pb-cap-src">Drawn by Wayne, from the MFlashKV paper, Section 1 and Table 1.</span></figcaption>
</figure>

That leaves the SSD, the only tier with enough room, which also costs about 176 times less per gigabyte than HBM. Several storage machines full of drives can be pooled over the network until the pool reaches petabytes.

The price is waiting time. Half of all 4 KiB reads from a remote SSD take longer than 65.6 µs. Yet each of M4's dozens of layers needs hundreds of blocks in every decode step. If each read waited for the one before it, every layer would stall.

Sparse attention is what keeps the amount to read small. MiniMax-M4 groups 16 consecutive tokens into one block. It also uses speculative decoding: a small draft model guesses seven tokens, and M4 checks them together in one step. Each step therefore has eight query tokens, and each picks its top 128 blocks. Because the picks overlap, they land on only about 300 distinct blocks. The rest of the history stays on the SSD until some layer picks it.[^paper]

| Number | What it measures |
|---|---|
| $220, $10 to 34, $1.25 | Price per GB of HBM, host DRAM and SSD |
| 32.3 µs | Median 4 KiB read from a local SSD |
| 802.1 µs | 16 remote reads completed one after another, a separate test from the single read, close to one 812 µs decode layer |
| 294 to 311 | Distinct blocks that one request's 1,024 picks land on, per layer and step |

## Prefetching needs the read set early

The usual way to hide a slow read is to start it early, so that it runs while the GPU computes earlier layers. That works only if the system knows what to fetch before the layer runs, and sparse attention does not tell it. Layer 20's blocks are chosen by layer 20's indexer, which needs layer 20's input.

Janus, the closest earlier system, therefore guesses[^janus]. It feeds an earlier layer's hidden state, the vector passed between layers, into layer 20's indexer and fetches what that picks. Janus looks two layers back on DeepSeek-V4 and four on GLM-5.2. The figure below shows the simplest case, one layer back. When layer 20 runs, the indexer runs again on the true input, and every block the guess missed has to be read right then.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/janus.png" width="1329" height="579" alt="Janus with a fixed model: during layer 19, layer 20's indexer runs on an earlier hidden state to predict and prefetch blocks from a local SSD, then layer 20 recomputes its exact picks and issues fix-up reads for missed blocks" loading="lazy" decoding="async">
  <figcaption><strong>Figure 3.</strong> Janus prefetches from a prediction, here one layer early, then fixes the blocks it missed. The script l in the figure is the layer being served.<span class="pb-cap-src">Source: MFlashKV paper, Figure 2.</span></figcaption>
</figure>

MiniMax tried this on M4 and found three problems.[^paper]

1. **The guess misses blocks.** Every missed block becomes a corrective read just before attention.
2. **The indexer runs twice.** Even when the guess is perfect, attention still waits for the second, exact pass.
3. **One layer of lead is too short for a remote read.** Guessing from further back buys more time but picks worse blocks. MiniMax measured this on an early M4 checkpoint that was not trained for it. With picks made two layers back, its score for finding several facts in a long text fell from 81.8% to 70.2% (RULER-32K, multi-key). Finding common words also fell, from 63.3% to 51.1%, while coding hardly changed.

So the pick that is early enough to hide a remote read is inaccurate, and the accurate pick comes too late.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_timings.svg" alt="Three schematic timelines for one offloaded layer: select then read leaves the GPU waiting; Janus guesses before layer 19, prefetches, then waits on fix reads; MFlashKV selects beside layer 18's MoE block and hides the read behind layer 19" loading="lazy" decoding="async">
  <figcaption><strong>Figure 4.</strong> Where the wait goes in each design. Block widths are schematic.<span class="pb-cap-src">Drawn by Wayne, after Figures 2 and 8 of the MFlashKV paper.</span></figcaption>
</figure>

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/training-free.png" width="1329" height="512" alt="Guessing without retraining on MiniMax-M4: how the share of missed picks spreads across layers for three earlier hidden states used as the guess, and RULER-32K multi-key accuracy dropping when attention uses those guesses uncorrected" loading="lazy" decoding="async">
  <figcaption><strong>Figure 5.</strong> Without retraining, an earlier hidden state misses blocks, and using its picks directly costs accuracy on this retrieval test. In the legend, 1-A guesses from one layer back, before its attention. 2-M and 2-A guess from two layers back, before the MoE block and before attention.<span class="pb-cap-src">Source: MFlashKV paper, Figure 5.</span></figcaption>
</figure>

| Number | What it measures |
|---|---|
| 12.4% | True picks a one-layer-back guess omits in the median layer |
| 47% to 54% | Picks the early guesses omit in the worst layers |

## Two-layer lookahead: the model picks early

Janus has to guess because it treats the model as fixed. MiniMax trains its own model, so it could remove the rule that causes the problem: that layer 20 picks from layer 20's input.

The paper first checked that data two layers back is already close to what layer 20 will see. After normalization, their cosine similarity is 0.85 to above 0.90. M4 therefore lets layer 20's indexer read layer 18's hidden state, taken just before that layer's MoE (mixture of experts) block. Its pick is final, so there is no second pass and nothing to fix.

The accuracy drop above came from a model that had never seen such early input, so MiniMax continued training an intermediate M4 checkpoint on it. During training only, an extra penalty (a KL divergence, which measures how far two distributions differ) keeps the early pick close to what attention wants.[^paper][^msa2]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/lookahead.png" width="1329" height="626" alt="Two-layer lookahead: layer 20's index branch takes layer 18's hidden state from before its MoE block, blocks training gradients there, scores blocks against merged 4-bit keys in GPU memory, and passes the chosen block numbers to sparse attention; an extra loss applies only in training" loading="lazy" decoding="async">
  <figcaption><strong>Figure 6.</strong> Layer 20's index branch reads layer 18's hidden state, and training gradients stop there. Its picks go straight to attention. The script l in the figure is the served layer, 20 here.<span class="pb-cap-src">Source: MFlashKV paper, Figure 7.</span></figcaption>
</figure>

The timing works because each layer has two parts, attention and MoE. The MoE block spends much of its time passing data between GPUs, while the compute units wait. So when layer 18 finishes attention, layer 20's indexer starts beside that block, and the reads follow as soon as the pick is done. The reads run during layer 19, so they have about one layer of time. Picking and reading together get about a layer and a half.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/schedule.png" width="1329" height="331" alt="Schedule of an offloaded layer: layer 20's indexer runs beside layer 18's MoE block, and the KV fetch starts after it and finishes just before layer 20's attention, covering layer 19" loading="lazy" decoding="async">
  <figcaption><strong>Figure 7.</strong> The indexer for layer 20 runs beside layer 18's MoE block, and the fetch spans layer 19. In the figure, script l is layer 20, and each T marks the time that stage takes.<span class="pb-cap-src">Source: MFlashKV paper, Figure 8.</span></figcaption>
</figure>

## A fast, small index

Picking early creates the next problem, because the pick must now finish while layer 18's MoE block runs. The indexer scores every position in the history, so its time grows with the conversation while the MoE time does not. What it searches is its own short key for every token, separate from attention's keys. This table of index keys also takes a large share of each request's HBM.[^paper]

The fix is a smaller index: merge every four adjacent keys into one, so the indexer scores a quarter as many positions. A plain average does not work, because a key token next to three filler tokens keeps only a quarter of its weight.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_softmax_pool.svg" alt="Merging four index keys for the tokens my, cat, is and Miso: an average gives each key weight 0.25, so Miso keeps 25 percent; Softmax Pool scores each key with a learned probe and gives Miso weight 0.84; the weights are illustrative" loading="lazy" decoding="async">
  <figcaption><strong>Figure 8.</strong> An average dilutes the one key that matters. Softmax Pool keeps its weight. The weights are illustrative.<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

Softmax Pool therefore weighs the four keys before merging them. A small learned vector in each layer scores each key, a softmax turns the scores into weights, and the merged key is the weighted sum. MFlashKV then stores it as 4-bit floating-point numbers (FP4). Four times fewer keys and a quarter of the bits would give 16 times. Each merged key also stores 8 bytes of scales, so one block's index shrinks 14.2 times. The scan then fits in the MoE time, and the whole index stays in HBM.[^paper]

| Number | What it measures |
|---|---|
| 56% | Indexer share of a layer's decode time at a 1M-token history, batch 64 |
| 53% to 95% | Index keys' share of the KV each request keeps in GPU memory once the rest moves to SSD, before merging, for histories of 64K to 1M tokens |
| 81.8% → 28.2% | RULER-32K multi-key accuracy with a plain average, on the early checkpoint without retraining |
| 4,096 B → 288 B | One block's index, as 16-bit floats (FP16) before and as merged FP4 keys after |

## One block, one SSD page

Once the right blocks are known, the next concern is not to read bytes that nobody uses. An NVMe SSD, the standard server flash drive, reads in pages of 4 KiB. Asking for half a page takes about as long as asking for all of it. A block of 16 tokens fills one page exactly only if each token takes 256 bytes per layer.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_page_fit.svg" alt="One token's stored vector has 256 dimensions in FP8, 256 bytes: the first 64 dimensions carry rotary position, the key uses all 256 and the value uses the last 192; 16 tokens of 256 bytes make 4,096 bytes, one 4 KiB SSD page and one read" loading="lazy" decoding="async">
  <figcaption><strong>Figure 9.</strong> One shared 256-byte vector per token, and 16 tokens per 4 KiB page.<span class="pb-cap-src">Drawn by Wayne, from the MFlashKV paper, Section 5.4.</span></figcaption>
</figure>

MiniMax shaped the model to reach that number. All 128 query heads share one stored vector per token, and the key and the value share it too. The key uses all 256 dimensions, with rotary position encoding (RoPE) on the first 64, while the value uses the last 192. Stored as 8-bit floating point (FP8), that is 256 bytes.

The block the indexer picks, the slot in the GPU's cache and the page on the SSD now have the same size. A missed block therefore costs one aligned read with no wasted bytes.[^paper]

## One cache pool, warmed from prefill

The cheapest read is the one that never happens, and the picks repeat heavily: the next step picks about two-thirds of the current blocks again. So each decode GPU turns its spare HBM into one cache for all layers and requests, which drops the least recently used (LRU) block first. Splitting the same space by layer or by request does worse. The shared cache helps the weakest layers most, and they decide whether a batch of misses arrives in time.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/pool-scopes.png" width="1329" height="670" alt="Per-layer hit rate for four exact-LRU pooling scopes and an infinite cache: the global pool tracks the infinite cache most closely, and lifts the worst layers the most" loading="lazy" decoding="async">
  <figcaption><strong>Figure 10.</strong> Per-layer hit rate under four pool scopes. One global pool lifts the worst layers most.<span class="pb-cap-src">Source: MFlashKV paper, Figure 10.</span></figcaption>
</figure>

The cache starts empty, but prefill, the pass that reads the whole prompt before decoding, has already run every layer's indexer. MFlashKV records which blocks the last prompt tokens picked and loads them before the first decode step. Averaged per request, the share of blocks found in cache rises from 81.6% to 90.5%.[^paper] The paper also reports 25% fewer SSD reads during decode. Going by the hit rates alone, the misses would fall by about half, from 18.4% to 9.5%. The saving is smaller, presumably because long turns, which warm up anyway, do most of the reading.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/warm-up.png" width="1329" height="509" alt="Cache warm-up: hit rate over the first 20 decode steps for no warm-up, random, recent and top-k union preloads, and step-1 hit rate against preload volume, where prefill's own top-k selections reach the highest step-1 hit rate for the least data" loading="lazy" decoding="async">
  <figcaption><strong>Figure 11.</strong> A cache seeded with prefill's own picks beats random or recent blocks by a wide margin.<span class="pb-cap-src">Source: MFlashKV paper, Figure 11.</span></figcaption>
</figure>

| Number | What it measures |
|---|---|
| 512 | Prompt tokens whose picks seed the cache |
| 25% | Fewer decode-time SSD reads after warm-up |

## Why the CPU becomes the bottleneck

With the blocks small and well cached, the processor that issues the reads becomes the limit. To read an NVMe drive, the CPU writes a command into a queue. It then alerts the drive by writing to a register called the doorbell. The drive copies the data into memory by itself (direct memory access, DMA), reports in a second queue and interrupts the CPU.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_nvme_cpu.svg" alt="The usual remote read path: the storage CPU writes the command and rings the doorbell, the SSD writes the page into host memory by DMA and the CPU takes the interrupt, then the CPU forwards the data to GPU HBM; a CPU works on every 4 KiB read" loading="lazy" decoding="async">
  <figcaption><strong>Figure 12.</strong> On the usual path, a CPU works on every read.<span class="pb-cap-src">Drawn by Wayne, from the MFlashKV paper, Section 3.</span></figcaption>
</figure>

So DMA spares the CPU the copying, but not the work around it: every command, doorbell and completion still passes through it.

At the paper's largest batch, each GPU needs about 50,000 scattered pages in one decode step. The authors drove eight local SSDs with a disk benchmark tool (fio). The rate stopped at 20.6 million reads per second, and more jobs only burned more CPU. A remote SSD adds a second relay, because the storage machine's CPU has to buffer the data and forward it to the GPU.[^paper]

| Number | What it measures |
|---|---|
| 27.8 → 42.4 cores | CPU use when the fio jobs double, with no gain in reads |

## The GPU issues reads over RDMA

MFlashKV takes both CPUs out of each read. It relies on RDMA, which lets one machine read and write another machine's memory through the network card, without that machine's CPU. A kernel module on the storage machine takes over the drive. It exposes the queues, the doorbells and one 4 KiB holding slot per command as such memory. The GPU can then drive the remote SSD directly.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_nvme_gpu.svg" alt="MFlashKV's read path: the GPU's issue kernel writes the command and rings the doorbell over RDMA, the SSD fetches the command and writes the page into a staging slot, and the finish kernel reads the page back into GPU HBM over RDMA; neither CPU touches a read" loading="lazy" decoding="async">
  <figcaption><strong>Figure 13.</strong> In MFlashKV the GPU drives the remote queue.<span class="pb-cap-src">Drawn by Wayne, from the MFlashKV paper, Section 7 and Figure 12.</span></figcaption>
</figure>

One difficulty remains, because a program on a GPU cannot sleep until an interrupt wakes it. In earlier GPU-driven storage such as BaM, each GPU thread submits a read and keeps checking for the answer. It holds compute for the whole read. MFlashKV splits a read into two programs (kernels) instead:

1. The issue kernel writes the commands, rings the doorbell and returns. The GPU continues with layer 19.
2. Just before layer 20's attention, the finish kernel checks the completion queue and moves the pages into their reserved HBM slots.

Between the two kernels, the SSD reads while the GPU computes. Sending the reads together matters as well: sixteen reads done one by one take 802.1 µs, whereas sixty-four sent as one batch take 137.0 µs. Because the list of missed blocks lives in GPU memory, the whole sequence fits in a CUDA graph (many GPU operations started with one launch).[^paper]

## Results

MiniMax replayed 429 real DeepSWE coding-agent sessions on M4.[^paper]

1. **While the KV fits in HBM, offloading costs almost nothing.** At 768 sessions, MFlashKV reaches 99.3% of all-HBM throughput.
2. **Past that point, all-HBM collapses and MFlashKV keeps scaling.** All-HBM must recompute evicted histories. Its throughput falls from 38.8K tokens/s at 768 sessions to 2.1K at 1,152.
3. **Against Janus on the same SSDs,** MFlashKV delivers 1.5 to 1.8 times the throughput at about half the median time per output token.
4. **Against HiSparse, which keeps the history in host DRAM,** peak end-to-end throughput is 25.3% higher. The paper does not run HiSparse itself. It runs a DRAM version of MFlashKV that reads a 1.4 TB host memory store per node, as HiSparse does. That version keeps MFlashKV's lookahead and cache, so it is a stronger baseline. At equal batch size they are comparable at 10 and 20 requests per GPU, with SSD ahead by 1.9% at 40 and 4.1% at 64. The large gap comes from capacity, because the DRAM store fills up while the SSD pool keeps admitting more sessions.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/end-to-end.png" width="1329" height="448" alt="End-to-end metrics at 768, 1,152, 1,536 and 1,920 concurrent sessions for HBM, MFlashKV on SSD, MFlashKV on DRAM, Janus and HiCache: batch size, throughput, time per output token at several percentiles, read stall and completion rate" loading="lazy" decoding="async">
  <figcaption><strong>Figure 14.</strong> End-to-end results as concurrency grows past what fits in HBM.<span class="pb-cap-src">Source: MFlashKV paper, Figure 13.</span></figcaption>
</figure>

## Limits

1. **The numbers come from MiniMax,** measured on their cluster with their model. Janus was designed to speed up reading each new turn's prompt (prefill), with KV on local SSDs. The paper runs Janus's two-pass schedule on the same adapted M4, for decode over a remote pool, a setting Janus was not designed for.[^janus]
2. **The repo contains only two parts of the system.**[^repo] One is the I/O engine, which lets programs on the GPU read and write 4 KiB blocks on NVMe SSDs. The other is PureLRU, a cache manager that runs on the GPU. They support NVIDIA, AMD, Moore Threads and Ascend 950 hardware, though not every part on each. The license is MIT. The indexer, the lookahead model, the cache planner and the training recipe are not in it. It is not a plug-in for vLLM (an open-source LLM serving engine) or SGLang.
3. **Most of the gain needs training.** Two-layer lookahead, Softmax Pool and the shared 256-dimension KV are model changes. They do not work on someone else's checkpoint.
4. **Deployment is heavy.** On NVIDIA hardware the remote path needs Ampere or newer GPUs and RoCE (RDMA over Ethernet) network cards. The kernel module controls the SSDs while it runs. The repo's Ascend 950 backend reaches only SSDs on the same host.

## Co-design, and my questions from reading the paper

None of these pieces is new on its own, since prefetching, caching, quantization, page-sized blocks and GPUs that drive NVMe all existed before. What MFlashKV adds is that the storage shapes the model. The pick is timed to the SSD's delay, and the KV is sized to its page. The paper's title calls this model and storage infrastructure co-design.

**When the system learns what to read.** LMCache can move KV to local disk, and SGLang HiCache works with outside storage[^lmcache][^hicache]. Both reload a whole session when it resumes, so they know up front what to read. In MFlashKV, attention uses about 300 scattered blocks per layer and step, and only those missing from GPU memory come from the SSD. It learns which ones only about a layer and a half before it needs them.

**Where MFlashKV comes from.** I first read it as SGLang's design applied to LMCache, and I was wrong. The paper lists LMCache as related work, and its repo contains code from neither project. It compares against SGLang's HiCache, and a DRAM version of MFlashKV stands in for HiSparse. The closest earlier design is Janus.

HiSparse keeps sparse KV in main memory and fetches a layer's missing blocks only after that layer has picked. The DRAM version in the paper copies blocks from main memory in a similar way, but keeps MFlashKV's early pick and shared cache.[^hisparse]

**The picture I keep in my head** is virtual memory. HBM is RAM, the SSD pool is swap and a 4 KiB block is a page. Janus is then a hardware prefetcher that guesses from outside the program. MFlashKV is a compiler that inserts prefetch instructions, so that the program announces its own accesses. Letting the GPU own the drive's queues has a precedent, since SPDK already lets an ordinary program own them instead of the kernel.[^spdk]

<figure class="pb-article-hero pb-article-contain">
  <table>
    <thead><tr><th>Design</th><th>OS or database analogy</th><th>What decides the read</th></tr></thead>
    <tbody>
      <tr><td>All-HBM</td><td>No swap: kill and restart</td><td>Nothing to read; evicted history is recomputed</td></tr>
      <tr><td>LMCache, HiCache</td><td>Whole-process swap in</td><td>Whole session, known when it resumes</td></tr>
      <tr><td>HiSparse</td><td>Demand paging backed by DRAM</td><td>The layer's own indexer, then fetch</td></tr>
      <tr><td>Janus</td><td>Hardware prefetcher</td><td>Guess from an earlier layer, fix misses</td></tr>
      <tr><td>MFlashKV</td><td>Compiler-inserted software prefetch</td><td>Trained selection two layers early</td></tr>
    </tbody>
  </table>
  <table>
    <thead><tr><th>Component of MFlashKV</th><th>OS or database analogy</th><th>What it removes</th></tr></thead>
    <tbody>
      <tr><td>16-token block = 4 KiB</td><td>B-tree node sized to a disk page</td><td>Partial-page reads</td></tr>
      <tr><td>One least-recently-used pool per GPU</td><td>Unified page cache, buffer pool</td><td>Fixed per-layer quotas</td></tr>
      <tr><td>GPU rings remote doorbells</td><td>SPDK user-space NVMe plus RDMA</td><td>A CPU on every I/O</td></tr>
    </tbody>
  </table>
  <figcaption><strong>Figure 15.</strong> Each design next to the operating system or database idea it resembles.<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

The analogy fails in one place. A compiler can insert prefetches because the access pattern is written in the code. The KV blocks a layer wants depend on the text being processed. Continued training takes the compiler's place here, which is why the method works only on a model you can train yourself.

## Exercises

1. The paper's estimate is 9.4 to 21.9 TB of KV per serving unit, and a unit has 4 TB of host DRAM. By what factor does the KV exceed the DRAM?
2. HBM costs $220 per GB and an SSD pool $1.25 per GB. How many times cheaper is the SSD?
3. A model keeps 512 bytes per token and layer, and a block holds 16 tokens. How many tokens fit one 4 KiB SSD page, and how many aligned reads does one missed block need?
4. Sixteen remote reads that complete one after another take 802.1 µs. Sixty-four reads submitted as one batch take 137.0 µs. What does one read cost in each case?
5. On an early M4 checkpoint without retraining, picks from two layers back cut RULER-32K multi-key accuracy from 81.8% to 70.2%. How many points is that, and what lets MFlashKV use such an early pick as final?
6. All-HBM throughput falls from 38.8K tokens/s at 768 sessions to 2.1K at 1,152. What share of the throughput is gone?

??? success "Answers"
    1. 9.4 / 4 = 2.35 and 21.9 / 4 = 5.5, so 2.4 to 5.5 times.
    2. 220 / 1.25 = 176 times.
    3. 4,096 / 512 = 8 tokens. A 16-token block is 8,192 bytes, so one missed block needs two aligned reads. The 256-byte token of M4 is what makes it one.
    4. 802.1 / 16 ≈ 50 µs each in the first case, and 137.0 / 64 ≈ 2.1 µs each in the second. Batching makes each read about 23 times cheaper.
    5. 81.8 − 70.2 = 11.6 points. MiniMax continued training an intermediate M4 checkpoint on the early input. A training-only KL term keeps the early pick close to what attention wants. The pick is then final, so there is no second pass.
    6. 2.1 / 38.8 ≈ 5.4%, so about 95% of the throughput is gone.

    (My arithmetic on the numbers above.)

## Citation

> Chiu, Wayne. (Dec 2026). MFlashKV: two-layer lookahead and KV on remote SSDs. wayne.is-a.dev. https://wayne.is-a.dev/blog/mflashkv-ssd-sparse-kv/

## References

[^paper]: Xu et al., "MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving", MiniMax, 2026, `docs/MFlashKV-MiniMax.pdf` in the repo. Used for the design, the figures and every number unless another note says otherwise.
[^video]: 轩辕的编程宇宙, "GPU被卡脖子，MiniMax把KV Cache放到硬盘，绝地反击，一个动画彻底搞懂！", YouTube, 2026-12-10. This post follows its order of topics. The wording, examples and figures here are mine, and every number was rechecked against the paper.
[^repo]: [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV), MIT license. Used for the I/O engine, hardware requirements and release scope.
[^janus]: [He et al., "Efficient Agentic LLM Serving over SSD-based Sparse KV Storage"](https://arxiv.org/abs/2609.36938), the Janus paper, as cited and reimplemented in the MFlashKV paper.
[^hicache]: [SGLang HiCache: fast hierarchical KV caching with your favorite storage backends](https://lmsys.org/blog/2025-09-10-sglang-hicache/), LMSYS blog, cited by the MFlashKV paper as a baseline.
[^hisparse]: [Xie et al., "HiSparse: Scaling sparse-attention decoding with hierarchical KV cache management"](https://arxiv.org/abs/2608.07009). The abstract says HiSparse is merged into upstream SGLang.
[^lmcache]: [LMCache docs, Local storage](https://docs.lmcache.ai/kv_cache/local_storage.html): disk offload is opt-in, and prefetch moves KV from disk into CPU memory.
[^spdk]: [SPDK, Getting Started](https://spdk.io/doc/getting_started.html): NVMe devices must be unbound from the native kernel drivers before an SPDK application runs, and `scripts/setup.sh` automates it.
[^msa2]: [Lai et al., "MiniMax Sparse Attention 2"](https://arxiv.org/abs/2612.07395), which the MFlashKV paper points to for model-level ablations and training details.
