---
description: "MiniMax's MFlashKV keeps sparse attention KV on a remote SSD pool at close to all-HBM speed. A walk through the chain of problems it solves, from KV size to GPU-driven NVMe reads, with every number checked against the paper."
date: "2026-12-08"
updated: "2026-12-10"
language: "en"
hero: mflashkv
image: "https://wayne.is-a.dev/assets/blog/mflashkv/cover-minimax.png"
tags:
  - Architecture
  - KV Cache
  - LLM Serving
---

# MFlashKV: two-layer lookahead and KV on remote SSDs

An agent that waits for a tool must keep its session's KV cache, or the next turn recomputes the whole history. In MiniMax's DeepSWE traces, a two-machine serving unit holds thousands of such sessions, which take 9.4 to 21.9 TB of KV. That is several times the unit's host memory and far more than its GPU memory[^paper]. A remote SSD pool is the only tier that fits, but one remote read takes tens of microseconds and each layer needs hundreds. MiniMax's MFlashKV closes that gap with a model that picks its blocks two layers early and a GPU that issues the NVMe (flash-drive interface) reads over RDMA (remote memory access). This post follows that chain of problems and fixes, and every number in it follows the paper.

**Follows:** [the animated walkthrough by 轩辕的编程宇宙](https://www.youtube.com/watch?v=jlzn0KLOFik) (Chinese, 22 min)[^video]

**Sources:** the MFlashKV paper and repo[^paper][^repo] | the Janus paper[^janus] | SGLang (LLM serving engine) HiCache[^hicache] | HiSparse[^hisparse] | LMCache docs[^lmcache] | SPDK (user-space NVMe toolkit) docs[^spdk]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_window.svg" alt="Decode timeline for one offloaded layer: without lookahead the SSD read sits before attention; with a two-layer lookahead the indexer runs beside layer l-2's MoE and the read overlaps layer l-1" loading="lazy" decoding="async">
  <figcaption>Where the KV read lands, with and without lookahead<span class="pb-cap-inline"><span class="pb-cap-dot"> · </span>Wayne, after Figure 8 of the MFlashKV paper</span></figcaption>
</figure>

## The whole chain at a glance

Each fix leaves a new problem, and the next piece of the design answers it.

| Problem | Fix |
|---|---|
| Agent sessions keep 9.4 to 21.9 TB of KV. GPU memory and host memory cannot hold it. | Put the full history on a remote SSD pool. Sparse attention reads only a few blocks per step. |
| An SSD read takes tens of microseconds, and a layer needs hundreds of them. | Fetch early, so the read overlaps compute. |
| A layer knows what it needs only when it starts. Guessing from an earlier layer misses blocks. | Train the model to pick each layer's blocks two layers early, and use that pick as final. |
| The picker scans the whole history, and its index fills GPU memory. | Merge four index keys into one with learned weights, and store them in FP4 (4-bit floating point). |
| An SSD reads whole 4 KiB pages. | Shape the KV so 16 tokens fill exactly one page. |
| Every read still costs time. | Keep one LRU cache per GPU, warmed with the blocks prefill already picked. |
| A CPU that issues a flood of tiny reads becomes the bottleneck. | The GPU writes NVMe commands to the remote SSD over RDMA. Neither CPU touches a read. |

## How much KV agent sessions keep

Every token stores a key and a value at every layer. This store is the KV cache, and it grows with the conversation. Sparse attention keeps each step cheap. A small indexer in each layer scores the whole history, and attention reads only the top blocks.

A coding agent reasons, calls a tool, appends the output and repeats. In MiniMax's DeepSWE traces, a median session's KV is 5.48 GB. A session that waits for a tool must keep its KV, or the next turn recomputes the whole history. One serving unit of two machines keeps thousands of these sessions at once. That needs 9.4 to 21.9 TB of KV, several times the unit's host memory (host DRAM). GPU memory (HBM) is far smaller.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/cost-capacity.png" width="1329" height="523" alt="Per-token speed against KV storage capacity: all-HBM at about 100 GB, HiSparse and ECHO in host DRAM at about 4 TB, Janus on local SSDs at about 10 TB, MFlashKV on a disaggregated SSD pool at PB scale, with cost per GB for each tier" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> Each design sits at a different point of capacity and cost. MFlashKV aims for PB-scale KV at close to HBM speed.<span class="pb-cap-src">Source: MFlashKV paper, Figure 1.</span></figcaption>
</figure>

| Number | What it measures |
|---|---|
| 1,700&nbsp;to&nbsp;4,000 | Sessions a two-node serving unit hosts at once (Little's law estimate) |
| 2.4 to 5.5× | That KV against the unit's 4 TB of host DRAM |
| about 100 GB | KV capacity of the all-HBM design (paper Figure 1). Weights take most of the HBM |
| 3T class | Parameter count of MiniMax-M4 |

## Storage tiers: capacity, price and read latency

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_tiers.svg" alt="Three storage tiers against 9.4 to 21.9 TB of KV: GPU HBM holds about 100 GB of KV at 220 dollars per GB and does not fit; host DRAM 4 TB per unit at 10 to 34 dollars per GB is 2.4 to 5.5 times too small; an SSD pool at PB scale and 1.25 dollars per GB fits, but a remote read takes about 66 microseconds" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> Only the SSD pool fits, and it is the cheapest tier. Its cost is read latency.<span class="pb-cap-src">Drawn by Wayne, from the MFlashKV paper, Section 1 and Table 1.</span></figcaption>
</figure>

The SSD is the only tier that fits, and per gigabyte it costs about 176 times less than HBM. Several storage nodes full of drives form a pool that reaches petabytes.

The cost is latency. One 4 KiB read from a remote SSD takes 65.6 µs at the median. In each decode step, each of M4's dozens of layers needs hundreds of blocks. If every read waits for the one before it, every layer stalls.

Sparse attention makes the SSD possible. M4 groups 16 consecutive tokens into one block. In the paper's replay, each decode step checks eight speculative query tokens per request, which are draft tokens that the model verifies together. Each token picks its top 128 blocks, and the 1,024 picks land on about 300 distinct blocks. The rest of the history can remain on the SSD until a layer picks it.[^paper]

| Number | What it measures |
|---|---|
| $220, $10 to 34, $1.25 | Price per GB of HBM, host DRAM and SSD |
| 32.3 µs | Median 4 KiB read from a local SSD |
| 802.1 µs | 16 remote reads completed one after another, close to one 812 µs decode layer |
| 294 to 311 | Distinct blocks that one request's 1,024 picks land on, per layer and step |

## Prefetching needs the read set early

The usual way to hide a slow read is to start it early, while the GPU computes earlier layers. That works only if the system knows what to fetch before the layer runs. Sparse attention does not give that. Layer 20's blocks come from layer 20's indexer, and that indexer needs layer 20's input.

Janus, the closest earlier system, guesses.[^janus] It feeds layer 19's hidden state, the vector passed between layers, into layer 20's indexer and prefetches the result. When layer 20 runs, the indexer runs again on the true input. Each block the guess missed needs a corrective read right then.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/janus.png" width="1329" height="579" alt="Janus with a fixed model: layer l minus 1 applies layer l's indexer to its own hidden state to predict and prefetch blocks from local SSD, then layer l recomputes its exact top-k and issues fix-up reads for missed blocks" loading="lazy" decoding="async">
  <figcaption><strong>Figure 3.</strong> Janus prefetches from a prediction one layer early, then fixes the blocks it missed.<span class="pb-cap-src">Source: MFlashKV paper, Figure 2.</span></figcaption>
</figure>

MiniMax tried this on M4 and found three problems.[^paper]

1. **The guess misses blocks.** Every missed block becomes a corrective read just before attention.
2. **The indexer runs twice.** Even after a perfect guess, attention waits for the second, exact pass.
3. **One layer of lead is too short for a remote read.** A guess from further back gives more time but worse picks. With picks from two layers back and no retraining, RULER-32K (a synthetic long-context benchmark) multi-key accuracy drops from 81.8% to 70.2%.

A pick early enough to hide a remote read is inaccurate, and an accurate pick comes too late.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_timings.svg" alt="Three schematic timelines for one offloaded layer: select then read leaves the GPU waiting; Janus guesses before layer l minus 1, prefetches, then waits on fix reads; MFlashKV selects beside layer l minus 2's MoE and hides the read behind layer l minus 1" loading="lazy" decoding="async">
  <figcaption><strong>Figure 4.</strong> Where the wait goes in each design. Block widths are schematic.<span class="pb-cap-src">Drawn by Wayne, after Figures 2 and 8 of the MFlashKV paper.</span></figcaption>
</figure>

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/training-free.png" width="1329" height="512" alt="Training-free lookahead on MiniMax-M4: a CDF of omitted selections per layer for the 1-A, 2-M and 2-A sources, and RULER-32K multi-key accuracy dropping when attention uses early selections without correction" loading="lazy" decoding="async">
  <figcaption><strong>Figure 5.</strong> Without retraining, an earlier hidden state misses blocks, and using its picks directly costs accuracy.<span class="pb-cap-src">Source: MFlashKV paper, Figure 5.</span></figcaption>
</figure>

| Number | What it measures |
|---|---|
| 12.4% | True picks a one-layer-back guess omits in the median layer |
| 47% to 54% | Picks the early guesses omit in the worst layers |

## Two-layer lookahead: the model picks early

Janus guesses because it treats the model as a fixed black box. MiniMax trains its own model, so it changed the rule that layer 20 picks from layer 20's input.

The hidden state two layers back is already close to a layer's input. After the target layer's normalization, the paper measured a cosine similarity of 0.85 to above 0.90. So in M4, layer 20's indexer reads the hidden state of layer 18, from just before that layer's MoE (mixture of experts) block. Its pick is final. There is no second pass and nothing to fix.

The 11.6-point drop in the previous section came from a model that had never seen this input. MiniMax continued training an intermediate M4 checkpoint on it. A training-only KL term keeps the early pick close to what attention wants.[^paper][^msa2]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/lookahead.png" width="1329" height="626" alt="Two-layer lookahead: layer l's index branch takes layer l-2's detached pre-MoE residual through a stop gradient, normalization and projection, scores blocks over FP4 pooled keys in HBM, and passes top-k IDs to sparse attention in the main branch; a KL term is used only in training" loading="lazy" decoding="async">
  <figcaption><strong>Figure 6.</strong> Layer 20's index branch reads layer 18's hidden state through a stop gradient. Its top-k goes straight to attention. The paper writes ℓ for layer 20.<span class="pb-cap-src">Source: MFlashKV paper, Figure 7.</span></figcaption>
</figure>

Each layer has an attention part and an MoE part. When layer 18 finishes attention, layer 20's indexer starts on a side stream, next to layer 18's MoE block. With experts spread over many GPUs, that block spends much of its time in all-to-all communication, so compute units are mostly idle. The reads start as soon as the pick is done and overlap all of layer 19. So the read set is known about a layer and a half before attention needs it.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/schedule.png" width="1329" height="331" alt="Schedule of an offloaded layer: indexer l runs on layer l-2's pre-MoE state beside the MoE block, the KV fetch issues after it and finishes just before layer l's attention, covering layer l-1" loading="lazy" decoding="async">
  <figcaption><strong>Figure 7.</strong> The indexer for layer 20 runs beside layer 18's MoE, and the fetch spans layer 19. The paper writes them as ℓ, ℓ−2 and ℓ−1.<span class="pb-cap-src">Source: MFlashKV paper, Figure 8.</span></figcaption>
</figure>

## A fast, small index

The pick must now finish inside layer 18's MoE block. But the indexer still scores every position in the history, so its cost grows with context while the MoE time stays fixed. Its index keys also take a large share of each request's HBM.[^paper]

The fix is a smaller index. Merge every four adjacent index keys into one, and the indexer scores a quarter as many positions. A plain average fails. A key token next to three filler tokens keeps only a quarter of its weight.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_softmax_pool.svg" alt="Merging four index keys for the tokens my, cat, is and Miso: an average gives each key weight 0.25, so Miso keeps 25 percent; Softmax Pool scores each key with a learned probe and gives Miso weight 0.84; the weights are illustrative" loading="lazy" decoding="async">
  <figcaption><strong>Figure 8.</strong> An average dilutes the one key that matters. Softmax Pool keeps its weight. The weights are illustrative.<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

Softmax Pool weights the four keys before it merges them. A learned probe vector in each layer scores each key, a softmax turns the scores into weights, and the merged key is the weighted sum. MFlashKV stores the merged keys in FP4. Together, the two steps make one block's index 14.2 times smaller. The scan fits in the MoE time, and the whole index stays in HBM.[^paper]

| Number | What it measures |
|---|---|
| 56% | Indexer share of a layer's decode time at a 1M-token history, batch 64 |
| 53% to 95% | Index keys' share of each request's HBM KV once main KV moves to SSD |
| 81.8% → 28.2% | RULER-32K multi-key accuracy with a plain average |
| 4,096 B → 288 B | One block's index, FP16 (16-bit float) before and pooled FP4 after |

## One block, one SSD page

An NVMe SSD reads in 4 KiB pages, and a 2 KiB read takes about as long as a 4 KiB read. M4 picks 16-token blocks, so the best case is 4,096 / 16 = 256 bytes per token per layer.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_page_fit.svg" alt="One token's stored vector has 256 dimensions in FP8, 256 bytes: the first 64 dimensions carry rotary position, the key uses all 256 and the value uses the last 192; 16 tokens of 256 bytes make 4,096 bytes, one 4 KiB SSD page and one read" loading="lazy" decoding="async">
  <figcaption><strong>Figure 9.</strong> One shared 256-byte vector per token, and 16 tokens per 4 KiB page.<span class="pb-cap-src">Drawn by Wayne, from the MFlashKV paper, Section 5.4.</span></figcaption>
</figure>

MiniMax shaped the model to hit 256 bytes. All 128 query heads share one stored vector per token, and the key and the value share it too. The key uses all 256 dimensions, with rotary position on the first 64. The value uses the last 192. At FP8 (8-bit floating point), one token is 256 bytes.

The selection unit, the HBM cache slot and the SSD page now have the same size. One missed block is one aligned read with no wasted bytes.[^paper]

## One cache pool, warmed from prefill

Picks repeat heavily. The next step picks about two-thirds of the current blocks again. So each decode GPU gives its spare HBM to one exact LRU pool, which evicts the least recently used block first. Every layer and every request share it. Per-layer or per-request slices of the same total size do worse. The shared pool keeps the worst layers' hit rates highest, and those layers decide whether a batch of misses fits in the fetch window.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/pool-scopes.png" width="1329" height="670" alt="Per-layer hit rate for four exact-LRU pooling scopes and an infinite cache: the global pool tracks the infinite cache most closely, and lifts the worst layers the most" loading="lazy" decoding="async">
  <figcaption><strong>Figure 10.</strong> Per-layer hit rate under four pool scopes. One global pool lifts the worst layers most.<span class="pb-cap-src">Source: MFlashKV paper, Figure 10.</span></figcaption>
</figure>

Prefill is the pass that reads the whole prompt before decoding starts. It already ran every layer's indexer. MFlashKV records the blocks that the last prompt tokens picked and loads them before the first decode step. This raises the per-request hit rate from 81.6% to 90.5%.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/warm-up.png" width="1329" height="509" alt="Cache warm-up: hit rate over the first 20 decode steps for no warm-up, random, recent and top-k union preloads, and step-1 hit rate against preload volume, where prefill's own top-k selections reach the highest step-1 hit rate for the least data" loading="lazy" decoding="async">
  <figcaption><strong>Figure 11.</strong> A cache seeded with prefill's own picks beats random or recent blocks by a wide margin.<span class="pb-cap-src">Source: MFlashKV paper, Figure 11.</span></figcaption>
</figure>

| Number | What it measures |
|---|---|
| 512 | Prompt tokens whose picks seed the cache |
| 25% | Fewer decode-time SSD reads after warm-up |

## Why the CPU becomes the bottleneck

To read an NVMe SSD, a host writes a command into a submission queue (SQ) and writes the controller's doorbell register. The controller writes the data into memory by DMA (direct memory access), with no CPU copy. Then it posts a completion entry into a completion queue (CQ) and raises an interrupt.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_nvme_cpu.svg" alt="The usual remote read path: the storage CPU writes the command and rings the doorbell, the SSD writes the page into host memory by DMA and the CPU takes the interrupt, then the CPU forwards the data to GPU HBM; a CPU works on every 4 KiB read" loading="lazy" decoding="async">
  <figcaption><strong>Figure 12.</strong> On the usual path, a CPU works on every read.<span class="pb-cap-src">Drawn by Wayne, from the MFlashKV paper, Section 3.</span></figcaption>
</figure>

DMA removes the CPU from the data copy. The CPU still writes every command, rings every doorbell and handles every completion.

At the largest batch the paper ran, each GPU reads 205.9 MB per decode step, about 50,000 scattered 4 KiB pages. The paper drove eight local SSDs with fio (a disk I/O benchmark tool), and the read rate stopped at 20.6M IOPS. More jobs only raised CPU use. A remote SSD adds a CPU relay on the storage node, which buffers the data in host memory and forwards it to the GPU.[^paper]

| Number | What it measures |
|---|---|
| 27.8 → 42.4 cores | CPU use when the fio jobs double, with no gain in reads |

## The GPU issues reads over RDMA

MFlashKV removes the CPU from each read. A kernel module on the storage node takes control of the NVMe controller. It exposes the queues, the doorbells and one 4 KiB staging slot per queue entry as RDMA memory. RDMA lets one machine read and write another machine's memory through the network card, without that machine's CPU.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_nvme_gpu.svg" alt="MFlashKV's read path: the GPU's issue kernel writes the command and rings the doorbell over RDMA, the SSD fetches the command and writes the page into a staging slot, and the finish kernel reads the page back into GPU HBM over RDMA; neither CPU touches a read" loading="lazy" decoding="async">
  <figcaption><strong>Figure 13.</strong> In MFlashKV the GPU drives the remote queue.<span class="pb-cap-src">Drawn by Wayne, from the MFlashKV paper, Section 7 and Figure 12.</span></figcaption>
</figure>

A GPU kernel has no interrupt to sleep on. In earlier GPU-driven storage such as BaM (which lets GPU threads issue NVMe reads), each thread submits a read and polls the completion queue. The thread holds compute for the whole read. MFlashKV splits a read into two kernels instead:

1. The issue kernel writes the commands, rings the doorbell and returns. The GPU continues with layer 19.
2. Just before layer 20's attention, the finish kernel checks the completion queue and moves the pages into their reserved HBM slots.

Between the two kernels, the SSD reads and the GPU computes. Batching matters too. Sixteen remote reads completed one by one take 802.1 µs, and sixty-four reads submitted as one batch take 137.0 µs. The miss list and the request count live in GPU memory, so the whole sequence fits in a CUDA graph (many GPU operations, one launch).[^paper]

## Results

MiniMax replayed 429 real DeepSWE coding-agent sessions on M4.[^paper]

1. **While the KV fits in HBM, offloading costs almost nothing.** At 768 sessions, MFlashKV reaches 99.3% of all-HBM throughput.
2. **Past that point, all-HBM collapses and MFlashKV keeps scaling.** All-HBM must recompute evicted histories. Its throughput falls from 38.8K tokens/s at 768 sessions to 2.1K at 1,152.
3. **Against Janus on the same SSDs,** MFlashKV delivers 1.5 to 1.8 times the throughput at about half the median time per output token.
4. **Against HiSparse, which keeps the history in host DRAM,** peak end-to-end throughput is 25.3% higher. The paper measures this against a DRAM version of MFlashKV. Its GPU copy kernels read host memory as HiSparse does, from a 1.4 TB store per node. It keeps MFlashKV's lookahead and cache, so it is a stronger baseline than HiSparse itself. At 10 and 20 requests per GPU the two versions are comparable, and the SSD version leads by 1.9% at 40 and 4.1% at 64. Then the DRAM store is full, while the SSD pool keeps admitting larger batches.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/end-to-end.png" width="1329" height="448" alt="End-to-end metrics at 768, 1,152, 1,536 and 1,920 concurrent sessions for HBM, MFlashKV on SSD, MFlashKV on DRAM, Janus and HiCache: batch size, throughput, TPOT percentiles, read stall and completion rate" loading="lazy" decoding="async">
  <figcaption><strong>Figure 14.</strong> End-to-end results as concurrency grows past what fits in HBM.<span class="pb-cap-src">Source: MFlashKV paper, Figure 13.</span></figcaption>
</figure>

## Limits

1. **The numbers come from MiniMax,** measured on their cluster with their model. Janus was built for append prefill on local SSDs. The paper runs Janus's two-pass schedule on the same adapted M4, for decode over a remote pool, a setting Janus was not designed for.[^janus]
2. **The repo contains only the I/O engine.**[^repo] It lets GPU (CUDA) and Ascend 950 kernels read and write 4 KiB blocks on NVMe SSDs. The license is MIT. The indexer, the lookahead model, the cache planner and the training recipe are not in it. It is not a plug-in for vLLM (an open-source LLM serving engine) or SGLang.
3. **Most of the gain needs training.** Two-layer lookahead, Softmax Pool and the shared 256-dimension KV are model changes. They do not work on someone else's checkpoint.
4. **Deployment is heavy.** The remote path needs Hopper-class or newer GPUs and RoCE (RDMA over Ethernet) network cards. The kernel module controls the SSDs while it runs. The repo's Ascend 950 backend reaches only SSDs on the same host.

## Co-design, and my questions from reading the paper

None of these pieces is new on its own. Prefetching, caching, quantization, page-sized blocks and GPUs that drive NVMe all existed before. MFlashKV lets the storage shape the model: the pick is timed to the SSD's latency, and the KV is sized to the SSD's page. The paper's title calls this model and storage infrastructure co-design.

**Other systems offload KV to SSD too.** LMCache can spill KV to local disk. SGLang HiCache works with outside storage backends. Janus keeps sparse KV on SSDs.[^lmcache][^hicache] The difference is when the system learns what to read. LMCache and HiCache reload a whole session when it resumes, so the read set is known up front. MFlashKV reads a few hundred scattered blocks per layer per step. It decides about a layer and a half before it needs them.

**Where MFlashKV comes from.** I first read it as SGLang's design applied to LMCache, and I was wrong. In the paper, LMCache is related work, and SGLang's HiCache and HiSparse are baselines.

HiSparse keeps sparse KV in host DRAM and fetches a layer's misses only after that layer has picked. The paper's DRAM baseline reads host memory the way HiSparse does, but keeps MFlashKV's lookahead and cache.[^hisparse] The repo contains no SGLang or LMCache code. The real ancestor is Janus.

**The picture I keep in my head** is virtual memory. HBM is RAM, the SSD pool is swap, and a 4 KiB block is a page. Janus is a hardware prefetcher that guesses from outside the program. MFlashKV is a compiler that inserts prefetch instructions, so the program announces its own accesses. SPDK likewise gives NVMe queues to something other than the kernel driver.[^spdk]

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
      <tr><td>One exact-LRU pool per GPU</td><td>Unified page cache, buffer pool</td><td>Fixed per-layer quotas</td></tr>
      <tr><td>GPU rings remote doorbells</td><td>SPDK user-space NVMe plus RDMA</td><td>A CPU on every I/O</td></tr>
    </tbody>
  </table>
  <figcaption><strong>Figure 15.</strong> Each design next to the operating system or database idea it resembles.<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

The analogy fails in one place. A compiler can insert prefetches because the access pattern is in the code. Which KV blocks a layer wants depends on the content. Here continued training plays the compiler, which is why the method works only on a model you train yourself.

## Exercises

1. The paper's estimate is 9.4 to 21.9 TB of KV per serving unit, and a unit has 4 TB of host DRAM. By what factor does the KV exceed the DRAM?
2. HBM costs $220 per GB and an SSD pool $1.25 per GB. How many times cheaper is the SSD?
3. A model keeps 512 bytes per token and layer, and a block holds 16 tokens. How many tokens fit one 4 KiB SSD page, and how many aligned reads does one missed block need?
4. Sixteen remote reads that complete one after another take 802.1 µs. Sixty-four reads submitted as one batch take 137.0 µs. What does one read cost in each case?
5. Without retraining, picks from two layers back cut RULER-32K multi-key accuracy from 81.8% to 70.2%. How many points is that, and what lets MFlashKV use such an early pick as final?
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
