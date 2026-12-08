---
description: "How MiniMax's MFlashKV serves sparse attention KV from a remote SSD pool: what each design choice buys, what it costs, and how it compares with Janus, SparDA, HiSparse and BaM."
date: "2026-12-08"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/mflashkv-window.png"
tags:
  - Architecture
  - KV Cache
  - LLM Serving
---

# MFlashKV: two-layer lookahead and KV on remote SSDs

*2026-12-08 · LLM Serving / Sparse Attention / KV Cache*

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv-window.png" width="1200" height="630" alt="Decode timeline for one offloaded layer: without lookahead the SSD read sits before attention; with a two-layer lookahead the indexer runs beside layer l-2's MoE and the read overlaps layer l-1" loading="eager" decoding="async">
  <figcaption>Where the KV read lands, with and without lookahead<span class="pb-cap-inline"><span class="pb-cap-dot"> · </span>Wayne, after Figure 8 of the MFlashKV paper</span></figcaption>
</figure>

MiniMax open-sourced MFlashKV on December 5. The release is two things: a paper on how they serve MiniMax-M4, their 3T-parameter-class model, with the KV history on a disaggregated SSD pool, and a repo with the GPU-driven NVMe I/O engine underneath it.[^repo]

I care less about the headline throughput than about the design choices. Each one buys something and gives something up, and most of them only make sense once you see which earlier system made the opposite choice.

## The paper and the problem

The paper is "MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving", written by MiniMax with Peking University and the University of Chinese Academy of Sciences.[^paper]

The target workload is agent sessions. A coding agent reasons, calls a tool, appends the output and goes again, so the KV history only grows, and a session waiting on a tool still holds all of it. Sparse attention makes each step cheap. A small indexer in each layer scores the history and picks the top-k KV blocks, and attention reads only those. The picked blocks change every step, though, so the full history still has to live somewhere the GPU can reach.

MFlashKV puts the full history on a cross-node NVMe SSD pool and keeps only hot blocks in HBM. There is no host DRAM tier in between. SSDs give capacity, a low cost per GB, and a shared pool that lets any decode GPU pick up any session. The price is read latency: an SSD read is much slower than DRAM, and a read that crosses the network to a remote SSD is slower again.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/architecture.png" width="1329" height="379" alt="MFlashKV architecture: the indexer on the serving GPU picks top-k KV block IDs from layer l-2's state, the cache planner looks them up in an HBM LRU, and the GPU-driven I/O engine reads the misses from NVMe SSDs on a remote storage pool" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> The serving GPU selects blocks early, checks its HBM cache, and reads the misses straight from the remote SSD pool.<span class="pb-cap-src">Source: MFlashKV paper, Figure 6.</span></figcaption>
</figure>

Earlier KV offload systems split into two groups. LMCache and DeepSeek's 3FS-backed DeepInfer move dense KV out of HBM too, but they load it back by prefix before prefill starts. They know the read set before the request runs, and what they save is prefill time. HiSparse and ECHO offload sparse attention KV during decode, from each node's host DRAM. DRAM keeps latency low, but capacity stops at one node, and a session that moves to another node leaves a second copy of its KV behind.

## Choosing the read set early

Hiding SSD latency behind compute means starting the read early, which means knowing early which blocks to read. Normally that read set exists only after the target layer's indexer runs, and by then attention needs the data. There is no time left for an SSD.

MFlashKV handles this in the model. It trains the model so that an early selection is the final selection. Attention uses those blocks directly, so there is no misprediction to fix and no second read. The catch is that you need to train the model yourself. This does not work on someone else's checkpoint.

The paper's experiments also use speculative decoding, where a draft proposes tokens and the target model verifies them. That speculation is about tokens. The claim that MFlashKV does not guess is about which KV blocks to read, and the two do not conflict.

Janus is the system the paper measures itself against.[^janus] It also keeps sparse attention KV on SSDs, but local ones, and it leaves the model alone. Every layer runs its indexer twice. The first pass feeds an earlier layer's hidden state to the target layer's indexer, guesses the read set and prefetches it. The second pass uses the target layer's own hidden state to compute the exact top-k, and any block the guess missed is fetched with a corrective read.

Janus works on any existing checkpoint. On M4, though, the early hidden state is far enough from what the indexer was trained on that the guesses miss often, and every corrective read lands back on the critical path. Other model-agnostic schemes reuse the previous step's selection or let the indexer lag a step behind. They trade accuracy for time in the same way.

## Two-layer lookahead

Layer ℓ's indexer takes layer ℓ−2's hidden state from just before its MoE block as input, detached from the gradient, and passes it through layer ℓ's own normalization and index projection. Attention uses the result as is. There is no second selection pass.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/schedule.png" width="1329" height="331" alt="Schedule of an offloaded layer: indexer l runs on layer l-2's pre-MoE state beside the MoE block, the KV fetch issues after it and finishes just before layer l's attention, covering layer l-1" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> The indexer for layer ℓ runs beside layer ℓ−2's MoE, and the fetch spans layer ℓ−1.<span class="pb-cap-src">Source: MFlashKV paper, Figure 8.</span></figcaption>
</figure>

That gives the read two windows. The indexer and the cache planner run alongside layer ℓ−2's MoE, where under expert parallelism the all-to-all leaves the GPU idle anyway. The SSD read then overlaps the whole of layer ℓ−1 and completes before layer ℓ's attention starts. The paper writes the budget as

$$A_\ell = T^{\text{MoE}}_{\ell-2} + T^{\text{layer}}_{\ell-1}$$

Where to take the hidden state from is a trade-off. An earlier hidden state gives the read more time, but it is further from the target layer and selects less accurately. A later one squeezes selection and read into the same layer. Taking it just before ℓ−2's MoE puts the selection inside that all-to-all idle time and leaves all of ℓ−1 for the read. MiniMax adapted an intermediate M4 checkpoint to this input through continued training, so the indexer learns to select well from the earlier state.

Training a model to decide early what it will read has been done before. Pre-gated MoE trained the gate in one block to pick the next block's experts, so they could be copied from CPU memory in time.[^pregated] NVIDIA's SparDA adds a trained forecast projection to a frozen model to predict the next layer's KV blocks and prefetch them from CPU memory.[^sparda] The MFlashKV paper cites neither. MiniMax's own sparse attention paper, MSA2, does cite SparDA.[^msa2]

SparDA reads from CPU memory and looks one layer ahead. MFlashKV reads from a remote SSD with much higher latency and looks two layers ahead. SparDA bolts a predictor onto an unchanged model, so it works on any checkpoint. MFlashKV changes the model's own indexer, so attention consumes exactly the selection that was prefetched, and in exchange it only works on a model you train.

## Index compression and KV layout

Two more model changes come from MSA2. The first compresses the index keys so that every active session's index fits in HBM, and so that one scan of the index fits inside the MoE block it runs beside.

The second changes the KV layout so that one selected block is exactly one SSD page, and every miss becomes one aligned read. With a per-token layout, fetching a small piece of KV still moves a whole page, and most of the bandwidth is wasted.

Together these make the size and count of every read predictable. The cost is that the model architecture now follows the storage. Earlier offload systems leave the model untouched, so they can serve any model, but they have to live with whatever layout the model already has.

## Cache planner and warm-up

Each GPU keeps one LRU pool of KV blocks in HBM, shared across layers and requests. The reason is that selections repeat heavily: most blocks picked in one step are picked again in the next, so the working set is small and changes slowly.

Prefill also warms the cache. At the end of prefill, the blocks selected by the last tokens go straight into the decode GPU's cache. Decode starts with hot blocks in place and does not have to fill a cold cache first.

HiSparse gives each request a fixed cache partition per layer. Layers do not interfere with each other, but when layers differ in how hot they are, hot layers run short while cold layers sit on space they do not use. A shared pool hands that space to whichever layer needs it. The price is global eviction and pinning blocks that are still in flight.

## GPU-driven reads from remote SSDs

Cache misses are read by the GPU directly from the remote SSD. A kernel module on the storage node takes over the NVMe controller and exposes its submission queue, completion queue, staging buffer and doorbells as RDMA-accessible memory.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/io-path.png" width="1329" height="682" alt="Sequence diagram of one read: the issue kernel writes SQEs and rings the SQ-tail doorbell over RDMA, the SSD fetches commands and writes 4 KiB pages and CQEs on its own, then the finish kernel reads CQEs and pages back into HBM and rings the CQ-head doorbell" loading="lazy" decoding="async">
  <figcaption><strong>Figure 3.</strong> The issue kernel posts commands and returns, the SSD works alone, and the finish kernel collects completions and data before attention.<span class="pb-cap-src">Source: MFlashKV paper, Figure 12.</span></figcaption>
</figure>

A read is split across two kernels. The issue kernel builds the NVMe commands on the GPU, writes them into the remote queue over RDMA, rings the doorbell and returns. The SSD executes the reads on its own while the GPU computes the next layer. The finish kernel runs just before the data is needed, collects the completions and pulls the pages into HBM.

Neither CPU sits on the data path, and the whole I/O sequence can be captured in a CUDA graph, so the host does not step in per layer. The cost shows up in deployment: it needs specific GPUs and RDMA NICs, and the storage node has to hand its SSDs over to the kernel module exclusively.

The conventional path issues I/O from the CPU. Every read costs CPU time, and at high IOPS the CPU becomes the bottleneck. BaM already lets GPU threads submit NVMe commands, but only to local SSDs, and each thread spins on the completion queue after submitting, holding GPU compute while it waits.

## The repo

The GitHub repo is this I/O engine on its own, under the MIT license. It has no notion of a KV cache. It lets accelerator kernels read and write fixed-size blocks on NVMe SSDs.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/repo-readme.png" width="1916" height="1243" alt="MFlashKV README: badges for MIT license, C++17, CUDA SM90+, Ascend 950 AIV and NVMe 4 KiB, a summary of IoLink and the two-stage submit and finish, and a table of the NVIDIA CUDA and Ascend 950 AIV data paths" loading="lazy" decoding="async">
  <figcaption><strong>Figure 4.</strong> The repo README: one engine, two accelerator backends.<span class="pb-cap-src">Source: <a href="https://github.com/MiniMax-AI/MFlashKV">MiniMax-AI/MFlashKV</a>.</span></figcaption>
</figure>

The API is small. An `IoLink` owns one NVMe queue pair, and an `IoBatch` describes a batch of read and write requests with a status for each. Request counts live in device memory, so one CUDA graph can be replayed on a new batch without the host rebuilding it.

There are two backends, CUDA and Ascend, and they share the same descriptor layout. The target-side kernel module takes exclusive ownership of the SSD controller, and the README warns that the write example overwrites raw blocks.

The indexer, the lookahead model, the cache planner and the training recipe are not in the repo. What MiniMax released is the transport layer. Plugging it into a serving framework means building selection and cache management yourself. DeepSeek's DeepInfer is the opposite case. It is a complete inference framework you can deploy as is, and its deployment notes say decode is not bound by cache capacity, so it does no decode-time offload at all.[^deepinfer]

## What the results show

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/end-to-end.png" width="1329" height="448" alt="End-to-end metrics at 768, 1,152, 1,536 and 1,920 concurrent sessions for HBM, MFlashKV on SSD, MFlashKV on DRAM, Janus and HiCache: batch size, throughput, TPOT percentiles, read stall and completion rate" loading="lazy" decoding="async">
  <figcaption><strong>Figure 5.</strong> End-to-end results as concurrency grows past what fits in HBM.<span class="pb-cap-src">Source: MFlashKV paper, Figure 13.</span></figcaption>
</figure>

While the KV still fits in HBM, MFlashKV's throughput is about the same as keeping everything in HBM, so the offload itself costs little. Once sessions outgrow HBM, the all-HBM setup has to recompute evicted histories and its throughput collapses. SGLang's HiCache, which reloads the full history from host DRAM before each turn, also falls behind MFlashKV.

The ablation I found most convincing holds the selected blocks fixed and changes only when selection and reads happen. Timing alone accounts for a large gap. Moving only the selection earlier, with the read still inside the layer, helps a little. Janus ends up slower than doing no lookahead at all, because its corrective reads stay on the critical path and its speculative reads compete with the attention and MoE kernels running beside them.

## Limits of the evaluation

There is no SparDA-style baseline, a trained predictor one layer ahead. Without it, the paper cannot show how much of the gain comes from looking two layers ahead and how much from changing the model.

Janus was designed for local SSDs and reports high recall on its own models. The paper reimplements it on M4 over remote SSDs, which is a different setting from the one Janus was built for.

The DRAM baseline gets less memory per node than the motivation section assumes, and the speculative decoding acceptance rate is simulated.

[^repo]: [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV). The paper PDF is `docs/MFlashKV-MiniMax.pdf` in the repo. Used for the I/O engine, the API, hardware requirements and release scope.
[^paper]: Xu et al., "MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving", MiniMax, 2026, in the repo above. Used for the design, the figures and the results unless another note says otherwise.
[^janus]: [He et al., "Efficient Agentic LLM Serving over SSD-based Sparse KV Storage"](https://arxiv.org/abs/2609.36938), the Janus paper, as cited and reimplemented in the MFlashKV paper.
[^msa2]: [Lai et al., "MiniMax Sparse Attention 2"](https://arxiv.org/abs/2612.07395). Used for the lookahead, index compression and KV layout design and for its citation of SparDA.
[^pregated]: [Hwang et al., "Pre-gated MoE"](https://arxiv.org/abs/2308.12066), ISCA 2024.
[^sparda]: [Fu et al., "SparDA: Sparse Decoupled Attention for Efficient Long-Context LLM Inference"](https://arxiv.org/abs/2606.04511).
[^deepinfer]: [DeepInfer inference deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md).
