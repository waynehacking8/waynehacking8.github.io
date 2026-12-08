---
description: "How MiniMax's MFlashKV serves sparse attention KV from a remote SSD pool, and how its two-layer lookahead relates to SparDA, Janus and Pre-gated MoE."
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
  <img src="/assets/blog/mflashkv-window.png" alt="Decode timeline for one offloaded layer: without lookahead the SSD read sits before attention; with a two-layer lookahead the indexer runs beside layer l-2's MoE and the read overlaps layer l-1" loading="eager" decoding="async">
  <figcaption>Where the KV read lands, with and without lookahead<span class="pb-cap-inline"><span class="pb-cap-dot"> · </span>Wayne, after Figure 8 of the MFlashKV paper</span></figcaption>
</figure>

MiniMax open-sourced MFlashKV on December 5. The repo ships a GPU-driven NVMe I/O engine and a paper describing how they serve MiniMax-M4, their 3T-class model, with the KV history on a disaggregated SSD pool instead of HBM or host DRAM.[^repo] At 768 concurrent agent sessions, SSD-backed KV matches the all-HBM baseline at 14.2 ms median time per output token. Past the point where the sessions fit in HBM, all-HBM collapses and MFlashKV keeps climbing.

I read the paper, MiniMax's companion model paper, and the prior work both cite. The engineering is impressive. The core idea, training the model to say early which KV it will read, was done before by Pre-gated MoE for MoE experts and by NVIDIA's SparDA for KV blocks, and the MFlashKV paper cites neither.

## Why the KV has to leave HBM

Agent sessions keep growing. A coding agent reasons, calls a tool, appends the output, and goes again, so one session in MiniMax's DeepSWE traces holds a median of 5.48 GB of KV. Sessions waiting on a tool still hold their KV. A two-node serving unit carrying 1,700 to 4,000 sessions needs 9.4 to 21.9 TB, which is 2.4 to 5.5 times the 4 TB of DRAM in a node.[^paper]

Block sparse attention makes the attention itself cheap: an indexer scores the history and each query reads only the top 128 blocks of 16 tokens. But the selected blocks change every step, so the whole history has to stay somewhere reachable. HiSparse and ECHO keep it in host DRAM with a hot cache in HBM. MiniMax wanted SSDs ($1.25 per GB against $10 to 34 for DRAM in their numbers), and specifically a shared SSD pool across nodes, so any decode GPU can pick up any session.

## The problem with reading sparse KV from SSD

The paper measures three things that make this hard.

Remote reads are slow and small. A 4 KiB read takes 32.3 µs locally and 65.6 µs across RoCEv2. Sixteen of them issued one after another take 802 µs, about the length of a whole decode layer. Issued as one batch of 64, the cost per block drops to about 2 µs. Driving the reads from the CPU doesn't scale either: on eight local SSDs, fio tops out at 20.6 MIOPS, and adding jobs only burns more cores.

The indexer becomes the bottleneck. Attention reads a fixed number of blocks, but the indexer scans the whole history. At a 1M-token history it takes 56% of per-layer decode time at batch 64. Its keys also take 53% to 95% of each request's HBM once the main KV is offloaded.

Seeing the read set early costs accuracy or time. The selection is known only when the target layer's indexer finishes, right before attention needs the data. Feeding an earlier layer's hidden state to the target indexer (Janus does this) misses 12% to 18% of the blocks in a typical layer and about half in the worst ones. Using those early picks as is drops RULER-32K multi-key accuracy from 81.8% to as low as 70.0%. Fixing them with corrective reads puts the reads back on the critical path.

## What MFlashKV does

The design follows one time budget. If layer ℓ's selection is ready before layer ℓ−2's MoE starts, the read has

$$A_\ell = T^{\text{MoE}}_{\ell-2} + T^{\text{layer}}_{\ell-1}$$

to finish, about one and a half layers. Selection and cache planning get the MoE slot, which is also where expert-parallel all-to-all leaves compute units idle. The SSD read gets the whole of layer ℓ−1.

Three model changes make that budget real. They come from MSA2, MiniMax's sparse attention paper, which MFlashKV cites for the derivations.[^msa2]

1. **Two-layer lookahead.** Layer ℓ's indexer takes layer ℓ−2's pre-MoE residual, detached from the gradient, with layer ℓ's own normalization and index projections. The model is trained so that this early pick is the final pick. Attention uses it directly, with no second pass and no corrective reads. They switched an intermediate M4 checkpoint to this in continued training, without resetting the optimizer.
2. **A compressed index.** Softmax Pool merges every four index keys into one with a learned probe, and the keys are stored in FP4. A 16-token block's index goes from 4,096 B to 288 B, small enough for every active session's index to stay in HBM and for the scan to fit inside the MoE slot.
3. **One block, one page.** A shared-KV MQA stores one 256-dim vector per token, used as both key and value. In FP8, 16 tokens are exactly 4 KiB, so each missing block is one aligned SSD read.

The system side is MFlashKV's own:

1. **One exact-LRU pool per GPU**, shared across layers and requests. Eight speculative query tokens make 1,024 selections per request per layer and step, but they land on only about 300 distinct blocks, and about two thirds come back next step. Pooling lifts the worst layer's hit rate from 85.2% to 89.3%.
2. **Warm-up from prefill.** Prefill sends the blocks its last 512 tokens selected straight into the decode GPU's cache, which lifts the per-request hit rate from 81.6% to 90.5% and cuts decode-time SSD reads by 25%.
3. **GPU-driven remote NVMe.** A kernel module on the storage node exposes the NVMe submission queue, completion queue, staging buffer and doorbells as RDMA regions. An `issue` kernel writes the 64-byte read commands and rings the doorbell with one-sided RDMA writes, then returns. A `finish` kernel later pulls completions and pages back into HBM in one chain. Neither CPU touches the data path, and the whole thing sits inside the CUDA graph, so the host never has to sync per layer.

## Results

The testbed is one decode instance with 16 data-parallel attention ranks, 32 SSDs across four nodes, and 429 recorded DeepSWE sessions replayed in closed loop.

| output tok/s | 768 sessions | 1,152 sessions | 1,920 sessions |
|---|---:|---:|---:|
| All-HBM | 38.8K | 2.1K | |
| HiCache (host DRAM) | | 38.6K | |
| MFlashKV on a 1.4 TB DRAM store | 37.0K | 42.9K | |
| MFlashKV | 38.5K | 47.6K | 53.8K |

At 768 sessions everything fits in HBM, and MFlashKV gets 99.3% of all-HBM while waiting on reads for 1.7% of decode time. At 1,152 all-HBM has to recompute evicted histories and falls to 2.1K. MFlashKV keeps the read stall at 0.8%, and at 1,920 it is down to 0.2%. Against Janus run on the same SSDs, it delivers 1.5 to 1.8 times the throughput at about half the median TPOT.

The ablation is the part I found most convincing. With the selection held fixed and only its timing changed, a decode step takes 1.30 times as long with no lookahead and 1.37 times as long with Janus-style prediction plus corrective reads (at a 64K-token cache quota). Janus ends up slower than not prefetching at all: its corrective reads stay on the critical path, and its speculative reads, about 70% of its bytes, slow down the attention and MoE kernels they run beside.

After SFT, the lookahead model holds up: AIME 88.52 against 87.39, MMMU-Pro 73.37 against 73.86, DeepSWE 43.48 against 40.22.

## How new is the idea?

The paper frames prior systems as treating the model as a black box: they speculate, reuse old selections, or lag the indexer, and then pay for it in corrective reads or accuracy. That describes Janus, InfiniGen, SolidAttention and the Multi-layer Indexer well. Two earlier works had already trained the model to pick early.

**Pre-gated MoE** (KAIST and Microsoft Research, arXiv August 2023, ISCA 2024) trained a gate in block N to pick block N+1's experts, so the experts could be copied from CPU memory while block N ran.[^pregated] That is the same move, aimed at MoE experts instead of KV.

**SparDA** (NVIDIA, arXiv June 2026) is closer still. It adds a Forecast projection to each layer that predicts the next layer's KV blocks and prefetches them from CPU memory while the current layer runs. The backbone stays frozen and only the Forecast projections are trained.[^sparda]

Neither appears in the MFlashKV paper. MSA2 does cite SparDA, describing it as learning "a Forecast projection for next-layer block selection", and says its own lookahead was "inspired by HiSparse." So the lineage is known at MiniMax; it is missing only from the systems paper's related work.

What MSA2 and MFlashKV add on top is narrower:

1. Two layers of lead instead of one. Remote SSD latency needs it; PCIe from host DRAM doesn't.
2. Retraining the model's own indexer mid-pretraining, instead of bolting on a predictor to a frozen model. That buys accuracy, at the cost that only a lab training its own model can do it. SparDA's approach can be applied to someone else's checkpoint.
3. A two-tier HBM and SSD hierarchy with no DRAM tier, and GPU-initiated NVMe across nodes with no CPU at either end. BaM, Tutti and Janus already let GPU kernels drive local NVMe.
4. All of it running at 3T scale in production.

## Caveats

A few things in the evaluation I'd want to see done differently:

1. Janus was reimplemented by MiniMax on M4 over remote SSDs. Janus targets local SSDs and reports recall above 96% on its own models; on M4 the paper measures 12% to 18% misses.
2. There is no SparDA-style baseline (a trained one-layer predictor). The "selection overlapped, fetch inline" row in the ablation is the nearest stand-in.
3. The DRAM baseline gets 1.4 TB per node, while the motivation section counts 4 TB of DRAM per node.
4. Speculative acceptance is simulated at 0.8 per draft token, and DeepSWE accuracy is reported without variance.

On the release side, the repo contains the I/O engine only. The training recipe and the cache planner aren't there. Running the CUDA path needs a Hopper or newer GPU, a RoCEv2 NIC supported by DOCA GPUNetIO, and an NVMe controller the module can take over; the README warns that the write example overwrites raw blocks.

## Where it sits

MFlashKV sits in the same KV cache layer as LMCache, Strata and DeepSeek's KV store, and solves a different problem. Those systems load a dense prefix before the request starts and cut TTFT. MFlashKV reads a few selected blocks inside every decode layer and cuts TPOT. The paper says it directly: for those systems "read sets are known before execution. Sparse attention breaks this assumption." DeepSeek's DeepInfer deployment notes go the other way for their own model, saying decode is not bound by cache capacity, so no decode-time offload is used.[^deepinfer] Which of the two is right depends on how much KV a session leaves behind, and at 3T parameters with agent traces, MiniMax ran out of room first.

[^repo]: [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV). The paper PDF is `docs/MFlashKV-MiniMax.pdf` in the repo. Used for the I/O engine, hardware requirements and release scope.
[^paper]: Xu et al., "MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving", MiniMax, 2026, in the repo above. Used for every measurement in this post unless another note says otherwise.
[^msa2]: [Lai et al., "MiniMax Sparse Attention 2"](https://arxiv.org/abs/2612.07395). Used for the lookahead, Softmax Pool and shared-KV design and for its citations of SparDA and HiSparse.
[^pregated]: [Hwang et al., "Pre-gated MoE"](https://arxiv.org/abs/2308.12066), ISCA 2024.
[^sparda]: [Fu et al., "SparDA: Sparse Decoupled Attention for Efficient Long-Context LLM Inference"](https://arxiv.org/abs/2606.04511).
[^deepinfer]: [DeepInfer inference deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md).
