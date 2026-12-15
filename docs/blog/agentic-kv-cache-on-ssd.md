---
description: "A textbook walk through why long agent sessions push the KV cache from GPU memory onto SSD, built up from first principles, and what that changes in every layer of the serving stack: the API, the router, the engine, the KV store, the model, the data path and the hardware."
date: "2026-12-15"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/agentic-kv/cover-vllm.png"
tags:
  - Serving
  - Architecture
  - KV Cache
---

# Why agents put the KV cache on SSD, and what every layer must change

*2026-12-15 · LLM Serving / KV Cache / Storage*

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/fig_stack.png" width="2000" height="1487" class="pb-diagram" alt="Seven layers of the serving stack, top down, each with its question, the link of the chain it moves, and the techniques it adds once agent KV lives on SSD: application and API (stable prefixes, priced retention, retention hints), routing (session affinity, shared KV pool), inference engine (asynchronous load, layer-wise load, state checkpoints, bounded replay), KV store (write buffer, log segments, touch, write admission), model (compressed KV, fixed-size state, short windows, FP8 KV), data path (direct I/O, GPUDirect, RDMA transfer, admission by length) and hardware (host DRAM, local NVMe, flash tier)" loading="eager" decoding="async">
  <figcaption><strong>Figure 1.</strong> The serving stack, top down, and what each layer adds once agent KV has to live for minutes to days. The blue line under each layer names the link of the chain it moves. The post builds up to this picture.<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

AI agents now run long sessions. Each turn resends the whole conversation, a median of 142K tokens in one recorded set of Claude Code sessions. Between turns the agent waits minutes or hours for tools, builds and people. More than 96% of those prompt tokens are a prefix the server has already computed. If the server still holds that prefix's KV cache when the next turn arrives, it skips most of the prefill. If it has dropped the KV, it computes the whole prompt again. The problem is where to keep the KV of many paused sessions for hours, cheaply, and still load it back fast.

GPU memory runs out first. On an eight-GPU server, a dense 70B-class model in BF16 has room for the KV of about ten such sessions. Host DRAM holds more, but its cost grows with every hour of KV it keeps. SSD is priced by the bytes written to it. At November 2026 list prices it becomes the cheaper medium once KV must live longer than about 24 minutes. In a recent test, an NVMe pool served agent traffic as well as a DRAM pool of the same size. Moving the KV there changes every layer of the serving stack, from the API that sells cache lifetimes down to drive endurance.

This post builds that answer from first principles. It explains what the KV cache holds and how agent traffic turns it into session state. It then shows why SSD wins on price and when its slower reads stay hidden. After that it walks through what each layer of the stack changes, and combines the formulas to size a pool. Two questions run through it: why an SSD pool lost nothing against DRAM, and whether every model needs its own offloading design. Exercises with answers close the post.

Unless a sentence says otherwise, a measurement comes from the vLLM post [Skip the DRAM Tier](https://vllm.ai/blog/2026-11-23-skip-the-dram-tier) (AMD and Embedded LLM, 2026). Its authors served Kimi-K3 and DeepSeek models on 16 AMD MI355X GPUs, one prefill node and one decode node. The KV pool was UMBP, from AMD's MoRI library. You need to know what a transformer layer is. The post defines every other term on first use and links setup guides and benchmark tables without repeating them.

**Notation.** These symbols appear throughout.

| Symbol | Meaning | Typical unit |
|---|---|---|
| \(h\) | Hit rate: the share of prompt tokens whose KV comes from a cache | % |
| \(b\) | KV bytes per token, summed over the layers that keep per-token KV | bytes |
| \(P\) | Length of a prefix | tokens |
| \(N\) | Prompt tokens that arrive per hour | tokens/h |
| \(n\) | Prompt tokens the server computes per hour: the misses, \(N(1-h)\) | tokens/h |
| \(R\) | Write rate: the KV bytes a pool stores per hour, about \(n \times b\) plus saved model state | TB/h |
| \(C\) | Capacity of a pool | TB |
| \(T\) | Retention: how long a block survives in the pool after its last use | minutes or hours |
| \(D\) | Total capacity of the drives under a pool | TB |
| \(E\) | Endurance rating of a drive, in drive writes per day | DWPD |
| \(v\) | Prefill speed | tokens/s |
| \(B\) | Bandwidth of the path that loads KV | GB/s |

KB, GB and TB are powers of 1000. KiB and GiB are powers of 1024.

## Background: the KV cache in one page

### What the cache holds

In a decoder layer, each token produces a query, a key and a value vector. The layer compares a new token's query with the keys of every earlier token, and the result weights their values. A token attends only to tokens before it, so the keys and values of earlier tokens never change. The server computes them once and keeps them. That store is the KV cache.

Grouped-query attention (GQA) lets several query heads share one key head and one value head. For a standard GQA layer stack, the cache per token is:

$$
b = 2 \times L \times H_{kv} \times d_h \times s
$$

Here \(L\) is the number of layers and \(H_{kv}\) is the number of key and value heads. \(d_h\) is the dimension of each head, and \(s\) is the bytes per stored value. The 2 counts the key and the value.

!!! example "Worked example 1: one agent prompt on a dense model"
    Llama 3 70B has 80 layers and 8 KV heads of dimension 128 ([Llama Team 2024](https://arxiv.org/abs/2407.21783)). In BF16, a 16-bit floating point format, each value takes 2 bytes:

    \(b = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\) bytes, which is 320 KiB per token.

    The median turn in the agent traces below has 142K tokens. Llama 3.1 itself stops at a 128K context, so take a model of this shape with a longer window. Its KV for one such turn takes \(142{,}000 \times 327{,}680 \approx 46.5\) GB. One session fills a large share of one GPU's memory, and a server runs dozens of sessions at once. Worked example 6 counts how many fit. (My arithmetic.)

### Three kinds of layer state

Recent models mix layer types, and each type keeps a different kind of state. That difference shapes almost every later section, so it is worth fixing now.

1. **Per-token KV.** Full attention keeps a key and a value for every token, so its state grows with the prompt. Multi-head latent attention (MLA) is a compressed form. It stores one latent vector per token and layer, and rebuilds the keys and values of every head from it. DeepSeek-V2 uses a 512-value latent plus a 64-value key that carries position, so 576 values per token and layer ([DeepSeek-AI 2024](https://arxiv.org/abs/2405.04434)).
2. **A fixed-size running state.** A linear attention layer, such as Kimi's KDA, folds each new token into one state of fixed size. The state at position \(p\) summarizes all tokens up to \(p\), and no per-token slice exists. To resume at \(p\), the engine needs a copy of the state saved at \(p\): a checkpoint.
3. **A bounded window.** A sliding window layer attends only to its last \(W\) tokens. It needs the KV of those \(W\) tokens and nothing older.

So the KV of \(P\) tokens has three parts. The per-token layers add their bytes for every token. The fixed-size states and the window come on top, once per sequence or per checkpoint:

$$
\text{KV bytes for } P \text{ tokens} \;=\; P \times \sum_{\text{per-token layers}} b_\ell \;+\; \text{fixed state} \;+\; \text{window state}
$$

In this post \(b\) is the sum in that formula. For a dense GQA model it is the formula above. Kimi-K3, the main model of the vLLM post, has 93 layers: 24 MLA layers keep per-token KV, and 69 KDA layers keep fixed-size state.

### Prefill and decode

A request runs in two phases. Prefill reads the whole prompt and computes the KV of every token in every layer. It processes the tokens in parallel, so compute limits it, and its cost grows with the prompt length. Decode then generates one token at a time. Each decode step reads the whole cache, so memory bandwidth limits it.

The time from sending a request to receiving its first token is the time to first token (TTFT). It is mostly the wait for a prefill slot plus prefill itself.

Large deployments often run the two phases on different GPUs. This is prefill and decode disaggregation (P/D). In the vLLM post, the prefill node sends each request's KV to the decode node over RDMA. Remote direct memory access (RDMA) lets a network card read and write another machine's memory without its CPU. In most tests the prefill node also hosts the KV pool. A cached prefix saves prefill work, so the cache belongs next to prefill.

The KV travels between the nodes through a KV connector, a vLLM plug-in that moves KV in and out of the engine. In the vLLM post's AMD setup, vLLM sends it with MoRI, the library that also holds the pool. vLLM's NixlConnector does the same job with [NIXL](https://github.com/ai-dynamo/nixl), the NVIDIA Inference Xfer Library, built for NVIDIA Dynamo and other inference frameworks. NIXL gives one API for moving data between GPU memory, host memory and storage. For each transfer it picks a backend, such as UCX for network transfers or GPUDirect Storage for drives ([NIXL overview](https://github.com/ai-dynamo/nixl/blob/main/docs/nixl.md)).

NIXL works best when each process registers its memory once at startup and sends its peers the metadata they need to reach that memory. After that, each transfer is an asynchronous NIXL read or write. By default the decode node reads the KV blocks from the prefill node after prefill finishes. A push mode instead lets the prefill node write the blocks into memory that the decode node set aside ([NixlConnector guide](https://docs.vllm.ai/en/latest/features/nixl_connector_usage.html), [push mode design](https://docs.vllm.ai/en/latest/design/nixl_kv_push_connector.html)).

### Prefix caching

If two prompts start with the same tokens, their KV for those tokens is identical, so the second prompt can reuse it. That reuse is prefix caching. vLLM implements it with a hash chain ([vLLM design doc](https://docs.vllm.ai/en/latest/design/prefix_caching.html)). It splits the KV into fixed-size blocks and names each full block by a hash of three inputs:

1. the hash of the parent block,
2. the tokens in the block,
3. extra keys, such as a LoRA ID or a per-tenant cache salt.

The parent hash chains in every earlier token. So two blocks with the same hash hold KV for the same prefix.

A new request hashes its own blocks and walks the chain from the first block. The lookup stops at the first hash that the cache does not hold ([`find_longest_cache_hit`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/single_type_kv_cache_manager.py)), and prefill computes only the rest (Figure 2). One consequence matters later. A change early in the prompt changes the hash of every block after it, so everything after the change misses. When GPU memory needs room, vLLM evicts cached blocks that no running request uses. It evicts the least recently used block first (LRU).

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/fig_prefix_blocks.png" width="2000" height="1043" class="pb-diagram" alt="Four prompts split into blocks. Turn 1 computes system prompt, tool definitions and user task, hashed k1, k2 = H(k1, tokens), k3 = H(k2, tokens). Turn 2 of the same session finds k1 to k3 and computes only the model reply and the tool result. Another session with the same system prompt and tools finds k1 and k2 and computes its different task. Turn 3 after a compaction finds k1 and k2, and the summary and everything after it are computed" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> Prefix caching in an agent loop. Each block's name covers its own tokens and, through the parent hash, every token before it. The reply in turn 2 is drawn as computed, as when its KV stays on a separate decode node. A single engine can also cache the full blocks of its own reply.<span class="pb-cap-src">Drawn by Wayne from vLLM's prefix caching design doc. Schematic: each real block holds a fixed number of tokens.</span></figcaption>
</figure>

The **hit rate** \(h\) is the share of prompt tokens whose KV came from a cache. In the vLLM post it counts hits in GPU memory and hits in the pool together. Prefill work is proportional to the rest, the miss rate \(1 - h\).

### Where else KV can live

GPU memory, the high-bandwidth memory (HBM) on the GPU package, is the fastest place for KV, and the smallest. NVIDIA describes four storage tiers for KV, G1 to G4: GPU HBM, system RAM, local SSDs and shared storage ([NVIDIA 2026](https://developer.nvidia.com/blog/introducing-nvidia-bluefield-4-powered-inference-context-memory-storage-platform-for-the-next-frontier-of-ai/)). Each tier down is larger and slower, and costs less per byte. The list prices in Worked example 7 show the gap: about $42 per GB of server DRAM against about $0.67 per GB of enterprise SSD.

This post uses three words for this, and keeps them apart:

1. A **tier** is a level of the hierarchy: GPU memory, host DRAM, SSD.
2. **Offloading** copies KV blocks out of GPU memory into a lower tier. The blocks then survive GPU eviction, and a later hit loads them back. In vLLM, a store implements the KV connector API to save and load those blocks.
3. A **pool** is such a store, with its own capacity and eviction policy. UMBP is one.

## Agents turn the KV cache into session state

### Every turn resends the conversation

An agent works on one task in a **session**. Each call to the model inside it is a **turn**. Each turn sends the whole history again: the system prompt, the tool definitions, every earlier message and tool result, and then the newest part.

The vLLM post replayed two recorded agent workloads on their recorded timing:

1. The **AgentX traces**: 393 Claude Code sessions that SemiAnalysis recorded for [AgentX](https://inferencex.semianalysis.com/infx/agentx), the agentic benchmark of its InferenceX suite. The median turn carries 142K input tokens.
2. The **kvlab corpus**: about 3,200 sessions of WEKA's own agent traffic, recorded over 40 days and published with kvlab, WEKA's agent replay benchmark. Its prompts are longer, with a median of 165K tokens in the replayed requests.

The vLLM post, citing AMD, reports that over 96% of the AgentX prompt tokens are a prefix that the server has already seen. So almost every token of an agent prompt is a possible hit, and the hit rate controls the cost of serving it.

**Throughput** in the vLLM post counts input and output tokens per second per GPU, as AgentX reports it. It averages over all 16 GPUs and counts cached prompt tokens too.

### Why one point of hit rate matters

!!! example "Worked example 2: the value of one point of hit rate"
    Take the 142K-token median turn.

    1. At \(h = 96\%\), prefill computes \(0.04 \times 142{,}000 = 5{,}680\) tokens.
    2. At \(h = 95\%\), prefill computes \(0.05 \times 142{,}000 = 7{,}100\) tokens.

    One point of hit rate adds 25% to prefill work. The work follows the miss rate, and a change from 4% to 5% is a 25% increase. CPU caches follow the same arithmetic. When hits are the norm, a small absolute change to the miss rate is a large relative change in work.

The vLLM post measured the effect on throughput (Figure 3). The authors ran Kimi-K3 at 70 sessions 42 times, with pools in DRAM, on NVMe and in both, at different sizes and settings. Across those runs, the hit rate alone explained 96% of the variance in throughput, or 92% without the one run with a 0.9 TB pool. Each extra point of hit rate added about 1,280 tokens per second per GPU, about 10% near a 95% hit rate.

Pools in DRAM, on NVMe and in both sit near the same line, so the medium explained little beyond the hit rate. The scatter around the line is still visible. Between 95.5% and 96%, runs spread from about 13,250 to 14,250 tokens per second, about 7.5%. The NVMe run with the default 4 GiB segment files sits furthest below the line, for a reason that the KV store section explains.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/hit-rate.png" width="1344" height="1030" alt="Scatter of 42 Kimi-K3 runs at 70 sessions: throughput per GPU rises along one line with the KV cache hit rate, R squared 0.96, from 9,851 tokens per second at 92.56% to about 14,200 near 96%, whatever the pool medium" loading="lazy" decoding="async">
  <figcaption><strong>Figure 3.</strong> Throughput follows the KV cache hit rate, whatever medium the pool uses: 42 runs of Kimi-K3 on vLLM at 70 sessions, AgentX traces.<span class="pb-cap-src">Source: <a href="https://vllm.ai/blog/2026-11-23-skip-the-dram-tier">AMD and Embedded LLM 2026</a>, Figure 3.</span></figcaption>
</figure>

Worked example 2 says one point costs 25% more prefill. Figure 3 says one point is worth 10% of throughput. A small model connects the two.

!!! example "Worked example 3: a cost model that links prefill work and throughput"
    Measure the GPU time of one request in units of *prefill the whole prompt*. The misses cost \(1 - h\). Everything else, mostly decode, costs a constant \(a\). Throughput is then proportional to \(1 / (a + 1 - h)\), and one point of hit rate changes it by a relative \(1 / (a + 1 - h)\) per unit of \(h\).

    1. Fit \(a\). The measured slope is 10% per point near \(h = 95\%\), so \(1 / (a + 0.05) = 10\), and \(a = 0.05\). At a 95% hit rate, the misses still take half the GPU time.
    2. Check it on Figure 3. From 92.56% to 96% the model predicts a ratio of \((0.05 + 0.0744) / (0.05 + 0.04) \approx 1.38\). The measured ratio is \(14{,}200 / 9{,}851 \approx 1.44\).
    3. Check it on Figure 6 below, a different corpus. From 90% to 41% the model predicts a fall of \(1 - 0.15 / 0.64 \approx 77\%\). The measurement fell 80%. For 93% against 52% it predicts \(0.53 / 0.12 \approx 4.4\) times, and the measurement was 5.1 times.

    The line in Figure 3 is the local tangent of this curve. The model is mine, and it ignores queueing, so treat it as a rough lens.

### Retention: how long a block survives

A hit needs the prefix to still be in a cache when the next turn arrives. Call the time a pool keeps a block after its last use the **retention** \(T\).

Take a full pool that stores every new block and evicts the least recently used one. A block leaves when \(C\) bytes of other blocks have moved ahead of it since its last use. New blocks arrive at the write rate \(R\), and each one moves ahead. So a block survives at most:

$$
T = \frac{C}{R}
$$

The formula rests on three assumptions:

1. The pool is full and \(R\) is steady.
2. \(R\) counts only new bytes. A hit writes nothing, because the hash finds the block already stored.
3. Nothing else evicts blocks early. The KV store section shows that segment cleaning breaks this one.

Under these assumptions \(C/R\) is an upper bound. Hits on older blocks also move them ahead of a block and push it out sooner.

For a FIFO pool, which evicts in write order, the formula is exact when \(T\) counts from the write. For LRU it is close when the blocks that get hits are a small share of \(C\). For Kimi-K3 at 96 sessions that share is about a tenth of a 1.8 TB pool (Worked example 6). So \(C/R\) overstates retention by at most about 10%. The vLLM post uses the same formula to size pools, and it is the most useful formula in this post.

Figure 4, panel A, draws it as a conveyor.

!!! example "Worked example 4: retention of a 1.8 TB pool"
    In the vLLM tests Kimi-K3 wrote between 2.3 and 4.6 TB of KV an hour, depending on load.

    1. At 4.6 TB/h: \(T = 1.8 / 4.6 \approx 0.39\) h, about 23 minutes.
    2. At 2.3 TB/h: \(T = 1.8 / 2.3 \approx 0.78\) h, about 47 minutes.
    3. At 70 sessions on the AgentX traces, \(R \approx 3.0\) TB/h, so \(T \approx 36\) minutes.
    4. At 96 sessions on the AgentX traces, \(R = 3.5\) TB/h, so \(T \approx 31\) minutes.

    Twice the pool gives twice the retention. Twice the traffic gives half.

### Reuse gaps and the miss curve

Whether half an hour is enough depends on the time between reuses. For each block that a later request reuses, measure the time since its last use. Call that time the **reuse gap**. A pool with retention \(T\) hits a block whose gap is at most \(T\) and misses it otherwise (Figure 4, panel B). So the extra miss rate of the pool is the share of reused tokens whose gap is longer than \(T\). It is the tail of the gap distribution.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/fig_reuse_gap.png" width="2000" height="1163" class="pb-diagram" alt="A. A full LRU pool drawn as a conveyor: new and reused KV enters at the newest end at rate R, and a block that nobody uses again reaches the oldest end and is evicted after about C over R. B. Three sessions on a 60 minute time line with a retention of 10 minutes: each turn is followed by a band of 10 minutes in which its KV is still in the pool; gaps of 8 minutes hit, gaps of 25 and 38 minutes miss" loading="lazy" decoding="async">
  <figcaption><strong>Figure 4.</strong> Retention and reuse gaps. A: a full LRU pool keeps a block for about \(C/R\) after its last use. B: a turn hits if it starts inside the retention band of the turn before it.<span class="pb-cap-src">Drawn by Wayne. Schematic: real pools hold blocks of many sessions, and the gaps here are made up.</span></figcaption>
</figure>

This is old theory in new units. Denning's working set model describes a program by the pages it used in a recent window ([Denning 1968](https://doi.org/10.1145/363095.363141)). Mattson and colleagues measured the stack distance of each reference in one pass over a trace. From that one pass they got the miss rate of an LRU cache of every size ([Mattson et al. 1970](https://doi.org/10.1147/sj.92.0078)).

Che, Tung and Wang showed why a single time describes an LRU cache well. Such a cache has a characteristic time, and it acts "roughly as a low-pass filter with its cutoff frequency equal to the inverse of the characteristic time" ([Che et al. 2002](https://doi.org/10.1109/JSAC.2002.801752)). Retention \(T\) plays the role of that characteristic time. Here the trace is a set of agent sessions, and the distance is in minutes.

Figure 5 shows the miss curve for the AgentX traces. The vLLM authors replayed the recorded timing of the traces through a model of an LRU pool. The baseline is a pool that never evicts. A pool that keeps KV for 1 minute misses about 14% more of the prompt tokens. At 5 minutes the extra misses are 4%, at 36 minutes 1.0%, at 1 hour 0.7%, at 3.2 hours 0.27% and at 24 hours 0.03%. Agents wait for tools, builds and people, so the tail is long.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/retention.png" width="1344" height="1030" alt="Log-log curve from the AgentX traces: extra prompt tokens that miss against how long the pool keeps KV, about 14% at 1 minute, 4% at 5 minutes, 1.0% at 36 minutes, 0.7% at 1 hour, 0.27% at 3.2 hours and 0.03% at 24 hours" loading="lazy" decoding="async">
  <figcaption><strong>Figure 5.</strong> The miss curve: how long KV stays in the pool sets the hit rate. A model of an LRU pool on the recorded timing of the AgentX traces.<span class="pb-cap-src">Source: <a href="https://vllm.ai/blog/2026-11-23-skip-the-dram-tier">AMD and Embedded LLM 2026</a>, Figure 6.</span></figcaption>
</figure>

!!! example "Worked example 5: reading the miss curve"
    1. The first minutes give the largest gain. From 1 to 5 minutes, the extra misses fall by about 10 points. A 5 minute lifetime is a common default for API prompt caching, and it still sits on the steep part of the curve.
    2. The tail still has value. The vLLM post estimates that a day of retention instead of 31 minutes removes about 1% of prompt tokens from the misses. By the fit in Figure 3, that is worth roughly 10% of throughput. The authors note that this estimate chains two fitted models, and that they checked the retention model only between 36 minutes and one hour.
    3. The model predicted the gain from a larger pool. For growth from 1.8 TB to 3.0 TB it predicted 0.34% of prompt tokens, and the measurement found 0.32%.

### Load shrinks retention, and misses feed on themselves

\(T = C / R\) has a consequence under load. More open sessions write more KV per hour into the same capacity, so retention falls exactly when the system is busiest. A tier that is large enough at light load can fall onto the steep part of the miss curve at peak.

Two effects make the fall steeper than a smooth slide along the miss curve.

1. **The live set.** At any moment the open sessions have prefixes that they will reuse within minutes. Call those prefixes the live set. If \(C\) is smaller than the live set, LRU evicts prefixes that are about to be reused, and the hit rate collapses. Denning's working set describes the same condition for pages. Operating systems call the result thrashing. Above the live set, the second regime begins, and the miss curve decides.
2. **Feedback loops.** The vLLM post explains its steepest fall this way: "each miss causes more misses: a recompute holds up the prefill node, the queue grows, sessions wait longer between turns, and their KV must survive longer in the pool." The queue stretches the reuse gaps, so the same retention covers less of them. A second loop runs through the write rate. Every miss is computed, and every computed block is written, so \(n = N(1 - h)\) and \(R \approx n \times b\). Fewer hits mean more writes, and more writes mean a shorter \(T\). At light load both loops settle. Near the edge they can run away, and the hit rate falls off a cliff.

!!! example "Worked example 6: does the live set fit?"
    1. A dense model in GPU memory. Assume one server with eight 80 GB GPUs, 640 GB in all. A model of Llama 3 70B's shape takes about 140 GB of weights in BF16. That leaves about 500 GB for KV, minus activations. At 46.5 GB per median agent turn (Worked example 1), about 10 sessions fit. A server that runs dozens of sessions sits in the first regime, whatever the miss curve says.
    2. Kimi-K3 in a 1.8 TB pool. One median turn holds \(142{,}000 \times 13{,}824 \approx 1.96\) GB of MLA KV. At 96 sessions the live set is about 190 GB, a tenth of the pool, before KDA checkpoints. The pool sits in the second regime, where retention and the miss curve decide.

    (My arithmetic. The server in item 1 is an assumption for illustration.)

Figure 6 shows both regimes in the measurements. With GPU memory alone, Kimi-K3's hit rate fell from 90% at 32 sessions to 41% at 48 sessions, and throughput fell 80%. A 1.5 times rise in load cannot move a smooth curve that far, so the live set and the loops are at work. A 1.0 TB DRAM pool held 88% at 48 sessions but fell to 52% at 70, where its median TTFT reached 743 s. A 4.6 TB NVMe pool, spread over the drives of both nodes, held 93% at 70 sessions. Its throughput was 5.1 times that of the 1.0 TB DRAM pool.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/load-sweep.png" width="1344" height="1080" alt="Throughput per GPU against concurrent sessions on the kvlab corpus: GPU memory only collapses past 32 sessions to a 41% hit rate at 48; a 1.0 TB DRAM pool falls to 52% at 70; a 4.6 TB NVMe pool keeps 93% and 8,813 tokens per second per GPU, 5.1 times the DRAM pool's 1,725" loading="lazy" decoding="async">
  <figcaption><strong>Figure 6.</strong> Smaller tiers collapse as sessions grow. A 4.6 TB NVMe pool holds up. Kimi-K3 on vLLM, kvlab corpus, one prefill node and one decode node.<span class="pb-cap-src">Source: <a href="https://vllm.ai/blog/2026-11-23-skip-the-dram-tier">AMD and Embedded LLM 2026</a>, Figure 5.</span></figcaption>
</figure>

Now put the steps together. Agent prompts are almost all prefix, so the hit rate sets the cost. The hit rate depends on retention through the miss curve, as long as the live set fits. Retention is capacity divided by write rate, and the write rate rises with the misses. The rest of the post is about two goals: make \(C\) large and cheap, and make \(R\) small.

## Why the KV ends up on SSD

### Two ways to pay for retention

Turn the retention formula around. The capacity you need is \(C = R \times T\). The price model of that capacity decides which medium wins.

**DRAM is priced by the bytes it holds.** Its cost is \(p_{\text{DRAM}} \times R \times T\), which grows in a straight line with retention. Twice the retention costs twice the DRAM.

**SSD is priced by the bytes written to it.** Flash cells wear out with writes. So each drive has an endurance rating \(E\) in drive writes per day (DWPD). The rating tells how many times a day you can overwrite the whole drive during its warranty period.

Two sizes now matter, and they can differ: the capacity of the pool \(C\), and the total capacity of the drives under it \(D\). The drives take \(24\text{ h} \times R / D\) drive writes a day. To stay within the rating:

$$
D \;\ge\; \frac{24 \text{ h} \times R}{E}, \qquad C = R \times T \;\le\; D
$$

When the pool fills its drives (\(C = D\)), the drive writes a day are \(24/T\), with \(T\) in hours. A pool that keeps a day writes each drive once a day.

Read the two bounds together. Below a retention of \(24/E\) hours, wear sets the drive budget, and the pool can grow to fill the drives at no extra cost. Above it, capacity sets the budget, as with DRAM. For 1 DWPD drives the threshold is a day. For 3 DWPD drives it is 8 hours.

In the wear-bound range the SSD bill is \(p_{\text{SSD}} \times 24R/E\). Set it equal to the DRAM bill and solve for the retention where the two meet:

$$
T_\times = \frac{24 \text{ h}}{E} \times \frac{p_{\text{SSD}}}{p_{\text{DRAM}}}
$$

\(R\) cancels. The crossover depends only on the two prices and the rating, so you can redo it with your own prices.

The comparison rests on three assumptions:

1. The load runs around the clock for five years. The vLLM post states this for its cost figures, which also leave out power, rack space and the servers that hold the drives.
2. Wear follows the average write rate, while retention follows the peak. With a steady load the two are equal.
3. Each byte the pool writes is written once on the flash. Write amplification inside the drive would raise the wear.

!!! example "Worked example 7: the price of retention for Kimi-K3"
    The vLLM post uses list prices of November 13, 2026: $42.15 per GB of DDR5 server memory and $666.04 per TB of enterprise SSD. A drive rated for one write a day takes 1,825 writes in five years. So each TB written uses about $0.36 of drive. At 96 sessions Kimi-K3 writes \(R = 3.5\) TB an hour, about 83 TB a day (3.5 is rounded).

    1. The crossover is \(T_\times = 24 \text{ h} \times 666.04 / 42{,}150 \approx 0.38\) h, about 23 minutes. Add the DRAM buffers that the NVMe pool keeps (about $3,400), and the vLLM post gets about 24 minutes, 1.4 TB at this write rate.
    2. A 1.8 TB DRAM pool costs about $76,000 and keeps 31 minutes.
    3. Drives rated for one write a day must add up to about 83 TB to absorb the writes. Filled, they keep a day of KV. Over five years the pool costs about $59,000, including the DRAM buffers.
    4. A 1.8 TB NVMe pool that is replaced as it wears out costs about the same, because it takes the same writes. Drives that hold exactly 1.8 TB would take about 46 writes a day and last about 40 days. That is about 46 replacements in five years, and the price leaves out the work of each swap.
    5. A day in DRAM would take 83 TB of DRAM, about $3.5 million.

    Below about 24 minutes of retention, DRAM is the cheaper pool. Above that point NVMe is cheaper, and up to a day a larger NVMe pool costs nothing extra.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/cost.png" width="1344" height="1120" alt="Log-log chart of five-year cost against retention for Kimi-K3 writing 3.5 TB an hour: the DRAM line rises from about $30,000 at 12 minutes to $3.5 million for a day; the NVMe line stays flat at about $59,000 up to a day, then rises with capacity" loading="lazy" decoding="async">
  <figcaption><strong>Figure 7.</strong> DRAM pays for every hour of KV it holds. NVMe pays for what it writes, until capacity sets the price past a day. The source computed this chart from list prices.<span class="pb-cap-src">Source: <a href="https://vllm.ai/blog/2026-11-23-skip-the-dram-tier">AMD and Embedded LLM 2026</a>, Figure 7.</span></figcaption>
</figure>

I think this reframing is the most useful idea in the vLLM post. It moves the question from the speed of the medium to the price of an hour of retention. For DRAM that price grows with the hours. For SSD it follows the write rate.

### Hiding SSD latency

A cheaper medium helps only if its slower reads stay out of TTFT. Three facts explain why they mostly did in these tests.

First, compare with the right alternative. Without a large SSD pool, the KV that only such a pool can keep would be gone. So the fair comparison for an SSD hit is a recompute. MoRI's guide has a single-request test with a 128K-token prefix (Kimi-K2.6 under SGLang, eight drives, six of them on a second node). The first token came 0.45 s after a DRAM hit, 0.84 s after an NVMe hit and 7.7 s after a recompute. An SSD hit costs about 0.4 s more than a DRAM hit, and saves about 7 s against a miss.

Second, a busy engine hides the load. vLLM's KV connector API lets a connector load KV asynchronously. The scheduler holds a request back until its KV arrives, and schedules other requests meanwhile. On a busy prefill node a request waits for a prefill slot anyway. A load hides when that wait is at least as long as the load. On DeepSeek-V4-Pro at 64 sessions, a load took 0.80 s from DRAM and 0.85 s from NVMe, a difference of 0.05 s. It finished about 2 s before the request's prefill started (Figure 8, panel A).

The vLLM tests ran deep in this regime. On the AgentX traces at 70 sessions, the median TTFT was about 5 s and the 90th percentile (p90) was 16 to 23 s. At 96 sessions the median was about 24 s.

Third, pools of the same size with the same eviction rules keep the same KV, so they hit the same blocks. The vLLM post compared Kimi-K3 on the AgentX traces six times: three loads on two sets of machines. The hit rates of the DRAM and NVMe pools differed by at most 0.08% of prompt tokens, and throughput stayed within 1%.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/fig_timeline.png" width="2000" height="1079" class="pb-diagram" alt="Two timelines from two setups. A, busy engine, DeepSeek-V4-Pro on vLLM at 64 sessions: a DRAM load of 0.80 s and an NVMe load of 0.85 s both finish inside the wait for a prefill slot, so the first token comes at the same time. B, idle engine, Kimi-K2.6 on SGLang, one request with a 128K-token prefix: the first token comes 0.45 s after a DRAM hit, 0.84 s after an NVMe hit and 7.7 s after a recompute" loading="lazy" decoding="async">
  <figcaption><strong>Figure 8.</strong> Where an SSD load goes: inside the queue wait on a busy engine, on the critical path on an idle one. The two panels come from different setups.<span class="pb-cap-src">Drawn by Wayne from the numbers in AMD and Embedded LLM 2026. In panel A, only the load widths are to scale.</span></figcaption>
</figure>

The result has five limits.

1. An idle engine has no queue to hide a load in, so the extra 0.4 s lands on the first token (Figure 8, panel B).
2. A service that keeps its queue short sits between the two panels. The tests do not cover that middle regime.
3. In the same-size runs GPU memory served most hits, so the pool served at most 16% of prompt tokens. The vLLM post did not compare the two media where the pool serves most of them.
4. Every model in these tests keeps little KV per token: Kimi-K3 about 14 KB and DeepSeek-V4-Pro about 5.5 KB, both with FP8 KV. A dense model loads many times more bytes per hit (Worked example 9 and the data path section).
5. Most results are single runs. Repeats of one configuration on one pair of machines varied by 0.3% to 0.45%, and on one cluster by about ±2.5%. Read differences of a few percent with care.

### The industry reached the same answer

Several providers now say in public that they keep KV for longer than a few minutes, and some say where.

- DeepSeek's API has cached prompt prefixes ["on a distributed disk array"](https://api-docs.deepseek.com/news/news0802) since August 2024. It [clears an unused cache](https://api-docs.deepseek.com/guides/kv_cache) "usually within a few hours to a few days". Its [DeepInfer](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md) serving stack keeps KV in the 3FS file system on roughly 100 PiB of SSD. The time to live is 3 days for agent traffic and 7 days for chat (Figure 9).
- OpenAI's extended prompt caching keeps prefixes for up to 24 hours by ["offloading the key/value tensors to GPU-local storage when memory is full"](https://developers.openai.com/api/docs/changelog) ([November 13, 2025](https://openai.com/index/gpt-5-1-for-developers/)).
- Google's Gemini 4 models can store evicted implicit cache prefixes ["in encrypted durable storage (SSD) for up to 12 hours"](https://aistudio.google.com/docs/changelog) (December 4, 2026).
- NVIDIA's [CMX platform](https://developer.nvidia.com/blog/introducing-nvidia-bluefield-4-powered-inference-context-memory-storage-platform-for-the-next-frontier-of-ai/) adds "a new G3.5 layer, an Ethernet-attached flash tier optimized specifically for KV cache" (March 16, 2026). The hardware section places it in the hierarchy.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/deepinfer-architecture.png" width="1727" height="911" alt="DeepSeek's DeepInfer architecture: user requests pass through DeepSeek Recipe and an entrypoint to prefill, decode and vision encoder load balancers; prefill and decode services exchange KV, and both read from and write to an external KVCache storage built on 3FS" loading="lazy" decoding="async">
  <figcaption><strong>Figure 9.</strong> DeepSeek's DeepInfer: prefill and decode services keep KV in an external 3FS store.<span class="pb-cap-src">Source: <a href="https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md">DeepSeek, DeepInfer deployment Q&amp;A</a>.</span></figcaption>
</figure>

## What every layer must change, top down

When KV lives on storage for hours, no single component can keep it alone. The vLLM team draws agentic serving as three planes (Figure 10):

1. a control plane that routes and schedules requests,
2. an execution plane that generates tokens,
3. a data plane that keeps KV caches warm and close to compute.

Figure 1 splits the same stack into seven layers. In its terms, the control plane covers the API and routing layers. The execution plane covers the engine and the model. The data plane covers the KV store, the data path and the hardware. Each section below takes one layer, from the top. Each asks the same four questions: what problem the layer sees, what mechanism solves it, what the numbers show, and what the mechanism costs.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/vllm-agentx-planes.png" width="1999" height="856" alt="Three planes for agentic serving: a control plane for large-scale prefill and decode deployment with session routing, cache affinity and P/D disaggregation; an execution plane that generates tokens fast with parallelism, kernels and speculative decoding; and a data plane that keeps KV caches warm and close with a hybrid KV manager, a KV connector and a distributed KV cache pool" loading="lazy" decoding="async">
  <figcaption><strong>Figure 10.</strong> The vLLM team's view of agentic serving: three planes, one of them only for keeping KV warm.<span class="pb-cap-src">Source: <a href="https://vllm.ai/blog/2026-09-08-vllm-agentx">vLLM Team 2026</a>, Figure 3.</span></figcaption>
</figure>

### Application and API: retention becomes a contract

**The problem.** The best possible eviction policy removes the block whose next use lies furthest in the future ([Belady 1966](https://doi.org/10.1147/sj.52.0078)). No cache knows the future, so LRU guesses from the past. For agents the guess fails in a specific way. When a turn ends, a session that waits for a long tool call looks exactly like a session that is finished. A vLLM RFC states the problem: "vLLM cannot distinguish a temporarily idle but valuable agent context from a prefix that will never be used again" ([#52113](https://github.com/vllm-project/vllm/issues/52113)).

**The mechanism.** The application knows which sessions will come back, and it controls whether their prefixes stay valid. Three mechanisms follow.

The first is a stable prefix. Retention helps only if the next prompt matches the stored prefix token for token. One changed block changes every hash after it (Figure 2, last row). The providers give the same advice. Anthropic: "Place static content (tool definitions, system instructions, context, examples) at the beginning of your prompt" ([prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)). OpenAI: "Append new messages rather than rewriting earlier turns. Summarization, compaction, or context truncation can change the prefix and reset cache reuse" ([prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)).

An agent that puts a timestamp at the top of its system prompt starts each turn with a cold prefix. Reordering its tools or compacting its history does the same.

The second is priced retention. API providers now sell cache lifetimes.

| Provider | Default lifetime | Longer option | Price of a cache write |
|---|---|---|---|
| [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) | 5 minutes | 1 hour | 1.25 times base input for 5 minutes, 2 times for 1 hour |
| [OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching), GPT-5.6 and later | 30 minutes | 12 hours (Responses API) | 1.25 times for 30 minutes, 2.5 times for 12 hours |
| [Google](https://aistudio.google.com/docs/caching), Gemini 4 | 5 minute minimum from January 12, 2027 | evicted prefixes kept on SSD for up to 12 hours | 1.25 times from January 12, 2027 |
| [DeepSeek](https://api-docs.deepseek.com/guides/kv_cache) | best effort | cleared within hours to days | no separate write price |

A longer lifetime costs more per write. That matches a cache held in memory, where each extra hour holds capacity. The SSD arithmetic above suggests that extra hours can be nearly free once a pool sits on flash. I read the price gap two ways. Short lifetimes may be served from tiers priced like memory. And a paid lifetime is a promise, while a pool offers only best effort. The providers do not publish their tiers, so this is my reading.

The third is a retention hint inside the server. vLLM v0.35.0 (December 8, 2026) added best-effort retention leases to its CPU offload tier ([#70151](https://github.com/vllm-project/vllm/pull/70151)). An orchestrator can send a `cpu.retain` hint for the KV that a request used. The lease lasts 300 seconds by default and 3,600 seconds at most, and the orchestrator can release or invalidate it later. The design RFC treats hints as recommendations, because they "come from a remote orchestrator and are not capacity-aware". Retained chunks stay evictable. So a hint can lower the hit rate under pressure, but it can never block new stores ([#69888](https://github.com/vllm-project/vllm/issues/69888)).

**The cost.** Retention that one tenant pays for is capacity that other KV cannot use. Leases that are too generous push out new KV, which is why vLLM keeps leased chunks evictable.

My view: these mechanisms move retention out of the cache's private policy and into an interface between the application and the server. I expect that interface to matter more than any single eviction algorithm, because only the application knows the future.

### Routing: send the turn to its KV, or make the KV reachable

**The problem.** A hit happens only where the KV is. With many replicas, the next turn of a session can land on a replica that never saw the session.

**The mechanism.** There are two options, and they combine.

Session affinity sends the next turn of a session back to the replica that served the last turn. On AgentX, the vLLM team tried to balance requests by queue depth, running tokens or KV utilization. All of these policies ["underperformed simple session-aware sticky routing"](https://vllm.ai/blog/2026-09-08-vllm-agentx). A move forces a KV transfer even when a shared pool holds the prefix: "The transfer is asynchronous and overlaps with computation, but it is not free."

A shared pool makes KV reachable from every replica. DeepSeek's 3FS store, [Mooncake Store](https://vllm.ai/blog/2026-05-06-mooncake-store) in vLLM and the L3 tier of [SGLang HiCache](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx) keep KV where other instances can read it. HiCache copies the CPU cache layout on purpose. Its GPU tier (L1) and host memory tier (L2) are private to each instance, like a core's L1 and L2. Its storage tier (L3) is shared across instances when the backend spans them, like a shared L3.

**The cost.** Pure affinity creates hot spots, because ["affinity concentrates traffic on cache-warm endpoints"](https://llm-d.ai/blog/sticky-until-saturated-token-aware-routing). So [llm-d 1.0](https://llm-d.ai/blog/llm-d-v1.0-state-of-the-art-inference-ready-for-day-2) keeps a conversation on the replica that holds its KV until that replica is saturated, and then routes by load. A shared pool frees the router, but each hit that is not local pays for a network transfer. In practice the two options stack. The router keeps locality first, and the pool serves the turn when the replica is busy or has dropped the prefix.

### Inference engine: hide the load, keep the whole state

**Hiding the load.** The asynchronous connector hides a load behind the queue. DeepInfer adds a second method, layer-wise loading. A separate process fetches KV from 3FS into host shared memory. The engine then copies the KV into GPU memory one layer at a time while the forward pass runs. The next layer loads while the current layer computes.

The vLLM post built layer-wise loading into vLLM for Kimi-K3. On an idle engine it served a single pool hit 14% to 55% faster, for example 0.91 s against 1.32 s. Under load it matched the asynchronous load, because "the loading request starts sooner, and the rest of the batch waits by as much." Overlap inside a batch helps only when the GPU has idle time. Under load, the time one request saves, the others lose.

**Keeping the whole state.** The three kinds of layer state from the background section change what it means for a prefix to be cached:

1. A per-token KV layer (full attention or MLA) can resume at any block boundary.
2. A linear attention layer can resume only where the engine saved a checkpoint.
3. A sliding window layer needs the window that ends at the resume point.

A turn can resume only at a point where every layer type has its state. vLLM's [offloading guide](https://github.com/vllm-project/vllm/blob/main/docs/features/kv_offloading_usage.md) states the rule: "a hybrid prefix is reusable only up to a boundary where every group has a residency".

The rule bites when a turn shares only part of an earlier prompt. An agent that only appends shares the whole earlier prompt, and a checkpoint at its end is enough. Three patterns share only part:

1. compaction or truncation, which rewrites the history (Figure 2, last row),
2. subagents and parallel sessions, which share a system prompt and some context with a parent and then diverge,
3. retries and edits, where a client resends an earlier prompt with a change.

Figure 11 applies the rule to such a turn.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/fig_hybrid_resume.png" width="2000" height="1268" class="pb-diagram" alt="Turn 2 shares turn 1's tokens up to a red line where the history was edited. A full attention layer has KV blocks along the whole prompt, grey after the red line. With setting A, the default, the KDA layer has saved state only at the end of turn 1, after the line, so turn 2 cannot resume. With setting B, saves every 7,168 tokens, the last save before the red line marks the resume point, shown as a blue line: turn 2 reuses everything before it and recomputes the shared tokens between the blue and red lines. A sliding window layer needs the window that ends at the blue line, which bounded replay recomputes approximately" loading="lazy" decoding="async">
  <figcaption><strong>Figure 11.</strong> Where a hybrid model can resume a prefix: the last point before the turns diverge where every layer type has its state. The model is hypothetical. It combines KDA and MLA layers like Kimi-K3 with a sliding window like DeepSeek-V4.1-Flash.<span class="pb-cap-src">Drawn by Wayne from AMD and Embedded LLM 2026 and the DeepInfer Q&amp;A. Schematic positions.</span></figcaption>
</figure>

!!! example "Worked example 8: checkpoint spacing on Kimi-K3"
    Kimi-K3 has 93 layers: 69 KDA layers and 24 MLA layers. By default vLLM keeps a KDA checkpoint at the end of each prompt. A turn that shares only part of an earlier prompt finds no checkpoint before the point where the two prompts diverge, so it recomputes.

    1. A checkpoint every 7,168 tokens (`--prefix-cache-retention-interval 7168`) raised the hit rate from 91.4% to 95.6%. Throughput rose 33%, from 5,113 to 6,791 tokens per second per GPU (kvlab corpus, 8 sessions, DRAM pool).
    2. Checkpoints are writes. Even at vLLM's default spacing, they were more than half of Kimi-K3's NVMe writes on the AgentX traces.

    Denser checkpoints raise \(h\) and raise \(R\) at the same time. The test in item 1 shows only the gain. The vLLM post does not report how much the denser checkpoints raised \(R\), and at 8 sessions on a DRAM pool, retention did not bind. On an NVMe pool under load, the spacing is a trade between hit rate and retention, and the cost side is still unmeasured.

Sliding window layers allow a cheaper method. DeepSeek-V4.1-Flash's window is only 128 tokens, so DeepInfer's bounded replay keeps no window checkpoints. On a hit it recomputes the last 128 tokens and limits their attention to the replayed span. A query at position \(i\) sees only keys from \(\max(s, i - 127)\) to \(i\), where \(s\) is where the replay starts. DeepSeek says this "yields an approximate SWA KV cache". In exchange, "The cost of recomputation is thereby reduced to a constant, independent of context length and layer count" ([DeepInfer Q&amp;A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)).

The method trades exactness for a fixed cost. In the vLLM post it gave 2.2 times the throughput of a window checkpoint every 2K tokens (DRAM pool, 288 sessions, kvlab corpus).

vLLM's hybrid KV cache manager keeps all these state types in GPU memory in one block pool with one page size. Memory then moves between the types as the workload changes (Figure 12).

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/hybrid-kv-cache-manager.png" width="1999" height="844" alt="vLLM's hybrid KV cache allocator: one uniform page size, the least common multiple of the full attention, sliding window and linear attention block sizes, and a single shared block pool that allocates on demand between token-proportional full attention blocks and fixed-per-request sliding window and linear attention blocks" loading="lazy" decoding="async">
  <figcaption><strong>Figure 12.</strong> One page size and one block pool for full attention, sliding window and linear attention state.<span class="pb-cap-src">Source: <a href="https://vllm.ai/blog/2026-09-08-vllm-agentx">vLLM Team 2026</a>, Figure 4.</span></figcaption>
</figure>

This answers the second of the two questions from the opening. All models share the connector interface. The model's layer types decide what a connector must store, and where a turn can resume.

### KV store: old storage ideas on a new workload

The pool reuses four ideas from storage systems, and it adds a fifth property that storage systems rarely have. Each idea solves a problem that appears once the pool sits on flash.

**1. DRAM only buffers writes and stages reads.** In the NVMe pool of the vLLM post, new KV lands in a 64 GB DRAM write buffer. The buffer moves blocks on to the drives as it fills. For a hit on the drives, the pool reads the block into a 16 GiB staging buffer. It reads with direct I/O, which bypasses the operating system's page cache (the data path section explains why). The engine loads the block from there (Figure 13).

The pool keeps about 80 GB of DRAM, under 5% of the pool, against 1.8 TB for the DRAM pool it matched. The buffer absorbs bursts and serves the newest blocks. It does not try to hold the live set.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/datapath.png" width="1344" height="844" alt="Two data paths on the prefill node: a DRAM pool where the vLLM prefill engine saves and loads KV from a 1.8 TB UMBP pool in host memory; and an NVMe pool where the engine saves KV to a 64 GB DRAM write buffer that writes 256 MiB segment files to 1.8 TB of NVMe, and drive hits are read with direct I/O into a 16 GiB staging buffer" loading="lazy" decoding="async">
  <figcaption><strong>Figure 13.</strong> Where the pool sits, with a DRAM pool and with an NVMe pool. In the NVMe pool, DRAM only buffers writes and stages reads.<span class="pb-cap-src">Source: <a href="https://vllm.ai/blog/2026-11-23-skip-the-dram-tier">AMD and Embedded LLM 2026</a>, Figure 2.</span></figcaption>
</figure>

**2. Writes become a log.** UMBP only appends. It writes each block at the end of a segment file, and evicting a block frees no space by itself. Space comes back only when UMBP deletes a whole file.

The log-structured file system uses the same design ([Rosenblum and Ousterhout 1992](https://doi.org/10.1145/146941.146943)), and it brings the same cleaning problem. Before the cleaner deletes a file, it must deal with the live data in it. A file system copies live data forward. UMBP can evict it instead, because KV can be recomputed (idea 5). UMBP picks the files with the fewest live blocks and the least recent use. The file is still the unit, so its size decides how much useful KV leaves with the stale KV (Figure 14).

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/fig_segments.png" width="2000" height="700" class="pb-diagram" alt="A. One large file of 16 blocks, 6 of them live: deleting it to reclaim space evicts all 6 live blocks. B. The same 16 blocks split into four small files with 2, 0, 1 and 3 live blocks: the cleaner picks the file with 0 live blocks and frees a quarter of the space without losing any live KV" loading="lazy" decoding="async">
  <figcaption><strong>Figure 14.</strong> In an append-only pool the file is the unit of reclamation, so smaller files lose less live KV per byte freed. Panel A frees 16 blocks and loses 6 live ones. Panel B frees 4 and loses none, and its next pick would lose 1 of 4.<span class="pb-cap-src">Drawn by Wayne from AMD and Embedded LLM 2026. Schematic block counts.</span></figcaption>
</figure>

With the default 4 GiB files, each freed file threw away KV that sessions still used. The authors changed only one setting, to 256 MiB files. At 70 sessions, Kimi-K3's hit rate rose from 94.45% to 95.65%. TTFT p90 fell from 63.0 s to 21.3 s, and throughput rose 15.6%. NVMe went from 12.8% behind DRAM to 0.8% ahead. Smaller files cost more open files.

In terms of the formulas, segment cleaning lowers the effective capacity \(C\), because it evicts live KV early. Smaller segments give some of that capacity back.

**3. Two cache levels must share what they see.** GPU memory and the pool form two cache levels. The pool holds copies of blocks that GPU memory also holds, so the arrangement is inclusive. GPU memory serves the hottest prefixes itself, and the pool never sees those reads. To the pool's LRU the hottest blocks look cold, so it evicts them first. When GPU memory later drops one of them, the pool's copy is already gone (Figure 15, top).

The damage is larger than one block. Without the GPU's reads, the pool sees each block only when it is written, so its LRU acts like FIFO in write order. For a long session the oldest writes are the start of its prompt: the system prompt, the tools, the first turns. Those blocks are the head of the session's hash chain. The lookup stops at the first missing hash. So when the pool evicts the head, every later block of the session becomes unreachable, even though it is still on the drives. I think this explains why touch, below, cut the tail latency so much.

Storage researchers met the same problem between client caches and disk array caches. Che, Tung and Wang modelled two LRU caches in a row as "a tandem of low-pass filters" ([Che et al. 2002](https://doi.org/10.1109/JSAC.2002.801752)). The lower cache sees only what the upper one misses. Wong and Wilkes showed that an inclusive pair acts only as large as the larger of the two caches. They proposed exclusive caching, where a block lives at one level only. When the client evicts a block, a DEMOTE operation passes it down to the array ([Wong and Wilkes 2002](https://www.usenix.org/legacy/publications/library/proceedings/usenix02/wong.html)).

UMBP keeps the inclusive copies and removes the blind spot with touch. vLLM's connector reports each GPU prefix hit to the pool, and the pool marks those blocks as recently used (Figure 15, bottom). On Kimi-K3 at 70 sessions, touch cut the 99th percentile TTFT (p99) from 70 to 77 s down to 35 to 43 s. It also added 2.1% and 3.9% to throughput in two tests.

The vLLM post does not say why UMBP stays inclusive. Two reasons seem likely to me. The prefill engine writes every block it computes to the pool anyway, so the copy exists from the start. Demotion would add writes at the moment GPU memory is under pressure. And GPU memory is small next to the pool, so the copies cost little capacity.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/fig_touch.png" width="2000" height="1013" class="pb-diagram" alt="Two sequences across five steps. Without touch: GPU computes block X and the pool stores a copy; later turns hit X in GPU memory and the pool sees no reads; the pool evicts X first; GPU memory later evicts X; the next turn misses and recomputes X. With touch: each GPU hit is reported to the pool, which marks X recently used, keeps it and evicts colder KV, so the next turn hits X in the pool" loading="lazy" decoding="async">
  <figcaption><strong>Figure 15.</strong> Two cache levels, one blind spot: the pool never sees the hits that GPU memory serves, unless the engine reports them.<span class="pb-cap-src">Drawn by Wayne from AMD and Embedded LLM 2026.</span></figcaption>
</figure>

**4. Writes need admission.** On SSD every write spends endurance, and \(R\) sets both retention and wear. So the choice of what to store becomes a policy.

Sometimes a later turn resumes from a KDA checkpoint and moves well past it. The connector can then mark that checkpoint as replaced. UMBP drops a replaced checkpoint when it leaves the DRAM buffer, and does not move it to NVMe.

This cut NVMe writes by 53% at 70 sessions, with 1.8 TB of DRAM in front of the drives. Writes fell from 2.26 to 1.05 TB an hour, and the hit rate stayed the same. TTFT p99 rose from 38 s to 62 s, and throughput fell 1.0%. The vLLM post does not explain the p99 rise, and these are single runs. Behind a small write buffer, fewer checkpoints get replaced before they reach NVMe, so the saving is smaller.

vLLM's own offloading connector exposes admission and eviction as settings ([offloading guide](https://github.com/vllm-project/vllm/blob/main/docs/features/kv_offloading_usage.md)):

1. `store_threshold` sets how many lookups a block needs before the connector offloads it.
2. `offload_prompt_only` skips decode blocks.
3. `eviction_policy` selects LRU or ARC. ARC, the adaptive replacement cache, balances recency against frequency and adapts the balance to the workload ([Megiddo and Modha 2003](https://www.usenix.org/conference/fast-03/arc-self-tuning-low-overhead-replacement-cache)).

**5. KV is soft state.** The tokens are the source of truth, and the KV can always be recomputed from them. So a store can drop any block it doubts: one that fails a checksum, one written by another model version, one on a failed drive. A local NVMe pool needs no replication, because losing a drive costs recompute time and no data. The same property lets the cleaner evict live blocks. Two duties come with this freedom.

1. The key must name everything that shapes the KV. vLLM's hash covers the tokens and extra keys such as a LoRA ID. A store that keeps KV for days outlives deployments, so its key must also change when the weights or the KV format change.
2. Corruption must be loud. A wrong block is worse than a missing one, because the model reads it without complaint. LMCache has an open report of this on a hybrid model: "about 1 multi-turn session in 750 is silently corrupted" ([#6778](https://github.com/LMCache/LMCache/issues/6778)).

### Model: bytes per token set the write rate

**The problem.** \(R \approx n \times b\). At the same traffic, the model's architecture sets how fast a pool fills and wears. Worked example 1 showed a dense model at 320 KiB per token.

**The mechanism.** Each architectural lever shrinks one term of the KV formula, or removes per-token KV from some layers:

1. Compressed KV. MLA stores one latent vector per token and layer (background section).
2. Fewer bits. FP8 KV stores each value in one byte, half of BF16. DeepSeek-V4.1-Flash goes down to FP4.
3. A fixed-size state. Linear attention layers keep a running state whose size does not grow with the prompt.
4. Short windows and cross-layer sharing. Sliding window layers need only their window, and some designs reuse the KV of one layer in other layers.

!!! example "Worked example 9: the same traffic on two models"
    Kimi-K3 keeps about 14 KB of KV per token. The vLLM post gives the breakdown: 576 bytes in each of its 24 MLA layers with FP8 KV, \(576 \times 24 = 13{,}824\) bytes. Its 69 KDA layers keep fixed-size state. A dense GQA model like Llama 3 70B keeps 320 KiB per token in BF16, or 160 KiB in FP8.

    Pick a traffic level that matches the measurements. At 96 sessions Kimi-K3 writes 3.5 TB an hour, and checkpoints are more than half of it. So its KV alone is below about 1.75 TB an hour, about 127 million tokens at 13,824 bytes each. Take a round 100 million prompt tokens computed per hour, one hour of retention, and ignore checkpoints:

    1. Kimi-K3: \(10^8 \times 13{,}824\) bytes \(\approx 1.4\) TB written per hour, so a 1.4 TB pool keeps an hour.
    2. The dense model in BF16: \(10^8 \times 327{,}680\) bytes \(\approx 32.8\) TB per hour, about 9 GB/s of sustained writes. The same hour takes 32.8 TB, and at equal capacity every drive wears about 24 times faster.

    (My arithmetic. The ratio compares Kimi-K3 in FP8 with the dense model in BF16. In FP8 the dense model is about 12 times heavier.)

The vLLM post states the consequence: "A dense model without MLA stores many times more and would need that much more drive bandwidth." DeepSeek pushes in the other direction. The [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) paper combines cross-layer KV reuse with FP4 KV caching. That brings its global KV footprint in HBM to 890 bytes per token, roughly a quarter of DeepSeek-V4-Flash's. Bounded replay then brings the persistent footprint, the part kept on SSD or in host memory, to roughly an eighth.

**The cost.** None of these levers changes how long a user pauses. They shrink \(R\) and leave the reuse gaps as they are. The hybrid levers also bring back the checkpoint trade from the engine section.

### Data path: when loading beats recomputing

**The problem.** A load is worth it only if it is faster than a recompute. For a prefix of \(P\) tokens:

$$
t_{\text{load}} \approx t_0 + \frac{P \times b}{B}, \qquad t_{\text{recompute}} \approx \frac{P}{v}
$$

Here \(t_0\) is the fixed cost of a lookup and a transfer setup. \(B\) is the bandwidth of the load path, and \(v\) is the prefill speed. Both times grow with \(P\), so the slopes decide. Loading wins for long prefixes only if \(b / B < 1 / v\), that is, if

$$
B > b \times v
$$

The path must move a token's KV faster than prefill computes it. When that holds, loading wins above the break-even prefix:

$$
P^{*} = \frac{t_0}{1/v - b/B}
$$

On long prompts, prefill slows per token, because attention compares every token with every earlier one. That bends the recompute line upward and helps loading, so the linear condition is the conservative one.

!!! example "Worked example 10: three models on one load path"
    Take \(v \approx 16{,}600\) tokens per second, from the 7.7 s recompute of 128K tokens in MoRI's test. Assume \(B = 5\) GB/s and \(t_0 = 0.2\) s. These are values for illustration.

    1. Kimi-K3, \(b = 13{,}824\) bytes: \(b \times v \approx 0.23\) GB/s, far below \(B\). \(P^{*} = 0.2 / (60.2 - 2.8)\,\mu\text{s} \approx 3{,}500\) tokens. A 142K agent prefix is about 40 times longer.
    2. A dense 70B model in FP8, \(b = 163{,}840\) bytes: \(b \times v \approx 2.7\) GB/s. \(P^{*} \approx 7{,}300\) tokens.
    3. The same model in BF16, \(b = 327{,}680\) bytes: \(b \times v \approx 5.4\) GB/s, above \(B\). Loading never beats recompute on this path. A 128K prefix holds about 42 GB, about 8.4 s to load against 7.7 s to recompute.

    Each model prefills at its own speed, so in practice \(v\) differs too. The condition still shows where SSD offload gets hard: heavy KV, fast prefill and a slow path.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/fig_breakeven.png" width="2000" height="1166" class="pb-diagram" alt="Time against prefix length from 0 to 32K tokens. Recompute rises from zero along a red line. A load line for 14 KB per token starts at 0.2 s and stays almost flat, crossing the recompute line near 3.5K tokens. A load line for 160 KiB per token crosses near 7.3K tokens. A load line for 320 KiB per token starts above recompute and rises faster, so it never crosses" loading="lazy" decoding="async">
  <figcaption><strong>Figure 16.</strong> Load against recompute as the prefix grows. Loading wins only where its line falls below the recompute line, and only if its slope is smaller.<span class="pb-cap-src">Drawn by Wayne. Illustration with the assumed values of Worked example 10.</span></figcaption>
</figure>

The py-kvcache study of vLLM with NVMe found the losing case on one setup: "on an H100 the average request falls below the break-even point". The authors concluded that "External KV caching should therefore be treated as a setup specific admission decision" ([Kanichai et al. 2026](https://arxiv.org/abs/2609.11744)).

**The mechanism.** The same study found that "cache performance depends on transfer granularity, intermediate memory use, and when transfers enter the request schedule, not only on device bandwidth." Real data paths address those three factors:

1. Direct I/O. UMBP reads its segment files with direct I/O through io_uring, the asynchronous I/O interface of Linux. The reads bypass the page cache, the DRAM cache that Linux keeps of recently read files. A pool that claims to have no DRAM tier must make sure that the page cache does not act as one.
2. Fewer copies. vLLM v0.35.0 added [GPUDirect Storage](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) for its filesystem tier, which lets a drive move data straight into GPU memory. DeepInfer copies KV from host memory to the GPU with GPUDirect RDMA. The CUDA copy engine performs poorly on many small KV block copies. An RDMA network card can fill the PCIe link without using GPU compute.
3. Transfers between machines. GPUDirect RDMA lets a network card read and write GPU memory directly. Mooncake uses it to move KV "without using SMs or staging through CPU memory" ([Mooncake Store](https://vllm.ai/blog/2026-05-06-mooncake-store)). The [vLLM recipes](https://github.com/vllm-project/recipes/blob/main/SCHEMA.md) list NIXL, Mooncake and MoRI-IO as connectors for moving KV between prefill and decode nodes.

**The cost.** Each of these methods adds a platform dependency: file systems that support direct I/O, drivers for GPUDirect, RDMA networks. Admission is the cheap safety net. Do not offload KV that will not pay back its transfer.

### Hardware: endurance becomes the budget

At the bottom of the stack, the price model of the medium sets the design. For DRAM the budget is capacity. For SSD the budget is endurance. The vLLM test pool sat on two 3.84 TB drives rated for one write a day. At 96 sessions the drives took about 11 drive writes a day (\(84 / 7.68\)), "enough to use up its rated life in about five and a half months." The 1.8 TB pool did not fill its 7.68 TB of drives, so the wear follows \(R / D\), with \(D\) the drive capacity.

The remedies are more drives or fewer writes. That is why write admission and smaller KV per token matter as much as raw capacity. The authors plan to spread the writes over more SSDs with a distributed version of the pool.

Vendors are adding tiers for this load. In NVIDIA's hierarchy, local SSDs (G3) belong to one node, which makes them hard to share. Shared storage (G4) is built for durability and sits off the critical path. NVIDIA's G3.5 flash tier sits between them and, in NVIDIA's words, "acts as the agentic long-term memory of the AI infrastructure pod". Since KV is soft state, a tier for it can trade the durability of G4 for speed.

### Across layers: isolation and privacy

KV is derived from the prompt. A store that keeps it for days holds user data for days, and the retention and deletion promises that cover prompts also cover the KV. Three mechanisms appear in the sources.

1. Isolation. vLLM can salt the hash of the first block with a per-request `cache_salt`, "ensuring that only requests with the same salt can reuse cached KV blocks". The design doc names the threat: "timing-based attacks where an adversary could infer cached content by observing latency differences" ([vLLM design doc](https://docs.vllm.ai/en/latest/design/prefix_caching.html)).
2. A louder timing signal. For a long prefix a hit and a miss differ by seconds (0.84 s against 7.7 s in MoRI's test). An SSD pool keeps prefixes for hours. Both make a shared prefix easier to probe, so in my view salting matters more on SSD.
3. Encryption at rest. Google keeps evicted prefixes "in encrypted durable storage (SSD)".

## Putting it together

### A worked sizing example

The vLLM post ends with a method to size a pool. Here is the method applied to the numbers in this post, with both bounds computed before the choice.

!!! example "Worked example 11: size a pool for Kimi-K3 at 96 sessions"
    1. **Measure the write rate.** Run the load and read how many TB the pool writes per hour, at peak and on average. Here \(R = 3.5\) TB/h. The cost figures assume this load around the clock, so peak and average are equal.
    2. **Compute the wear bound.** \(D \ge 24 \text{ h} \times R / E\): 84 TB of drives at \(E = 1\), or 28 TB at \(E = 3\). (Worked example 7 says 83 TB, because the vLLM post uses the unrounded write rate.)
    3. **Read your miss curve.** Measure the reuse gaps of your own traffic. On the AgentX curve, 31 minutes leaves about 1% extra misses, 1 hour 0.7%, 3.2 hours 0.27% and a day 0.03%.
    4. **Compute the capacity bound.** \(C = R \times T\). One hour needs 3.5 TB.
    5. **Take the larger bound.** At \(E = 1\) the 84 TB of drives already hold a day. Let the pool fill them: \(T \approx 24\) h at no extra drive cost. At \(E = 3\) the 28 TB hold 8 hours, between the 3.2 hour and one day points of the curve.
    6. **Estimate the throughput.** A day instead of 31 minutes removes about 1% of prompt tokens from the misses. By the fit in Figure 3, that is worth roughly 10% of throughput. That is the vLLM post's estimate, and it chains two fitted models.
    7. **Check the bandwidth.** 3.5 TB an hour is about 1 GB/s of sustained writes, plus the reads of every pool hit. In the same-size runs, reads peaked at about 0.64 GB/s.
    8. **Compare with DRAM.** One hour in DRAM is 3.5 TB, about $147,500 at $42.15 per GB. A day is about $3.5 million. The NVMe pool costs about $59,000 over five years.
    9. **Check the scale.** The largest NVMe pool in the vLLM post was 4.6 TB, across two nodes. An 84 TB pool is arithmetic, and the authors plan a distributed version of the pool for it.

    (Steps 2 to 8 are my arithmetic on the rules and prices of the vLLM post.)

### The chain, as a loop

The whole stack serves one chain of dependencies:

$$
\begin{aligned}
&\text{throughput rises with } h, \qquad h \text{ follows } m(T), \qquad T = \frac{C}{R},\\
&R \approx n \times b, \qquad n = N(1-h)
\end{aligned}
$$

The last link closes the chain into a loop (Figure 17). Each layer controls one link:

1. The application decides which KV deserves retention, keeps its prefixes stable, and pays for retention.
2. The router decides whether a hit is local.
3. The engine hides the load and decides which state to save.
4. The store decides what survives, what gets written, and how much capacity cleaning wastes.
5. The model sets the bytes per token.
6. The data path sets the break-even point against a recompute.
7. The hardware sets the price of an hour.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/agentic-kv/fig_chain_loop.png" width="2000" height="974" class="pb-diagram" alt="A loop of four quantities: hit rate h feeds prefill work n through the misses, n feeds the write rate R through b, R feeds retention T through C over R, and T feeds h through the miss curve. Throughput rises with h. Inputs from outside the loop: the application, routing and engine set which KV is kept and where; hardware and the KV store set the capacity C; the model sets b. Under load the loop feeds itself: fewer hits, more writes, shorter retention, and misses also lengthen the queue, which stretches the reuse gaps" loading="lazy" decoding="async">
  <figcaption><strong>Figure 17.</strong> The chain behind every layer, drawn as a loop. Each layer of Figure 1 sets one input.<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

### The two questions, answered

1. **Why nothing got worse on SSD.** Pools of the same size and policy keep the same blocks, so they hit the same tokens. The hit rate decides throughput. The extra read time hid in the queue of a busy engine. And GPU memory served most hits, so the pool's reads were a small share of the work. The answer holds for busy engines, small-KV models and pools that serve a minority of hits. Outside those conditions it is still open.
2. **Whether every model needs its own offloading design.** The interface is shared, because every model goes through the same connector. The model decides what the connector must store (KV, checkpoints, windows), where a turn can resume, and how many bytes each token costs.

### What is still open

1. The middle regime between an idle engine and a saturated one.
2. Pools that serve most of the prompt tokens. DeepSeek-V4-Pro's pool does beyond 64 sessions, serving 64% to 86% of prompt tokens, but its DRAM against NVMe comparisons stop at 64 sessions.
3. Dense models. No test here loads 160 to 320 KiB per token.
4. Wear. A small pool on 1 DWPD drives at 96 sessions uses up its rated life in about five and a half months.
5. Hybrid models make checkpoints both a cost and a correctness risk.
6. Benchmarks. SemiAnalysis's AgentX benchmark caps the idle time of each stream at 5 minutes and lists SSD offloading as ["a fast follow"](https://newsletter.semianalysis.com/p/agentx-inferencexv3-does-cuda-moat). The vLLM post replayed the same traces on their recorded timing, but each run measures one hour after 37 to 46 minutes of warmup. Gaps of several hours appear only in the miss curve model.
7. Defaults. The [vLLM recipes](https://github.com/vllm-project/recipes/blob/main/SCHEMA.md) site offers the simple CPU offload on every model. The tiered options, including MoRI UMBP, render "only on recipes that list it as `verified`", which means an end-to-end run with that option on that model.

## Exercises

1. A pool of 4 TB takes 2 TB of new KV an hour. Estimate its retention, and say whether the estimate is high or low.
2. The hit rate falls from 97% to 96%. By how much does prefill work grow?
3. With the cost model of Worked example 3 (\(a = 0.05\)), estimate the throughput gain from a hit rate of 96% to 97%.
4. Drives are rated 3 DWPD, and the pool writes 1 TB an hour around the clock. How many TB of drives keep the wear within the rating? What retention do they give if the pool fills them?
5. A model keeps 64 KiB of KV per token, and prefill runs at 20,000 tokens per second. What bandwidth must the load path exceed for loading to win on long prefixes?
6. Without touch, why does a pool lose whole sessions, and not just single blocks?

??? success "Answers"
    1. \(T \le C / R = 2\) hours. It is an upper bound, because hits on other blocks also push a block toward eviction.
    2. The miss rate goes from 3% to 4%, so prefill work grows by a third.
    3. \((0.05 + 0.04) / (0.05 + 0.03) \approx 1.125\), about 12.5% more throughput.
    4. \(D \ge 24 \times 1 / 3 = 8\) TB. Filled, the pool keeps \(8 / 1 = 8\) hours, which is the \(24/E\) threshold.
    5. \(b \times v = 65{,}536 \times 20{,}000 \approx 1.3\) GB/s.
    6. The pool sees a block only when it is written, so it evicts the oldest writes first. Those are the head of each long session's hash chain. The lookup stops at the first missing hash, so every later block of the session becomes unreachable.

## Citation

> Chiu, Wayne. (Dec 2026). Why agents put the KV cache on SSD, and what every layer must change. wayne.is-a.dev. https://wayne.is-a.dev/blog/agentic-kv-cache-on-ssd/

## References

1. AMD and Embedded LLM. [Skip the DRAM Tier: MoRI UMBP Runs the Agentic KV Cache on NVMe](https://vllm.ai/blog/2026-11-23-skip-the-dram-tier). vLLM Blog, November 23, 2026.
2. SemiAnalysis. [AgentX Methodology and Datasets](https://inferencex.semianalysis.com/infx/agentx). InferenceX.
3. SemiAnalysis. [AgentX, InferenceXv3: Does CUDA Moat Hold up in Agentic Inferencing?](https://newsletter.semianalysis.com/p/agentx-inferencexv3-does-cuda-moat) August 24, 2026.
4. vLLM Team. [vLLM x AgentX: Optimizing for Real-World Agentic Serving](https://vllm.ai/blog/2026-09-08-vllm-agentx). vLLM Blog, September 8, 2026.
5. vLLM. [Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html), design document.
6. vLLM. [RFC: Session-Aware KV Cache Hints for Agentic Workloads](https://github.com/vllm-project/vllm/issues/52113), #52113. [RFC: CPU Offloading Tier: Best-Effort KV Hint Retention](https://github.com/vllm-project/vllm/issues/69888), #69888. [[KV Offload] Add best-effort CPU KV hint retention leases](https://github.com/vllm-project/vllm/pull/70151), #70151.
7. vLLM. [KV offloading usage guide](https://github.com/vllm-project/vllm/blob/main/docs/features/kv_offloading_usage.md) and [v0.35.0 release notes](https://github.com/vllm-project/vllm/releases/tag/v0.35.0).
8. llm-d. [Sticky Until Saturated: Token-Aware Routing in llm-d](https://llm-d.ai/blog/sticky-until-saturated-token-aware-routing), August 17, 2026, and [llm-d v1.0](https://llm-d.ai/blog/llm-d-v1.0-state-of-the-art-inference-ready-for-day-2), October 20, 2026.
9. vLLM Team. [Serving Agentic Workloads at Scale with vLLM x Mooncake](https://vllm.ai/blog/2026-05-06-mooncake-store). vLLM Blog, May 6, 2026.
10. SGLang. [HiCache design](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_design.mdx).
11. DeepSeek. [DeepSeek V4.1 Flash Inference Deployment Q&amp;A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md). [Context Caching on Disk](https://api-docs.deepseek.com/news/news0802), August 2, 2024. [KV cache guide](https://api-docs.deepseek.com/guides/kv_cache).
12. DeepSeek-AI. [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969). arXiv 2609.19969, 2026.
13. DeepSeek-AI. [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434). arXiv 2405.04434, 2024.
14. Anthropic. [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).
15. OpenAI. [Prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching), [API changelog](https://developers.openai.com/api/docs/changelog) and [Introducing GPT-5.1 for developers](https://openai.com/index/gpt-5-1-for-developers/), November 13, 2025.
16. Google. [Gemini API context caching](https://aistudio.google.com/docs/caching) and [changelog](https://aistudio.google.com/docs/changelog).
17. NVIDIA. [Introducing NVIDIA BlueField-4-Powered CMX Context Memory Storage Platform for the Next Frontier of AI](https://developer.nvidia.com/blog/introducing-nvidia-bluefield-4-powered-inference-context-memory-storage-platform-for-the-next-frontier-of-ai/). March 16, 2026.
18. LMCache. [[Bug][MP][Hybrid] Rare silent session corruption: restore ends in a prompt chunk stored after decoding began (GDN, align mode)](https://github.com/LMCache/LMCache/issues/6778), #6778, open.
19. Kanichai, De Matteis and Trivedi. [Building py-kvcache: A Performance Characterization of External KV Caching for vLLM with NVMe SSDs](https://arxiv.org/abs/2609.11744). arXiv 2609.11744, 2026.
20. Llama Team, AI at Meta. [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783). arXiv 2407.21783, 2024.
21. vLLM. [Recipes schema](https://github.com/vllm-project/recipes/blob/main/SCHEMA.md).
22. Belady. [A study of replacement algorithms for a virtual-storage computer](https://doi.org/10.1147/sj.52.0078). IBM Systems Journal, 1966.
23. Denning. [The working set model for program behavior](https://doi.org/10.1145/363095.363141). Communications of the ACM, 1968.
24. Mattson, Gecsei, Slutz and Traiger. [Evaluation techniques for storage hierarchies](https://doi.org/10.1147/sj.92.0078). IBM Systems Journal, 1970.
25. Che, Tung and Wang. [Hierarchical Web caching systems: modeling, design and experimental results](https://doi.org/10.1109/JSAC.2002.801752). IEEE Journal on Selected Areas in Communications, 2002.
26. Rosenblum and Ousterhout. [The design and implementation of a log-structured file system](https://doi.org/10.1145/146941.146943). ACM Transactions on Computer Systems, 1992.
27. Wong and Wilkes. [My cache or yours? Making storage more exclusive](https://www.usenix.org/legacy/publications/library/proceedings/usenix02/wong.html). USENIX Annual Technical Conference, 2002.
28. Megiddo and Modha. [ARC: A Self-Tuning, Low Overhead Replacement Cache](https://www.usenix.org/conference/fast-03/arc-self-tuning-low-overhead-replacement-cache). USENIX FAST, 2003.
