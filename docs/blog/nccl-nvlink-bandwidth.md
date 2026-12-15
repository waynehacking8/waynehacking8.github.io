---
description: "Measured NCCL collectives on an 8x H100 NVSwitch host: why 366 GB/s does not help tiny TP-decode messages."
date: "2026-05-31"
updated: "2026-12-15"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/nccl-cube.webp"
tags:
  - NCCL
  - Distributed
  - NVLink
  - LLM Serving
---

# Where tensor-parallel inference hits the NVLink wall

*2026-05-31 · updated 2026-12-15 · GPU / distributed systems*

<figure class="pb-article-hero">
  <img src="/assets/blog/nccl-cube.webp" alt="NVIDIA NCCL communication stack visualization" loading="eager" decoding="async">
  <figcaption>NCCL communication stack<span class="pb-cap-inline"><span class="pb-cap-dot"> · </span><a href="https://developer.nvidia.com/blog/enabling-fast-inference-and-resilient-training-with-nccl-2-27/">Source: NVIDIA Developer</a></span></figcaption>
</figure>

The large-message number is **366 GB/s**. It is also the wrong number for tensor-parallel decode (layers split across GPUs, one token generated at a time).

I measured NCCL (NVIDIA's multi-GPU communication library) on an 8× H100 80 GB SXM5 NVSwitch (the switch chip joining the GPUs) host. The main sweep used a four-GPU slice, and the scaling runs used 2, 4 and 6 GPUs. All-reduce (a collective where every GPU gets the combined data) reaches 77% of the measured 478 GB/s per-GPU unidirectional NVLink (NVIDIA's GPU-to-GPU link) budget. Decode lives below 64 KB. There the same collective sits on a roughly **23 μs launch/protocol floor**[^repo]. Multiply that floor by two collectives and 80 layers, and bandwidth is no longer the bottleneck.

The post shows the measurements and a two-term latency model that explains the gap. It then covers what moved the floor (CUDA Graphs, which launch many GPU operations in one CPU call) and what did not (symmetric memory). It ends with a checklist and exercises for an inference design review.

## Peak bus bandwidth against the NVLink budget

The harness drives NVIDIA’s `nccl-tests`. It records the topology and NCCL tuning logs, then parses every sweep into committed CSV/JSON artifacts.[^nccl-tests] On the four-GPU NCCL 2.18.3 run:

| Collective| Peak bus bandwidth| NVLink-budget share| Small-message floor|
| --- | ---: | ---: | ---: |
| all-reduce | 366 GB/s | 77% | 22.7 μs |
| all-gather | 344 GB/s | 72% | 16.8 μs |
| reduce-scatter | 350 GB/s | 73% | 21.4 μs |

The host has 18 NVLinks per GPU at 26.562 GB/s each, so the comparison budget is $18\times26.562\approx478$ GB/s in one direction. That figure is a link budget. It makes no claim about end-to-end application throughput.

## A two-term latency model

For one collective, a useful first-order model is

$$
T_{\text{collective}}(M) \approx \alpha + \frac{M}{B_{\text{eff}}},
\tag{1}
$$

where $M$ is payload size, $\alpha$ is the launch/protocol floor, and $B_{\text{eff}}$ is measured bandwidth. The model assumes $\alpha$ and $B_{\text{eff}}$ stay constant over the sizes of interest. If a decoder executes $k$ collectives in each of $L$ layers, its communication time per token is approximately

$$
T_{\text{comm/token}} \approx
Lk\left(\alpha + \frac{M_{\text{token}}}{B_{\text{eff}}}\right).
\tag{2}
$$

Equation (2) assumes the collectives run one after another and do not overlap with compute.

For an 80-layer model with two all-reduces per layer, a 23.1 μs quiet-box floor alone costs about

$$
80\times2\times23.1\ \mu\text{s}=3.70\ \text{ms/token}.
\tag{3}
$$

That is a hard ceiling of roughly 270 tokens/s before attention, GEMMs, sampling, or any other work. More large-message bandwidth barely moves it, because $M_{\text{token}}$ is too small for the second term to dominate.

## `busbw` is not always physical link traffic

`nccl-tests` reports algorithm bandwidth (`algbw`) and a ring-normalized bus bandwidth. For all-reduce on $N$ ranks, the displayed normalization is

$$
B_{\text{bus}} = B_{\text{alg}}\frac{2(N-1)}{N}.
\tag{4}
$$

That conversion describes Ring traffic well. It becomes misleading when the tuner selects NVLS (NVLink SHARP), which reduces data inside NVSwitch. In the scaling run, displayed peak `busbw` rose from 365 GB/s at four GPUs to 443 GB/s at six. The tuning logs show Ring at 2 and 4 GPUs and NVLS at 6. The six-GPU algorithm bandwidth was 266 GB/s, and physical per-link traffic was closer to that value than to 443.[^scaling-report]

NVLS still helped: pinned NVLS delivered **21% more algorithm bandwidth** than pinned Ring at six GPUs (266 vs 220 GB/s). The mechanism was less link traffic through in-switch reduction. No fabric exceeded its measured budget.

## CUDA Graphs reduce the fixed term

On the controlled quiet-box rerun, eager (one CPU launch per operation) all-reduce settled at 23.1 μs while CUDA-Graph capture settled at 13.7 μs. In Equation (3), that changes the communication floor from 3.70 ms/token to 2.19 ms/token, or from about 271 to 456 tokens/s before compute.[^latency-report]

Graphs also removed the long-tail spikes seen in eager mode. An earlier shared-box run had an 82 μs spike that I initially blamed on other NVSwitch tenants. The quiet-box rerun produced a similar spike at a different message size while the graph path remained flat. That rejected the original attribution. The tail came from host-side eager launch jitter, and fabric contention did not cause it.

This correction matters more than a clean chart. A benchmark should make it possible to disprove its own explanation.

## Symmetric memory raised bandwidth and left the floor unchanged

NCCL 2.29.2 adds symmetric buffer registration (each GPU registers matching buffers so peers can access them directly). On the same four-GPU slice it did **not** produce the advertised class of small-message latency gain for this path:[^symmetric-report]

| Configuration| Small-message floor| BusBW at 16 MB|
| --- | ---: | ---: |
| NCCL 2.18.3 eager reference| 23.3 μs | 247 GB/s |
| NCCL 2.29.2 eager | 25.1 μs | 248 GB/s |
| NCCL 2.29.2 eager + symmetric | 23.6 μs | 329 GB/s |
| NCCL 2.29.2 graph | 16.3 μs | 238 GB/s |
| NCCL 2.29.2 graph + symmetric | 19.7 μs | 300 GB/s |

Registration raised large-message bandwidth by 33% (247→329 GB/s) but left the eager floor near 23 to 25 μs. On this intra-node small-message path, launches dominate. A zero-copy data path cannot remove a kernel launch.

## What to carry into an inference design review

1. Quote **latency at the model’s actual message size** next to peak bandwidth.
2. Keep `algbw`, normalized `busbw`, and physical traffic separate when the algorithm is not Ring.
3. Capture decode collectives in a CUDA Graph before concluding the fabric is slow.
4. Record topology, versions, tuner decisions, and raw logs. NCCL version changes can move results even on identical hardware.
5. Rerun surprising tails under controlled host load, then update the explanation when the evidence rejects it.

Tensor-parallel decode issues hundreds of small, ordered collectives per token. Once their fixed launch cost dominates, reducing launch count and scheduling overhead matters more than raising peak large-message bandwidth.

→ Raw logs, CSVs, attribution scripts, and reproduction commands:
[github.com/waynehacking8/nccl-collectives-bench](https://github.com/waynehacking8/nccl-collectives-bench)

## Exercises

1. A 32-layer model runs two all-reduces per layer, with the 13.7 μs CUDA-Graph floor. Estimate the communication time per token and the token rate it caps.
2. At six GPUs the displayed `busbw` was 443 GB/s and the algorithm bandwidth was 266 GB/s. Use Equation (4) to check that the two numbers agree.
3. Take $\alpha = 23.1$ μs and $B_{\text{eff}} = 366$ GB/s in Equation (1). At what payload does the transfer term equal the floor? Compare it with a 64 KB decode message.
4. In the symmetric-memory table, which row has the lowest small-message floor? Treat that floor as the cost of each collective, and take 80 layers with two collectives each. What ceiling does it set?

??? success "Answers"
    1. $32\times2\times13.7\ \mu\text{s}\approx0.88$ ms per token, which caps decode near 1,140 tokens/s before compute.
    2. $N=6$ gives $2(N-1)/N=10/6$, and $266\times10/6\approx443$ GB/s. The displayed number is the Ring normalization of the algorithm bandwidth. It does not show extra link traffic.
    3. $M=\alpha B_{\text{eff}}=23.1\ \mu\text{s}\times366\ \text{GB/s}\approx8.5$ MB. A 64 KB message needs about 0.18 μs of transfer time, under 1% of the floor.
    4. NCCL 2.29.2 graph, at 16.3 μs. For 160 collectives per token, $160\times16.3\ \mu\text{s}\approx2.6$ ms, or about 383 tokens/s before compute.

## Citation

> Chiu, Wayne. (May 2026). Where tensor-parallel inference hits the NVLink wall. wayne.is-a.dev. https://wayne.is-a.dev/blog/nccl-nvlink-bandwidth/

## References

[^repo]: [NCCL collectives benchmark repository](https://github.com/waynehacking8/nccl-collectives-bench), the primary artifact for hardware state, raw results, analysis scripts, and current conclusions.
[^nccl-tests]: [NVIDIA/nccl-tests](https://github.com/NVIDIA/nccl-tests), the canonical benchmark driven by the harness.
[^scaling-report]: [Algorithm-attributed scaling report](https://github.com/waynehacking8/nccl-collectives-bench/blob/main/results/scaling_attributed/report.md), including pinned Ring/NVLS arms and captured tuner logs.
[^latency-report]: [TP latency report](https://github.com/waynehacking8/nccl-collectives-bench/blob/main/results/tp_latency_report.md), comparing eager, CUDA Graph, shared-box, and quiet-box measurements.
[^symmetric-report]: [NCCL symmetric-memory report](https://github.com/waynehacking8/nccl-collectives-bench/blob/main/results/symmetric/report.md), with NCCL 2.29.2 registered/unregistered raw runs and caveats.
