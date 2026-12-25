---
description: "A model split over several GPUs stops 160 times per token to add up results. Measured on H100: the start of each stop costs the time, and link speed hardly matters."
date: "2026-05-31"
updated: "2026-12-25"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/nccl-cube.webp"
hero: nccl
tags:
  - NCCL
  - Distributed
  - NVLink
  - LLM Serving
---

# Why a Faster Link Barely Speeds Up a Model Split over GPUs

A large language model is often too big or too slow for one GPU. **Tensor parallelism** cuts every layer into slices and gives each GPU one slice. All GPUs then work on the same token at once, which makes each token faster. In return they have to talk, because each GPU ends its part with only a partial result. The parts must be added up before the next step can start.

This adding up is called an **all-reduce**: every GPU puts in its partial result, and every GPU gets the total. A typical model needs two of them in every layer, so a model with 80 layers stops 160 times for each token it writes.

The data travels over NVLink, NVIDIA's fast connection between GPUs, and NCCL, NVIDIA's communication library, runs the exchange. The number people quote for both is bandwidth, the amount of data moved per second. When I measured them on a server with eight H100 GPUs, bandwidth hardly mattered for writing tokens. The messages are so small that nearly all the time goes into **starting** each all-reduce, which takes about 23 microseconds[^repo]. For 160 of them that adds up to 3.7 milliseconds per token, however much the link can carry.

Launching many operations with one call cut that start by about 40%. Letting the GPUs read each other's memory directly, which NVIDIA advertises for small messages, did not.

<figure class="pb-article-hero">
  <img src="/assets/blog/nccl-cube.webp" alt="NVIDIA NCCL communication stack visualization" loading="lazy" decoding="async">
  <figcaption>NCCL communication stack<span class="pb-cap-inline"><span class="pb-cap-dot"> · </span><a href="https://developer.nvidia.com/blog/enabling-fast-inference-and-resilient-training-with-nccl-2-27/">Source: NVIDIA Developer</a></span></figcaption>
</figure>

## Where this sits in a model server

There are three common ways to spread a model over GPUs, and they talk in different amounts:

| Way to use more GPUs | What each GPU holds | What has to be sent |
| --- | --- | --- |
| Copies of the model | The whole model | Nothing between copies |
| Pipeline parallelism | Some of the layers | One handover from each group of layers to the next |
| Tensor parallelism | A slice of every layer | A combined result, usually twice in every layer |

Of these three, only tensor parallelism makes a single token faster, and it is also the one that talks most. This post looks at that talk during **decode**, the phase in which the model writes its answer one token at a time.

In decode, each all-reduce carries the numbers for one new token of each running request. For a single request that is [8 KB with Llama 3 8B and 32 KB with Llama 3 405B](https://github.com/waynehacking8/nccl-collectives-bench/blob/main/results/tp_latency_report.md). While the model reads a long prompt, the messages are far larger, and there bandwidth does count.

The all-reduce itself can also be done in several ways. In a **ring**, the GPUs pass pieces around and each one adds its share. With [NVLink SHARP](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/), which NCCL calls NVLS, the switch between the GPUs does the adding. The model server vLLM has [its own version](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/custom_all_reduce.py), in which the GPUs read each other's memory. I measured the first two through NCCL, so the 23 microseconds are the price of NCCL on this server, and another way over the same links may cost less.

## With large messages, the link does its job

NVIDIA's test program, `nccl-tests`[^nccl-tests], sends messages of growing size and reports the speed of each. NVIDIA rates the links of one H100 at [450 GB/s in each direction](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/). With four GPUs and NCCL 2.18.3, large messages used about four fifths of that. The table gives **bus bandwidth**, the program's estimate of the traffic on the links.

| Operation | What it does | Best bus bandwidth | Share of 450 GB/s | Time for a tiny message |
| --- | --- | ---: | ---: | ---: |
| all-reduce | adds up, everyone gets the total | 366 GB/s | 81% | 22.7 μs |
| all-gather | collects, everyone gets all parts | 344 GB/s | 76% | 16.8 μs |
| reduce-scatter | adds up, each gets one part of the total | 350 GB/s | 78% | 21.4 μs |

(The reports in the repository divide by 478 GB/s, the slightly higher link speed that `nvidia-smi` shows, so their shares are lower.)

For decode, the last column counts. However small the message gets, the time does not fall below about 17 to 23 microseconds when the CPU launches each operation on its own, as it did here.

## With small messages, the start is everything

The time of one all-reduce has two parts. The **start** is about the same for every small message. Much of it is the CPU launching the work on each GPU, as the test with CUDA Graphs below shows. What the rest is made of, I did not measure. The **transfer** grows with the message and equals its size divided by the **algorithm bandwidth**, the speed at which whole messages get finished. For an all-reduce on four GPUs that speed peaks at 243 GB/s. The bus bandwidth of 366 counts what the links carry. In a ring of four, the message is cut into four quarters. Each GPU sends three quarters while the sums are formed and three more while the result goes round. That is 1.5 times the message, and 1.5 times 243 is about 366.

Take a message of 64 KB, larger than any of the decode messages above. At 243 GB/s its transfer takes 0.27 microseconds, while the start takes 23.1, more than eighty times as long. The two only become equal at about 5.6 MB.

For a whole token, a model of 80 layers makes 160 starts of 23.1 microseconds, or **3.70 milliseconds**. Even if all computing took no time, the model could write at most about 270 tokens per second for one request. A link twice as fast would leave that limit almost where it is.

This estimate assumes that the all-reduces run one after another and do not overlap with the computing. An engine that overlaps them would lose less.

## Starting many operations at once cuts the start

Normally the CPU launches each operation on its own, which is called eager mode. A **CUDA Graph** records a whole series of operations once and launches it with a single call. On a quiet machine this had a clear effect[^latency-report]:

| Way to launch | One small all-reduce | 160 of them | Limit before any computing |
| --- | ---: | ---: | ---: |
| One at a time | 23.1 μs | 3.70 ms | 271 tokens/s |
| CUDA Graph | 13.7 μs | 2.19 ms | 456 tokens/s |

The graph also removed sudden slow moments. In an early run on a shared machine, a few message sizes took 65 to 71 microseconds, and I suspected the traffic of other users on the same NVLink switch. When I repeated the test on a quiet machine, such spikes came back, one of them at 82 microseconds, so other users could not be the cause. The graph runs stayed flat both times, which points to the CPU launching the work.

## Shorter data paths do not help the start

NCCL 2.29.2 can let GPUs read each other's memory directly, without a copy in between. NVIDIA calls this symmetric memory and advertises lower delay for small messages. On the same four GPUs I did not see that gain[^symmetric-report]:

| Setup | Time for a tiny message | Bus bandwidth at 16 MB |
| --- | ---: | ---: |
| NCCL 2.18.3, one at a time | 23.3 μs | 247 GB/s |
| NCCL 2.29.2, one at a time | 25.1 μs | 248 GB/s |
| NCCL 2.29.2, one at a time, symmetric memory | 23.6 μs | 329 GB/s |
| NCCL 2.29.2, CUDA Graph | 16.3 μs | 238 GB/s |
| NCCL 2.29.2, CUDA Graph, symmetric memory | 19.7 μs | 300 GB/s |

Large messages became 33% faster, from 247 to 329 GB/s, but the start stayed between 23 and 25 microseconds. Leaving out a copy shortens the transfer, which was never the slow part. The speeds are lower than the 366 GB/s above because a message of 16 MB is still too small to reach the peak.

The four rows for 2.29.2 come from one session and can be compared with each other. The 16.3 microseconds cannot be compared with the 13.7 above, because a different test program measured them.

## One trap in the reported speed

`nccl-tests` prints two speeds. **Algorithm bandwidth** is the message size divided by the time. **Bus bandwidth** is meant to show how busy the links are. It takes the first number and multiplies it by a factor that depends on the number of GPUs. For an all-reduce the factor is 1.5 with four GPUs. With six it is 10/6, because each GPU sends five sixths of the message twice.

That factor is right when the GPUs pass data around in a ring, as they did in the runs with four. With six GPUs, NCCL switched to a method called NVLS, where the NVLink switch does the adding itself and less data travels. The factor no longer fits there. The tool reported 443 GB/s, while the algorithm bandwidth was 266 GB/s, and the report estimates the real traffic of each GPU at about 266 GB/s as well[^scaling-report].

NVLS was still the better method, with 266 GB/s against 220 GB/s for the ring at six GPUs. Algorithm bandwidth shows that gain of 21% correctly, so it is the number to use when two methods are compared.

## Before you blame the link

1. Find the size of the messages your model sends while it writes, and measure the delay **at that size**.
2. Count the all-reduces per token and multiply. If the result is a large part of your time per token, the start is your problem.
3. Turn on CUDA Graphs for decode before you conclude that the connection is slow.
4. Write down the NCCL version, the number of GPUs and the method that NCCL chose. Any of them can change the result on the same machine.

The raw logs, the scripts and the commands to repeat the runs are in
[nccl-collectives-bench](https://github.com/waynehacking8/nccl-collectives-bench).

## Exercises

1. A model has 32 layers with two all-reduces each. With a CUDA Graph, each start takes 13.7 μs. How long does the model talk per token, and what speed does that allow at most?
2. With six GPUs, the tool showed 443 GB/s of bus bandwidth and 266 GB/s of algorithm bandwidth. Do the two numbers agree?
3. A new link has twice the bandwidth. How much time does it save on one 64 KB all-reduce that takes 23.1 μs to start?
4. In the symmetric memory table, which setup has the shortest time for a tiny message? What limit does it set for 80 layers with two all-reduces each?

??? success "Answers"
    1. It makes 64 starts of 13.7 μs, about 0.88 ms per token. That allows at most about 1,140 tokens per second before any computing.
    2. Yes. The factor for six GPUs is 10/6, and 266 × 10/6 is about 443. Both describe the same run.
    3. The transfer falls from 0.27 to about 0.13 μs. The whole operation gets about 0.6% faster.
    4. NCCL 2.29.2 with a CUDA Graph and without symmetric memory, at 16.3 μs. With 160 of them, a token needs about 2.6 ms, which allows about 383 tokens per second.

## Citation

> Chiu, Wayne. (May 2026). Why a Faster Link Barely Speeds Up a Model Split over GPUs. wayne.is-a.dev. https://wayne.is-a.dev/blog/nccl-nvlink-bandwidth/

## References

[^repo]: [NCCL collectives benchmark repository](https://github.com/waynehacking8/nccl-collectives-bench), the primary artifact for hardware state, raw results, analysis scripts, and current conclusions.
[^nccl-tests]: [NVIDIA/nccl-tests](https://github.com/NVIDIA/nccl-tests), the canonical benchmark driven by the harness.
[^scaling-report]: [Algorithm-attributed scaling report](https://github.com/waynehacking8/nccl-collectives-bench/blob/main/results/scaling_attributed/report.md), including pinned Ring/NVLS arms and captured tuner logs.
[^latency-report]: [TP latency report](https://github.com/waynehacking8/nccl-collectives-bench/blob/main/results/tp_latency_report.md), comparing eager, CUDA Graph, shared-box, and quiet-box measurements.
[^symmetric-report]: [NCCL symmetric-memory report](https://github.com/waynehacking8/nccl-collectives-bench/blob/main/results/symmetric/report.md), with NCCL 2.29.2 registered/unregistered raw runs and caveats.
