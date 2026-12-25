---
description: "TensorRT-LLM vs vLLM on 4x H100 and the measured low/mid- versus high-concurrency crossover."
date: "2026-05-31"
updated: "2026-12-25"
language: "en"
hero: trtllm
image: "https://wayne.is-a.dev/assets/blog/trtllm-triton.webp"
tags:
  - Serving
  - TensorRT-LLM
  - Triton
---

# TensorRT-LLM vs vLLM on 4×H100: The Concurrency Crossover

A client sends a prompt to a server. An engine behind it groups requests into batches, reads each prompt (prefill) and writes the answer token by token (decode). The engine runs on one GPU, or splits every layer across several.

This post compares two engines for that middle place: TensorRT-LLM, NVIDIA's LLM inference library, and vLLM. Which one is faster depends on how many requests arrive at once, and one misplaced setting can hide the answer. The measurements ran on 4× H100 connected by NVLink (NVIDIA's GPU-to-GPU link).

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/trtllm/fig_system.svg" alt="A request goes from the load generator to the server, then to the engine, then to the GPUs. The server is trtllm-serve or vLLM's own server. The engine is TensorRT-LLM or vLLM, and groups requests into batches. The GPUs are two or four H100 joined by NVLink. A band marks the server and the engine as the compared parts. Above the server stands a cluster layer that picks a machine, such as Dynamo, which these tests do not use" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> The way of a request, and the part this post compares.<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

Other parts of the system have their own choices:

| Part | What it decides | Choices |
| --- | --- | --- |
| Cluster layer | Which machine gets a request | [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo), which runs above several engines |
| Server | How clients connect | `trtllm-serve`, Triton (NVIDIA's model-serving server), vLLM's own server |
| Engine | How requests share the GPU | TensorRT-LLM, vLLM, [SGLang](https://github.com/sgl-project/sglang) |

Only TensorRT-LLM behind `trtllm-serve` and vLLM behind its own server are in the headline comparison. The code and results are in the [**trtllm-triton-serving**](https://github.com/waynehacking8/trtllm-triton-serving) repository.

<figure class="pb-article-hero">
  <img src="/assets/blog/trtllm-triton.webp" alt="NVIDIA TensorRT-LLM and Triton serving architecture" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> NVIDIA’s illustration for TensorRT-LLM serving: inputs in several formats connect to three model instances. The pipeline the post measures is described below.<span class="pb-cap-src">Source: <a href="https://developer.nvidia.com/blog/scaling-llms-with-nvidia-triton-and-nvidia-tensorrt-llm-using-kubernetes/">NVIDIA Developer</a>.</span></figcaption>
</figure>

## The measured pipeline

Both engines load a Hugging Face checkpoint and offer an OpenAI-compatible endpoint. A load generator then sends a fixed number of requests at a time.

TensorRT-LLM 0.20 had two ways to run a model. Its PyTorch backend loads the checkpoint directly. Its compiled engine was built first with `trtllm-build`, for one GPU type, precision and number of GPUs. The headline numbers here use [the PyTorch backend](https://github.com/waynehacking8/trtllm-triton-serving/blob/main/scripts/serve_trtllm.sh). The compiled engine ran in a separate test.

NVIDIA has since [removed the compiled engine](https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html), and PyTorch is the only backend in current releases. The `trtllm-build` step applies only to older versions.

## Tensor parallelism (TP)

When a model does not fit on one GPU, or when the target is lower latency, TensorRT-LLM can shard each layer across GPUs. On a 4× H100 NVLink host, `TP=4` introduces all-reduce communication (a sum shared with every GPU) across all four GPUs during each forward pass.

> On this fabric, all-reduce reaches about 77% of the NVLink budget (see the separate [NVLink-wall notes](nccl-nvlink-bandwidth.md)). Prefill (reading the prompt) uses large tensors and benefits from bandwidth. Decode (generating output tokens) communicates one token at a time and can hit the small-message latency floor. Adding TP beyond that point can make decode slower.
>
Choose TP for the message sizes and latency regime of the deployed workload.

## Precision: FP16 vs FP8

This benchmark compares FP16 and FP8 on Hopper:

| Precision | Memory| Throughput| Accuracy risk|
| --- | --- | --- | --- |
| **FP16** | baseline| baseline| reference|
| **FP8** | ~½ weights + KV cache (stored attention keys and values)| higher| small, model-dependent|

FP8 uses Hopper Transformer Engine and reduces weight and KV-cache storage. The accuracy delta must be measured on the target workload, under the same harness as the throughput result.

## Continuous batching and paged KV cache

Two features shape the production configurations compared here:

- **In-flight (continuous) batching** lets new requests join a running batch at the next iteration instead of waiting for it to drain. Both vLLM and TensorRT-LLM support it.
- **Paged KV cache** allocates cache in pages rather than reserving the worst-case sequence length for each request, allowing more concurrent sequences to fit.

Results without these features describe static batching rather than the production configurations measured here.

## Matching the generated work

Completion length is a confounder: a stack that emits fewer tokens can appear faster while doing less work. The harness therefore asks for exactly 256 tokens per request, with `ignore_eos=True` and matched minimum and maximum token limits.

The server settings were not matched as closely. TensorRT-LLM ran with explicit batch and memory limits, and vLLM ran near its defaults. The one-request results come from only 8 requests.

Report all metrics at matched concurrency:

- **Throughput** in total tokens/s.
- **TTFT (time to first token)**, dominated by prefill.
- **Inter-token latency**, dominated by decode.

## Triton as the deployment surface

The benchmark uses TensorRT-LLM’s OpenAI server, `trtllm-serve`. The repository also includes a Triton setup for the compiled engine, meant for deployments that need Triton metrics, health checks, ensembles, or multi-model hosting ([Triton documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/)).

The Triton path can place tokenizer, engine, and detokenizer stages in one ensemble and expose them through a shared control plane.

## Measured crossover on 4×H100

On the matched-work sweep, TensorRT-LLM led at low-to-mid concurrency and vLLM led at high concurrency. The numbers below are for Llama-3.1-8B in FP8 on two of the four GPUs. Qwen2.5-32B on all four gave the same shape.

- **TensorRT-LLM with CUDA Graphs (many GPU launches replayed by one call) leads at low-to-mid concurrency.** Replaying a captured graph reduces the launch overhead of each step, which weighs most when batches are small. One request at a time gives 374 tokens/s, against 300 for vLLM. From 4 to 32 requests the lead is 3 to 5%.
- **vLLM leads at high concurrency.** At 128 requests it reaches 22,783 tokens/s, against 13,802. A rerun of TensorRT-LLM with chunked prefill and the `MAX_UTILIZATION` scheduler policy moved that by 0.2%. In a BF16 run at 128 requests the compiled engine with CUDA Graphs came within about 6% of the PyTorch backend. For this workload the gap is in the engine runtime of TensorRT-LLM 0.20.

> One configuration bug hid this curve. The server accepted the CUDA Graph setting under the wrong key and ignored it. TensorRT-LLM then gave 162 tokens/s for one request, about half the speed of vLLM. The corrected configuration gave 374. The same change also set the backend and the batch limits, so CUDA Graphs do not account for the whole gain.
>
Choose from the measured load regime: TensorRT-LLM with CUDA Graphs for the latency-sensitive low/mid-concurrency range, and vLLM for the tested high-concurrency throughput range. Rerun the sweep on the target hardware before carrying over the crossover.

→ Launch scripts, raw results and load generator:
[github.com/waynehacking8/trtllm-triton-serving](https://github.com/waynehacking8/trtllm-triton-serving)

## Exercises

1. A run shows vLLM emitting fewer tokens per request than TensorRT-LLM and finishing sooner. Why is the comparison invalid, and how does the harness prevent it?
2. TensorRT-LLM looks about half as fast as vLLM at low concurrency. Which setting do you check first?
3. Why can raising TP beyond a point slow decode on a 4× H100 NVLink host?
4. Which stack do you pick for a latency-sensitive service at low or mid concurrency, and which for a throughput-saturated one? What must you do before carrying the answer to other hardware?

??? success "Answers"
    1. A stack that emits fewer tokens does less work and can appear faster. The harness asks for exactly 256 tokens per request with `ignore_eos=True` and matched minimum and maximum token limits.
    2. Whether CUDA Graphs are actually enabled. The startup log says so. A misplaced key is accepted and ignored.
    3. Decode communicates one token at a time and can hit the small-message latency floor of the all-reduce.
    4. TensorRT-LLM with CUDA Graphs for the low and mid range, vLLM for the tested high-concurrency range. Rerun the sweep on the target hardware.

## References

1. [TensorRT-LLM + Triton serving benchmark](https://github.com/waynehacking8/trtllm-triton-serving), GitHub repository. Launch scripts, raw results and the load generator.
2. NVIDIA. [TensorRT-LLM documentation](https://nvidia.github.io/TensorRT-LLM/). Runtime reference.
3. NVIDIA. [Triton Inference Server documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/). Model repository, scheduling, metrics, and protocol reference.
4. NVIDIA Developer. [Scaling LLMs with NVIDIA Triton and NVIDIA TensorRT-LLM Using Kubernetes](https://developer.nvidia.com/blog/scaling-llms-with-nvidia-triton-and-nvidia-tensorrt-llm-using-kubernetes/). Source of Figure 2.
