---
description: "TensorRT-LLM vs vLLM on 4x H100 and the measured low/mid- versus high-concurrency crossover."
date: "2026-05-31"
updated: "2026-07-21"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/trtllm-triton.webp"
tags:
  - Serving
  - TensorRT-LLM
  - Triton
---

# TensorRT-LLM vs vLLM on 4×H100: The Concurrency Crossover

*2026-05-31 · updated 2026-07-21 · LLM serving / NVIDIA stack*

<figure class="pb-article-hero">
  <img src="/assets/blog/trtllm-triton.webp" alt="NVIDIA TensorRT-LLM and Triton serving architecture" loading="eager" decoding="async">
  <figcaption><strong>Figure 1.</strong> NVIDIA’s illustration for TensorRT-LLM serving: inputs in several formats connect to three model instances. The pipeline the post measures is in the list below.<span class="pb-cap-src">Source: <a href="https://developer.nvidia.com/blog/scaling-llms-with-nvidia-triton-and-nvidia-tensorrt-llm-using-kubernetes/">NVIDIA Developer</a>.</span></figcaption>
</figure>

Choosing between TensorRT-LLM (NVIDIA's LLM inference library) and vLLM on the same GPUs looks like one question. The answer changes with concurrency, and one misconfigured setting can hide it. The [**trtllm-triton-serving**](https://github.com/waynehacking8/trtllm-triton-serving) harness takes an open-weights Hugging Face checkpoint through a TensorRT-LLM engine build and exposes it with `trtllm-serve` or Triton (NVIDIA's model-serving server). Its matched-work benchmark compares that stack with vLLM on 4× H100 connected by NVLink (NVIDIA's GPU-to-GPU link). This post walks the pipeline, the settings that matter, and the measured crossover.

## The serving pipeline

The path from checkpoint to endpoint has four stages. A choice at any stage can change latency, throughput, or accuracy:

1. **Checkpoint**: a Hugging Face model.
2. **Engine build**: compile a TensorRT-LLM engine for a selected tensor-parallel (TP) degree, precision, and batching policy.
3. **Model repository**: wrap the engine in a Triton `tensorrt_llm` backend repository.
4. **Serving and load test**: expose an OpenAI-compatible endpoint and drive it with controlled concurrency.

TensorRT-LLM builds an engine for a selected GPU architecture, TP degree, precision, and batching configuration. vLLM makes more of those decisions at runtime, so the two stacks trade build-time specialization for runtime flexibility ([TensorRT-LLM documentation](https://nvidia.github.io/TensorRT-LLM/)).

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

Completion length is a confounder: a stack that emits fewer tokens can appear faster while doing less work. The harness therefore forces every request to decode exactly 256 tokens with `ignore_eos=True` and matched minimum and maximum token limits.

Report all metrics at matched concurrency:

- **Throughput** in total tokens/s.
- **TTFT (time to first token)**, dominated by prefill.
- **Inter-token latency**, dominated by decode.

## Triton as the deployment surface

The benchmark uses TensorRT-LLM’s OpenAI server, `trtllm-serve`. The repository also includes a Triton `tensorrt_llm` backend model repository for deployments that need Triton metrics, health checks, ensembles, or multi-model hosting ([Triton documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/)).

The Triton path can place tokenizer, engine, and detokenizer stages in one ensemble and expose them through a shared control plane.

## Measured crossover on 4×H100

On the matched-work sweep, TensorRT-LLM led at low-to-mid concurrency and vLLM led at high concurrency:

- **TensorRT-LLM with CUDA Graphs (many GPU launches replayed by one call) leads at low-to-mid concurrency.** Ahead-of-time specialization and graph capture reduce per-iteration launch overhead when batches are small. This lowers TTFT and inter-token latency.
- **vLLM leads at high concurrency.** In the throughput-saturated regime, its scheduler keeps the GPU packed and the launch-overhead advantage no longer determines the result.

> One configuration bug changed this curve: CUDA Graphs only help when the graph setting is actually enabled. A misconfigured run made TensorRT-LLM look only slightly faster. Fixing the setting moved the low-concurrency result substantially.
>
Choose from the measured load regime: TensorRT-LLM with CUDA Graphs for the latency-sensitive low/mid-concurrency range, and vLLM for the tested high-concurrency throughput range. Rerun the sweep on the target hardware before carrying over the crossover.

→ Full pipeline, Triton model repository, and matched-work harness:
[github.com/waynehacking8/trtllm-triton-serving](https://github.com/waynehacking8/trtllm-triton-serving)

## Exercises

1. A run shows vLLM emitting fewer tokens per request than TensorRT-LLM and finishing sooner. Why is the comparison invalid, and how does the harness prevent it?
2. TensorRT-LLM looks only slightly faster than vLLM at low concurrency. Which setting do you check first?
3. Why can raising TP beyond a point slow decode on a 4× H100 NVLink host?
4. Which stack do you pick for a latency-sensitive service at low or mid concurrency, and which for a throughput-saturated one? What must you do before carrying the answer to other hardware?

??? success "Answers"
    1. A stack that emits fewer tokens does less work and can appear faster. The harness forces every request to decode exactly 256 tokens with `ignore_eos=True` and matched minimum and maximum token limits.
    2. Whether CUDA Graphs are actually enabled. A misconfigured run made TensorRT-LLM look only slightly faster.
    3. Decode communicates one token at a time and can hit the small-message latency floor of the all-reduce.
    4. TensorRT-LLM with CUDA Graphs for the low and mid range, vLLM for the tested high-concurrency range. Rerun the sweep on the target hardware.

## References

1. [TensorRT-LLM + Triton serving benchmark](https://github.com/waynehacking8/trtllm-triton-serving), GitHub repository. Engine configs, the matched-work harness, and the measured crossover.
2. NVIDIA. [TensorRT-LLM documentation](https://nvidia.github.io/TensorRT-LLM/). Engine-build and runtime reference.
3. NVIDIA. [Triton Inference Server documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/). Model repository, scheduling, metrics, and protocol reference.
4. NVIDIA Developer. [Scaling LLMs with NVIDIA Triton and NVIDIA TensorRT-LLM Using Kubernetes](https://developer.nvidia.com/blog/scaling-llms-with-nvidia-triton-and-nvidia-tensorrt-llm-using-kubernetes/). Source of Figure 1.
