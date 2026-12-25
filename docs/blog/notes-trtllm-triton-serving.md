---
description: "TensorRT-LLM and vLLM under the same load on H100 GPUs, from 1 to 128 requests at a time. Which one is faster, and what a single number hides."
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

# TensorRT-LLM and vLLM on H100: Which One Is Faster, and When

A language model needs a program that takes in requests, groups them into batches and runs them on the GPUs. That program is the inference engine. Two engines can run the same model on the same GPUs and still differ a lot in speed.

This post compares two of them: TensorRT-LLM, NVIDIA's own engine, and vLLM, the open-source one. I gave both the same work and raised the load from 1 to 128 requests at a time. TensorRT-LLM produced more tokens per second only at light load, and only with the model stored in 8-bit numbers. In every other case the two tied or vLLM was ahead, and at 128 requests its lead was large.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/trtllm/fig_system.svg" alt="A request goes from the load generator to the server, then to the engine, then to the GPUs. The server is trtllm-serve or vLLM's own server. The engine is TensorRT-LLM or vLLM, and groups requests into batches. The GPUs are two or four H100 joined by NVLink. A band marks the server and the engine as the compared parts. Above the server stands a cluster layer that picks a machine, such as Dynamo, which these tests do not use" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> The way of a request, and the part this post compares.<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

## Where the engine sits

A request passes through several programs before it reaches a GPU, and each one makes its own decision. In a large installation, a cluster layer first picks the machine. The server on that machine accepts the connection and hands the text to the engine. The engine decides which requests share the GPU at each step.

| Part | What it decides | Choices |
| --- | --- | --- |
| Cluster layer | Which machine gets a request | [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo), which runs above several engines |
| Server | How clients connect | `trtllm-serve`, Triton (NVIDIA's general model server), vLLM's own server |
| Engine | How requests share the GPU | TensorRT-LLM, vLLM, [SGLang](https://github.com/sgl-project/sglang) |

The engines have grown alike in their main ideas. Both let a new request join a running batch at the next step, so it does not wait for the others to finish. Both also store the KV cache, the model's memory of the text so far, in small pages, so more requests fit on one GPU. The differences that remain lie in how quickly each engine prepares a step and how well it fills it.

## The result

The table shows how much more or fewer tokens per second TensorRT-LLM produced than vLLM. FP8 means that the model's weights are stored in 8-bit numbers, and 16-bit means that they are stored in 16-bit numbers.

| Requests at a time | Llama-3.1-8B in FP8, two GPUs | Llama-3.1-8B in 16-bit, two GPUs | Qwen2.5-32B in 16-bit, four GPUs |
| ---: | ---: | ---: | ---: |
| 1 | **25% more** | 1% more | 1% more |
| 4 | **5% more** | 5% fewer | 3% fewer |
| 16 | **3% more** | 13% fewer | 7% fewer |
| 32 | **5% more** | 16% fewer | 11% fewer |
| 64 | 10% fewer | 12% fewer | 9% fewer |
| 128 | 39% fewer | 28% fewer | 39% fewer |

The first column is the interesting one, because the order changes on the way down. With one request, TensorRT-LLM wrote 374 tokens per second and vLLM wrote 300. At 128 requests TensorRT-LLM reached 13,802 and vLLM reached 22,783. TensorRT-LLM had stopped growing at 64 requests, while vLLM went on.

Tokens per second is only one side of speed. A person in front of a chat window first notices how long the answer takes to begin. vLLM began sooner at every load in all three tests. With one FP8 request, half of its answers began within 15 milliseconds, against 24 for TensorRT-LLM.

## The setting that was ignored

My first FP8 result said something else. It had TensorRT-LLM at 162 tokens per second for one request, about half of vLLM. That was hard to believe of NVIDIA's own engine on NVIDIA's own GPUs.

A rough limit shows why. To write one token, the GPU has to read all the weights once, so memory speed sets a ceiling on the tokens per second of a single request. The 162 tokens were about 19% of that ceiling, while vLLM reached about 36%.

TensorRT-LLM 0.20 could run a model through an engine compiled in advance or through PyTorch. The slow run used the compiled engine, and its launch script did not ask for **CUDA Graphs**. They record the many small jobs of a step and start them all with one call.

Asking is not enough either. An earlier run, on the PyTorch backend, did ask for them and was slow as well. The line stood in the wrong place of the configuration. The server ignored it and gave no warning. Only the startup log showed the truth: `use_cuda_graph=False`.

With the line in the right place, the PyTorch backend gave 374 tokens per second in the FP8 test. That run differs from the one with 162 in three ways: CUDA Graphs, the backend, and the limits on the batch size. The gain therefore does not belong to CUDA Graphs alone. At 128 requests the compiled engine had even been slightly faster.

| Run | CUDA Graphs | Tokens per second, 1 request | Tokens per second, 128 requests |
| --- | --- | ---: | ---: |
| Compiled engine | not asked for | 162 | 15,006 |
| PyTorch, line in the wrong place | asked for, ignored | slow as well | not given here |
| PyTorch, line in the right place | on | 374 | 13,802 |

## Why the gap at 128 requests stays

I tried two explanations for the gap at high load, and neither removed it.

1. **The scheduler.** TensorRT-LLM can split long prompts into chunks and admit requests more eagerly. With both switched on, throughput at 128 requests moved by 0.2%. At 32 requests it fell by 7%, below vLLM.
2. **The backend.** The compiled engine in 16-bit reached 14,802 tokens per second at 128 requests, against 14,194 for PyTorch and 19,659 for vLLM.

What remains is the engine itself, or a setting I did not find. NVIDIA has since [removed the compiled engine](https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html), so newer versions may behave differently.

## How the test worked, and what it cannot say

One small program sent the same prompt to both engines and kept a fixed number of requests open. Every answer had exactly 256 tokens. That matters, because an engine that stops earlier does less work and looks faster.

Four things limit the result:

1. **One short prompt.** Every request asked the same nine-word question. Long or varied prompts load the engine in another way.
2. **Unequal settings.** I set TensorRT-LLM's batch and memory limits by hand, while vLLM ran close to its defaults. For 16-bit, TensorRT-LLM used the BF16 format and vLLM's launch script asks for FP16. The vLLM version was not recorded.
3. **The KV cache.** The FP8 checkpoint asks TensorRT-LLM to keep the KV cache in 8 bits too. I did not record what vLLM used, so part of the FP8 difference may come from there.
4. **Few requests at the light end.** The figures for one request rest on 8 requests.

The tests ran on TensorRT-LLM 0.20. The code and every raw result are in [**trtllm-triton-serving**](https://github.com/waynehacking8/trtllm-triton-serving).

## Triton in front of the engine

Triton is NVIDIA's server for models of any kind. It adds metrics, health checks and pipelines of several steps, which it calls ensembles. In the ensemble I tested, one step turned text into tokens, the next ran the compiled engine, and the last turned tokens back into text.

Up to 32 requests this cost nothing measurable compared with the same engine behind `trtllm-serve`. At 128 requests Triton gave 5,769 tokens per second, while `trtllm-serve` without CUDA Graphs gave 14,663. Half of Triton's requests waited about three seconds for their first token. The ensemble ran only one copy of the first step, which is the likely reason, though I did not test more copies.

## Choosing between them

Start with the load you expect. If many requests arrive together, or if answers must begin quickly, these tests favour vLLM. TensorRT-LLM is worth trying for an FP8 model at light load, where it wrote each answer a little faster.

Then measure with your own prompts, at several loads, and look at the start of the answer as well as the tokens per second. Before you believe a slow result, read the startup log and check that your settings arrived.

## Exercises

1. One engine writes fewer tokens per request than the other and finishes sooner. Why is the comparison invalid, and how does this test prevent it?
2. TensorRT-LLM looks half as fast as vLLM with one request. What do you check first?
3. At 128 requests, vLLM reached 22,783 tokens per second and TensorRT-LLM 13,802. How many times faster is vLLM?
4. A chat service with a 16-bit model usually has 16 requests open. Which engine do these tests favour, and what would you measure before deciding?

??? success "Answers"
    1. The engine that writes fewer tokens does less work. This test asks both for exactly 256 tokens per request.
    2. Whether the settings arrived. The startup log shows `use_cuda_graph=False` when CUDA Graphs are off.
    3. 22,783 / 13,802 ≈ 1.65 times.
    4. vLLM, which wrote 15% more tokens per second there and began its answers sooner. Measure again with your own prompts and hardware.

## References

1. [trtllm-triton-serving](https://github.com/waynehacking8/trtllm-triton-serving), GitHub repository. Launch scripts, raw results and the load generator.
2. NVIDIA. [TensorRT-LLM documentation](https://nvidia.github.io/TensorRT-LLM/).
3. NVIDIA. [Triton Inference Server documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/).
4. NVIDIA. [Llama-3.1-8B-Instruct-FP8](https://huggingface.co/nvidia/Llama-3.1-8B-Instruct-FP8), the FP8 checkpoint. Its quantization file asks for an 8-bit KV cache.
