---
description: "Why vLLM's b12x backend returned nonsense for NVFP4 mixture of experts models: a warmup check wrote a calibrated scale over the 1.0 that the kernel divides by, and a separate tensor fixes it."
date: "2026-12-24"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/vllm-b12x/cover-vllm.png"
hero: b12x
tags:
  - vLLM
  - NVFP4
  - Quantization
---

# How a Warmup Check Broke NVFP4 Inference in vLLM

vLLM is a server for large language models. Before it takes the first request, it loads the weights and prepares its kernels, the programs that do the matrix work on the GPU. Several libraries offer such kernels, so vLLM lets you choose one, and it compiles some kernels in advance to spare the first users the wait.

With one of these choices, the server started normally and then wrote nonsense. I ran the model Qwen3-30B-A3B on a Blackwell workstation with the kernel called b12x and asked it 200 school math questions. It got none of them right. With the default kernel, the same model got 182 right.

The cause was a single number per layer. The b12x kernel divides its input by that number, which has to be 1.0. vLLM sets it to 1.0 at startup, but a later check, meant for a different library called DeepGEMM, overwrites it with a scale from the checkpoint. In the first layer that scale is 351, and dividing by it makes most small inputs so small that they are rounded to zero. My fix, [PR #68082](https://github.com/vllm-project/vllm/pull/68082), gives the kernel a number of its own that the check cannot reach. It was still open on December 24, 2026.

## Where the fault sits in vLLM

Qwen3-30B-A3B is a mixture of experts model. Each of its layers holds 128 small networks, the experts, and picks a few of them for every token. The kernels in this post run those experts, and the setting `--moe-backend` chooses among them:

| Setting | Where the kernel comes from | Result with this model |
|---|---|---|
| `flashinfer_cutlass`, the default | FlashInfer, built on NVIDIA's matrix library CUTLASS | correct |
| `flashinfer_b12x` | FlashInfer, for Blackwell cards whose hardware version, the compute capability, is 12.x, such as the GB10 | nonsense |
| `cutlass` | vLLM itself, also built on CUTLASS | correct |

Choosing b12x is not enough to meet the fault at startup. The checkpoint must also be in NVFP4, a 4-bit number format, with input scales that were fixed in advance. DeepGEMM must be usable on the machine, and its warmup must be on, which is the default.

## The input scale in an NVFP4 checkpoint

NVFP4 stores each value in 4 bits. The format can hold only 0, 0.5, 1, 1.5, 2, 3, 4 and 6, with a sign. Scales stretch this short list over the real range of a tensor. Every block of 16 values shares one 8-bit scale, and the whole tensor shares one 32-bit scale ([NVIDIA, 2025](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)). The 8-bit format is E4M3. Its largest value is 448 and its smallest value above zero is about 0.002.

The inputs of a layer change with every request, so their tensor scale has to be estimated beforehand. A calibration run sends sample text through the model and records the largest absolute value that each layer receives. NVIDIA's Model Optimizer then stores [that value divided by 6 × 448](https://github.com/NVIDIA/Model-Optimizer/blob/bcfdb89af648fb2a474929591d7fd459c842f9ab/modelopt/torch/quantization/qtensor/nvfp4_tensor.py#L239-L257) in the checkpoint. The 6 is the largest 4-bit value and the 448 is the largest 8-bit scale.

vLLM runs each expert of [Qwen3-30B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen3-30B-A3B-NVFP4) as two matrix multiplications, fc1 and fc2, and each has its own input scale. For fc2, the FlashInfer backends take the largest stored scale among the 128 experts of a layer. vLLM keeps [the reciprocal of it](https://github.com/vllm-project/vllm/blob/d37c76fd5a26204da5f548b0aef0864d617c374d/vllm/model_executor/layers/fused_moe/oracle/nvfp4.py#L600-L604) under the name `a2_gscale`, which is therefore 6 × 448, or 2688, divided by the largest value seen in calibration.

At layer 0 of this checkpoint, `a2_gscale` is 351.09, so the largest input seen in calibration was about 7.66. In the other 47 layers, `a2_gscale` lies between 1.39 and 123.59.

fc1 has a scale of the same kind. The b12x kernel never receives it, so the fault concerns only fc2.

The default backend multiplies by `a2_gscale`. The 8-bit scale of a block is the largest absolute value of the block, times `a2_gscale`, divided by 6, so the largest value from calibration gets the largest scale, 448. A block whose largest value is 1.56 gets the scale 91.3, which E4M3 rounds to 88. The value 1.56 itself is stored as 6, the largest 4-bit value.

After the matrix multiplication, a [separate factor](https://github.com/vllm-project/vllm/blob/d37c76fd5a26204da5f548b0aef0864d617c374d/vllm/model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py#L166-L169) takes `a2_gscale` out again. It is calculated from the checkpoint while the weights load and kept in a different tensor. In the example, 6 times 88 divided by 351.09 is 1.50, so 1.56 comes back as 1.50.

## How b12x scales the input of fc2

The b12x kernel works the other way round and divides by the input scale, the number that the caller passes for the whole tensor. [FlashInfer's quantizer](https://github.com/flashinfer-ai/flashinfer/blob/7ac8e6a88583dbb9ca027ba25e1787a8305cfd08/flashinfer/cute_dsl/fp4_common.py#L2687-L2710) first finds the scale of a block: its largest value, divided by 6 and by the input scale. After rounding that to E4M3, it divides every value of the block by both scales and rounds the result to 4 bits.

The matrix multiplication then works with the 4-bit value times the block scale, which is close to the original value divided by the input scale. FlashInfer expects the caller to multiply the result by the input scale through another argument, `w2_alpha`. vLLM's b12x backend passes 1.0 there, so nothing undoes the division.

This is correct as long as the input scale is 1.0 as well. The kernel loses nothing by it, because the block scales already fit the values in front of it. The backend therefore wrote 1.0 into the tensor after loading the weights, and it [kept that same tensor](https://github.com/vllm-project/vllm/blob/d37c76fd5a26204da5f548b0aef0864d617c374d/vllm/model_executor/layers/fused_moe/experts/flashinfer_b12x_moe.py#L116-L125) as the input scale for the kernel:

```python
self.a2_gscale.fill_(1.0)
self._fc2_input_scale = self.a2_gscale
```

The second line copies no data. It gives one tensor two names. The block whose largest value is 1.56 now gets the scale 0.26, which E4M3 rounds to 0.25, and 1.56 comes back as 1.50. That matches the result of the default backend.

## The DeepGEMM warmup writes the scale back

vLLM compiles the DeepGEMM kernels that a model needs at startup, so that the first requests do not wait for the compiler. To find them, the warmup asks of every mixture of experts layer whether it may use DeepGEMM. It asks this for a b12x model too.

[The check](https://github.com/vllm-project/vllm/blob/d37c76fd5a26204da5f548b0aef0864d617c374d/vllm/model_executor/warmup/deep_gemm_warmup.py#L146-L154) only needs to know the layer's data type. That is written in the layer's quantization config, an object that also holds the scales for the kernels. To get the config, the check calls `get_fused_moe_quant_config`, and this function does not look the config up. It builds it again from the weights, so `a2_gscale` is computed once more from the checkpoint.

For an NVFP4 layer the answer is no, and the warmup moves on. The new value of `a2_gscale` stays behind.

Where that new value goes changed in November 2026. Earlier, each build made a new tensor, and b12x kept the old one with its 1.0. Since [PR #64692](https://github.com/vllm-project/vllm/pull/64692), a rebuild [refills the existing tensor](https://github.com/vllm-project/vllm/blob/d37c76fd5a26204da5f548b0aef0864d617c374d/vllm/model_executor/utils.py#L316-L331) in place. This keeps the memory address the same, which CUDA graphs depend on. A CUDA graph is a recorded sequence of GPU work that vLLM replays with the recorded addresses. The refill puts 351.09 into the tensor that b12x also calls `_fc2_input_scale`.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/vllm-b12x/fig_startup.svg" alt="Values at layer 0 through startup. On main, one tensor with two names holds 351.09 after the first build of the quant config, 1.0 after the b12x setup, and 351.09 again after the DeepGEMM warmup check, so the kernel divides by 351.09. With the PR, a2_gscale holds 351.09 throughout and the separate tensor _fc2_input_scale holds 1.0 from the b12x setup on, so the kernel divides by 1.0" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> The scale of layer 0 from the first build of the quantization config to the first request. On main, the warmup check refills the tensor that the kernel reads. With the PR, it refills a tensor that the b12x kernel never reads.<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

The check runs only when DeepGEMM is usable. The library itself comes with the vLLM wheel. The machine also needs version 12.9 or newer of nvcc, NVIDIA's CUDA compiler. [Two environment variables](https://github.com/vllm-project/vllm/blob/d37c76fd5a26204da5f548b0aef0864d617c374d/vllm/envs.py#L1796-L1800), `VLLM_USE_DEEP_GEMM` and `VLLM_MOE_USE_DEEP_GEMM`, have to be on, which is their default. The same model with the same command can therefore start up healthy on a machine with an older compiler.

## Sixteen values divided by 351

Take a block of 16 inputs of fc2 whose largest value is 1.56, first with the scale 1.0 and then with 351.09. I calculated these numbers from the source code of the kernel. They were not read from a GPU.

| Step | Scale 1.0 | Scale 351.09 |
|---|---|---|
| Block scale before rounding, 1.56 / (6 × scale) | 0.26 | 0.00074 |
| Block scale in E4M3 | 0.25 | 0 |
| Stored 4-bit value | 6 | 0 |
| Value in the matrix multiplication | 1.50 | 0 |

E4M3 has no number between 0 and about 0.00195. The scale 0.00074 lies below half of that, so it rounds to 0. The kernel then writes zeros for the whole block, because it cannot divide by a scale of 0. All 16 values are lost, including those that 4 bits could have held.

At layer 0 this happens to every block whose largest value is below about 2.06. That limit is 6 × 351.09 times 0.00098, half of the smallest E4M3 number. A block with a larger value survives, but its values enter the multiplication about 351 times too small. The other layers have smaller scales, so fewer of their blocks round to zero. Their values are still divided by `a2_gscale`, by about 32 at layer 24 and by 1.39 at layer 47.

The output of the experts is added to the hidden state of each token, the vector that every layer updates in turn. With inputs this small, the experts should add far too little in most layers. I did not measure this layer by layer. The [test log of the PR](https://github.com/vllm-project/vllm/pull/68082) shows the effect on main. There DeepGEMM was off, and the test itself built the config again. The model continued "The capital of France is" with "organising organisingatoriatoriatoriatoriatoriatori".

## A separate tensor for the kernel

The PR gives the b12x experts [a tensor of their own](https://github.com/vllm-project/vllm/pull/68082/files). It is created once with the experts and holds 1.0 for each of them:

```python
self._fc2_input_scale = torch.ones(
    self.num_local_experts,
    device=moe_config.device,
    dtype=torch.float32,
)
```

The lines that wrote 1.0 into `a2_gscale` are gone. The warmup check still rebuilds the config and still refills `a2_gscale` with 351.09. The kernel reads `_fc2_input_scale`, which no rebuild touches.

The change could also have gone into the warmup, which could reuse the config that already exists. That would remove this one trigger. The experts would still write into a tensor that belongs to the quantization config, so any later rebuild that is not followed by the b12x setup would undo it. With the PR, the experts own the 1.0.

Existing tests did not show the fault, because the b12x tests are skipped on GPUs without compute capability 12.x, and the CI steps that collected them ran on GPUs that skip them. The PR adds three tests and puts their file into the optional CI step for the DGX Spark, which runs when a maintainer starts it.

Two of the tests rebuild the config of a layer and compare every tensor the kernel reads before and after. The third loads the real checkpoint, rebuilds the configs and asks for the capital of France. All three fail on main. They cover different mistakes: when I handed `a2_gscale` to the kernel again and left the new tensor in place, only the third test failed. The other two look at the tensors the experts hold and do not run the kernel.

## GSM8K before and after the change

The 200 questions come from GSM8K, a set of grade school math problems with one number as the answer. I asked the first 200 of its test questions on the Blackwell workstation, with greedy decoding and one server for each row.

| vLLM | Backend | Setting | Correct of 200 | Accuracy |
|---|---|---|---|---|
| main | `flashinfer_cutlass` | default | 182 | 0.910 |
| main | b12x | default | 0 | 0.000 |
| main | b12x | `VLLM_MOE_USE_DEEP_GEMM=0` | 189 | 0.945 |
| PR | b12x | default | 192 | 0.960 |

The third row switches off the warmup check and leaves the code unchanged. The kernel then gets the same 1.0 as with the PR. Each row is a single run, and runs on 200 questions differ by a few points. The three healthy scores are too close together to rank.

On a GB10, main scored 0.000 with b12x and 0.920 with `cutlass`, vLLM's own CUTLASS backend, on the same questions. With the PR's change, b12x scored 0.930. The commits, versions and commands are in the [PR description](https://github.com/vllm-project/vllm/pull/68082).

## Running b12x before the merge

The fault is also in the releases. Another user [measured it on 0.34.0](https://github.com/vllm-project/vllm/pull/68082), and 0.35.0 has the same code in the experts and in the warmup. Both releases contain the in-place refill of PR #64692. On these versions, one environment variable keeps the check from rebuilding the config:

```bash
VLLM_MOE_USE_DEEP_GEMM=0 vllm serve nvidia/Qwen3-30B-A3B-NVFP4 --moe-backend flashinfer_b12x
```

This turns off DeepGEMM for mixture of experts layers, and an NVFP4 model on b12x does not use it there. Setting [`VLLM_DEEP_GEMM_WARMUP=skip`](https://github.com/vllm-project/vllm/blob/d37c76fd5a26204da5f548b0aef0864d617c374d/vllm/envs.py#L1822) also avoids the check, because the DeepGEMM warmup is left out. A weight reload builds the config again too, but it then repeats the b12x setup, which writes 1.0 once more.

## Exercises

1. At layer 24, `a2_gscale` is 31.6. Below about 0.0156, the numbers of E4M3 are 0.00195 apart. Take the block whose largest value is 1.56 and calculate what the faulty kernel uses in place of 1.56. Below which largest value does a block of this layer become zero?
2. Suppose something writes 1.0 over `a2_gscale` while the default backend is running, after the weights have loaded. Is the output too large, too small or correct?
3. After a weight reload, vLLM builds the config first and repeats the b12x setup afterwards. Which scale does the kernel on main divide by then, and what would change if the order were reversed?
4. Design a test for this fault that needs no DeepGEMM and no full model. A GPU with compute capability 12.x is available.

??? success "Answers"
    1. The block scale is 1.56 / (6 × 31.6) = 0.0082. E4M3 rounds it to 4 × 0.00195 = 0.0078. The 4-bit value is 1.56 / (0.0078 × 31.6) = 6.3, which is cut to 6. The kernel uses 6 × 0.0078 = 0.047, about 33 times less than 1.56. A block becomes zero below 6 × 31.6 × 0.00098, about 0.19.
    2. Too small. The default backend multiplies the input by `a2_gscale` and later applies the stored scale, which is about 1 / 351 at layer 0. With 1.0 in the tensor, the first factor is gone and the second remains.
    3. By 1.0. The build writes 351.09 into the tensor, and the setup writes 1.0 over it. In the reverse order the build comes last, as in the warmup, and the kernel divides by 351.09. With the PR, the order does not matter.
    4. Set up one small layer with the b12x experts and copy every tensor the kernel reads. Call `get_fused_moe_quant_config` again, as the warmup does, and compare the tensors with the copies. On main, the input scale of fc2 differs.

## Citation

> Chiu, Wayne. (Dec 2026). How a Warmup Check Broke NVFP4 Inference in vLLM. wayne.is-a.dev. https://wayne.is-a.dev/blog/vllm-b12x-fc2-input-scale/

## References

1. Chiu, Wayne. [PR #68082: Keep the FlashInfer b12x FC2 input scale at 1.0 after a quant config rebuild](https://github.com/vllm-project/vllm/pull/68082). vLLM, 2026. The fix, its tests and the GSM8K runs.
2. Chiu, Wayne. [Issue #67914](https://github.com/vllm-project/vllm/issues/67914). vLLM, November 16, 2026. The first report of the wrong output.
3. vLLM. [PR #64692: Refill weight-derived tensors in place on every post-load rerun](https://github.com/vllm-project/vllm/pull/64692). Merged November 2, 2026. The change that made a rebuild write into the existing tensor.
4. vLLM. [Source at commit d37c76f](https://github.com/vllm-project/vllm/tree/d37c76fd5a26204da5f548b0aef0864d617c374d), December 24, 2026. The NVFP4 config, the b12x and CUTLASS experts, and the DeepGEMM warmup.
5. FlashInfer. [Source of version 0.7.7](https://github.com/flashinfer-ai/flashinfer/tree/7ac8e6a88583dbb9ca027ba25e1787a8305cfd08). The block quantizer of the b12x kernel.
6. NVIDIA. [Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/). The number format and its two scales.
7. NVIDIA. [Model Optimizer source at commit bcfdb89](https://github.com/NVIDIA/Model-Optimizer/tree/bcfdb89af648fb2a474929591d7fd459c842f9ab). How the input scale of a checkpoint is computed.
8. NVIDIA. [Qwen3-30B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen3-30B-A3B-NVFP4). The checkpoint used for all numbers here.
