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

vLLM can return nonsense when it serves an NVFP4 mixture of experts model on the FlashInfer b12x backend. In such a model, each layer holds many small networks, the experts, and picks a few of them for every token. In my run on a Blackwell workstation, Qwen3-30B-A3B answered none of the first 200 GSM8K questions correctly. The server started and accepted requests as usual. During startup, a check for DeepGEMM, another library of GPU kernels, had overwritten one number in every layer. The b12x kernel divides the input of the experts by that number. In layer 0 it is 351 where the kernel needs 1.0, and a block of sixteen values comes out as sixteen zeros unless one of them is larger than about 2 in absolute value. The fix gives the kernel a tensor of its own.

At startup, the fault needs four things together. The backend is chosen with `--moe-backend flashinfer_b12x`, which runs on Blackwell cards with compute capability 12.x, the GB10 among them. The checkpoint is NVFP4 with static input scales, which a calibration run fixed in advance. DeepGEMM is usable on the machine, and its warmup is left on, which is the default. The default backend, `flashinfer_cutlass`, runs kernels built on CUTLASS, NVIDIA's library for matrix multiplication, and gives correct output. The fix is [PR #68082](https://github.com/vllm-project/vllm/pull/68082), which was still open on December 24, 2026.

## The input scale in an NVFP4 checkpoint

NVFP4 stores each value in 4 bits. The format can hold only 0, 0.5, 1, 1.5, 2, 3, 4 and 6, with a sign. Scales stretch this short list over the real range of a tensor. Every block of 16 values shares one 8-bit scale, and the whole tensor shares one 32-bit scale ([NVIDIA, 2025](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)). The 8-bit format is E4M3. Its largest value is 448 and its smallest value above zero is \(2^{-9}\), about 0.002.

The inputs of a layer change with every request, so their tensor scale has to be estimated beforehand. A calibration run sends sample text through the model and records the largest absolute value \(a_{\max}\) that each layer receives. NVIDIA's Model Optimizer then stores [\(a_{\max} / (6 \times 448)\)](https://github.com/NVIDIA/Model-Optimizer/blob/bcfdb89af648fb2a474929591d7fd459c842f9ab/modelopt/torch/quantization/qtensor/nvfp4_tensor.py#L239-L257) in the checkpoint. The 6 is the largest 4-bit value and the 448 is the largest 8-bit scale.

An expert in [Qwen3-30B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen3-30B-A3B-NVFP4) is a small network that vLLM runs as two matrix multiplications, fc1 and fc2. Each has its own input scale. For fc2, the FlashInfer backends take the largest stored scale among the 128 experts of a layer. vLLM keeps [the reciprocal of it](https://github.com/vllm-project/vllm/blob/d37c76fd5a26204da5f548b0aef0864d617c374d/vllm/model_executor/layers/fused_moe/oracle/nvfp4.py#L600-L604) under the name `a2_gscale`:

$$
g = \frac{6 \times 448}{a_{\max}}
$$

At layer 0 of this checkpoint, `a2_gscale` is 351.09. The largest input seen in calibration was therefore 2688 / 351.09, or about 7.66. In the other 47 layers, `a2_gscale` lies between 1.39 and 123.59.

fc1 has a scale of the same kind. The b12x kernel never receives it, so the fault concerns only fc2.

The default backend uses \(g\) as a multiplier. For a block whose largest absolute value is \(m\), it stores the 8-bit scale \(m \times g / 6\). The largest value from calibration then gets the largest scale, 448. After the matrix multiplication, a [separate factor](https://github.com/vllm-project/vllm/blob/d37c76fd5a26204da5f548b0aef0864d617c374d/vllm/model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py#L166-L169) takes \(g\) out again. It is calculated from the checkpoint while the weights load and kept in a different tensor. A block with \(m = 1.56\) gets the scale 91.3, which E4M3 rounds to 88. The value 1.56 comes back as 1.50.

## How b12x scales the input of fc2

The b12x kernel computes the scale of each block from the 16 values in front of it. In [FlashInfer's quantizer](https://github.com/flashinfer-ai/flashinfer/blob/7ac8e6a88583dbb9ca027ba25e1787a8305cfd08/flashinfer/cute_dsl/fp4_common.py#L2687-L2710), the values are divided by the tensor scale \(g\):

$$
s = \mathrm{E4M3}\left(\frac{m}{6 \times g}\right)
$$

$$
q_i = \mathrm{FP4}\left(\frac{x_i}{s \times g}\right)
$$

Here \(x_i\) is one of the 16 values, \(s\) is the scale of the block, and \(q_i\) is the stored 4-bit value. The matrix multiplication then works with \(q_i \times s\), which is close to \(x_i / g\). FlashInfer expects the caller to multiply the result by \(g\) through another argument, `w2_alpha`. vLLM's b12x backend passes 1.0 there, so nothing puts \(g\) back.

This is correct as long as \(g\) is 1.0 as well. The kernel loses nothing by it, because the block scales already fit the values in front of it. The backend therefore wrote 1.0 into the tensor after loading the weights, and it [kept that same tensor](https://github.com/vllm-project/vllm/blob/d37c76fd5a26204da5f548b0aef0864d617c374d/vllm/model_executor/layers/fused_moe/experts/flashinfer_b12x_moe.py#L116-L125) as the input scale for the kernel:

```python
self.a2_gscale.fill_(1.0)
self._fc2_input_scale = self.a2_gscale
```

The second line copies no data. It gives one tensor two names. The block with \(m = 1.56\) now gets the scale 0.26, which E4M3 rounds to 0.25, and 1.56 comes back as 1.50. That matches the result of the default backend.

## The DeepGEMM warmup writes the scale back

DeepGEMM is another library of matrix kernels. vLLM compiles the DeepGEMM kernels that a model needs at startup, so that the first requests do not wait for the compiler. To find them, the warmup asks of every mixture of experts layer whether it may use DeepGEMM. It asks this for a b12x model too.

[The check](https://github.com/vllm-project/vllm/blob/d37c76fd5a26204da5f548b0aef0864d617c374d/vllm/model_executor/warmup/deep_gemm_warmup.py#L146-L154) needs the layer's data type, and it reads that from the layer's quantization config, the object that collects the scales of a layer for its kernels. It gets the config by calling `get_fused_moe_quant_config`, which builds the config again from the weights, `a2_gscale` included. The answer for an NVFP4 layer is no, and the warmup moves on. By then the rebuild has computed `a2_gscale` once more from the checkpoint.

Where that new value goes changed in November 2026. Earlier, each build made a new tensor, and b12x kept the old one with its 1.0. Since [PR #64692](https://github.com/vllm-project/vllm/pull/64692), a rebuild [refills the existing tensor](https://github.com/vllm-project/vllm/blob/d37c76fd5a26204da5f548b0aef0864d617c374d/vllm/model_executor/utils.py#L316-L331) in place. This keeps the memory address the same, which CUDA graphs depend on. A CUDA graph is a recorded sequence of GPU work that vLLM replays with the recorded addresses. The refill puts 351.09 into the tensor that b12x also calls `_fc2_input_scale`.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/vllm-b12x/fig_startup.svg" alt="Values at layer 0 through startup. On main, one tensor with two names holds 351.09 after the first build of the quant config, 1.0 after the b12x setup, and 351.09 again after the DeepGEMM warmup check, so the kernel divides by 351.09. With the PR, a2_gscale holds 351.09 throughout and the separate tensor _fc2_input_scale holds 1.0 from the b12x setup on, so the kernel divides by 1.0" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> The scale of layer 0 from the first build of the quantization config to the first request. On main, the warmup check refills the tensor that the kernel reads. With the PR, it refills a tensor that the b12x kernel never reads.<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

The check runs only when DeepGEMM is usable. The library itself comes with the vLLM wheel. The machine also needs version 12.9 or newer of nvcc, NVIDIA's CUDA compiler. [Two environment variables](https://github.com/vllm-project/vllm/blob/d37c76fd5a26204da5f548b0aef0864d617c374d/vllm/envs.py#L1796-L1800), `VLLM_USE_DEEP_GEMM` and `VLLM_MOE_USE_DEEP_GEMM`, have to be on, which is their default. The same model with the same command can therefore start up healthy on a machine with an older compiler.

## Sixteen values divided by 351

Take a block of 16 inputs of fc2 whose largest value is 1.56, first with the scale 1.0 and then with 351.09. I calculated these numbers from the source code of the kernel. They were not read from a GPU.

| Step | \(g\) = 1.0 | \(g\) = 351.09 |
|---|---|---|
| Block scale before rounding, \(1.56 / (6 \times g)\) | 0.26 | 0.00074 |
| Block scale in E4M3 | 0.25 | 0 |
| Stored 4-bit value | 6 | 0 |
| Value in the matrix multiplication | 1.50 | 0 |

E4M3 has no number between 0 and \(2^{-9}\) (about 0.00195). The scale 0.00074 lies below half of that, so it rounds to 0. The kernel then writes zeros for the whole block, because it cannot divide by a scale of 0. All 16 values are lost, including those that 4 bits could have held.

At layer 0 this happens to every block whose largest value is below about 2.06. That limit is \(6 \times 351.09 \times 2^{-10}\). A block with a larger value survives, but its values enter the multiplication about 351 times too small. The other layers have smaller scales, so fewer of their blocks round to zero. Their values are still divided by `a2_gscale`, by about 32 at layer 24 and by 1.39 at layer 47.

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

The change could also have gone into the warmup, which could reuse the config that already exists. That would remove this one trigger. The experts would still write into a tensor that belongs to the quantization config, and any later rebuild would undo it. With the PR, the experts own the 1.0.

Existing tests did not show the fault. The b12x tests are skipped on GPUs without compute capability 12.x, and the CI steps that collected them ran on such GPUs. The PR adds three tests and puts their file into the optional CI step for the DGX Spark, which runs when a maintainer starts it. Two of the tests rebuild the config of a layer and compare every tensor the kernel reads before and after. The third loads the real checkpoint, rebuilds the configs and asks for the capital of France. All three fail on main. They cover different mistakes: when I handed `a2_gscale` to the kernel again and left the new tensor in place, only the third test failed. The other two look at the tensors the experts hold and do not run the kernel.

## GSM8K before and after the change

GSM8K is a set of grade school math problems with one number as the answer. I asked the first 200 test questions on a Blackwell workstation, with greedy decoding and one server for each row.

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

1. At layer 24, `a2_gscale` is 31.6. Below \(2^{-6}\), the numbers of E4M3 are \(2^{-9}\) apart. Take the block whose largest value is 1.56 and calculate what the faulty kernel uses in place of 1.56. Below which largest value does a block of this layer become zero?
2. Suppose something writes 1.0 over `a2_gscale` while the default backend is running, after the weights have loaded. Is the output too large, too small or correct?
3. After a weight reload, vLLM builds the config first and repeats the b12x setup afterwards. Which scale does the kernel on main divide by then, and what would change if the order were reversed?
4. Design a test for this fault that needs no DeepGEMM and no full model. A GPU with compute capability 12.x is available.

??? success "Answers"
    1. The block scale is 1.56 / (6 × 31.6) = 0.0082. E4M3 rounds it to 4 × \(2^{-9}\) = 0.0078. The 4-bit value is 1.56 / (0.0078 × 31.6) = 6.3, which is cut to 6. The kernel uses 6 × 0.0078 = 0.047, about 33 times less than 1.56. A block becomes zero below 6 × 31.6 × \(2^{-10}\), about 0.19.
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
