---
description: "A walkthrough of the Thinking Machines Lab Inkling 975B architecture: 5:1 sliding-window attention, relative position embeddings, short convolutions, jointly normalized MoE, and hybrid Muon/Adam optimization."
date: "2026-07-20"
updated: "2026-12-15"
language: "en"
hero: inkling
image: "https://wayne.is-a.dev/assets/blog/inkling-cover.png"
tags:
  - Architecture
  - MoE
  - Multimodal
---

# Inkling 975B: How 5:1 Hybrid Attention Reallocates Compute

A 975B model with a 1M-token window has two costs to control: attention over long sequences and compute per token. On July 15, 2026, Thinking Machines Lab released its first open-weight model, **Inkling**. It has 975B total parameters and activates 41B per token. It supports up to 1M tokens of context and was pretrained on 45T text, image, audio and video tokens. The lab positions it as a natively multimodal base model meant for fine-tuning. It uses sparse activation and hybrid attention to keep inference cost under control.[^inkling-release][^inkling-card]

This post follows the architecture from attention to the multimodal input. On the way it covers position encoding, local mixing, the mixture of experts and the optimizer. It separates what the lab published from what I infer, and it ends with exercises on the numbers.

<figure class="pb-article-hero">
  <img src="/assets/blog/inkling-cover.png" width="1200" height="630" alt="Official launch key visual for Thinking Machines Lab Inkling" loading="lazy" decoding="async">
  <figcaption>Official launch key visual<span class="pb-cap-inline"><span class="pb-cap-dot"> · </span><a href="https://thinkingmachines.ai/news/introducing-inkling/">Source: Thinking Machines Lab</a></span></figcaption>
</figure>

## Architecture at a glance

- A **975B total / 41B active** MoE Transformer with 1M context.
- The attention layers use a **5:1 sliding-window / global** mix instead of global attention in every layer.
- RoPE is dropped in favor of **relative positional embedding**.
- **Short convolution** is added to the attention projections and the residual branches.
- 256 routed experts (picked per token by a router) and 2 shared experts (used by every token), with 6 routed experts active per token. The scores of both kinds of expert are normalized together.
- **Muon** (an optimizer for 2D weight matrices) for the large matrices, **Adam** for everything else.
- Vision and audio use encoder-free input, then are processed together with text tokens.

## 5:1 hybrid attention: global compute happens less often

Methods like MLA (DeepSeek's latent attention) mainly compress the KV cache (the stored keys and values of past tokens). That is a different axis from whether every layer runs global attention. Inkling makes a more direct structural trade. In every six attention layers, five look only at a local sliding window and one keeps a global view, with 8 KV heads.

One layer in six still exchanges information across segments, and the other five confine most of their compute to nearby tokens. For long sequences this lowers how dense global attention is. It deals with how often global compute happens, which is a different problem from shrinking the cache representation.

The lab has published only the architecture ratio and benchmarks so far, with no full ablations. So I can't attribute every speed difference to the 5:1 attention. I can't generalize it to "always faster than every compressed attention."

### Writing the 5:1 saving as a cost formula

Let the sequence length be $n$ and the sliding-window width $w$. The estimate counts attention scores for the newest token, at the end of the sequence, with $w$ fixed and $w \le n$. A global layer scores that token against $n$ positions, and a local layer against $w$. For a group of six layers:

$$
C_{\text{Inkling}} \propto 5w+n,
\qquad
\frac{C_{\text{Inkling}}}{C_{\text{all-global}}}
=\frac{5w+n}{6n}
=\frac{1}{6}+\frac{5w}{6n}.
$$

Summed over every token of a causal sequence, a global layer computes about $n^2/2$ scores and a local layer about $nw-w^2/2$, so the share is somewhat higher: $\frac{1}{6}+\frac{5}{6}\left(\frac{2w}{n}-\frac{w^2}{n^2}\right)$. At $n=10w$ that is 32.5%, against 25% for the newest token.

When $n \gg w$, both shares approach one sixth of six global layers, and they never drop to zero. Over the whole sequence the global layer still costs $O(n^2)$. End-to-end latency also includes the QKV projections, MoE, communication and memory movement, so the formula does not mean the whole model gets six times faster.

## Relative position embeddings replace RoPE

Inkling uses relative position embeddings instead of the RoPE found in Llama, Qwen and most current models. The lab says that in this hybrid sliding-window architecture, relative position representations extrapolate better to longer sequences.

My intuition: RoPE rotates position information into the query and key, while relative position methods express the distance between tokens directly. The latter fits a fixed local window naturally. Local attention mostly cares about "how many positions apart", and the global layers handle integration across windows.

Inkling's choice applies only to this hybrid sliding-window architecture. Position encoding still has to be evaluated together with the attention topology. It cannot be compared on its own, apart from the rest of the model.

## Short convolution handles local mixing

Inkling adds short convolutions in two places:

1. After the key/value projection in every attention layer.
2. Before the attention and MLP residual branches return to the main residual stream.

The short convolution handles nearby patterns first, and attention keeps handling content-dependent and longer-range relations. This gives the Transformer an extra data path with a local inductive bias.

## MoE: shared and routed experts settled together

Inkling's MoE largely follows DeepSeek-V3. Each layer has **256 routed experts + 2 shared experts**. Each token selects 6 routed experts, the router uses a sigmoid, and load balancing uses an auxiliary-loss-free bias (a per-expert score offset).

Inkling **jointly normalizes** the scores of the selected routed experts and the shared experts, then combines the outputs with those weights. The router can therefore allocate the contribution of both kinds of expert on the same scale.

The Thinking Machines release post and model card describe this mechanism but do not name it. The Day-0 systems article published jointly by LMSYS/SGLang and Thinking Machines calls it a **shared-expert sink**. So "Sink MoE" works as an engineering shorthand. Concretely, shared and routed experts share one normalized weight budget.[^inkling-day0]

## Muon for matrices, Adam for everything else

Training uses a hybrid optimizer strategy: **Muon** for large matrix weights and **Adam** for the other parameters. The lab also couples weight decay strength to the square of the learning rate, to control the weight scale across different training lengths.

Muon applies an update that respects matrix geometry, while vectors and scalars such as biases and norms stay on the mature Adam path. It is an engineering split by parameter structure. The lab does not claim the optimizer alone removes all loss spikes. It does not present VRAM savings as the sole conclusion of this design.

### Deployment still has to hold 975B weights

41B active parameters describes the weights that take part in computing each token. It is not the capacity needed to load the checkpoint. As an idealized lower bound, 975B BF16 (16-bit float) weights take about $975\times 10^9\times2$ bytes, which is about **1.95 TB**. The 4-bit weights alone are about **487.5 GB**, before scales, metadata, embeddings, KV cache and runtime workspace.

That is the same order of magnitude as the lab's stated minimum aggregate VRAM of 2 TB for BF16 and 600 GB for NVFP4 (NVIDIA's 4-bit float format). MoE saves active compute. It does not remove the cost of weight storage or the bandwidth cost of expert routing.

## Encoder-free multimodal input still needs preprocessing

Inkling's vision and audio components are trained jointly from scratch. Audio uses dMel spectrograms. Images are cut into 40×40 patches and passed through a four-layer hMLP and a lightweight embedding. The main model then receives them together with the text tokens.

Inkling uses an **encoder-free multimodal architecture**: there is no large separate vision or audio encoder with late fusion. Images and audio still go through patching, spectrograms, the hMLP and embeddings before they reach the main model.

## Limits of the benchmark comparisons

Thinking Machines says plainly that Inkling is not the strongest open or closed model today. The lab emphasizes the capability profile, reasoning token efficiency, native text/image/audio, and customization through Tinker. Some evaluations use an internal harness, and external models may use self-reported numbers, so any cross-model comparison has to account for harness and checkpoint differences.

The lab says pretraining started from scratch. For post-training, the initial SFT (supervised fine-tuning) still used synthetic data generated by open-weight models, Kimi K2.5 among them. Only afterwards did most of the compute go into large-scale RL (reinforcement learning). So I don't summarize it as "no distillation at all."

## What deployment will cost

975B only describes the size of the checkpoint. Actual compute and deployment cost also depend on the 5:1 attention, the 41B active parameters, expert routing, weight format and context length. Those say more about what the system really pays than total parameters alone.

## Exercises

1. With sliding-window width $w$ and sequence length $n=100w$, what share of the all-global attention-score cost does one Inkling group of six layers pay for the newest token? Use the first formula above.
2. What share of the 975B parameters is active per token? How many experts take part in one token's MoE output, counting shared experts?
3. Compute the weight memory of 975B parameters at 8 bits each, and the BF16 weight memory of only the 41B active parameters. Which number sets the minimum deployment size?
4. The lab states a minimum aggregate VRAM of 600 GB for NVFP4. How much of it is left after the 4-bit weights alone?

??? success "Answers"
    1. $\frac{1}{6}+\frac{5w}{6\cdot100w}=\frac{1}{6}+\frac{5}{600}\approx0.175$, so about 17.5%. Over the whole sequence it is about 18.3%. The estimate leaves out projections, MoE and communication.
    2. $41/975\approx4.2\%$. Each token uses 6 routed experts and the 2 shared experts, which makes 8 of the 258 experts in a layer.
    3. About 975 GB at 8 bits, and $41\times10^9\times2=82$ GB for the active weights in BF16. The 975 GB total sets the minimum, because every expert has to be resident.
    4. $600-487.5=112.5$ GB, about 19% of the budget. It has to hold scales, metadata, embeddings, KV cache and runtime workspace.

## Citation

> Chiu, Wayne. (Jul 2026, updated Dec 2026). Inkling 975B: How 5:1 hybrid attention reallocates compute. wayne.is-a.dev. https://wayne.is-a.dev/blog/inkling-975b-architecture/

## References

[^inkling-release]: [Thinking Machines Lab, “Introducing Inkling”](https://thinkingmachines.ai/news/introducing-inkling/). The release post is the source for the public architecture overview and training-token count.
[^inkling-card]: [Inkling Model Card](https://thinkingmachines.ai/model-card/inkling/). Used for parameter, context, modality, training, and deployment-memory details.
[^inkling-day0]: [LMSYS, “Inkling Day-0 Support”](https://www.lmsys.org/blog/2026-07-15-inkling-day0-support). Used only for the serving-system terminology and implementation notes.
