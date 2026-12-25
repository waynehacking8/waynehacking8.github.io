---
description: "What 23 inference projects, from llama.cpp, vLLM and SGLang to one-person engines, teach about where MoE experts and the KV cache should live: seven design lessons read from their own docs, with few numbers."
date: "2026-12-14"
updated: "2026-12-25"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/inference-engine-lessons/cover-llamacpp.png"
tags:
  - Serving
  - Architecture
hero: experts
---
# Seven lessons from today's inference engines

An inference engine is the program that runs a model on your hardware. A hard case for it is a mixture-of-experts (MoE) model bigger than GPU memory.

Picture three shelves: GPU memory is small and fast, host RAM is larger and slower, and the SSD is larger and slower again. Two things have to be placed on them. One is the weights, split into experts of which each token uses only a few. The other is the KV cache, the attention keys and values of the tokens so far, which grows with the conversation. So the engine decides what stays on the top shelf, what waits below and when to move it.

New engines that make these choices keep appearing, many of them for only a few models ([ds4](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L16)).

I read the design docs of 23 projects to see how each one decides, picked by stars or discussion. They include llama.cpp, vLLM and SGLang, one-person engines, a few forks and one public log of experiments (list at the end). I skipped the benchmarks. What I found comes down to seven design lessons, and the Exercises section turns them into six questions to ask any new engine.

Placement inside an engine is only one way to make a model fit. Other work stores the weights in fewer bits, as in [GPTQ](https://arxiv.org/abs/2210.17323). [FlexGen](https://arxiv.org/abs/2303.06865) trades latency for throughput by offloading with large batches, and [exo](https://github.com/exo-explore/exo) splits a model across several devices. This post stays with placement.

## Experts form a working set

Each token uses only a few experts per layer, and the next token often uses the same ones. So an engine can keep a working set of experts on the GPU and page the rest in from host memory, "so expert capacity is bounded by host RAM rather than VRAM" ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L14-L17)). llama.cpp ([MoE cache](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L3)), ktransformers ([hot and cold experts](https://github.com/kvcache-ai/ktransformers/blob/4dc041a4743b47a93503588234ae6f5a52b6cedf/README.md?plain=1#L93)) and Strata ([learned hot set](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/HOW_IT_WORKS.md?plain=1#L14-L15)) also keep the hot experts on the GPU. ktransformers and Strata compute the others on the CPU.

When the model outgrows RAM, the same idea moves one tier down to the SSD ([ds4](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/docs/SSD_STREAMING.md?plain=1#L5-L8), [SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L252-L256)). It is the operating system's working set ([Denning, 1968](https://doi.org/10.1145/363095.363141)), with the router (the layer that picks experts for each token) as the access pattern.

## Ship weights or ship work, and measure

A missing expert can be copied to the GPU ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L19-L21)). It can also be computed on the CPU where its weights already sit, so "Only activations cross the bus" ([llm.asm](https://github.com/alesha-pro/llm.asm/blob/a0c042172bed5c029fd616431b9a9932c68e557c/00-engine/kernels/gfx1032/MEMORY_PLAN.md?plain=1#L17-L20), [Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/HOW_IT_WORKS.md?plain=1#L27)).

Activations are small, but the CPU computes slower. llama.cpp lets you split the misses between the two, because "The best share depends on the machine, the model and the cache size" ([llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L12)). Measure it on your machine and keep the switch.

## Replay router traces

Router decisions are cheap to log, so a cache policy can be tested offline. llama.cpp replays recorded routing to tune its cache ([llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L41-L43)).

The playbook runs a simulator "before writing engine code: static, random, your policy, Belady" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L77)). Belady's optimal policy ([Belady, 1966](https://doi.org/10.1147/sj.52.0078)) shows the headroom. Count moves as well as hits: "A policy with more hits and many more moves can be slower" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L79)).

## Experts and KV share one budget

Experts and KV share GPU memory, so an engine must choose which gives way. SGLang sizes the KV first by default and gives the experts the rest ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L330-L340)). Basalt does the same. When experts want room back, it parks idle cached conversations, "the longest idle first" ([Basalt](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/docs/architecture/batching.md?plain=1#L100-L119)).

Basalt's order is KV that a running request needs, then experts, then KV kept in case a conversation returns. Write this order down. In my reading, it decides whether the engine favours long contexts or fast decoding (generating tokens one at a time).

## Cache keys and restore points in agent loops

An agent sends its whole conversation again with every call. The engine keeps the work on the part it has seen, and resumes from there. Two choices decide how much it can keep: how it recognises that part, and at which positions it can resume.

Some models also carry a **recurrent state**, a summary of all tokens so far that changes with every token. The engine can resume such a model only at a position where it saved a copy of that state. MTPLX compared itself with vLLM on both choices:

1. **vLLM** recognises content. It hashes the tokens in blocks of 16 and [can save the state at every block](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L27-L36), also while it writes an answer.
2. **MTPLX** recognises conversations. It keeps the exact tokens of each one. It saves the state [only at a few positions of the prompt](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L38-L42), because one copy takes about 200 MB for the model it tested, Flash-Next. It saves none while it writes an answer.

Suppose one token changes inside an answer of 2,300 tokens. vLLM redoes the work from the start of that block of 16. MTPLX goes back to the end of the prompt and redoes the whole answer.

One trailing newline stripped from a tool argument [is enough for that](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L43-L49). When the conversation comes back, MTPLX now puts the exact text it once wrote in place of its earlier answers. It also [plans to save the state while it writes](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L71-L76). Strata has an option for chats whose last message is edited: it [saves the state at the previous turn](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/MESSAGE_BOUNDARY_CACHE.md?plain=1#L1-L9).

If you build an engine, let the cache recognise content. If you only use one, first find what changes the earlier text in your client, "before any engine work" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/11-sessions-and-prompt-cache.md?plain=1#L59)).

## State what must stay exact

Precision is spent unevenly. Keys need more precision than values ([ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/blob/bc40f75d218eaf8f4256ed5f8d9b87120e8ecb1b/github-data/issues/92%20-%20Bug_%20Quantized%20KV%20cache%20produces%20garbage%20in%20situation%20where%20llama.cpp%20do.md?plain=1#L41-L45)). Seppia keeps the first and most recent tokens in BF16 (a 16 bit floating point format) ([SealKV](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/docs/sealkv.md?plain=1#L21-L27)).

The better docs also say what must not change. SGLang's paged experts are bit-identical for some formats with deterministic mode on ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L23-L32)). In Basalt "A kernel never picks its arithmetic by row count when that would change a row's bits" ([Basalt](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/docs/architecture/continuous.md?plain=1#L141)).

A live cache that moves experts between GPU and CPU compute can break this: "A live cache makes output non-deterministic" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L60)). Hence the rule: "For any quality check, freeze the cache content" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L81)).

## Keep the failures

The best docs keep what did not work. The playbook logs each hypothesis with its verdict ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/README.md?plain=1#L3)), such as "A short DeepSeek quant benchmark showed a 27% decode gain. Real generation gained 2%" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/README.md?plain=1#L27)). Kapitsa appends errata instead of rewriting results ([Kapitsa](https://github.com/nace-ai/kapitsa/blob/6c9d22bec173b7163ca155d770e2701445733ddc/bench/results/2026-10-24-m5-pro-flash-next-ssd/README.md?plain=1#L178)).

Strata keeps the test where a shortcut gave an answer that "began with an invented row", and ships that shortcut off ([Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/KVA.md?plain=1#L1-L23)). llama.cpp warns contributors that "AI-written PRs often overstate the gain" ([llama.cpp](https://github.com/ggml-org/llama.cpp/blob/fc235780d02c81c669de93b9af313b1c62fdb3c3/AGENTS.md?plain=1#L188)).

## Old ideas at a lower price

None of this is new: working sets and Belady come from operating systems, while trace simulation and cache tiers are familiar from computer architecture. Expert offloading ([Eliseev and Mazur, 2023](https://arxiv.org/abs/2312.17238)), CPU experts ([Kamahori et al., 2024](https://arxiv.org/abs/2402.07033)) and paged KV come from papers. Paged KV splits the KV cache into pages like virtual memory ([Kwon et al., 2023](https://arxiv.org/abs/2309.06180)).

What changed is the cost of tuning an engine for one model, which coding agents have made much cheaper ([Gao, 2026](https://edwingao.com/posts/shrinking-half-life-of-an-inference-advantage)). The big projects take the results back: llama.cpp merged a port of a fork's MoE cache four days after the PR opened ([#29887](https://github.com/ggml-org/llama.cpp/pull/29887)).

## Exercises

These are the six questions I now ask any new engine. Pick one project from the list below and answer them from its own docs. Link the line that supports each answer. The questions follow the order of the lessons.

1. Where do the experts live, and what moves on a miss?
2. How was the cache policy tested?
3. When KV and experts compete for memory, which gives way?
4. What is the cache key, and where can a conversation resume?
5. Which outputs must stay bit-identical?
6. What did it try that failed?

??? info "The 23 projects I read"

    Stars as of 2026-12-25. Each link opens the commit I read.

    | Engine | Stars | Engine | Stars |
    |---|---:|---|---:|
    | [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/df459bc3f961a48093f15e6fcf18e55db1ee846e) | 140,605 | [MTPLX](https://github.com/youssofal/MTPLX/tree/3657ab9c106bcea5ec00a9b6b76f9f363c34407b) | 3,060 |
    | [vLLM](https://github.com/vllm-project/vllm/tree/5a7d9370292783505a50a55129d5b96f6ff933fc) | 99,547 | [openset-llm](https://github.com/opensetlabs/openset-llm/tree/e817f14b0a6cf2f8678f19e978cc237fc1e25474) | 1,975 |
    | [Strata](https://github.com/Niko1221/Strata/tree/68d642db54d4e41054f74ff09d9d173dbcaa446d) | 68,891 | [RustingStrata](https://github.com/RustingStudio/RustingStrata/tree/ea248e2a7dfd41cace487639f9b270fa32245344) | 1,249 |
    | [SGLang](https://github.com/sgl-project/sglang/tree/d5e3232126eb741c1125121642ae4f87e08b21b2) | 40,188 | [Seppia](https://github.com/sfumato-ai/seppia/tree/80587d00cd27459cfc9cb71cd83437133e5ad1a9) | 1,128 |
    | [ds4](https://github.com/antirez/ds4/tree/68112aaa8e8edefd8657d7f7a648c8f98666ed12) | 25,281 | [Kapitsa](https://github.com/nace-ai/kapitsa/tree/6c9d22bec173b7163ca155d770e2701445733ddc) | 1,070 |
    | [ktransformers](https://github.com/kvcache-ai/ktransformers/tree/4dc041a4743b47a93503588234ae6f5a52b6cedf) | 19,815 | [ninfer-all](https://github.com/iamwavecut/ninfer-all/tree/dd39eebaf803d62714d84756ccf99c12fc7c0ed6) | 691 |
    | [Basalt](https://github.com/jesdga95/basalt/tree/7e8de8d2789489b3d27710851edc809abe1d0547) | 9,838 | [Avalon](https://github.com/freriadoc/Avalon/tree/3b8b5657e0748532022f9b70a1862cec86055df0) | 680 |
    | [llm.asm](https://github.com/alesha-pro/llm.asm/tree/a0c042172bed5c029fd616431b9a9932c68e557c) | 9,499 | [Xolotl](https://github.com/Indras-Mirror/Xolotl/tree/c712754e9a97291919612af926a296b810d1d5a9) | 639 |
    | [mlx-lm](https://github.com/ml-explore/mlx-lm/tree/ba37bdb78c9990b248a22a3b9994eb30722ace08) | 8,071 | [inference-optimization-playbook](https://github.com/alesha-pro/inference-optimization-playbook/tree/8ae16c8eb924a9e4c3d4547f40b173d616104b35) | 204 |
    | [Splash](https://github.com/incoai/splash/tree/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d) | 4,943 | [qvac-fabric-llm.cpp](https://github.com/tetherto/qvac-fabric-llm.cpp/tree/e89ce354fa05f9452221c77c4175eb7bf6997e34) | 204 |
    | [NInfer](https://github.com/Neroued/ninfer/tree/dc60e8e94c3562386389b3ded024223e7000ffd1) | 3,701 | [SmallTide](https://github.com/raspy135/SmallTide/tree/1eeb36b3a4c363d00d2048b71e0dd91c8b3a69c8) | 125 |
    | [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/tree/bc40f75d218eaf8f4256ed5f8d9b87120e8ecb1b) | 3,651 | | |

## Citation

Cited as:

> Chiu, Wayne. (Dec 2026). Seven lessons from today's inference engines. wayne.is-a.dev. https://wayne.is-a.dev/blog/inference-engine-lessons/

```bibtex
@article{chiu2026engine-lessons,
  title   = "Seven lessons from today's inference engines",
  author  = "Chiu, Wayne",
  journal = "wayne.is-a.dev",
  year    = "2026",
  month   = "Dec",
  url     = "https://wayne.is-a.dev/blog/inference-engine-lessons/"
}
```

## References

1. Denning, Peter J. ["The working set model for program behavior"](https://doi.org/10.1145/363095.363141). Communications of the ACM 11(5), 1968.
2. Belady, L. A. ["A study of replacement algorithms for a virtual-storage computer"](https://doi.org/10.1147/sj.52.0078). IBM Systems Journal 5(2), 1966.
3. Eliseev, Artyom and Denis Mazur. ["Fast Inference of Mixture-of-Experts Language Models with Offloading"](https://arxiv.org/abs/2312.17238). arXiv 2312.17238, 2023.
4. Kamahori, Keisuke, Tian Tang, Yile Gu, Kan Zhu and Baris Kasikci. ["Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models"](https://arxiv.org/abs/2402.07033). arXiv 2402.07033, 2024.
5. Kwon, Woosuk et al. ["Efficient Memory Management for Large Language Model Serving with PagedAttention"](https://arxiv.org/abs/2309.06180). arXiv 2309.06180, 2023.
6. Gao, Wenyao. ["The Shrinking Half-Life of an Inference Advantage"](https://edwingao.com/posts/shrinking-half-life-of-an-inference-advantage). 12 Dec 2026.
7. llama.cpp. ["llama : add a GPU cache for MoE experts kept in host memory"](https://github.com/ggml-org/llama.cpp/pull/29887), pull request #29887, merged 7 Oct 2026.

The design docs and READMEs of the 23 projects are linked inline, each at the commit I read.
