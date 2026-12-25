---
description: "The local inference engines people discussed in 2026, from 云八云's video and the most starred new projects: what each one is, who builds it, why it drew attention and who it is for."
date: "2026-12-14"
updated: "2026-12-25"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/inference-engines-talked-about/cover-video.jpg"
tags:
  - Serving
hero: engines
---
# The inference engines people are talking about (December 2026)

An inference engine is the program between a model file and your hardware. A chat window or a coding agent sends it a prompt, it loads the weights and runs them, and tokens come back. This year a new local engine appeared every few weeks, mostly from one person or a small team, for one kind of machine. A reader with one GPU or one Mac therefore has to find the engine that fits.

What separates many of them is which machine they target and what they do when the model does not fit in GPU memory. For each engine people discussed most, I say what it is, who builds it and why people talk about it. I also say who it is for, and the last section maps machines to engines.

[云八云's video](https://www.youtube.com/watch?v=tNg_cbIAPXY) (2026-12-11) tested six engines: NInfer-all, Seppia, Strata, Basalt-Ada, Halocline and Xolotl. It also mentions Adamant. I added the others that drew the most GitHub stars or Hacker News discussion, with llama.cpp, vLLM and SGLang as the baseline. Many of these engines run mixture of experts (MoE) models, where a router sends each token to a few expert sub-networks. They also keep a KV cache, the attention keys and values of earlier tokens. Where the engines place both is in a separate post, [Seven lessons from today's inference engines](../inference-engine-lessons/).

The engines fall roughly into five groups. General runners such as llama.cpp run almost anywhere, while servers such as vLLM and SGLang serve many users at once. Strata and most engines built from it keep part of a large model outside the GPU. Some engines are written for one kind of chip or a few models. A few drop the usual base, with no GPU or no operating system. Outside this list, [Ollama](https://github.com/ollama/ollama) downloads and runs open models with one command, [MLX LM](https://github.com/ml-explore/mlx-lm) serves Apple silicon and [exo](https://github.com/exo-explore/exo) joins several devices.

## The engines in one table

Stars as of 2026-12-25.

| Engine | Stars | Since | Runs on | In one line |
|---|---:|---|---|---|
| [Strata](https://github.com/Niko1221/Strata/tree/68d642db54d4e41054f74ff09d9d173dbcaa446d) | 68,891 | 2026-09 | NVIDIA, AMD, Intel, Apple | a desktop app for big models |
| [ds4](https://github.com/antirez/ds4/tree/68112aaa8e8edefd8657d7f7a648c8f98666ed12) | 25,281 | 2026-05 | Mac, CUDA, ROCm | DeepSeek V4 Flash first |
| [Basalt](https://github.com/jesdga95/basalt/tree/7e8de8d2789489b3d27710851edc809abe1d0547) | 9,838 | 2026-10 | NVIDIA Blackwell | a Strata fork for RTX 50 and DGX Spark |
| [llm.asm](https://github.com/alesha-pro/llm.asm/tree/a0c042172bed5c029fd616431b9a9932c68e557c) | 9,499 | 2026-11 | RTX 3090 | boots from UEFI, no OS |
| [Splash](https://github.com/incoai/splash/tree/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d) | 4,943 | 2026-09 | Mac, M3 or newer | kernels made for each model |
| [NInfer](https://github.com/Neroued/ninfer/tree/dc60e8e94c3562386389b3ded024223e7000ffd1) | 3,701 | 2026-06 | RTX 5090, DGX Spark | selected models, tuned per GPU |
| [MTPLX](https://github.com/youssofal/MTPLX/tree/3657ab9c106bcea5ec00a9b6b76f9f363c34407b) | 3,060 | 2026-05 | Mac | multi-token prediction on the Mac |
| [openset-llm](https://github.com/opensetlabs/openset-llm/tree/e817f14b0a6cf2f8678f19e978cc237fc1e25474) | 1,975 | 2026-11 | x86 CPU, no GPU | a 27B model in 8 GB of RAM |
| [Seppia](https://github.com/sfumato-ai/seppia/tree/80587d00cd27459cfc9cb71cd83437133e5ad1a9) | 1,128 | 2026-12 | one 24 GB NVIDIA GPU | one binary, Qwen4 with 1M context |
| [Kapitsa](https://github.com/nace-ai/kapitsa/tree/6c9d22bec173b7163ca155d770e2701445733ddc) | 1,070 | 2026-10 | Mac, M1 or newer | starts coding agents on a local model |
| [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada/tree/99fb2ca00ee231ce0f0e64c590f03f45dc16429d) | 776 | 2026-11 | RTX 40 | Basalt for Ada cards |
| [NInfer-all](https://github.com/iamwavecut/ninfer-all/tree/dd39eebaf803d62714d84756ccf99c12fc7c0ed6) | 691 | 2026-08 | NVIDIA, Pascal to Blackwell | one repository that gathers the NInfer forks |
| [Xolotl](https://github.com/Indras-Mirror/Xolotl/tree/2f11e87798ee6c697dcbc712bec9244293508481) | 639 | 2026-10 | NVIDIA RTX and a lot of RAM | 552B DeepSeek on one gaming PC |
| [Adamant](https://github.com/nixcat-dev/adamant/tree/518b3173ff2a01a30571b28a598d2e0c1106872a) | 196 | 2026-11 | RTX 40, RTX 30 not yet validated | Basalt fork, early |
| [Halocline](https://github.com/T-Crypt/halocline/tree/4fdc1a95a4178218e38a416318157bb71f43d1f8) | 65 | 2026-11 | RTX 4090 | measures what each shortcut costs |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/df459bc3f961a48093f15e6fcf18e55db1ee846e) | 140,605 | 2023-03 | almost anything | the general local runner |
| [vLLM](https://github.com/vllm-project/vllm/tree/5a7d9370292783505a50a55129d5b96f6ff933fc) | 99,547 | 2023-02 | GPU servers | serving many users |
| [SGLang](https://github.com/sgl-project/sglang/tree/d5e3232126eb741c1125121642ae4f87e08b21b2) | 40,188 | 2024-01 | GPU servers | serving many users |

## The baseline: llama.cpp, vLLM, SGLang

llama.cpp runs almost any open model on almost any machine, from a laptop CPU to a GPU server. vLLM and SGLang serve many users at once from GPU servers. All three are general by design. The engines below give some of that up. Most target one kind of machine, several support only a few models, and they tune their kernels for that pair.

## The engines in 云八云's video

This part also covers NInfer and Basalt, because engines in the video are built from them.

Five engines here come from Strata's code. Basalt forks Strata ([Basalt](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/README.md?plain=1#L152)), and Basalt-Ada and Adamant fork Basalt ([Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada/blob/99fb2ca00ee231ce0f0e64c590f03f45dc16429d/README.md?plain=1#L3), [Adamant](https://github.com/nixcat-dev/adamant/blob/518b3173ff2a01a30571b28a598d2e0c1106872a/README.md?plain=1#L5-L8)). Xolotl was "Built from Strata, and grown a long way past it" ([Xolotl](https://github.com/Indras-Mirror/Xolotl/blob/2f11e87798ee6c697dcbc712bec9244293508481/README.md?plain=1#L7)). Halocline starts from a snapshot of Strata and Basalt code ([Halocline](https://github.com/T-Crypt/halocline/blob/4fdc1a95a4178218e38a416318157bb71f43d1f8/README.md?plain=1#L221-L225)).

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/inference-engines-talked-about/fig_engine_family_tree.svg" alt="Strata and the engines built from its code. Arrows point from the parent. Basalt forks Strata, Basalt-Ada and Adamant fork Basalt, and Xolotl is built from Strata. Halocline took a snapshot of Strata and Basalt code, drawn here from Basalt. The text at each dot names the GPUs the engine targets and what it adds." loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> Strata and the engines built from its code. Arrows point from the parent. Basalt forks Strata, Basalt-Ada and Adamant fork Basalt, and Xolotl is built from Strata. Halocline took a snapshot of Strata and Basalt code, drawn here from Basalt. The text at each dot names the GPUs the engine targets and what it adds.<span class="pb-cap-src">Image source: drawn by me from the README lines cited above.</span></figcaption>
</figure>

### Strata

Strata, by Niko Veit (Niko1221), is a desktop app for Windows, Linux and Mac: "Install the app, choose a model, and start chatting" ([README](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/README.md?plain=1#L116)). It runs big MoE models on gaming GPUs. Its Qwen4 packs are made for cards of 12, 24 and 32 GiB ([README](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/README.md?plain=1#L37)).

People talk about it because it made that a download instead of a project. A [Hacker News post](https://news.ycombinator.com/item?id=49953495) about it in October drew a long thread. It passed 60,000 stars in under three months, and five of the engines here grew from it. It is for anyone with a gaming PC or a Mac who wants a model running without a command line. Video: [07:50](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=470s).

### NInfer and NInfer-all

NInfer, by HaoJun Zhang (Neroued), is "Native C++/CUDA inference for selected models on RTX 5090 and DGX Spark" ([README](https://github.com/Neroued/ninfer/blob/dc60e8e94c3562386389b3ded024223e7000ffd1/README.md?plain=1#L3)). Its forks for other cards were gathered into one repository by Valeriy Selitskiy (WaveCut) as NInfer-all, which runs on NVIDIA GPUs "from Pascal to consumer Blackwell, from 8 GB of memory" ([README](https://github.com/iamwavecut/ninfer-all/blob/dd39eebaf803d62714d84756ccf99c12fc7c0ed6/README.md?plain=1#L8)). The video picked it for long context. NInfer-all reads a prompt of a million tokens on a single RTX 3090 by keeping the experts in host memory ([Qwen4 doc](https://github.com/iamwavecut/ninfer-all/blob/dd39eebaf803d62714d84756ccf99c12fc7c0ed6/docs/qwen4-35b-a3b.md?plain=1#L514-L517)). NInfer-all is for older or smaller NVIDIA cards that still need long context. Video: [03:46](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=226s).

### Seppia

Seppia, by sfumato, is "a single-binary C++20 and CUDA inference engine" for Qwen4-35B-A3B (35B total, about 3B active per token) and Inkling-2-Mini ([README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L34)). It has prebuilt releases for the RTX 3090, RTX 4090 and Blackwell ([README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L36)). It holds a 1M-token context on one 24 GiB GPU ([README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L34)). Its pitch: "You should not need a $30,000 datacenter GPU or a Python stack to run frontier MoEs at hardware speed" ([README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L32)).

It is the newest engine here, with a [repository created on 2 December](https://api.github.com/repos/sfumato-ai/seppia), and the video presents it as the daily driver. It calls itself a "Super early beta" ([README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L20)), and its licence is BUSL-1.1. Below $1M in revenue or funding, production use is free, but selling it as a hosted inference API is not covered ([README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L39)). It is for one 24 GB NVIDIA card running Qwen4 every day. Video: [05:36](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=336s).

### Basalt, Basalt-Ada and Adamant

Basalt, by Jesús Gulfo (jesdga95), runs large models on NVIDIA Blackwell, the RTX 50 cards and the DGX Spark ([README](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/README.md?plain=1#L4-L6)). It keeps what does not fit in GPU memory, the experts of a mixture-of-experts model, in system RAM ([README](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/README.md?plain=1#L4-L6)). Three of the engines here build on it, and all three target RTX 40 cards. Basalt-Ada, by KurrynDev, targets the RTX 40 series and adds ways to fit long context on 8 to 16 GB cards ([README](https://github.com/KurrynDev13/Basalt-Ada/blob/99fb2ca00ee231ce0f0e64c590f03f45dc16429d/README.md?plain=1#L3-L18)). Adamant, by nixcat-dev, targets the RTX 40 series, and its RTX 30 port builds but is not yet validated. It says it is in "early development" ([README](https://github.com/nixcat-dev/adamant/blob/518b3173ff2a01a30571b28a598d2e0c1106872a/README.md?plain=1#L5-L11)).

Blackwell owners should look at Basalt, while RTX 40 owners can try the forks and should expect rough edges. Video: Adamant at [08:10](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=490s), Basalt-Ada at [10:42](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=642s).

### Halocline

Halocline, by T-Crypt, calls itself "the engine that hides nothing" ([README](https://github.com/T-Crypt/halocline/blob/4fdc1a95a4178218e38a416318157bb71f43d1f8/README.md?plain=1#L6)). It runs the Qwen4 family on one RTX 4090 and "records the measured cost of every compression step" ([README](https://github.com/T-Crypt/halocline/blob/4fdc1a95a4178218e38a416318157bb71f43d1f8/README.md?plain=1#L7-L8)): what each shortcut, such as a smaller KV format, does to the answers. It is pre-alpha ([README](https://github.com/T-Crypt/halocline/blob/4fdc1a95a4178218e38a416318157bb71f43d1f8/README.md?plain=1#L12)). It is for RTX 4090 owners who want to know what each speedup costs before they turn it on.

### Xolotl

Xolotl, by Indras-Mirror, was built from Strata and adds its own engines for DeepSeek-V4.1, GLM-5.3-Flash and other models ([README](https://github.com/Indras-Mirror/Xolotl/blob/2f11e87798ee6c697dcbc712bec9244293508481/README.md?plain=1#L7-L10)). Its headline is "DeepSeek-V4.1-Flash, all 552 billion parameters, on one gaming PC" ([README](https://github.com/Indras-Mirror/Xolotl/blob/2f11e87798ee6c697dcbc712bec9244293508481/README.md?plain=1#L5)): an RTX 4090 with 110 GB of RAM ([README](https://github.com/Indras-Mirror/Xolotl/blob/2f11e87798ee6c697dcbc712bec9244293508481/README.md?plain=1#L73)), used as a local coding agent. Smaller cards work too: the README lists community runs on 12 GB cards, an RTX 3060 and an RTX 4070 ([README](https://github.com/Indras-Mirror/Xolotl/blob/2f11e87798ee6c697dcbc712bec9244293508481/README.md?plain=1#L102-L104)). It is for people who have that much RAM and want the largest open models at home.

## Other breakouts this year

### ds4 (DwarfStar)

DwarfStar, by Salvatore Sanfilippo (antirez), the [creator of Redis](https://en.wikipedia.org/wiki/Salvatore_Sanfilippo), "aims to be the best way to run a few excellent large language models on consumer hardware" ([README](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L5-L7)). It started with DeepSeek V4 Flash and added a few more models on Metal, CUDA and ROCm ([README](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L9-L14)). It is "deliberately narrow, not a general GGUF runner" ([README](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L16)). GGUF is llama.cpp's model file format. People talk about it because of who wrote it and because its [Hacker News launch](https://news.ycombinator.com/item?id=48050751) in May came early in this wave. It is for Macs with a lot of unified memory, or CUDA and ROCm machines, running the models it supports.

### llm.asm

llm.asm, by Alexey Fateev (alesha-pro), is an inference engine and "Ring-0 AI operating system" written in x86-64 assembly and hand-assembled NVIDIA SASS (NVIDIA GPU assembly) ([README](https://github.com/alesha-pro/llm.asm/blob/a0c042172bed5c029fd616431b9a9932c68e557c/README.md?plain=1#L7)). It boots from UEFI straight onto an RTX 3090 with "zero Linux, zero CUDA, zero NVIDIA driver" and runs Qwen4-35B-A3B ([README](https://github.com/alesha-pro/llm.asm/blob/a0c042172bed5c029fd616431b9a9932c68e557c/README.md?plain=1#L8)). Hacker News took it up as ["Bare Metal Qwen"](https://news.ycombinator.com/item?id=50648365) in November. I read it as a demonstration of how little software an engine needs, more than a daily driver. It is for people curious about what sits under CUDA.

## Built for one kind of machine

### Mac: Splash, Kapitsa and MTPLX

Splash, by Inco AI, is "A local inference engine for Apple silicon, built around the model" ([README](https://github.com/incoai/splash/blob/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d/README.md?plain=1#L7)). Each supported model gets its own Metal kernels for its shapes. It also gets its own speculative-decoding draft, a small model that proposes tokens for the big one to check ([README](https://github.com/incoai/splash/blob/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d/README.md?plain=1#L180-L181)). LM Studio added it as an experimental backend in September ([LM Studio](https://lmstudio.ai/blog/splash-engine)). It needs an M3 or newer.

Kapitsa, by nace.ai, is built for coding agents. It starts opencode, Claude Code, Codex, aider and others on a local model ([README](https://github.com/nace-ai/kapitsa/blob/6c9d22bec173b7163ca155d770e2701445733ddc/README.md?plain=1#L18)). It runs on any M1 or newer ([README](https://github.com/nace-ai/kapitsa/blob/6c9d22bec173b7163ca155d770e2701445733ddc/README.md?plain=1#L24)).

MTPLX, by Youssof Altoukhi, "brought native multi-token prediction (MTP) to the Mac" ([README](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/README.md?plain=1#L15)): the model proposes several tokens per step and keeps the ones that check out.

All three start coding agents on a local model ([Splash](https://github.com/incoai/splash/blob/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d/README.md?plain=1#L35), [MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/README.md?plain=1#L29)). On an M1 or M2, use Kapitsa or MTPLX, and MTPLX also ships as a Mac app ([README](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/README.md?plain=1#L15)).

### CPU only: openset-llm

openset-llm, by Open Set Labs, promises "Fast LLM inference on the hardware you already own. No GPU. 8 GB of RAM, or less" ([README](https://github.com/opensetlabs/openset-llm/blob/e817f14b0a6cf2f8678f19e978cc237fc1e25474/README.md?plain=1#L3)). It runs a 27B model on an x86-64 CPU under Linux or WSL2, fastest with AVX-512, and installs already built, with a chat page ([README](https://github.com/opensetlabs/openset-llm/blob/e817f14b0a6cf2f8678f19e978cc237fc1e25474/README.md?plain=1#L37)). It claims 3 to 4 times the speed of the next-fastest engine it tested on the same machine ([README](https://github.com/opensetlabs/openset-llm/blob/e817f14b0a6cf2f8678f19e978cc237fc1e25474/README.md?plain=1#L5)). It is for Linux machines without a GPU.

## Which engine fits which machine

This list is my reading of the sections above.

1. A Mac: MTPLX or Kapitsa, Splash on an M3 or newer, or ds4 for DeepSeek V4 Flash.
2. An RTX card, a supported Radeon or an Apple silicon Mac, without a command line: Strata.
3. An RTX 50 card: Basalt. An RTX 5090 or a DGX Spark: Basalt or NInfer.
4. An RTX 40 card: Basalt-Ada or Adamant. On a 4090, Halocline shows what each shortcut costs.
5. One 24 GB NVIDIA card: Seppia. An older or smaller NVIDIA card, from 8 GB: NInfer-all.
6. An RTX card and a lot of RAM: Xolotl, measured on an RTX 4090 with 110 GB.
7. No GPU, on Linux or WSL2: openset-llm.
8. Many users on GPU servers: vLLM or SGLang. Everything else: llama.cpp.

## Exercises

Pick the engine you would try on your own machine. Then answer these questions from its README at the pinned commit.

1. Which GPU or chip does it support, and which models?
2. How does it describe its own maturity?
3. What licence does it use?
4. If it claims a speed-up, what does it compare against?

## Citation

Cited as:

> Chiu, Wayne. (Dec 2026). The inference engines people are talking about (December 2026). wayne.is-a.dev. https://wayne.is-a.dev/blog/inference-engines-talked-about/

```bibtex
@article{chiu2026engines-talked-about,
  title   = "The inference engines people are talking about (December 2026)",
  author  = "Chiu, Wayne",
  journal = "wayne.is-a.dev",
  year    = "2026",
  month   = "Dec",
  url     = "https://wayne.is-a.dev/blog/inference-engines-talked-about/"
}
```

## References

1. 云八云. [Video on Qwen 4 35B inference frameworks](https://www.youtube.com/watch?v=tNg_cbIAPXY) (title in Chinese, my translation: "Slow local AI may not be the GPU's problem? A comparison of Qwen 4 35B inference frameworks"). YouTube, 11 Dec 2026.
2. Hacker News. ["Run Qwen 3.8 Flash Next (125B) on consumer hardware (RTX 4090) at 100T/s"](https://news.ycombinator.com/item?id=49953495). 4 Oct 2026.
3. Hacker News. ["DeepSeek 4 Flash local inference engine for Metal"](https://news.ycombinator.com/item?id=48050751). 7 May 2026.
4. Hacker News. ["Bare Metal Qwen"](https://news.ycombinator.com/item?id=50648365). 25 Nov 2026.
5. LM Studio. ["Splash Engine - the fastest local Qwen3.8 on Apple Silicon"](https://lmstudio.ai/blog/splash-engine). LM Studio Blog, 18 Sep 2026.
6. Wikipedia. ["Salvatore Sanfilippo"](https://en.wikipedia.org/wiki/Salvatore_Sanfilippo).

The README of each engine is linked inline, and the table links each repository, at the commit I read.
