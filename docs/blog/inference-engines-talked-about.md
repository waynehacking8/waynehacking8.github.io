---
description: "The local inference engines people discussed in 2026, from 云八云's video and the most starred new projects: what each one is, who builds it, why it drew attention and who it is for."
date: "2026-12-14"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/inference-engines-talked-about/fig_engine_family_tree.png"
tags:
  - Serving
---

# The inference engines people are talking about (December 2026)
*最近大家在討論的推理引擎*

This year a new local inference engine has turned up every few weeks, most of them from one person or a small team. [云八云's video](https://www.youtube.com/watch?v=tNg_cbIAPXY) (2026-12-11) covered seven of them. I added the others that drew the most GitHub stars or Hacker News discussion, and kept llama.cpp, vLLM and SGLang as the baseline. For each engine I say what it is, who builds it, why people talk about it, and who it is for. How they place MoE experts and the KV cache is in a separate post, [Seven lessons from today's inference engines](../inference-engine-lessons/).

??? note "中譯"

    今年每隔幾週就冒出一個新的本地推理引擎，大多是一個人或小團隊做的。[云八云的影片](https://www.youtube.com/watch?v=tNg_cbIAPXY)（2026-12-11）談到其中七個。我再補上 GitHub 星數或 Hacker News 討論最多的幾個，並把 llama.cpp、vLLM、SGLang 當作基準。每個引擎我回答四件事：它是什麼、誰做的、為什麼大家在討論、適合誰。它們怎麼擺放 MoE 的 expert 和 KV cache，寫在另一篇：[Seven lessons from today's inference engines](../inference-engine-lessons/)。

## At a glance
*一覽*

Stars as of 2026-12-14.

| Engine | Stars | Since | Runs on | In one line |
|---|---:|---|---|---|
| [Strata](https://github.com/Niko1221/Strata/tree/68d642db54d4e41054f74ff09d9d173dbcaa446d) | 62,865 | 2026-09 | NVIDIA, AMD, Intel, Apple | a desktop app for big models |
| [ds4](https://github.com/antirez/ds4/tree/68112aaa8e8edefd8657d7f7a648c8f98666ed12) | 24,596 | 2026-05 | Mac, CUDA, ROCm | DeepSeek V4 Flash first |
| [llm.asm](https://github.com/alesha-pro/llm.asm/tree/a0c042172bed5c029fd616431b9a9932c68e557c) | 7,694 | 2026-11 | RTX 3090 | boots from UEFI, no OS |
| [Basalt](https://github.com/jesdga95/basalt/tree/7e8de8d2789489b3d27710851edc809abe1d0547) | 6,888 | 2026-10 | NVIDIA Blackwell | a Strata fork for RTX 50 and DGX Spark |
| [Splash](https://github.com/incoai/splash/tree/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d) | 4,160 | 2026-09 | Mac, M3 or newer | kernels made for each model |
| [NInfer](https://github.com/Neroued/ninfer/tree/dc60e8e94c3562386389b3ded024223e7000ffd1) | 3,622 | 2026-06 | RTX 5090, DGX Spark | selected models, tuned per GPU |
| [MTPLX](https://github.com/youssofal/MTPLX/tree/3657ab9c106bcea5ec00a9b6b76f9f363c34407b) | 3,025 | 2026-05 | Mac | multi-token prediction on the Mac |
| [openset-llm](https://github.com/opensetlabs/openset-llm/tree/e817f14b0a6cf2f8678f19e978cc237fc1e25474) | 2,990 | 2026-11 | x86 CPU, no GPU | a 27B model in 8 GB of RAM |
| [Kapitsa](https://github.com/nace-ai/kapitsa/tree/6c9d22bec173b7163ca155d770e2701445733ddc) | 1,028 | 2026-10 | Mac, M1 or newer | starts coding agents on a local model |
| [Xolotl](https://github.com/Indras-Mirror/Xolotl/tree/2f11e87798ee6c697dcbc712bec9244293508481) | 615 | 2026-10 | RTX 4090 and a lot of RAM | 552B DeepSeek on one gaming PC |
| [Seppia](https://github.com/sfumato-ai/seppia/tree/80587d00cd27459cfc9cb71cd83437133e5ad1a9) | 612 | 2026-12 | one 24 GB NVIDIA GPU | one binary, Qwen4 with 1M context |
| [NInfer-all](https://github.com/iamwavecut/ninfer-all/tree/dd39eebaf803d62714d84756ccf99c12fc7c0ed6) | 525 | 2026-08 | NVIDIA, Pascal to Blackwell | NInfer's forks in one line |
| [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada/tree/99fb2ca00ee231ce0f0e64c590f03f45dc16429d) | 306 | 2026-11 | RTX 40 | Basalt for Ada cards |
| [Adamant](https://github.com/nixcat-dev/adamant/tree/518b3173ff2a01a30571b28a598d2e0c1106872a) | 186 | 2026-11 | RTX 40, RTX 30 planned | Basalt fork, early |
| [Halocline](https://github.com/T-Crypt/halocline/tree/4fdc1a95a4178218e38a416318157bb71f43d1f8) | 61 | 2026-11 | RTX 4090 | measures what each shortcut costs |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/df459bc3f961a48093f15e6fcf18e55db1ee846e) | 139,179 | 2023-03 | almost anything | the general local runner |
| [vLLM](https://github.com/vllm-project/vllm/tree/5a7d9370292783505a50a55129d5b96f6ff933fc) | 98,836 | 2023-02 | GPU servers | serving many users |
| [SGLang](https://github.com/sgl-project/sglang/tree/d5e3232126eb741c1125121642ae4f87e08b21b2) | 39,811 | 2024-01 | GPU servers | serving many users |

## The baseline: llama.cpp, vLLM, SGLang
*基準：llama.cpp、vLLM、SGLang*

llama.cpp runs almost any open model on almost any machine, from a laptop CPU to a GPU server. vLLM and SGLang serve many users at once from GPU servers. All three are general by design. The engines below give some of that up: most target one kind of machine, several support only a few models, and they tune their kernels for that pair.

??? note "中譯"

    llama.cpp 幾乎什麼開源模型、什麼機器都能跑，從筆電 CPU 到 GPU 伺服器。vLLM 和 SGLang 在 GPU 伺服器上同時服務很多使用者。這三個在設計上都是通用的。下面的引擎放棄了一部分通用性：大多只針對一種機器，有幾個只支援少數模型，然後為那個組合調 kernel。

## The engines in 云八云's video
*云八云影片裡的引擎*

Five engines here come from Strata's code. Basalt forks Strata ([Basalt](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/README.md?plain=1#L152)), Basalt-Ada and Adamant fork Basalt ([Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada/blob/99fb2ca00ee231ce0f0e64c590f03f45dc16429d/README.md?plain=1#L3), [Adamant](https://github.com/nixcat-dev/adamant/blob/518b3173ff2a01a30571b28a598d2e0c1106872a/README.md?plain=1#L5-L8)), Xolotl was "Built from Strata, and grown a long way past it" ([Xolotl](https://github.com/Indras-Mirror/Xolotl/blob/2f11e87798ee6c697dcbc712bec9244293508481/README.md?plain=1#L7)), and Halocline starts from a snapshot of Strata and Basalt code ([Halocline](https://github.com/T-Crypt/halocline/blob/4fdc1a95a4178218e38a416318157bb71f43d1f8/README.md?plain=1#L221-L225)).

![fig_engine_family_tree](/assets/blog/inference-engines-talked-about/fig_engine_family_tree.png){ .pb-diagram }

??? note "中譯"

    這裡有五個引擎來自 Strata 的程式碼。Basalt 是 Strata 的 fork（[Basalt](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/README.md?plain=1#L152)），Basalt-Ada 和 Adamant 是 Basalt 的 fork（[Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada/blob/99fb2ca00ee231ce0f0e64c590f03f45dc16429d/README.md?plain=1#L3)、[Adamant](https://github.com/nixcat-dev/adamant/blob/518b3173ff2a01a30571b28a598d2e0c1106872a/README.md?plain=1#L5-L8)），Xolotl「從 Strata 起家，然後走了很遠」（[Xolotl](https://github.com/Indras-Mirror/Xolotl/blob/2f11e87798ee6c697dcbc712bec9244293508481/README.md?plain=1#L7)），Halocline 則從 Strata 和 Basalt 程式碼的一份快照開始（[Halocline](https://github.com/T-Crypt/halocline/blob/4fdc1a95a4178218e38a416318157bb71f43d1f8/README.md?plain=1#L221-L225)）。

### Strata

Strata, by Niko Veit (Niko1221), is a desktop app for Windows, Linux and Mac: "Install the app, choose a model, and start chatting" ([README](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/README.md?plain=1#L116)). It runs big MoE models on gaming GPUs and ships model packs sized to the card, from 12 to 32 GiB ([README](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/README.md?plain=1#L37)). People talk about it because it made that a download instead of a project. A [Hacker News post](https://news.ycombinator.com/item?id=49953495) about it in October drew a long thread, it passed 60,000 stars in under three months, and five of the engines here grew from it. It is for anyone with a gaming PC or a Mac who wants a model running without a command line. Video: [07:50](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=470s).

??? note "中譯"

    Strata 由 Niko Veit（Niko1221）開發，是 Windows、Linux、Mac 都能用的桌面 app：「裝好 app、選一個模型，就能開始聊」（[README](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/README.md?plain=1#L116)）。它在電競顯卡上跑大型 MoE 模型，模型包依顯卡大小分好，從 12 到 32 GiB（[README](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/README.md?plain=1#L37)）。大家討論它，是因為它把這件事從一個專案變成一次下載。十月有一篇介紹它的 [Hacker News 貼文](https://news.ycombinator.com/item?id=49953495) 引起很長的討論，它不到三個月就超過 6 萬顆星，這裡有五個引擎是從它長出來的。適合有電競 PC 或 Mac、不想碰命令列就把模型跑起來的人。影片：[07:50](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=470s)。

### NInfer and NInfer-all

NInfer, by HaoJun Zhang (Neroued), is "Native C++/CUDA inference for selected models on RTX 5090 and DGX Spark" ([README](https://github.com/Neroued/ninfer/blob/dc60e8e94c3562386389b3ded024223e7000ffd1/README.md?plain=1#L3)). Its forks for other cards were gathered into one line by Valeriy Selitskiy (WaveCut) as NInfer-all, which runs on NVIDIA GPUs "from Pascal to consumer Blackwell, from 8 GB of memory" ([README](https://github.com/iamwavecut/ninfer-all/blob/dd39eebaf803d62714d84756ccf99c12fc7c0ed6/README.md?plain=1#L8)). The video picked it for long context: NInfer-all reads a prompt of a million tokens on a single RTX 3090 by keeping the experts in host memory ([Qwen4 doc](https://github.com/iamwavecut/ninfer-all/blob/dd39eebaf803d62714d84756ccf99c12fc7c0ed6/docs/qwen4-35b-a3b.md?plain=1#L514-L517)). NInfer-all is for older or smaller NVIDIA cards that still need long context. Video: [03:46](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=226s).

??? note "中譯"

    NInfer 由 HaoJun Zhang（Neroued）開發，是「針對特定模型、在 RTX 5090 和 DGX Spark 上的原生 C++/CUDA 推理」（[README](https://github.com/Neroued/ninfer/blob/dc60e8e94c3562386389b3ded024223e7000ffd1/README.md?plain=1#L3)）。它在其他顯卡上的各個 fork，被 Valeriy Selitskiy（WaveCut）整合成一條線，叫 NInfer-all，可以跑在 NVIDIA「從 Pascal 到消費級 Blackwell、8 GB 記憶體起」的 GPU 上（[README](https://github.com/iamwavecut/ninfer-all/blob/dd39eebaf803d62714d84756ccf99c12fc7c0ed6/README.md?plain=1#L8)）。影片選它是因為長 context：NInfer-all 把 expert 放在主機記憶體，在一張 RTX 3090 上就能讀完一百萬 token 的 prompt（[Qwen4 文件](https://github.com/iamwavecut/ninfer-all/blob/dd39eebaf803d62714d84756ccf99c12fc7c0ed6/docs/qwen4-35b-a3b.md?plain=1#L514-L517)）。NInfer-all 適合較舊或較小、但仍需要長 context 的 NVIDIA 卡。影片：[03:46](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=226s)。

### Seppia

Seppia, by sfumato, is "a single-binary C++20 and CUDA inference engine" for Qwen4-35B-A3B and Inkling-2-Mini ([README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L34)), with prebuilt releases for the RTX 3090, RTX 4090 and Blackwell ([README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L36)). It holds a 1M-token context on one 24 GiB GPU ([README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L34)). Its pitch: "You should not need a $30,000 datacenter GPU or a Python stack to run frontier MoEs at hardware speed" ([README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L32)). It is the newest engine here, started on 2 December, and the video presents it as the daily driver. It calls itself a "Super early beta" ([README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L20)), and its licence is BUSL-1.1, free below $1M in revenue or funding ([README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L39)). It is for one 24 GB NVIDIA card running Qwen4 every day. Video: [05:36](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=336s).

??? note "中譯"

    Seppia 由 sfumato 開發，是「單一執行檔的 C++20 和 CUDA 推理引擎」，跑 Qwen4-35B-A3B 和 Inkling-2-Mini（[README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L34)），有給 RTX 3090、RTX 4090 和 Blackwell 的預先編好版本（[README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L36)）。它在一張 24 GiB 的 GPU 上放得下一百萬 token 的 context（[README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L34)）。它的主張是：「跑前沿的 MoE，不該需要三萬美元的資料中心 GPU 或一整套 Python」（[README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L32)）。它是這裡最新的引擎，12 月 2 日才開始，影片把它當作日常主力介紹。它自稱「非常早期的 beta」（[README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L20)），授權是 BUSL-1.1，營收或募資一百萬美元以下免費（[README](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/README.md?plain=1#L39)）。適合用一張 24 GB 的 NVIDIA 卡每天跑 Qwen4 的人。影片：[05:36](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=336s)。

### Basalt, Basalt-Ada and Adamant

Basalt, by Jesús Gulfo (jesdga95), runs large models on NVIDIA Blackwell, the RTX 50 cards and the DGX Spark, and keeps the experts that do not fit in system RAM ([README](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/README.md?plain=1#L4-L6)). Three of the engines here build on it, and two of them bring it to older cards. Basalt-Ada, by KurrynDev, targets the RTX 40 series and adds ways to fit long context on 8 to 16 GB cards ([README](https://github.com/KurrynDev13/Basalt-Ada/blob/99fb2ca00ee231ce0f0e64c590f03f45dc16429d/README.md?plain=1#L3-L18)). Adamant, by nixcat-dev, targets the RTX 40 and RTX 30 series and says it is in "early development" ([README](https://github.com/nixcat-dev/adamant/blob/518b3173ff2a01a30571b28a598d2e0c1106872a/README.md?plain=1#L5-L11)). Blackwell owners should look at Basalt. RTX 40 owners can try the forks and should expect rough edges. Video: Adamant at [08:10](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=490s), Basalt-Ada at [10:42](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=642s).

??? note "中譯"

    Basalt 由 Jesús Gulfo（jesdga95）開發，在 NVIDIA Blackwell（RTX 50 系列和 DGX Spark）上跑大模型，放不下的 expert 放在系統 RAM（[README](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/README.md?plain=1#L4-L6)）。這裡有三個引擎建立在它上面，其中兩個把它帶到較舊的卡上。KurrynDev 的 Basalt-Ada 針對 RTX 40 系列，並加上讓 8 到 16 GB 的卡也放得下長 context 的做法（[README](https://github.com/KurrynDev13/Basalt-Ada/blob/99fb2ca00ee231ce0f0e64c590f03f45dc16429d/README.md?plain=1#L3-L18)）。nixcat-dev 的 Adamant 針對 RTX 40 和 RTX 30 系列，自稱「早期開發中」（[README](https://github.com/nixcat-dev/adamant/blob/518b3173ff2a01a30571b28a598d2e0c1106872a/README.md?plain=1#L5-L11)）。用 Blackwell 的人看 Basalt；用 RTX 40 的人可以試這兩個 fork，但要有遇到問題的心理準備。影片：Adamant 在 [08:10](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=490s)，Basalt-Ada 在 [10:42](https://www.youtube.com/watch?v=tNg_cbIAPXY&t=642s)。

### Halocline

Halocline, by T-Crypt, calls itself "the engine that hides nothing" ([README](https://github.com/T-Crypt/halocline/blob/4fdc1a95a4178218e38a416318157bb71f43d1f8/README.md?plain=1#L6)). It runs the Qwen4 family on one RTX 4090 and "records the measured cost of every compression step" ([README](https://github.com/T-Crypt/halocline/blob/4fdc1a95a4178218e38a416318157bb71f43d1f8/README.md?plain=1#L7-L8)): what each shortcut, such as a smaller KV format, does to the answers. It is pre-alpha ([README](https://github.com/T-Crypt/halocline/blob/4fdc1a95a4178218e38a416318157bb71f43d1f8/README.md?plain=1#L12)). It is for RTX 4090 owners who want to know what each speedup costs before they turn it on.

??? note "中譯"

    Halocline 由 T-Crypt 開發，自稱「什麼都不隱藏的引擎」（[README](https://github.com/T-Crypt/halocline/blob/4fdc1a95a4178218e38a416318157bb71f43d1f8/README.md?plain=1#L6)）。它在一張 RTX 4090 上跑 Qwen4 家族，並「記錄每一步壓縮實際量到的代價」（[README](https://github.com/T-Crypt/halocline/blob/4fdc1a95a4178218e38a416318157bb71f43d1f8/README.md?plain=1#L7-L8)），也就是每個捷徑（例如較小的 KV 格式）對答案的影響。目前是 pre-alpha（[README](https://github.com/T-Crypt/halocline/blob/4fdc1a95a4178218e38a416318157bb71f43d1f8/README.md?plain=1#L12)）。適合想在打開每個加速選項之前，先知道它代價的 RTX 4090 使用者。

### Xolotl

Xolotl, by Indras-Mirror, was built from Strata and adds its own engines for DeepSeek-V4.1, GLM-5.3-Flash and other models ([README](https://github.com/Indras-Mirror/Xolotl/blob/2f11e87798ee6c697dcbc712bec9244293508481/README.md?plain=1#L7-L10)). Its headline is "DeepSeek-V4.1-Flash, all 552 billion parameters, on one gaming PC" ([README](https://github.com/Indras-Mirror/Xolotl/blob/2f11e87798ee6c697dcbc712bec9244293508481/README.md?plain=1#L5)): an RTX 4090 with 110 GB of RAM ([README](https://github.com/Indras-Mirror/Xolotl/blob/2f11e87798ee6c697dcbc712bec9244293508481/README.md?plain=1#L73)), used as a local coding agent. It is for people who have that much RAM and want the largest open models at home.

??? note "中譯"

    Xolotl 由 Indras-Mirror 開發，從 Strata 起家，再加上自己為 DeepSeek-V4.1、GLM-5.3-Flash 等模型寫的引擎（[README](https://github.com/Indras-Mirror/Xolotl/blob/2f11e87798ee6c697dcbc712bec9244293508481/README.md?plain=1#L7-L10)）。它的主打是「DeepSeek-V4.1-Flash 全部 5520 億參數，跑在一台電競 PC 上」（[README](https://github.com/Indras-Mirror/Xolotl/blob/2f11e87798ee6c697dcbc712bec9244293508481/README.md?plain=1#L5)），也就是一張 RTX 4090 加上 110 GB 的 RAM（[README](https://github.com/Indras-Mirror/Xolotl/blob/2f11e87798ee6c697dcbc712bec9244293508481/README.md?plain=1#L73)），當作本地的 coding agent。適合有這麼多 RAM、想在家裡跑最大開源模型的人。

## Other breakouts this year
*今年其他爆紅的引擎*

### ds4 (DwarfStar)

DwarfStar, by Salvatore Sanfilippo (antirez), the [creator of Redis](https://en.wikipedia.org/wiki/Salvatore_Sanfilippo), "aims to be the best way to run a few excellent large language models on consumer hardware" ([README](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L5-L7)). It started with DeepSeek V4 Flash and added a few more models on Metal, CUDA and ROCm ([README](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L9-L14)). It is "deliberately narrow, not a general GGUF runner" ([README](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L16)). People talk about it because of who wrote it and because its [Hacker News launch](https://news.ycombinator.com/item?id=48050751) in May came early in this wave. It is for Macs with a lot of unified memory, or CUDA and ROCm machines, running the models it supports.

??? note "中譯"

    DwarfStar 由 [Redis 的作者](https://en.wikipedia.org/wiki/Salvatore_Sanfilippo) Salvatore Sanfilippo（antirez）開發，目標是「成為在消費級硬體上跑少數幾個優秀大模型的最好方式」（[README](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L5-L7)）。它先做 DeepSeek V4 Flash，再在 Metal、CUDA、ROCm 上加了幾個模型（[README](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L9-L14)）。它「刻意做窄，不是通用的 GGUF 執行器」（[README](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L16)）。大家討論它，是因為作者是誰，也因為它五月在 [Hacker News 的發表](https://news.ycombinator.com/item?id=48050751) 是這一波裡很早的一個。適合統一記憶體很大的 Mac，或 CUDA、ROCm 的機器，跑它支援的模型。

### llm.asm

llm.asm, by Alexey Fateev (alesha-pro), is an inference engine and "Ring-0 AI operating system" written in x86-64 assembly and hand-assembled NVIDIA SASS ([README](https://github.com/alesha-pro/llm.asm/blob/a0c042172bed5c029fd616431b9a9932c68e557c/README.md?plain=1#L7)). It boots from UEFI straight onto an RTX 3090 with "zero Linux, zero CUDA, zero NVIDIA driver" and runs Qwen4-35B-A3B ([README](https://github.com/alesha-pro/llm.asm/blob/a0c042172bed5c029fd616431b9a9932c68e557c/README.md?plain=1#L8)). Hacker News took it up as ["Bare Metal Qwen"](https://news.ycombinator.com/item?id=50648365) in November. I read it as a demonstration of how little software an engine needs, more than a daily driver. It is for people curious about what sits under CUDA.

??? note "中譯"

    llm.asm 由 Alexey Fateev（alesha-pro）開發，是用 x86-64 組合語言和手寫 NVIDIA SASS 寫成的推理引擎兼「Ring-0 AI 作業系統」（[README](https://github.com/alesha-pro/llm.asm/blob/a0c042172bed5c029fd616431b9a9932c68e557c/README.md?plain=1#L7)）。它從 UEFI 直接開機到一張 RTX 3090 上，「沒有 Linux、沒有 CUDA、沒有 NVIDIA 驅動程式」，跑 Qwen4-35B-A3B（[README](https://github.com/alesha-pro/llm.asm/blob/a0c042172bed5c029fd616431b9a9932c68e557c/README.md?plain=1#L8)）。Hacker News 上以[「Bare Metal Qwen」](https://news.ycombinator.com/item?id=50648365) 為題討論過，時間是十一月。我把它看成一個示範：引擎底下其實需要多少軟體。它不太像日常用的工具。適合想知道 CUDA 底下有什麼的人。

## Built for one kind of machine
*為一種機器而做*

### Mac: Splash, Kapitsa and MTPLX

Splash, by Inco AI, is "A local inference engine for Apple silicon, built around the model" ([README](https://github.com/incoai/splash/blob/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d/README.md?plain=1#L7)): each supported model gets its own speculative-decoding draft and Metal kernels for its shapes ([README](https://github.com/incoai/splash/blob/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d/README.md?plain=1#L180-L181)). LM Studio added it as an experimental backend in September ([LM Studio](https://lmstudio.ai/blog/splash-engine)). It needs an M3 or newer. Kapitsa, by nace.ai, is built for coding agents: it starts opencode, Claude Code, Codex, aider and others on a local model ([README](https://github.com/nace-ai/kapitsa/blob/6c9d22bec173b7163ca155d770e2701445733ddc/README.md?plain=1#L18)), on any M1 or newer ([README](https://github.com/nace-ai/kapitsa/blob/6c9d22bec173b7163ca155d770e2701445733ddc/README.md?plain=1#L24)). MTPLX, by Youssof Altoukhi, "brought native multi-token prediction (MTP) to the Mac" ([README](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/README.md?plain=1#L15)): the model proposes several tokens per step and keeps the ones that check out. All three start coding agents on a local model ([Splash](https://github.com/incoai/splash/blob/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d/README.md?plain=1#L35), [MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/README.md?plain=1#L29)). On an M1 or M2, use Kapitsa or MTPLX; MTPLX also ships as a Mac app ([README](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/README.md?plain=1#L15)).

??? note "中譯"

    Inco AI 的 Splash 是「為 Apple silicon 做的本地推理引擎，圍繞模型打造」（[README](https://github.com/incoai/splash/blob/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d/README.md?plain=1#L7)）：每個支援的模型都有自己的 speculative decoding 草稿模型，以及依它的形狀寫的 Metal kernel（[README](https://github.com/incoai/splash/blob/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d/README.md?plain=1#L180-L181)）。LM Studio 在九月把它加成實驗性的後端（[LM Studio](https://lmstudio.ai/blog/splash-engine)）。需要 M3 以上。nace.ai 的 Kapitsa 是為 coding agent 做的：它會在本地模型上啟動 opencode、Claude Code、Codex、aider 等工具（[README](https://github.com/nace-ai/kapitsa/blob/6c9d22bec173b7163ca155d770e2701445733ddc/README.md?plain=1#L18)），M1 以上都能用（[README](https://github.com/nace-ai/kapitsa/blob/6c9d22bec173b7163ca155d770e2701445733ddc/README.md?plain=1#L24)）。Youssof Altoukhi 的 MTPLX「把原生的多 token 預測（MTP）帶到 Mac」（[README](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/README.md?plain=1#L15)）：模型每一步先提出好幾個 token，再留下驗證通過的。三個都能在本地模型上啟動 coding agent（[Splash](https://github.com/incoai/splash/blob/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d/README.md?plain=1#L35)、[MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/README.md?plain=1#L29)）。M1 或 M2 用 Kapitsa 或 MTPLX；MTPLX 也有 Mac app（[README](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/README.md?plain=1#L15)）。

### CPU only: openset-llm

openset-llm, by Open Set Labs, promises "Fast LLM inference on the hardware you already own. No GPU. 8 GB of RAM, or less" ([README](https://github.com/opensetlabs/openset-llm/blob/e817f14b0a6cf2f8678f19e978cc237fc1e25474/README.md?plain=1#L3)). It runs a 27B model on an x86-64 CPU under Linux or WSL2, fastest with AVX-512, and installs already built, with a chat page ([README](https://github.com/opensetlabs/openset-llm/blob/e817f14b0a6cf2f8678f19e978cc237fc1e25474/README.md?plain=1#L37)). It claims 3 to 4 times the speed of the next-fastest engine on the same machine ([README](https://github.com/opensetlabs/openset-llm/blob/e817f14b0a6cf2f8678f19e978cc237fc1e25474/README.md?plain=1#L5)). It is for Linux machines without a GPU.

??? note "中譯"

    Open Set Labs 的 openset-llm 主打「在你已經有的硬體上快速推理。不用 GPU，8 GB RAM 甚至更少」（[README](https://github.com/opensetlabs/openset-llm/blob/e817f14b0a6cf2f8678f19e978cc237fc1e25474/README.md?plain=1#L3)）。它在 Linux 或 WSL2 的 x86-64 CPU 上跑 27B 的模型，有 AVX-512 最快，裝好就能用，附聊天頁面（[README](https://github.com/opensetlabs/openset-llm/blob/e817f14b0a6cf2f8678f19e978cc237fc1e25474/README.md?plain=1#L37)）。它宣稱在同一台機器上是次快引擎的 3 到 4 倍（[README](https://github.com/opensetlabs/openset-llm/blob/e817f14b0a6cf2f8678f19e978cc237fc1e25474/README.md?plain=1#L5)）。適合沒有 GPU 的 Linux 機器。

## How to pick
*怎麼選*

1. A Mac: MTPLX or Kapitsa; Splash on an M3 or newer; ds4 for DeepSeek V4 Flash.
2. Any gaming GPU or Mac, without a command line: Strata.
3. An RTX 50 card: Basalt. An RTX 5090 or a DGX Spark: Basalt or NInfer.
4. An RTX 40 card: Basalt-Ada or Adamant. On a 4090, Halocline shows what each shortcut costs.
5. One 24 GB NVIDIA card: Seppia. An older or smaller NVIDIA card, from 8 GB: NInfer-all.
6. An RTX 4090 and about 110 GB of RAM: Xolotl.
7. No GPU, on Linux or WSL2: openset-llm.
8. Many users on GPU servers: vLLM or SGLang. Everything else: llama.cpp.

??? note "中譯"

    1. Mac：MTPLX 或 Kapitsa；M3 以上可用 Splash；要跑 DeepSeek V4 Flash 就用 ds4。
    2. 任何電競 GPU 或 Mac、不想碰命令列：Strata。
    3. RTX 50 系列：Basalt。RTX 5090 或 DGX Spark：Basalt 或 NInfer。
    4. RTX 40 系列：Basalt-Ada 或 Adamant。用 4090 的話，Halocline 會告訴你每個捷徑的代價。
    5. 一張 24 GB 的 NVIDIA 卡：Seppia。較舊或較小的 NVIDIA 卡（8 GB 起）：NInfer-all。
    6. 一張 RTX 4090 加約 110 GB RAM：Xolotl。
    7. 沒有 GPU，跑 Linux 或 WSL2：openset-llm。
    8. 在 GPU 伺服器上服務很多使用者：vLLM 或 SGLang。其他情況：llama.cpp。
