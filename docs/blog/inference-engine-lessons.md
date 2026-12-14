---
description: "What 23 inference engines, from llama.cpp, vLLM and SGLang to one-person projects, teach about where MoE experts and the KV cache should live: seven design lessons read from their own docs, with few numbers."
date: "2026-12-14"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/inference-engine-lessons/fig_engine_memory_map.png"
tags:
  - Serving
  - Architecture
---

# Seven lessons from today's inference engines
*從這波推理引擎學到的七件事*


Since the autumn, new inference engines have shown up every week. Many of the new ones are narrow on purpose, built for one model on one kind of machine: ds4 calls itself "deliberately narrow, not a general GGUF runner" ([ds4](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L16)), and some say plainly that an AI model wrote their kernels ([Avalon](https://github.com/freriadoc/Avalon/blob/3b8b5657e0748532022f9b70a1862cec86055df0/README.md?plain=1#L42-L44)). I read the design docs of 23 projects: engines, forks of engines, and one public log of experiments. I picked most of them by GitHub stars or by how much they are discussed, from llama.cpp, vLLM and SGLang down to one-person engines (list at the end). Several are forks of each other, so part of the agreement below is shared ancestry. I skipped the benchmark tables; those numbers age in weeks, and each comes from its own setup. What lasts is how each project reasons about two questions that every engine faces once an MoE model is bigger than its GPU memory: where do the experts live, and where does the KV cache live?

??? note "中譯"

    從秋天開始，每週都有新的推理引擎冒出來。新的這批很多是刻意做窄的，只為一個模型、一種機器而寫：ds4 說自己「刻意做窄，不是通用的 GGUF 執行器」（[ds4](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L16)），有些直接說 kernel 是 AI 模型寫的（[Avalon](https://github.com/freriadoc/Avalon/blob/3b8b5657e0748532022f9b70a1862cec86055df0/README.md?plain=1#L42-L44)）。我讀了 23 個專案的設計文件：引擎、引擎的 fork，還有一份公開的實驗紀錄。多數照 GitHub 星數或討論熱度挑，從 llama.cpp、vLLM、SGLang 一路到個人專案（清單在文末）。其中好幾個互為 fork，所以下面的共識有一部分來自同一個祖先。跑分表我跳過了：那些數字幾週就過時，而且各自是在自己的環境量的。能留下來的是每個專案怎麼想兩個問題，這是 MoE 模型一旦比 GPU 記憶體大、每個引擎都得回答的：expert 放哪裡？KV cache 放哪裡？

**Six questions I now ask any new engine:**

1. Where do the experts live, and what moves on a miss?
2. How was the cache policy tested?
3. When KV and experts compete for memory, which gives way?
4. What is the cache key, and where can a conversation resume?
5. Which outputs must stay bit-identical?
6. What did it try that failed?

The seven sections below are how the engines I read answer them.

??? note "中譯"

    **我現在會拿來問每個新引擎的六個問題：**

    1. Expert 放哪裡？miss 的時候搬什麼？
    2. 快取策略是怎麼測的？
    3. KV 和 expert 搶記憶體時，誰讓？
    4. 快取的 key 是什麼？對話可以從哪裡接續？
    5. 哪些輸出必須逐位元相同？
    6. 它試過什麼、失敗了什麼？

    下面七節是我讀的這些引擎怎麼回答這些問題。

![fig_engine_memory_map](/assets/blog/inference-engine-lessons/fig_engine_memory_map.png){ .pb-diagram }

## 1. Experts are a working set
*Expert 是一個工作集*

Most of an MoE model's weights sit in its experts, but each token uses only a few of them per layer, and the next token often uses the same ones. SGLang's Paged Experts doc spells out what follows: keep a working set on the GPU and page the rest in from host memory, "so expert capacity is bounded by host RAM rather than VRAM" ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L14-L17)). Most engines here that split experts between GPU and host land in the same place. llama.cpp's MoE cache keeps the most used experts on the device ([llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L3)), ktransformers puts hot experts on the GPU and cold ones on the CPU ([ktransformers](https://github.com/kvcache-ai/ktransformers/blob/4dc041a4743b47a93503588234ae6f5a52b6cedf/README.md?plain=1#L93)), and Strata keeps relearning which experts are hot as you chat ([Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/HOW_IT_WORKS.md?plain=1#L14-L15)). The idea repeats one tier down when the model outgrows RAM. ds4 keeps a bounded cache of experts and reads the missing ones from the SSD, and says it "trades speed for capacity" ([ds4](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/docs/SSD_STREAMING.md?plain=1#L5-L8)); SGLang has a disk tier as well ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L252-L256)).

The workload decides how well it works. llama.cpp's cache serves small batches only, because "Large batches still upload the experts they use" ([llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L3)), and short agent tool calls see a colder cache than long answers do ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L59)).

This is the working set from operating systems ([Denning, 1968](https://doi.org/10.1145/363095.363141)), with the router as the access pattern.

??? note "中譯"

    MoE 模型大部分權重都在 expert 裡，但每個 token 每層只用到少數幾個，下一個 token 又常用到同一批。SGLang 的 Paged Experts 文件把結論講白了：GPU 上只留一組常用的 expert，其餘從主機記憶體按需調進來，「所以 expert 的容量受限於主機 RAM，而不是 VRAM」（[SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L14-L17)）。這裡把 expert 分放在 GPU 和主機的引擎，多數走到同一處：llama.cpp 的 MoE cache 把最常用的 expert 留在 GPU 上（[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L3)），ktransformers 把熱的放 GPU、冷的放 CPU（[ktransformers](https://github.com/kvcache-ai/ktransformers/blob/4dc041a4743b47a93503588234ae6f5a52b6cedf/README.md?plain=1#L93)），Strata 在你聊天時持續重新學哪些 expert 是熱的（[Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/HOW_IT_WORKS.md?plain=1#L14-L15)）。模型比 RAM 還大時，同一個想法往下一層重複：ds4 留一個有上限的 expert 快取，缺的從 SSD 讀，並說這是「拿速度換容量」（[ds4](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/docs/SSD_STREAMING.md?plain=1#L5-L8)）；SGLang 也有磁碟層（[SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L252-L256)）。

    效果好不好看工作負載。llama.cpp 的快取只服務小批次，因為「大批次仍然會上傳它用到的 expert」（[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L3)）；agent 的短工具呼叫，看到的快取也比長回答冷（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L59)）。

    這就是作業系統的工作集（[Denning，1968](https://doi.org/10.1145/363095.363141)），router 的選擇就是存取模式。

## 2. Ship weights or ship work, and measure
*搬權重還是搬計算，量了再說*

When a token needs an expert that is not on the GPU, there are two ways out: copy the weights to the GPU, or compute the expert on the CPU, where its weights already sit, and send only the activations. SGLang copies: "Computation stays on the GPU" ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L19-L21)). llm.asm computes on the CPU, because on its machine the CPU reads RAM about four times faster than the GPU can pull the same data over PCIe, so "Only activations cross the bus, a few KB per layer" ([llm.asm](https://github.com/alesha-pro/llm.asm/blob/a0c042172bed5c029fd616431b9a9932c68e557c/00-engine/kernels/gfx1032/MEMORY_PLAN.md?plain=1#L17-L20)). Strata does the same ([Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/HOW_IT_WORKS.md?plain=1#L27)). Activations are tiny, but a CPU is a slower calculator than a GPU, so neither side always wins.

llama.cpp lets you split the misses. Its CPU share "is faster when the CPU reads the host experts faster than the device can upload them", and "The best share depends on the machine, the model and the cache size" ([llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L12)). A public log of experiments found that "The cheapest way to serve an expert miss flipped between models on the same rig" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/README.md?plain=1#L32)).

Which side to move depends on the bandwidths and compute speeds of your machine, so measure it and keep the switch.

??? note "中譯"

    一個 token 需要的 expert 不在 GPU 上時，有兩條路：把權重複製到 GPU，或在 CPU 上算（權重本來就在那裡），只傳 activation。SGLang 選擇複製：「計算留在 GPU」（[SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L19-L21)）。llm.asm 在 CPU 上算，因為在它的機器上，CPU 讀 RAM 比 GPU 經 PCIe 拉同一份資料快大約四倍，所以「只有 activation 過匯流排，每層幾 KB」（[llm.asm](https://github.com/alesha-pro/llm.asm/blob/a0c042172bed5c029fd616431b9a9932c68e557c/00-engine/kernels/gfx1032/MEMORY_PLAN.md?plain=1#L17-L20)）。Strata 也這樣做（[Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/HOW_IT_WORKS.md?plain=1#L27)）。Activation 很小，但 CPU 算得比 GPU 慢，所以沒有哪一邊永遠贏。

    llama.cpp 讓你把 miss 分給兩邊。交給 CPU 的比例「在 CPU 讀主機上的 expert 比 GPU 上傳還快時比較快」，而且「最好的比例取決於機器、模型和快取大小」（[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L12)）。一份公開的實驗紀錄也發現：「在同一台機器上，處理 expert miss 最便宜的方法會隨模型翻轉」（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/README.md?plain=1#L32)）。

    該搬哪一邊，看的是你機器上的頻寬和計算速度，所以要量，並且留著開關。

## 3. Replay router traces
*重播 router 紀錄*

Router decisions are cheap to log, so a cache policy can be tested on real traffic without serving it. llama.cpp uses this to tune: its script runs the server a few times, then "replays the routing of all the runs through a copy of the cache logic for other sizes and shares" ([llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L41-L43)). The playbook does it before writing any code: "Run a cache simulator on real router traces before writing engine code: static, random, your policy, Belady" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L77)). Belady's policy is the optimal one that knows the future ([Belady, 1966](https://doi.org/10.1147/sj.52.0078)); the gap between it and your policy is your headroom. Hit rate is not the goal, though: "A policy with more hits and many more moves can be slower" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L79)).

??? note "中譯"

    Router 的選擇很容易記錄，所以快取策略可以拿真實流量測，不必真的上線。llama.cpp 用它來調參：腳本先跑幾次 server，再「把所有執行的 routing 重播給一份快取邏輯的副本，試別的大小和比例」（[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L41-L43)）。playbook 則在寫程式之前就做：「寫引擎程式之前，先拿真實的 router 紀錄跑快取模擬：固定、隨機、你的策略、Belady」（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L77)）。Belady 是知道未來的最佳策略（[Belady，1966](https://doi.org/10.1147/sj.52.0078)），你的策略和它的差距就是還能改進的空間。不過目標不是命中率：「命中更多、但搬動多很多的策略，可能反而更慢」（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L79)）。

## 4. One budget, three classes
*同一份預算，三種東西*

Experts and KV share the same GPU memory, and a long context makes the KV grow. The engines that write the order down mostly agree. By default SGLang sizes the KV cache first ("The KV cache comes first") and gives the experts what is left ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L330-L340)). Basalt also sizes the KV for at least one session at full context before it spills experts. But when experts want their room back, idle cached conversations park first, "the longest idle first", into RAM or onto disk ([Basalt](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/docs/architecture/batching.md?plain=1#L100-L119)). Strata lets the line move with the context: when the KV runs short, chunks of the coldest experts go to it ([Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/INKLING_KV.md?plain=1#L56)).

That makes three classes, in this order: KV that a running request needs, then experts, then KV kept only in case a conversation comes back. Write the order down; it decides whether your engine favours long contexts or fast decoding.

??? note "中譯"

    Expert 和 KV 共用同一塊 GPU 記憶體，context 一長 KV 就變大。把優先順序寫下來的引擎，大致是一致的。SGLang 預設先決定 KV cache 的大小（「KV cache 優先」），剩下的才給 expert（[SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L330-L340)）。Basalt 也先替至少一個完整 context 的對話留好 KV，才把 expert 移出去；但當 expert 要拿回空間時，先停放的是閒置的快取對話，「閒置最久的先」，停到 RAM 或磁碟（[Basalt](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/docs/architecture/batching.md?plain=1#L100-L119)）。Strata 讓這條線跟著 context 移動：KV 不夠時，最冷的 expert 一塊塊讓給它（[Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/INKLING_KV.md?plain=1#L56)）。

    所以有三種東西，順序是：正在跑的請求需要的 KV，其次是 expert，最後才是只為了對話可能回來而留著的 KV。把順序寫下來；它決定你的引擎偏向長 context 還是快的 decode。

## 5. In agent loops, identity and restore points
*Agent 迴圈裡，要看 key 和接續點*

KV is tiered the same way experts are: recent blocks on the GPU, older ones in RAM, idle sessions parked. SGLang's HiCache is "Inspired by the classic three-level cache design of modern CPUs" ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/hicache_design.mdx?plain=1#L12)). MTPLX compared its cache with vLLM's on an agent loop. "vLLM keys the cache on content, at block granularity, statelessly", so a divergence costs only the blocks after it. "MTPLX keys the cache on session entries with sparse recurrent boundaries": it can resume only at those boundaries, because a snapshot of the model's recurrent state is large ([MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L27-L42)). So a trailing newline stripped from a tool argument made it re-read the whole turn, and every harness quirk "has been a cache killer here and a non-event there" ([MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L43-L49)). Its planned fix is more restore points ([MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L71-L76)). Strata added a checkpoint at the previous turn boundary for a related case: an agent that replaces its last message would otherwise reread history it already processed ([Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/MESSAGE_BOUNDARY_CACHE.md?plain=1#L1-L9)).

In agent work, reuse depends on what the key is and where a conversation can resume. Key on content, so a client quirk costs one block; until then, find what invalidates the prefix in your client "before any engine work" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/11-sessions-and-prompt-cache.md?plain=1#L59)).

??? note "中譯"

    KV 和 expert 一樣分層：最近的 block 在 GPU，舊的在 RAM，閒置的對話停放起來。SGLang 的 HiCache「參考現代 CPU 經典的三層快取設計」（[SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/hicache_design.mdx?plain=1#L12)）。MTPLX 在 agent 迴圈上拿自己的快取和 vLLM 比：「vLLM 以內容為 key，以 block 為單位，不記狀態」，所以分岔只會損失分岔之後的 block；「MTPLX 以 session 的紀錄為 key，加上稀疏的 recurrent 邊界」：它只能從那些邊界接續，因為模型 recurrent 狀態的快照很大（[MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L27-L42)）。結果工具參數尾端少了一個換行，它就得把整輪重讀一次；harness 只要動到歷史裡的一個 byte，「在這裡就是快取殺手，在那裡沒事」（[MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L43-L49)）。它打算的修法是加更多接續點（[MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L71-L76)）。Strata 為一個相關的情況在上一輪的邊界多存一個 checkpoint：agent 換掉最後一則訊息時，否則就得重讀已經處理過的歷史（[Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/MESSAGE_BOUNDARY_CACHE.md?plain=1#L1-L9)）。

    在 agent 工作裡，能不能重用取決於 key 是什麼、對話能從哪裡接續。用內容當 key，client 的小毛病就只損失一個 block；在那之前，先找出你的 client 裡是什麼讓 prefix 失效，「在動引擎之前」（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/11-sessions-and-prompt-cache.md?plain=1#L59)）。

## 6. Say what must stay exact
*說清楚哪些必須完全一樣*

Precision is spent unevenly. ik_llama.cpp's author found the K cache needs more accuracy than the V cache ([ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/blob/bc40f75d218eaf8f4256ed5f8d9b87120e8ecb1b/github-data/issues/92%20-%20Bug_%20Quantized%20KV%20cache%20produces%20garbage%20in%20situation%20where%20llama.cpp%20do.md?plain=1#L41-L45)), and Seppia's SealKV keeps the first tokens and a ring of recent ones in BF16 while compressing the middle ([Seppia](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/docs/sealkv.md?plain=1#L21-L27)). The better docs also state what must not change, and where they gave it up. SGLang's Paged Experts promises "Results are unchanged", then spells out the terms: bit-identical for some expert formats with deterministic mode on, "within the Marlin kernel's own run-to-run noise" for the others ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L23-L32)). Basalt: "A kernel never picks its arithmetic by row count when that would change a row's bits" ([Basalt](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/docs/architecture/continuous.md?plain=1#L141)). With an adaptive expert cache, an expert computed on the GPU one time and on the CPU the next rounds differently, so "A live cache makes output non-deterministic" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L60), [Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/BATCHING.md?plain=1#L440)). Hence the playbook's rule: "For any quality check, freeze the cache content" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L81)).

Decide which outputs must stay bit-identical, gate every shortcut against them, and say where you gave that up.

??? note "中譯"

    精度不平均分配。ik_llama.cpp 的作者發現 K cache 需要的精度比 V cache 高（[ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/blob/bc40f75d218eaf8f4256ed5f8d9b87120e8ecb1b/github-data/issues/92%20-%20Bug_%20Quantized%20KV%20cache%20produces%20garbage%20in%20situation%20where%20llama.cpp%20do.md?plain=1#L41-L45)）；Seppia 的 SealKV 讓開頭幾個 token 和最近的一圈 token 保持 BF16，只壓縮中間（[Seppia](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/docs/sealkv.md?plain=1#L21-L27)）。比較好的文件還會講清楚什麼不能變、哪裡放棄了。SGLang 的 Paged Experts 承諾「結果不變」，接著寫明條件：開啟確定性模式時某些 expert 格式逐位元相同，其他格式「在 Marlin kernel 本身的執行間誤差之內」（[SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L23-L32)）。Basalt：「kernel 不會因為列數不同就換算法，只要那會改變某一列的位元」（[Basalt](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/docs/architecture/continuous.md?plain=1#L141)）。用會自動調整的 expert 快取時，同一個 expert 這次在 GPU 算、下次在 CPU 算，捨入就不同，所以「即時快取會讓輸出不確定」（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L60)、[Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/BATCHING.md?plain=1#L440)）。所以 playbook 的規則是：「做任何品質檢查時，先把快取內容凍結」（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L81)）。

    先決定哪些輸出必須逐位元相同，每個捷徑都拿它們把關，放棄的地方要講出來。

## 7. Keep the failures
*把失敗留下來*

The best docs keep what did not work. The playbook records each hypothesis with its verdict ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/README.md?plain=1#L3)), including "A short DeepSeek quant benchmark showed a 27% decode gain. Real generation gained 2%" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/README.md?plain=1#L27)). Kapitsa appends errata to frozen result files instead of rewriting them ([Kapitsa](https://github.com/nace-ai/kapitsa/blob/6c9d22bec173b7163ca155d770e2701445733ddc/bench/results/2026-10-24-m5-pro-flash-next-ssd/README.md?plain=1#L178)). Strata's shortcut for long prompts is off by default, and its doc keeps the test where an answer "began with an invented row" ([Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/KVA.md?plain=1#L1-L23)). llama.cpp's guide for contributors warns that "AI-written PRs often overstate the gain" ([llama.cpp](https://github.com/ggml-org/llama.cpp/blob/fc235780d02c81c669de93b9af313b1c62fdb3c3/AGENTS.md?plain=1#L188)).

To me, a ledger of verdicts kept next to the code is the most reusable thing in these repos.

??? note "中譯"

    最好的文件會留下沒成功的事。playbook 記下每個假設和它的結論（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/README.md?plain=1#L3)），其中一條：「短的 DeepSeek 量化 benchmark 顯示 decode 快了 27%，實際生成只快 2%」（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/README.md?plain=1#L27)）。Kapitsa 把勘誤附加在凍結的結果檔後面，不改寫原文（[Kapitsa](https://github.com/nace-ai/kapitsa/blob/6c9d22bec173b7163ca155d770e2701445733ddc/bench/results/2026-10-24-m5-pro-flash-next-ssd/README.md?plain=1#L178)）。Strata 讀長 prompt 的捷徑預設關閉，文件裡留著那次測試：一個回答「開頭是一列捏造的資料」（[Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/KVA.md?plain=1#L1-L23)）。llama.cpp 給貢獻者的指引也提醒「AI 寫的 PR 常常誇大效益」（[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/fc235780d02c81c669de93b9af313b1c62fdb3c3/AGENTS.md?plain=1#L188)）。

    對我來說，放在程式碼旁邊的結論帳本，是這些 repo 裡最能重複利用的東西。

## Old ideas, new price
*舊想法，新價格*

None of this is new. Working sets, page replacement and Belady's bound come from operating systems, three-level caches and trace-driven simulation from computer architecture. Expert offloading with an LRU cache ([Eliseev and Mazur, 2023](https://arxiv.org/abs/2312.17238)), computing experts on the CPU ([Fiddler, 2024](https://arxiv.org/abs/2402.07033)) and paged KV ([PagedAttention, 2023](https://arxiv.org/abs/2309.06180)) were all in papers first. What changed is the cost of trying these ideas on one model and one machine; Wenyao Gao makes the economic case in [his essay](https://edwingao.com/posts/shrinking-half-life-of-an-inference-advantage). The large projects now carry the same ideas: llama.cpp merged a port of a fork's MoE cache four days after the PR opened ([#29887](https://github.com/ggml-org/llama.cpp/pull/29887)), and SGLang documents Paged Experts ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L1-L5)).

??? note "中譯"

    這些都不是新東西。工作集、分頁置換和 Belady 的上界來自作業系統，三層快取和 trace 模擬來自計算機結構。用 LRU 快取卸載 expert（[Eliseev 和 Mazur，2023](https://arxiv.org/abs/2312.17238)）、在 CPU 上算 expert（[Fiddler，2024](https://arxiv.org/abs/2402.07033)）、分頁式 KV（[PagedAttention，2023](https://arxiv.org/abs/2309.06180)），都先出現在論文裡。改變的是在一個模型、一台機器上試這些想法的成本；Wenyao Gao 在[他的文章](https://edwingao.com/posts/shrinking-half-life-of-an-inference-advantage)裡講了經濟面的論證。大專案現在也有同樣的想法：一個 fork 的 MoE cache 被移植進 llama.cpp，PR 開了四天就合併（[#29887](https://github.com/ggml-org/llama.cpp/pull/29887)）；SGLang 也有 Paged Experts 的文件（[SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L1-L5)）。

??? info "The 23 projects I read"

    Stars as of 2026-12-14. Each link opens the commit I read.

    | Engine | Stars | Engine | Stars |
    |---|---:|---|---:|
    | [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/df459bc3f961a48093f15e6fcf18e55db1ee846e) | 139,170 | [MTPLX](https://github.com/youssofal/MTPLX/tree/3657ab9c106bcea5ec00a9b6b76f9f363c34407b) | 3,025 |
    | [vLLM](https://github.com/vllm-project/vllm/tree/5a7d9370292783505a50a55129d5b96f6ff933fc) | 98,828 | [openset-llm](https://github.com/opensetlabs/openset-llm/tree/e817f14b0a6cf2f8678f19e978cc237fc1e25474) | 2,990 |
    | [Strata](https://github.com/Niko1221/Strata/tree/68d642db54d4e41054f74ff09d9d173dbcaa446d) | 62,829 | [Kapitsa](https://github.com/nace-ai/kapitsa/tree/6c9d22bec173b7163ca155d770e2701445733ddc) | 1,028 |
    | [SGLang](https://github.com/sgl-project/sglang/tree/d5e3232126eb741c1125121642ae4f87e08b21b2) | 39,805 | [RustingStrata](https://github.com/RustingStudio/RustingStrata/tree/ea248e2a7dfd41cace487639f9b270fa32245344) | 1,005 |
    | [ds4](https://github.com/antirez/ds4/tree/68112aaa8e8edefd8657d7f7a648c8f98666ed12) | 24,596 | [Avalon](https://github.com/freriadoc/Avalon/tree/3b8b5657e0748532022f9b70a1862cec86055df0) | 617 |
    | [ktransformers](https://github.com/kvcache-ai/ktransformers/tree/4dc041a4743b47a93503588234ae6f5a52b6cedf) | 19,781 | [Xolotl](https://github.com/Indras-Mirror/Xolotl/tree/c712754e9a97291919612af926a296b810d1d5a9) | 615 |
    | [mlx-lm](https://github.com/ml-explore/mlx-lm/tree/ba37bdb78c9990b248a22a3b9994eb30722ace08) | 7,950 | [Seppia](https://github.com/sfumato-ai/seppia/tree/80587d00cd27459cfc9cb71cd83437133e5ad1a9) | 612 |
    | [llm.asm](https://github.com/alesha-pro/llm.asm/tree/a0c042172bed5c029fd616431b9a9932c68e557c) | 7,641 | [ninfer-all](https://github.com/iamwavecut/ninfer-all/tree/dd39eebaf803d62714d84756ccf99c12fc7c0ed6) | 525 |
    | [Basalt](https://github.com/jesdga95/basalt/tree/7e8de8d2789489b3d27710851edc809abe1d0547) | 6,861 | [inference-optimization-playbook](https://github.com/alesha-pro/inference-optimization-playbook/tree/8ae16c8eb924a9e4c3d4547f40b173d616104b35) | 195 |
    | [Splash](https://github.com/incoai/splash/tree/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d) | 4,156 | [qvac-fabric-llm.cpp](https://github.com/tetherto/qvac-fabric-llm.cpp/tree/e89ce354fa05f9452221c77c4175eb7bf6997e34) | 158 |
    | [NInfer](https://github.com/Neroued/ninfer/tree/dc60e8e94c3562386389b3ded024223e7000ffd1) | 3,621 | [SmallTide](https://github.com/raspy135/SmallTide/tree/1eeb36b3a4c363d00d2048b71e0dd91c8b3a69c8) | 97 |
    | [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/tree/bc40f75d218eaf8f4256ed5f8d9b87120e8ecb1b) | 3,566 | | |
