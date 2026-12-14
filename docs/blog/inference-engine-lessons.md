---
description: "What 23 inference projects, from llama.cpp, vLLM and SGLang to one-person engines, teach about where MoE experts and the KV cache should live: seven design lessons read from their own docs, with few numbers."
date: "2026-12-14"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/inference-engine-lessons/fig_engine_memory_map.png"
tags:
  - Serving
  - Architecture
---

# Seven lessons from today's inference engines
*從這波推理引擎學到的七件事*


New inference engines show up every week, and many are built for one model on one kind of machine ([ds4](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L16)). I read the design docs of 23 projects, picked by stars or discussion: llama.cpp, vLLM and SGLang, one-person engines, a few forks and one public log of experiments (list at the end). I skipped the benchmarks. I wanted to see how each one answers two questions once an MoE model is bigger than GPU memory: where do the experts live, and where does the KV cache live?

??? note "中譯"

    新的推理引擎每週都在冒，很多只為一個模型、一種機器而寫（[ds4](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/README.md?plain=1#L16)）。我照星數或討論熱度挑了 23 個專案讀設計文件：llama.cpp、vLLM、SGLang、個人寫的引擎、幾個 fork，還有一份公開的實驗紀錄（清單在文末）。跑分我跳過了。我想看的是，MoE 模型比 GPU 記憶體大的時候，各家怎麼回答兩個問題：expert 放哪裡？KV cache 放哪裡？

**Six questions I now ask any new engine:**

1. Where do the experts live, and what moves on a miss?
2. How was the cache policy tested?
3. When KV and experts compete for memory, which gives way?
4. What is the cache key, and where can a conversation resume?
5. Which outputs must stay bit-identical?
6. What did it try that failed?

??? note "中譯"

    **我現在會拿來問每個新引擎的六個問題：**

    1. Expert 放哪裡？miss 的時候搬什麼？
    2. 快取策略是怎麼測的？
    3. KV 和 expert 搶記憶體時，誰讓？
    4. 快取的 key 是什麼？對話可以從哪裡接續？
    5. 哪些輸出必須逐位元相同？
    6. 它試過什麼、失敗了什麼？

![fig_engine_memory_map](/assets/blog/inference-engine-lessons/fig_engine_memory_map.png){ .pb-diagram }

## 1. Experts are a working set
*Expert 是一個工作集*

Each token uses only a few experts per layer, and the next token often uses the same ones. So the engines keep a working set on the GPU and page the rest in from host memory, "so expert capacity is bounded by host RAM rather than VRAM" ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L14-L17)). llama.cpp ([MoE cache](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L3)), ktransformers ([hot and cold experts](https://github.com/kvcache-ai/ktransformers/blob/4dc041a4743b47a93503588234ae6f5a52b6cedf/README.md?plain=1#L93)) and Strata ([learned hot set](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/HOW_IT_WORKS.md?plain=1#L14-L15)) do the same. When the model outgrows RAM, the same idea moves one tier down to the SSD ([ds4](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/docs/SSD_STREAMING.md?plain=1#L5-L8), [SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L252-L256)). It is the operating system's working set ([Denning, 1968](https://doi.org/10.1145/363095.363141)), with the router as the access pattern.

??? note "中譯"

    每個 token 每層只用到少數幾個 expert，下一個 token 又常用到同一批。所以這些引擎在 GPU 上留一組工作集，其餘從主機記憶體按需調進來，「所以 expert 的容量受限於主機 RAM，而不是 VRAM」（[SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L14-L17)）。llama.cpp（[MoE cache](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L3)）、ktransformers（[冷熱 expert](https://github.com/kvcache-ai/ktransformers/blob/4dc041a4743b47a93503588234ae6f5a52b6cedf/README.md?plain=1#L93)）、Strata（[學出來的熱集合](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/HOW_IT_WORKS.md?plain=1#L14-L15)）都這樣做。模型比 RAM 還大時，同一個想法往下一層搬到 SSD（[ds4](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/docs/SSD_STREAMING.md?plain=1#L5-L8)、[SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L252-L256)）。這就是作業系統的工作集（[Denning，1968](https://doi.org/10.1145/363095.363141)），router 的選擇就是存取模式。

## 2. Ship weights or ship work, and measure
*搬權重還是搬計算，量了再說*

A missing expert can be copied to the GPU ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L19-L21)), or computed on the CPU where its weights already sit, so "Only activations cross the bus" ([llm.asm](https://github.com/alesha-pro/llm.asm/blob/a0c042172bed5c029fd616431b9a9932c68e557c/00-engine/kernels/gfx1032/MEMORY_PLAN.md?plain=1#L17-L20), [Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/HOW_IT_WORKS.md?plain=1#L27)). Activations are small, but the CPU computes slower. llama.cpp lets you split the misses between the two, because "The best share depends on the machine, the model and the cache size" ([llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L12)). Measure it on your machine and keep the switch.

??? note "中譯"

    缺的 expert 可以複製到 GPU（[SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L19-L21)），也可以在權重所在的 CPU 上算，「只有 activation 過匯流排」（[llm.asm](https://github.com/alesha-pro/llm.asm/blob/a0c042172bed5c029fd616431b9a9932c68e557c/00-engine/kernels/gfx1032/MEMORY_PLAN.md?plain=1#L17-L20)、[Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/HOW_IT_WORKS.md?plain=1#L27)）。Activation 很小，但 CPU 算得慢。llama.cpp 讓你把 miss 分給兩邊，因為「最好的比例取決於機器、模型和快取大小」（[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L12)）。在你的機器上量，並且留著開關。

## 3. Replay router traces
*重播 router 紀錄*

Router decisions are cheap to log, so a cache policy can be tested offline. llama.cpp replays recorded routing to tune its cache ([llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L41-L43)). The playbook runs a simulator "before writing engine code: static, random, your policy, Belady" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L77)); Belady's optimal policy ([1966](https://doi.org/10.1147/sj.52.0078)) shows the headroom. Count moves as well as hits: "A policy with more hits and many more moves can be slower" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L79)).

??? note "中譯"

    Router 的選擇很容易記錄，所以快取策略可以離線測。llama.cpp 重播記錄下來的 routing 來調快取（[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/df459bc3f961a48093f15e6fcf18e55db1ee846e/docs/moe-cache.md?plain=1#L41-L43)）。playbook 則「在寫引擎程式之前」先跑模擬：「固定、隨機、你的策略、Belady」（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L77)）；Belady 的最佳策略（[1966](https://doi.org/10.1147/sj.52.0078)）告訴你還有多少空間。搬動次數也要算，不只命中率：「命中更多、但搬動多很多的策略，可能反而更慢」（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L79)）。

## 4. One budget, three classes
*同一份預算，三種東西*

Experts and KV share GPU memory. SGLang sizes the KV first by default and gives the experts the rest ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L330-L340)). Basalt does the same, but when experts want room back, idle cached conversations are parked, "the longest idle first" ([Basalt](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/docs/architecture/batching.md?plain=1#L100-L119)). The order is KV that a running request needs, then experts, then KV kept in case a conversation returns. Write it down: it decides whether the engine favours long contexts or fast decoding.

??? note "中譯"

    Expert 和 KV 共用 GPU 記憶體。SGLang 預設先決定 KV 的大小，剩下的給 expert（[SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L330-L340)）。Basalt 也一樣，但 expert 要拿回空間時，閒置的快取對話會被停放，「閒置最久的先」（[Basalt](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/docs/architecture/batching.md?plain=1#L100-L119)）。順序是：正在跑的請求需要的 KV，其次是 expert，最後是為了對話可能回來而留著的 KV。把順序寫下來：它決定引擎偏向長 context 還是快的 decode。

## 5. In agent loops, identity and restore points
*Agent 迴圈裡，要看 key 和接續點*

In an agent loop, reuse depends on the cache key and on where a conversation can resume. MTPLX compared itself with vLLM. "vLLM keys the cache on content, at block granularity, statelessly", so a divergence costs only the blocks after it. "MTPLX keys the cache on session entries with sparse recurrent boundaries" ([MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L27-L42)), so one trailing newline stripped from a tool argument made it re-read the whole turn ([MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L43-L49)). Its fix is more restore points ([MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L71-L76)); Strata saves a checkpoint at the previous turn for the same reason ([Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/MESSAGE_BOUNDARY_CACHE.md?plain=1#L1-L9)). Key on content. Until then, find what breaks the prefix in your client "before any engine work" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/11-sessions-and-prompt-cache.md?plain=1#L59)).

??? note "中譯"

    在 agent 迴圈裡，能不能重用取決於快取的 key，以及對話能從哪裡接續。MTPLX 拿自己和 vLLM 比：「vLLM 以內容為 key，以 block 為單位，不記狀態」，所以分岔只損失分岔之後的 block；「MTPLX 以 session 的紀錄為 key，加上稀疏的 recurrent 邊界」（[MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L27-L42)），所以工具參數尾端少一個換行，它就得把整輪重讀（[MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L43-L49)）。它的修法是加更多接續點（[MTPLX](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/docs/perf/agent-loop-cache-vs-vllm-20260903.md?plain=1#L71-L76)）；Strata 也為此在上一輪的邊界存一個 checkpoint（[Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/MESSAGE_BOUNDARY_CACHE.md?plain=1#L1-L9)）。用內容當 key。在那之前，先找出你的 client 裡是什麼讓 prefix 失效，「在動引擎之前」（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/11-sessions-and-prompt-cache.md?plain=1#L59)）。

## 6. Say what must stay exact
*說清楚哪些必須完全一樣*

Precision is spent unevenly: K needs more precision than V ([ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/blob/bc40f75d218eaf8f4256ed5f8d9b87120e8ecb1b/github-data/issues/92%20-%20Bug_%20Quantized%20KV%20cache%20produces%20garbage%20in%20situation%20where%20llama.cpp%20do.md?plain=1#L41-L45)), and Seppia keeps the first and most recent tokens in BF16 ([SealKV](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/docs/sealkv.md?plain=1#L21-L27)). The better docs also say what must not change. SGLang's paged experts are bit-identical for some formats with deterministic mode on ([SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L23-L32)), and in Basalt "A kernel never picks its arithmetic by row count when that would change a row's bits" ([Basalt](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/docs/architecture/continuous.md?plain=1#L141)). An adaptive expert cache breaks this, since "A live cache makes output non-deterministic" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L60)). Hence the rule: "For any quality check, freeze the cache content" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L81)).

??? note "中譯"

    精度不平均分配：K 需要的精度比 V 高（[ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/blob/bc40f75d218eaf8f4256ed5f8d9b87120e8ecb1b/github-data/issues/92%20-%20Bug_%20Quantized%20KV%20cache%20produces%20garbage%20in%20situation%20where%20llama.cpp%20do.md?plain=1#L41-L45)），Seppia 讓開頭和最近的 token 保持 BF16（[SealKV](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/docs/sealkv.md?plain=1#L21-L27)）。比較好的文件還會講清楚什麼不能變。SGLang 的 paged experts 在確定性模式下，某些格式逐位元相同（[SGLang](https://github.com/sgl-project/sglang/blob/d5e3232126eb741c1125121642ae4f87e08b21b2/docs/docs/advanced_features/paged_experts.mdx?plain=1#L23-L32)）；Basalt 則是「kernel 不會因為列數不同就換算法，只要那會改變某一列的位元」（[Basalt](https://github.com/jesdga95/basalt/blob/7e8de8d2789489b3d27710851edc809abe1d0547/docs/architecture/continuous.md?plain=1#L141)）。會自動調整的 expert 快取打破這點，因為「即時快取會讓輸出不確定」（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L60)）。所以規則是：「做任何品質檢查時，先把快取內容凍結」（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/playbook/04-live-expert-cache.md?plain=1#L81)）。

## 7. Keep the failures
*把失敗留下來*

The best docs keep what did not work. The playbook logs each hypothesis with its verdict ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/README.md?plain=1#L3)), such as "A short DeepSeek quant benchmark showed a 27% decode gain. Real generation gained 2%" ([playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/README.md?plain=1#L27)). Kapitsa appends errata instead of rewriting results ([Kapitsa](https://github.com/nace-ai/kapitsa/blob/6c9d22bec173b7163ca155d770e2701445733ddc/bench/results/2026-10-24-m5-pro-flash-next-ssd/README.md?plain=1#L178)). Strata keeps the test where a shortcut gave an answer that "began with an invented row", and ships that shortcut off ([Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/KVA.md?plain=1#L1-L23)). llama.cpp warns contributors that "AI-written PRs often overstate the gain" ([llama.cpp](https://github.com/ggml-org/llama.cpp/blob/fc235780d02c81c669de93b9af313b1c62fdb3c3/AGENTS.md?plain=1#L188)).

??? note "中譯"

    最好的文件會留下沒成功的事。playbook 記下每個假設和結論（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/README.md?plain=1#L3)），例如「短的 DeepSeek 量化 benchmark 顯示 decode 快了 27%，實際生成只快 2%」（[playbook](https://github.com/alesha-pro/inference-optimization-playbook/blob/8ae16c8eb924a9e4c3d4547f40b173d616104b35/README.md?plain=1#L27)）。Kapitsa 附上勘誤，不改寫結果（[Kapitsa](https://github.com/nace-ai/kapitsa/blob/6c9d22bec173b7163ca155d770e2701445733ddc/bench/results/2026-10-24-m5-pro-flash-next-ssd/README.md?plain=1#L178)）。Strata 留著那次測試：一個捷徑讓回答「開頭是一列捏造的資料」，所以這個捷徑預設關閉（[Strata](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/docs/KVA.md?plain=1#L1-L23)）。llama.cpp 也提醒貢獻者「AI 寫的 PR 常常誇大效益」（[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/fc235780d02c81c669de93b9af313b1c62fdb3c3/AGENTS.md?plain=1#L188)）。

## Old ideas, new price
*舊想法，新價格*

None of this is new. Working sets and Belady come from operating systems, trace simulation and cache tiers from computer architecture, and expert offloading ([2023](https://arxiv.org/abs/2312.17238)), CPU experts ([Fiddler](https://arxiv.org/abs/2402.07033)) and paged KV ([PagedAttention](https://arxiv.org/abs/2309.06180)) from papers. What changed is the cost of trying them on one model and one machine ([Wenyao Gao](https://edwingao.com/posts/shrinking-half-life-of-an-inference-advantage)). The big projects take the results back: llama.cpp merged a port of a fork's MoE cache four days after the PR opened ([#29887](https://github.com/ggml-org/llama.cpp/pull/29887)).

??? note "中譯"

    這些都不是新東西。工作集和 Belady 來自作業系統，trace 模擬和快取分層來自計算機結構；卸載 expert（[2023](https://arxiv.org/abs/2312.17238)）、在 CPU 上算 expert（[Fiddler](https://arxiv.org/abs/2402.07033)）、分頁式 KV（[PagedAttention](https://arxiv.org/abs/2309.06180)）都先出現在論文裡。改變的是在一個模型、一台機器上試這些想法的成本（[Wenyao Gao](https://edwingao.com/posts/shrinking-half-life-of-an-inference-advantage)）。大專案會把成果收回去：一個 fork 的 MoE cache 被移植進 llama.cpp，PR 開了四天就合併（[#29887](https://github.com/ggml-org/llama.cpp/pull/29887)）。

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
