---
description: "MiniMax's MFlashKV keeps sparse attention KV on a remote SSD pool at close to all-HBM speed. A walk through the chain of problems it solves, from KV size to GPU-driven NVMe reads, with every number checked against the paper."
date: "2026-12-08"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/mflashkv-window.png"
tags:
  - Architecture
  - KV Cache
  - LLM Serving
---

# MFlashKV: two-layer lookahead and KV on remote SSDs
*MFlashKV：提前兩層選好，把 KV 放在遠端 SSD*

*2026-12-08, rewritten 2026-12-10 · LLM Serving / Sparse Attention / KV Cache*

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv-window.png" width="1200" height="630" alt="Decode timeline for one offloaded layer: without lookahead the SSD read sits before attention; with a two-layer lookahead the indexer runs beside layer l-2's MoE and the read overlaps layer l-1" loading="eager" decoding="async">
  <figcaption>Where the KV read lands, with and without lookahead<span class="pb-cap-inline"><span class="pb-cap-dot"> · </span>Wayne, after Figure 8 of the MFlashKV paper</span></figcaption>
</figure>

**Follows:** [the animated walkthrough by 轩辕的编程宇宙](https://www.youtube.com/watch?v=jlzn0KLOFik) (Chinese, 22 min)[^video]

**Sources:** the MFlashKV paper and repo[^paper][^repo] | the Janus paper[^janus] | SGLang HiCache[^hicache] | HiSparse[^hisparse] | LMCache docs[^lmcache] | SPDK docs[^spdk]

!!! note "中譯"

    **架構參考**：軒轅的編程宇宙的動畫講解（中文，22 分鐘）。

    **來源**：MFlashKV 論文與 repo｜Janus 論文｜SGLang HiCache｜HiSparse｜LMCache 文件｜SPDK 文件

??? info "閱讀說明"

    1. 英文段落在上，`中譯` 框在下，標題下方的斜體是中文標題。
    2. 章節順序照軒轅的影片走：先問 KV 有多大，再一路問到 GPU 怎麼直接讀硬碟，每一節解決上一節留下的問題。這是我看過講得最清楚的版本。文字、圖和例子是我自己的，不是字幕翻譯。
    3. 每個數字都回論文原文對過。影片和論文說法不同的地方，以論文為準：例如影片說贏過主記憶體方案是因為省掉 CPU，論文的對照組其實也沒有 CPU 經手，差別在容量（第九節）。
    4. 標「Source: MFlashKV paper」的圖是論文原圖，只裁掉原本的圖說；標「Wayne」的圖是我畫的，原始檔在 repo 的 `tools/figs/`。
    5. 我自己讀論文時的疑問（「不都是 SSD offload 嗎？」「是不是拿 SGLang 的設計去改 LMCache？」）和作業系統類比，收在最後一節。

## The whole chain at a glance
*一頁看懂：一串問題，一串解法*

MFlashKV is easiest to follow as a chain. Each fix leaves a new problem, and the next piece of the design answers it.

| Problem | Fix |
|---|---|
| Agent sessions keep tens of terabytes of KV. HBM and host DRAM cannot hold it. | Put the full history on a remote SSD pool. Sparse attention only touches a few blocks per step. |
| An SSD read takes tens of microseconds, and a layer needs hundreds of them. | Fetch early, so the read overlaps compute. |
| A layer only knows what it needs when it starts. Guessing from an earlier layer misses blocks. | Train the model to pick each layer's blocks two layers early, and use that pick as final. |
| The picker scans the whole history, and its index fills HBM. | Merge four index keys into one with a learned weighting, store them in FP4: 14.2 times smaller. |
| An SSD reads whole 4 KiB pages. | Shape the KV so 16 tokens fill exactly one page. |
| Every read still costs time. | One LRU cache per GPU, warmed with the blocks prefill already picked. |
| The CPU issuing a flood of tiny reads becomes the bottleneck. | The GPU writes NVMe commands to the remote SSD over RDMA. Neither CPU touches a read. |

!!! note "中譯"

    MFlashKV 最好懂的方式是當成一條鏈：每個解法都會留下新問題，下一個設計零件就是在回答它。

    | 問題 | 解法 |
    |---|---|
    | agent 的 session 加起來有幾十 TB 的 KV，HBM 和主記憶體都放不下 | 完整歷史放到遠端 SSD 池；稀疏注意力每一步只碰少數幾塊 |
    | 讀一次 SSD 要幾十微秒，一層要讀上百次 | 提前去讀，讓讀取和計算重疊 |
    | 一層要開始算才知道要哪些塊；用前一層去猜會漏 | 訓練模型提前兩層就選好，選的直接當最終答案 |
    | 挑選要掃整段歷史，索引還佔滿 HBM | 用可學習的權重把四個索引 key 合成一個，再存成 FP4：小 14.2 倍 |
    | SSD 一次讀一整頁 4 KiB | 調整 KV 的形狀，讓 16 個 token 剛好填滿一頁 |
    | 每次讀取還是要時間 | 每張 GPU 一個 LRU 快取，用 prefill 已經選過的區塊預熱 |
    | CPU 發大量的小讀取，自己變成瓶頸 | GPU 透過 RDMA 直接把 NVMe 命令寫到遠端 SSD，兩邊 CPU 都不經手 |

## Terms first
*先懂名詞*

| Term | 中譯 |
|---|---|
| KV cache<br>KV 快取 | 每個 token 在每一層算出的 key 和 value，存起來給之後的 token 用。對話越長越大 |
| Prefill / decode<br>預填 / 解碼 | 一次讀完整段輸入 / 一個一個生成 token。這篇講的逐層讀取發生在 decode |
| Sparse attention<br>稀疏注意力 | 每一層只看挑出來的一小部分歷史，不看全部 |
| Indexer<br>索引器 | 每一層裡的小模組，替整段歷史打分，挑出 Top-k 個 block |
| Block<br>KV 區塊 | 16 個 token 的 KV 綁成一塊，挑選、快取、讀取都以塊為單位 |
| HBM<br>顯卡記憶體 | GPU 上的記憶體，最快、最貴、最小 |
| Host DRAM<br>主機記憶體 | 伺服器的一般記憶體，比 HBM 便宜，一台機器有上限 |
| Disaggregated SSD pool<br>分離式 SSD 池 | 放在獨立儲存節點上的一群 SSD，任何一張 GPU 都讀得到 |
| MoE, all-to-all<br>混合專家、全對全通訊 | 專家分散在多張 GPU 上，算 MoE 時要互傳資料，這段時間計算單元多半閒著 |
| Hidden state<br>隱藏狀態 | 層與層之間傳遞的向量；indexer 用它來打分 |
| Lookahead<br>前瞻 | 用前面某一層的狀態，提早決定後面那一層要讀什麼 |
| Corrective read<br>補讀 | 猜錯之後臨時補發的讀取，會卡在關鍵路徑上 |
| DMA / RDMA<br>直接記憶體存取 / 遠端直接記憶體存取 | 裝置自己把資料寫進記憶體，不用 CPU 搬；RDMA 是跨機器的版本，不經過對方 CPU |
| SQ, CQ, doorbell<br>提交佇列、完成佇列、門鈴 | NVMe 的工作方式：命令放進 SQ，寫門鈴通知 SSD，做完的結果出現在 CQ |
| Exact LRU<br>精確 LRU | 嚴格依照最近使用的先後順序淘汰，最久沒用的先丟 |

## 1 · How big is the KV?
*一、KV 到底有多大*

Two facts from earlier models carry this whole post. Every token stores a key and a value at every layer, so the KV cache grows with the conversation. And with sparse attention, a small indexer in each layer scores the whole history and picks a few top blocks, so attention reads only those.

Now look at what agents do to the first fact. A coding agent reasons, calls a tool, appends the output and goes again. After a few dozen rounds, one session holds hundreds of thousands of tokens. In MiniMax's DeepSWE traces, a median session's KV is 5.48 GB. A session waiting on a tool call cannot drop its KV either, because the next turn would then recompute the whole history.

A two-node serving unit hosts 1,700 to 4,000 such sessions at once, by the paper's Little's law estimate. That is 9.4 to 21.9 TB of KV, or 2.4 to 5.5 times the unit's 4 TB of host DRAM. HBM is out of the question: a GPU has on the order of a hundred gigabytes, and most of it holds the weights of MiniMax-M4, a 3T-parameter-class model.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/cost-capacity.png" width="1329" height="523" alt="Per-token speed against KV storage capacity: all-HBM at about 100 GB, HiSparse and ECHO in host DRAM at about 4 TB, Janus on local SSDs at about 10 TB, MFlashKV on a disaggregated SSD pool at PB scale, with cost per GB for each tier" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> Capacity and cost of each tier: HBM about $220/GB, host DRAM $10 to 34/GB, SSD $1.25/GB.<br>每一層的容量和成本：HBM 每 GB 約 220 美元，主記憶體 10 到 34 美元，SSD 1.25 美元。<span class="pb-cap-src">Source: MFlashKV paper, Figure 1.</span></figcaption>
</figure>

!!! note "中譯"

    前面的模型留下兩件事，撐起整篇文章。每個 token 在每一層都要存一份 key 和 value，所以 KV 快取跟著對話長大。而稀疏注意力讓每一層有個小 indexer 替整段歷史打分、挑出分數最高的幾塊，attention 只讀這幾塊。

    再看 agent 對第一件事做了什麼。寫程式的 agent 推理、呼叫工具、把輸出接回去，再來一輪。幾十輪下來，一個 session 有幾十萬個 token。MiniMax 的 DeepSWE 紀錄裡，一個 session 的 KV 中位數是 5.48 GB。等工具回傳的 session 也不能丟掉 KV，不然下一輪要把整段歷史重算一次。

    依論文用 Little's law 的估算，兩台機器組成的服務單元同時掛著 1,700 到 4,000 個這樣的 session，需要 9.4 到 21.9 TB 的 KV，是這組機器 4 TB 主記憶體的 2.4 到 5.5 倍。HBM 更不用說：一張 GPU 大約 100 GB，大半還要拿去放 MiniMax-M4 的權重，那是一個 3T 參數級的模型。

## 2 · Move it out, and the reads get slow
*二、往外放，讀取就變慢*

The SSD is the only tier that fits, and it is about 176 times cheaper per gigabyte than HBM. A storage node takes a row of drives, and several nodes form a pool that reaches petabytes.

The cost is latency. The paper measured one 4 KiB read at a median of 32.3 µs from a local SSD, and 65.6 µs from a remote one over the network. Sixteen remote reads issued one after another take 802.1 µs, which is about as long as a whole decode layer runs. A layer can need hundreds of blocks, and M4 has dozens of layers. Read them one by one and every layer stalls.

Sparse attention is what makes the SSD plausible at all. M4 picks blocks of 16 consecutive tokens, and each query token takes the top 128 blocks. In production traces, one request's picks for one layer and step land on only 294 to 311 distinct blocks, out of a history of hundreds of thousands of tokens. Everything else can sit on the SSD until it is picked.[^paper]

!!! note "中譯"

    放得下的只有 SSD，而且每 GB 比 HBM 便宜大約 176 倍。一台儲存節點可以插一排硬碟，好幾台組成一個池，容量上 PB 不成問題。

    代價是延遲。論文量到從本機 SSD 讀一塊 4 KiB 的中位數是 32.3 µs，經過網路讀遠端 SSD 是 65.6 µs。一塊接一塊讀 16 塊遠端資料要 802.1 µs，差不多就是 decode 一整層的時間。一層可能要讀上百塊，M4 有幾十層，一塊一塊讀的話每一層都會卡住。

    讓 SSD 有機會的是稀疏注意力。M4 以 16 個連續 token 為一塊來挑，每個 query token 挑分數最高的 128 塊。從實際紀錄看，一個 request 在一層一步的選擇只落在 294 到 311 個不同的區塊上，而整段歷史有幾十萬個 token。其他沒被挑中的，都可以先放在 SSD 上。

## 3 · Fetch early, but fetch what?
*三、提前去拿，可是要拿什麼？*

The obvious way to hide a slow read is to start it early. While the GPU computes earlier layers, the SSD reads what a later layer will need, and neither waits for the other.

The plan only works if you know what to fetch before the layer runs. Sparse attention does not give you that. Layer 20's blocks are chosen by layer 20's indexer, and that indexer needs layer 20's input. The moment you know what to read is the moment you need it.

Janus, the closest earlier system, guesses. It feeds layer 19's input into layer 20's indexer, prefetches what that guess picks, and when layer 20 really runs, it runs the indexer again on the true input. Any block the guess missed is read right then.[^janus]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/janus.png" width="1329" height="579" alt="Janus with a fixed model: layer l minus 1 applies layer l's indexer to its own hidden state to predict and prefetch blocks from local SSD, then layer l recomputes its exact top-k and issues fix-up reads for missed blocks" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> Janus prefetches from a prediction one layer early, then fixes up the blocks it missed.<br>Janus 提前一層用預測先讀，再補讀猜漏的區塊。<span class="pb-cap-src">Source: MFlashKV paper, Figure 2.</span></figcaption>
</figure>

MiniMax tried this on M4 and hit three problems.[^paper]

1. **The guess misses.** Predicting from one layer back omits 12.4% of the true picks in the median layer. In the worst layers, the early guesses miss about half (47% to 54%). Every miss becomes a corrective read right before attention.
2. **The indexer runs twice.** Even when the guess is perfect, attention still waits for the second, exact pass.
3. **One layer is not enough lead.** A remote read batch can take most of a layer. Guessing from further back gives more time but worse guesses: picking from two layers back without retraining drops RULER-32K multi-key accuracy from 81.8% to 70.2%.

So the system is stuck. Early enough to hide a remote read means inaccurate, and accurate means too late.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/training-free.png" width="1329" height="512" alt="Training-free lookahead on MiniMax-M4: a CDF of omitted selections per layer for the 1-A, 2-M and 2-A sources, and RULER-32K multi-key accuracy dropping when attention uses early selections without correction" loading="lazy" decoding="async">
  <figcaption><strong>Figure 3.</strong> Without retraining, an earlier hidden state misses blocks, and using its picks directly costs accuracy.<br>不重新訓練的話，用更早的狀態會挑漏，直接用它的結果準確度會掉。<span class="pb-cap-src">Source: MFlashKV paper, Figure 5.</span></figcaption>
</figure>

!!! note "中譯"

    要藏住慢的讀取，最直接的辦法是提早開始。GPU 在算前面幾層的時候，SSD 同時把後面某一層要用的區塊讀進來，誰也不用等誰。

    這個做法有個前提：那一層開始之前就得知道要讀什麼。稀疏注意力偏偏給不了。第 20 層要哪些塊，是第 20 層的 indexer 挑的，而它需要第 20 層的輸入。知道要讀什麼的那一刻，就是要用的那一刻。

    最接近的前作 Janus 選擇用猜的。它把第 19 層的輸入餵給第 20 層的 indexer，照猜出來的結果先讀；等第 20 層真的開始，再用真正的輸入把 indexer 跑一次，猜漏的區塊當場補讀。

    MiniMax 在 M4 上試了，遇到三個問題：

    1. **猜不準。** 用前一層來猜，中位數的那一層會漏掉 12.4% 真正要的區塊；最差的幾層，提早猜的結果漏掉將近一半（47% 到 54%）。每漏一塊，就是 attention 之前的一次補讀。
    2. **indexer 要跑兩次。** 就算全猜對，attention 還是得等第二次精確的挑選跑完。
    3. **提前一層不夠。** 一批遠端讀取可能就要花掉大半層。往更前面猜時間多了，但猜得更差：不重新訓練、直接用前兩層的資料挑，RULER-32K 多鍵檢索的準確率從 81.8% 掉到 70.2%。

    於是卡住了：提前到足以藏住遠端讀取，就不準；要準，就來不及。

## 4 · Two-layer lookahead: let the model tell you
*四、提前兩層：讓模型自己說要什麼*

Janus has to guess because, to the serving system, the model is a black box. Somebody else trained it, and layer 20 picks from layer 20's input. MiniMax trains its own model, so it changed the rule instead.

The paper measured that the hidden state two layers back is already close to a layer's input: cosine similarity 0.85 to above 0.90 after the target layer's normalization. So in M4, layer ℓ's indexer takes layer ℓ−2's hidden state, from just before its MoE block, and its pick is final. There is no second pass and nothing to fix.

The 11.6-point accuracy drop from the previous section came from a model that had never seen this input. MiniMax adapted an intermediate M4 checkpoint with continued training on it, plus a training-only KL term that keeps the early pick close to what attention wants.[^paper][^msa2] Which blocks to pick was always learned, not written by hand, so the model learns to pick well from the information it is given.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/lookahead.png" width="1329" height="626" alt="Two-layer lookahead: layer l's index branch takes layer l-2's detached pre-MoE residual through a stop gradient, normalization and projection, scores blocks over FP4 pooled keys in HBM, and passes top-k IDs to sparse attention in the main branch; a KL term is used only in training" loading="lazy" decoding="async">
  <figcaption><strong>Figure 4.</strong> Layer ℓ's index branch reads layer ℓ−2's hidden state through a stop gradient; its top-k goes straight to attention.<br>第 ℓ 層的索引分支透過 stop gradient 讀第 ℓ−2 層的隱藏狀態，選出的 Top-k 直接交給 attention。<span class="pb-cap-src">Source: MFlashKV paper, Figure 7.</span></figcaption>
</figure>

How much time does this buy? Split each layer into its attention part and its MoE part. When layer ℓ−2 finishes attention, layer ℓ's indexer starts on a side stream, beside ℓ−2's MoE block. Under expert parallelism that block spends much of its time in all-to-all communication, so the GPU's compute units are mostly free. The reads are issued as soon as the pick is done, and they overlap all of layer ℓ−1. Picking gets the length of the MoE block and fetching gets a full layer, so the reads start about a layer and a half ahead.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/schedule.png" width="1329" height="331" alt="Schedule of an offloaded layer: indexer l runs on layer l-2's pre-MoE state beside the MoE block, the KV fetch issues after it and finishes just before layer l's attention, covering layer l-1" loading="lazy" decoding="async">
  <figcaption><strong>Figure 5.</strong> The indexer for layer ℓ runs beside layer ℓ−2's MoE, and the fetch spans layer ℓ−1.<br>第 ℓ 層的 indexer 跟第 ℓ−2 層的 MoE 並行，讀取橫跨整個第 ℓ−1 層。<span class="pb-cap-src">Source: MFlashKV paper, Figure 8.</span></figcaption>
</figure>

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_timings.png" width="2400" height="1280" class="pb-diagram" alt="Three schematic timelines for one offloaded layer: select then read leaves the GPU waiting; Janus guesses before layer l minus 1, prefetches, then waits on fix reads; MFlashKV selects beside layer l minus 2's MoE and hides the read behind layer l minus 1" loading="lazy" decoding="async">
  <figcaption><strong>Figure 6.</strong> Where the wait goes in each design. Block widths are schematic.<br>三種做法各自在哪裡等待；方塊寬度只是示意。<span class="pb-cap-src">Drawn by Wayne, after Figures 2 and 8 of the MFlashKV paper.</span></figcaption>
</figure>

!!! note "中譯"

    Janus 只能猜，是因為對服務系統來說模型是黑盒子：別人訓練好的，第 20 層就是用第 20 層的輸入來挑。MiniMax 的模型是自己訓練的，所以乾脆改規則。

    論文量到，往前兩層的隱藏狀態已經很接近該層的輸入：經過目標層的正規化之後，餘弦相似度在 0.85 到 0.90 以上。所以在 M4 裡，第 ℓ 層的 indexer 直接拿第 ℓ−2 層進 MoE 之前的隱藏狀態來挑，挑出來的就是最終答案。不跑第二次，也沒有東西要補。

    上一節掉了 11.6 個百分點，是因為模型從沒看過這種輸入。MiniMax 拿 M4 的中間 checkpoint 用這個輸入續訓，訓練時另外加一個 KL 項，讓提早的選擇貼近 attention 真正想要的。要挑哪些塊本來就是學出來的，不是人寫的規則，所以模型會學著從手上的資訊挑好。

    這樣換到多少時間？把每一層分成前段的 attention 和後段的 MoE。第 ℓ−2 層算完 attention，第 ℓ 層的 indexer 就在旁邊的 stream 開始挑，和第 ℓ−2 層的 MoE 同時跑。專家平行時 MoE 有很多時間花在 all-to-all 通訊，GPU 的計算單元大多閒著。挑完馬上發出讀取，讀取和整個第 ℓ−1 層重疊。MoE 那段時間用來挑，一整層用來讀，等於提前了大約一層半。

## 5 · The picker itself must be fast and small
*五、挑選本身要夠快、夠小*

The pick now has to finish inside layer ℓ−2's MoE window. But sparse attention only made attention cheap. The indexer still scores every position in the history, so its cost grows with context while the window stays fixed. At a 1M-token history and batch 64, the indexer takes 56% of a layer's decode time. Its index keys also need memory: once the main KV moves to SSD, they make up 53% to 95% of each request's KV footprint in HBM.[^paper]

The fix is to shrink the index. Merge every four adjacent index keys into one, and there are a quarter as many positions to score. The simplest merge is an average, which cuts RULER-32K multi-key accuracy from 81.8% to 28.2%. An average gives each token the same weight. If one token in the group is the name the question will ask about and the other three are filler, the name ends up as a quarter of the merged key.

Softmax Pool weights the four keys instead of averaging them. Each layer has a learned probe vector. It takes a dot product with each of the four keys, a softmax turns the scores into weights, and the merged key is the weighted sum. It is a tiny attention over four keys, and the key that matters keeps its weight.

The pooled keys are stored in FP4. Together, one block's index shrinks from 4,096 B in FP16 to 288 B, 14.2 times smaller. The scan fits in the MoE window, and the whole index stays in HBM, so picking never touches the SSD.[^paper]

!!! note "中譯"

    現在挑選必須在第 ℓ−2 層 MoE 那段時間內做完。可是稀疏注意力只讓 attention 變便宜；indexer 還是要替歷史裡的每個位置打分，成本隨 context 變長，時間窗卻是固定的。歷史到 100 萬 token、batch 64 時，indexer 佔掉一層 decode 時間的 56%。它的索引 key 也要記憶體：主要的 KV 搬去 SSD 之後，每個 request 留在 HBM 的 KV 裡，這些索引 key 佔了 53% 到 95%。

    解法是把索引縮小。每四個相鄰的索引 key 合成一個，要打分的位置就只剩四分之一。最簡單的合併方法是取平均，結果很糟：直接平均讓 RULER-32K 多鍵檢索準確率從 81.8% 掉到 28.2%。平均讓每個 token 的份量一樣。如果一組裡有一個是之後會被問到的名字，另外三個只是虛詞，那個名字在合併後只剩四分之一的份量。

    Softmax Pool 不平均，而是加權。每一層有一個可學習的探針向量，分別和四個 key 做內積，經過 softmax 變成權重，合併後的 key 就是加權和。這其實是一個只在四個 key 之間做的迷你 attention，重要的 key 保住它的份量。合併後的 key 再存成 FP4。兩招加起來，一個區塊的索引從 FP16 的 4,096 B 縮到 288 B，小了 14.2 倍。掃描塞得進 MoE 的時間窗，整份索引也能常駐 HBM，挑選時完全不用讀 SSD。

## 6 · One block, one SSD page
*六、一個區塊剛好一頁*

Next, the read itself. An NVMe SSD reads in 4 KiB pages. Ask for one byte and it still reads the whole page, and the paper found a 2 KiB read takes about as long as a 4 KiB one. M4 picks 16-token blocks, so the best case is a block that fills exactly one page: 4,096 / 16 = 256 bytes per token per layer.

MiniMax shaped the model to hit that number. All 128 query heads share one stored vector per token, and the key and the value share it too. The vector has 256 dimensions. As a key it uses all 256, with rotary position applied to the first 64. As a value it uses the last 192, with no separate copy. At FP8 that is 256 bytes per token, and 16 tokens make 4 KiB.[^paper]

The model's selection unit, the HBM cache slot and the SSD page are now the same size. One missed block is one aligned read, with no wasted bytes.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/block-layout.png" width="1329" height="526" alt="One 16-token block on the read path: the index branch pools 16 FP16 index keys into 4 FP4 keys with Softmax Pool and stays in HBM; the main branch stores 16 tokens of 256-dimensional FP8 shared KV, 4 KiB, on SSD, read once per miss into one HBM slot" loading="lazy" decoding="async">
  <figcaption><strong>Figure 7.</strong> One 16-token block: a small pooled index in HBM, and 4 KiB of KV on SSD that is exactly one read.<br>一個 16 token 的區塊：HBM 裡一份精簡的索引，SSD 上剛好一次讀取的 4 KiB KV。<span class="pb-cap-src">Source: MFlashKV paper, Figure 9.</span></figcaption>
</figure>

!!! note "中譯"

    接著是讀取本身。NVMe SSD 以 4 KiB 的頁為單位讀取，只要一個位元組也會讀整頁；論文也量到讀 2 KiB 和讀 4 KiB 的時間差不多。M4 以 16 個 token 為一塊來挑，最理想是一塊剛好填滿一頁：4,096 / 16 = 每個 token 每一層 256 位元組。

    MiniMax 為了湊出這個數字改了模型。128 個 query head 共用每個 token 的同一份向量，連 key 和 value 也共用。這份向量有 256 維：當 key 用全部 256 維，前 64 維加上旋轉位置編碼；當 value 直接用後面 192 維，不另存一份。用 FP8 存，每個 token 正好 256 位元組，16 個 token 就是 4 KiB。

    於是模型挑選的單位、HBM 快取的格子、SSD 的頁，三者一樣大。沒命中一塊，就是一次對齊的讀取，一個位元組都不浪費。

## 7 · Read less: one cache pool, warmed from prefill
*七、少讀幾次：一個快取池，用 prefill 預熱*

Picks repeat heavily: the next step reselects about two-thirds of the current blocks, so the working set is small and changes slowly. Each decode GPU turns all the HBM left after weights, buffers, the compressed index and the first two layers' KV into one exact LRU pool, shared by every layer and every request. Against per-layer or per-request slices of the same total size, the shared pool keeps the worst layers' hit rates highest, and those layers decide whether a batch of misses fits in the window.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/pool-scopes.png" width="1329" height="670" alt="Per-layer hit rate for four exact-LRU pooling scopes and an infinite cache: the global pool tracks the infinite cache most closely, and lifts the worst layers the most" loading="lazy" decoding="async">
  <figcaption><strong>Figure 8.</strong> Per-layer hit rate under four pool scopes; one global pool lifts the worst layers most.<br>四種快取切法下每一層的命中率；一個全域池最能拉高最差的那幾層。<span class="pb-cap-src">Source: MFlashKV paper, Figure 10.</span></figcaption>
</figure>

A request fresh from prefill starts with a cold cache. But prefill already ran every layer's indexer over the prompt. MFlashKV records which blocks the last 512 prompt tokens picked and loads them before the first decode step, since the first decode steps tend to want the same blocks. That lifts the per-request hit rate from 81.6% to 90.5% and cuts decode-time SSD reads by 25%.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/warm-up.png" width="1329" height="509" alt="Cache warm-up: hit rate over the first 20 decode steps for no warm-up, random, recent and top-k union preloads, and step-1 hit rate against preload volume, where prefill's own top-k selections reach the highest step-1 hit rate for the least data" loading="lazy" decoding="async">
  <figcaption><strong>Figure 9.</strong> Seeding the cache with prefill's own selections beats random or recent blocks by a wide margin.<br>用 prefill 自己選過的區塊預熱，比隨機或最近的區塊好得多。<span class="pb-cap-src">Source: MFlashKV paper, Figure 11.</span></figcaption>
</figure>

!!! note "中譯"

    選擇的重複度很高：下一步會重選目前大約三分之二的區塊，所以工作集小、變化慢。每張 decode GPU 把放完權重、緩衝區、壓縮索引和前兩層 KV 之後剩下的 HBM，全部當成一個精確 LRU 池，所有層、所有 request 共用。和同樣總容量的「每層切一塊」「每個 request 切一塊」相比，共用池最能拉高最差那幾層的命中率，而一批沒命中的讀取塞不塞得進時間窗，就看這幾層。

    剛從 prefill 進來的 request 快取是冷的。但 prefill 已經對整段提示詞跑過每一層的 indexer。MFlashKV 記下最後 512 個提示詞 token 挑過哪些區塊，在第一個 decode 步之前先載入，因為 decode 剛開始那幾步通常還是要這些塊。這讓每個 request 的命中率從 81.6% 升到 90.5%，decode 期間的 SSD 讀取少了 25%。

## 8 · Who issues the read? The GPU
*八、誰來發起讀取？GPU*

The last bottleneck is the CPU.

A host reads an NVMe SSD in four steps. It writes a command into a submission queue: which blocks, how many, and where in memory to put them. It writes the SSD controller's doorbell register to say there is work. The controller fetches the command and writes the data straight into memory by DMA. Then it posts a completion entry and raises an interrupt.

DMA means the CPU never copies the data. But the CPU still writes every command, rings every doorbell, takes every interrupt and checks every completion. For one large file read, that overhead is nothing. For sparse attention, it is up to 205.9 MB of scattered 4 KiB reads per GPU in each decode step, about 50,000 of them, at the largest batch the paper ran.

The paper drove eight local SSDs with fio: throughput saturates at 20.6M IOPS with four jobs per SSD, and doubling the jobs raises CPU use from 27.8 to 42.4 cores with no gain. A remote SSD adds a CPU relay on the storage node, and the data still has to be copied from host memory to the GPU.[^paper]

MFlashKV takes the CPU out. A kernel module on the storage node takes over the NVMe controller and exposes its queues, its doorbells and a 4 KiB staging slot per queue entry as RDMA memory. The GPU then builds 64-byte NVMe commands itself, writes them into the remote submission queue through the NIC and rings the doorbell over RDMA. The SSD writes pages into the staging slots, and RDMA brings them into HBM. After setup, neither CPU touches a read.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/io-path.png" width="1329" height="682" alt="Sequence diagram of one read: the issue kernel writes SQEs and rings the SQ-tail doorbell over RDMA, the SSD fetches commands and writes 4 KiB pages and CQEs on its own, then the finish kernel reads CQEs and pages back into HBM and rings the CQ-head doorbell" loading="lazy" decoding="async">
  <figcaption><strong>Figure 10.</strong> The issue kernel posts commands and returns, the SSD works alone, and the finish kernel collects completions and data before attention.<br>issue kernel 寫完命令就走，SSD 自己做，finish kernel 在 attention 之前收回完成紀錄和資料。<span class="pb-cap-src">Source: MFlashKV paper, Figure 12.</span></figcaption>
</figure>

The GPU side has its own problem: a kernel has no interrupt to sleep on. Earlier GPU-initiated storage such as BaM has each thread submit and then spin on the completion queue, holding compute for the whole read. So MFlashKV splits a read into two kernels. The issue kernel writes the commands, rings the doorbell and returns, and the GPU goes on computing layer ℓ−1. Just before layer ℓ's attention, the finish kernel checks the completion queue and pulls the pages into their reserved HBM slots. Between the two, the SSD reads and the GPU computes.

The commands also go out in batches. Sixteen remote reads completed one by one take 802.1 µs. Sixty-four reads submitted as one batch take 137.0 µs. Because the miss list and request count live in GPU memory, the whole sequence fits in a CUDA graph.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/architecture.png" width="1329" height="379" alt="MFlashKV architecture: the indexer on the serving GPU picks top-k KV block IDs from layer l-2's state, the cache planner looks them up in an HBM LRU, and the GPU-driven I/O engine reads the misses from NVMe SSDs on a remote storage pool" loading="lazy" decoding="async">
  <figcaption><strong>Figure 11.</strong> All the pieces together: pick early, check the HBM cache, read the misses straight from the remote SSD pool.<br>所有零件合起來：提早選好、查 HBM 快取、沒命中的直接從遠端 SSD 池讀。<span class="pb-cap-src">Source: MFlashKV paper, Figure 6.</span></figcaption>
</figure>

!!! note "中譯"

    最後一個瓶頸是 CPU。

    主機讀 NVMe SSD 分四步。它把命令寫進提交佇列：讀哪幾塊、讀多少、放到記憶體哪裡；再寫一下 SSD 控制器的門鈴暫存器，通知有工作。控制器取出命令，用 DMA 把資料直接寫進記憶體，然後在完成佇列放一筆完成紀錄，發出中斷。

    有 DMA，資料就不用 CPU 搬。但每一道命令、每一次按門鈴、每一個中斷、每一筆完成紀錄，還是 CPU 在處理。讀一個大檔案時這點開銷可以忽略；稀疏注意力卻是散落的 4 KiB 小讀取：在論文跑過最大的 batch 下，每張 GPU 每個 decode 步要讀到 205.9 MB，大約五萬次。論文用 fio 驅動八顆本機 SSD：每顆四個 job 時吞吐停在 2,060 萬 IOPS，job 再加倍，CPU 用量從 27.8 核升到 42.4 核，吞吐一點都沒多。遠端 SSD 還要多一層儲存節點上的 CPU 轉送，資料也還得從主機記憶體再複製一次到 GPU。

    MFlashKV 把 CPU 拿掉。儲存節點上的核心模組接管 NVMe 控制器，把佇列、門鈴和每個佇列項目一格 4 KiB 的暫存槽開放成 RDMA 記憶體。GPU 自己組 64 位元組的 NVMe 命令，透過網卡寫進遠端的提交佇列，再用 RDMA 按門鈴。SSD 把資料寫進暫存槽，RDMA 再送進 HBM。初始化之後，兩邊 CPU 都不碰任何一次讀取。

    GPU 這邊也有自己的問題：kernel 沒有中斷可以等。BaM 這類較早的 GPU 發起儲存存取，是每個執行緒送出命令後一直輪詢完成佇列，整段讀取期間都佔著計算資源。所以 MFlashKV 把一次讀取拆成兩個 kernel。issue kernel 寫完命令、按完門鈴就返回，GPU 繼續算第 ℓ−1 層。到第 ℓ 層 attention 之前，finish kernel 再去查完成佇列，把資料搬進事先留好的 HBM 格子。兩者之間，SSD 在讀，GPU 在算。

    命令也是成批送出。16 次遠端讀取一次等一個要 802.1 µs；64 次一起送出只要 137.0 µs。缺漏清單和請求數量都放在 GPU 記憶體裡，整段流程可以錄進 CUDA graph。

## 9 · What it buys
*九、效果*

MiniMax replayed 429 real DeepSWE coding-agent sessions on M4.[^paper]

1. **While KV fits in HBM, offload is nearly free.** At 768 sessions, MFlashKV reaches 99.3% of all-HBM throughput.
2. **Past that, it keeps scaling.** The all-HBM setup has to recompute evicted histories and stops growing. MFlashKV keeps adding sessions and throughput.
3. **Against Janus on the same SSDs,** it delivers 1.5 to 1.8 times the throughput at about half the median time per output token.
4. **Against HiSparse, which keeps the history in host DRAM,** its peak end-to-end throughput is 25.3% higher. The SSD version wins on capacity. The paper also built a DRAM version of MFlashKV, with the same lookahead and cache and GPU copy kernels reading host memory. At equal batch it runs about as fast as the SSD version, but it fills each node's 1.4 TB store and stops there, while the SSD pool keeps admitting larger batches.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/end-to-end.png" width="1329" height="448" alt="End-to-end metrics at 768, 1,152, 1,536 and 1,920 concurrent sessions for HBM, MFlashKV on SSD, MFlashKV on DRAM, Janus and HiCache: batch size, throughput, TPOT percentiles, read stall and completion rate" loading="lazy" decoding="async">
  <figcaption><strong>Figure 12.</strong> End-to-end results as concurrency grows past what fits in HBM.<br>並行數超過 HBM 容量之後的端到端結果。<span class="pb-cap-src">Source: MFlashKV paper, Figure 13.</span></figcaption>
</figure>

!!! note "中譯"

    MiniMax 用 429 個真實的 DeepSWE 寫程式 agent session，在 M4 上重播測試。

    1. **KV 還放得下 HBM 時，offload 幾乎沒有成本。** 768 個 session 時，MFlashKV 的吞吐量是全放 HBM 的 99.3%。
    2. **超過之後還能繼續長。** 全放 HBM 的做法要重算被踢掉的歷史，停在原地；MFlashKV 可以繼續加 session，吞吐量跟著往上。
    3. **和用同一批 SSD 的 Janus 比，** 吞吐量是它的 1.5 到 1.8 倍，每個輸出 token 的中位數時間大約砍半。
    4. **和把歷史放在主記憶體的 HiSparse 比，** 峰值端到端吞吐量高 25.3%。最便宜的那一層反而跑贏，靠的是容量。論文另外做了一個 DRAM 版的 MFlashKV，保留同樣的前瞻和快取，用 GPU 的複製 kernel 讀主記憶體。同樣的 batch 下它和 SSD 版差不多快，但每台機器 1.4 TB 的空間塞滿就停了；SSD 池還能繼續收更大的 batch。

## 10 · Before you get excited
*十、先潑點冷水*

1. **The numbers are MiniMax's own,** measured on their cluster with their model. Janus was built for append prefill on local SSDs and reported high recall on its own models. The paper reimplements it for decode on M4 over a remote pool, which is not the setting Janus was designed for.[^janus]
2. **The repo is only the I/O engine.**[^repo] It lets GPU (CUDA) and Ascend 950 kernels read and write 4 KiB blocks on NVMe SSDs, under the MIT license. The indexer, the lookahead model, the cache planner and the training recipe are not in it, and it is not a plug-in for vLLM or SGLang.
3. **Most of the gain needs training.** Two-layer lookahead, Softmax Pool and the shared 256-dimension KV are all model changes. You cannot drop MFlashKV onto someone else's checkpoint.
4. **Deployment is heavy.** The remote path needs Hopper-class or newer GPUs and RoCE NICs, and the SSDs belong to the kernel module while it runs. The repo's Ascend 950 backend reaches only SSDs on the same host.

!!! note "中譯"

    1. **數字是 MiniMax 自己量的**，在他們的叢集、用他們的模型。Janus 原本是為本機 SSD 上的 append prefill 設計，在它自己的模型上回報的召回率很高；論文是在 M4 的 decode 和遠端 SSD 池上重新實作它，不是 Janus 原本的使用情境。
    2. **repo 只有 I/O 引擎。** 它讓 GPU（CUDA）和昇騰 950 的 kernel 讀寫 NVMe SSD 上的 4 KiB 區塊，MIT 授權。indexer、前瞻模型、快取規劃和訓練方法都不在裡面，也不是 vLLM 或 SGLang 裝上就能用的外掛。
    3. **大部分的效果要靠訓練。** 兩層前瞻、Softmax Pool、共用的 256 維 KV 都是模型上的改動，沒辦法直接套在別人的 checkpoint 上。
    4. **部署門檻高。** 遠端路徑要 Hopper 以上的 GPU 和 RoCE 網卡，模組執行期間 SSD 整顆歸它管；repo 裡的昇騰 950 後端只能讀同一台主機上的 SSD。

## Looking back
*回頭看*

None of these pieces is new on its own. Prefetching, caching, quantization, page-sized blocks, even GPUs driving NVMe: the industry had all of them. What MFlashKV does differently is let the storage shape the model. The pick is timed to the SSD's latency, and the KV is sized to the SSD's page. The paper's title calls this model and storage infrastructure co-design.

!!! note "中譯"

    單獨看，每一招都不新：預取、快取、量化、按頁對齊，甚至讓 GPU 直接驅動 NVMe，業界早就有了。MFlashKV 不一樣的地方，是讓儲存反過來決定模型長什麼樣子：挑選的時機照 SSD 的延遲設計，KV 的大小照 SSD 的頁設計。論文標題把這叫做模型和儲存基礎設施的協同設計。

## My own questions
*我自己讀論文時的疑問*

**Aren't they all SSD offload?** Mostly, yes. LMCache can spill KV to local disk, SGLang HiCache works with outside storage backends, and Janus keeps sparse KV on SSDs.[^lmcache][^hicache] Touching an SSD does not separate them. What separates them is when the system learns what to read, and how much time is left to read it. LMCache and HiCache reload a whole session when it resumes, so the read set is known up front because it is everything. MFlashKV reads a few hundred scattered blocks per layer per step, decided only one and a half layers before they are needed.

**Is this SGLang's design applied to LMCache?** That was my first reading, and it is wrong. In the paper, LMCache appears only as related work, and SGLang's HiCache and HiSparse are baselines. HiSparse, merged into upstream SGLang, keeps sparse KV in host DRAM and, on a model like M4 whose layers pick independently, fetches a layer's misses only after that layer has picked.[^hisparse] MFlashKV picks two layers early, pools the cache across layers and drops DRAM for a remote SSD pool. The repo contains no SGLang or LMCache code. Its real ancestor is Janus.

**The picture I keep in my head** is virtual memory: HBM is RAM, the SSD pool is swap, and a 4 KiB block is a page.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_os_analogy.png" width="2400" height="1520" class="pb-diagram" alt="Table pairing each KV serving design with an operating system or database idea: all-HBM is no swap, LMCache and HiCache are whole-process swap, HiSparse is demand paging backed by DRAM, Janus is a hardware prefetcher, MFlashKV is compiler-inserted software prefetch; components map to B-tree pages, a unified page cache and SPDK plus RDMA" loading="lazy" decoding="async">
  <figcaption><strong>Figure 13.</strong> Each design next to the operating system or database idea it resembles.<br>每種做法對應到哪個作業系統或資料庫的概念。<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

Seen that way, Janus is a hardware prefetcher guessing from outside the program, and MFlashKV is a compiler inserting prefetch instructions so the program announces its own accesses. Sizing a block to a page is the B-tree habit, the shared pool is a unified page cache, and handing NVMe queues to something other than the kernel driver is what SPDK does.[^spdk]

The analogy breaks in one place: a compiler can insert prefetches because the access pattern is in the code, while which KV blocks a layer wants depends on content. Here the "compiler" is continued training, which is also why it only works on a model you train yourself.

!!! note "中譯"

    **不都是 SSD offload 嗎？** 大致上是。LMCache 能把 KV 存到本機硬碟，SGLang HiCache 支援外接儲存後端，Janus 把稀疏 KV 放在 SSD。所以「有沒有用 SSD」分不出它們。真正的差別是：什麼時候知道要讀什麼，知道之後還剩多少時間去讀。LMCache 和 HiCache 在 session 回來時整段搬回，要讀什麼事前就知道，因為是全部。MFlashKV 每一層每一步讀幾百塊散落的區塊，而且只在要用之前一層半才決定。

    **是不是拿 SGLang 的設計去改 LMCache？** 這是我一開始的理解，但不對。論文裡 LMCache 只出現在相關研究，SGLang 的 HiCache 和 HiSparse 是比較用的 baseline。HiSparse 已經合併進 SGLang 主線，把稀疏 KV 放在主記憶體；在 M4 這種每層各自挑選的模型上，它要等每一層挑完才去拿缺的區塊。MFlashKV 提前兩層挑、快取跨層共用、拿掉 DRAM 直接用遠端 SSD 池。repo 裡也沒有任何 SGLang 或 LMCache 的程式碼。真正的前一代是 Janus。

    **我腦中的圖像**是虛擬記憶體：HBM 是 RAM，SSD 池是 swap，一個 4 KiB 區塊是一個 page。

    這樣看，Janus 是從程式外面猜的硬體預取器，MFlashKV 是編譯器插入 prefetch 指令，讓程式自己宣告要存取什麼。區塊大小剛好一頁是 B-tree 的習慣，共用的快取池是統一的 page cache，把 NVMe 佇列交給核心驅動以外的東西操作是 SPDK 在做的事。類比在一個地方失準：編譯器能插 prefetch，是因為存取模式寫在程式碼裡；一層要哪些 KV 區塊卻取決於內容。這裡的「編譯器」是續訓，這也是它只能用在自己訓練的模型上的原因。

[^video]: 轩辕的编程宇宙, "GPU被卡脖子，MiniMax把KV Cache放到硬盘，绝地反击，一个动画彻底搞懂！", YouTube, 2026-12-10. This post follows its order of topics; the wording, examples and figures here are mine, and every number was rechecked against the paper.
[^paper]: Xu et al., "MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving", MiniMax, 2026, `docs/MFlashKV-MiniMax.pdf` in the repo. Used for the design, the figures and every number unless another note says otherwise.
[^repo]: [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV), MIT license. Used for the I/O engine, hardware requirements and release scope.
[^janus]: [He et al., "Efficient Agentic LLM Serving over SSD-based Sparse KV Storage"](https://arxiv.org/abs/2609.36938), the Janus paper, as cited and reimplemented in the MFlashKV paper.
[^msa2]: [Lai et al., "MiniMax Sparse Attention 2"](https://arxiv.org/abs/2612.07395), which the MFlashKV paper points to for model-level ablations and training details.
[^lmcache]: [LMCache docs, Local storage](https://docs.lmcache.ai/kv_cache/local_storage.html): disk offload is opt-in, and prefetch moves KV from disk into CPU memory.
[^hicache]: [SGLang HiCache: fast hierarchical KV caching with your favorite storage backends](https://lmsys.org/blog/2025-09-10-sglang-hicache/), LMSYS blog, cited by the MFlashKV paper as a baseline.
[^hisparse]: [Xie et al., "HiSparse: Scaling sparse-attention decoding with hierarchical KV cache management"](https://arxiv.org/abs/2608.07009). The abstract says HiSparse is merged into upstream SGLang.
[^spdk]: [SPDK, Getting Started](https://spdk.io/doc/getting_started.html): NVMe devices must be unbound from the native kernel drivers before an SPDK application runs, and `scripts/setup.sh` automates it.
