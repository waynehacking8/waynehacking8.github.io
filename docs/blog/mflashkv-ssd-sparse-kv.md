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

    **架構參考**：「轩辕的编程宇宙」頻道的動畫講解（中文，22 分鐘）。

    **來源**：MFlashKV 論文與 repo｜Janus 論文｜SGLang HiCache｜HiSparse｜LMCache 文件｜SPDK 文件

??? info "閱讀說明"

    1. 英文段落在上，`中譯` 框在下，標題下方的斜體是中文標題。
    2. 章節順序照這部影片走：從 KV 有多大開始，一路講到 GPU 怎麼直接讀硬碟，每一節處理上一節留下的問題。這是我看過講得最清楚的版本。文字、圖和例子由我自己寫，沒有翻譯字幕。
    3. 每節正文只留一兩個關鍵數字，其他數字放在節末的「本節數字」表。每個數字都回論文原文對過。影片和論文說法不同的地方，以論文為準。例如影片說 MFlashKV 贏過主記憶體方案是因為省掉 CPU，論文的對照組其實也沒有 CPU 經手，差別在容量（第十節）。
    4. 名詞第一次出現時就地解釋，完整的名詞表在文末。
    5. 標「Source: MFlashKV paper」的圖是論文原圖，只裁掉原本的圖說。標「Wayne」的圖是我畫的，原始檔在 repo 的 `tools/figs/`。
    6. 我自己讀論文時的兩個疑問和作業系統類比，收在最後一節。

## The whole chain at a glance
*一頁看懂：一串問題，一串解法*

MFlashKV is easiest to follow as a chain. Each fix leaves a new problem, and the next piece of the design answers it.

| Problem | Fix |
|---|---|
| Agent sessions keep tens of terabytes of KV. GPU memory and host memory cannot hold it. | Put the full history on a remote SSD pool. Sparse attention reads only a few blocks per step. |
| An SSD read takes tens of microseconds, and a layer needs hundreds of them. | Fetch early, so the read overlaps compute. |
| A layer knows what it needs only when it starts. Guessing from an earlier layer misses blocks. | Train the model to pick each layer's blocks two layers early, and use that pick as final. |
| The picker scans the whole history, and its index fills GPU memory. | Merge four index keys into one with learned weights, and store them in FP4. |
| An SSD reads whole 4 KiB pages. | Shape the KV so 16 tokens fill exactly one page. |
| Every read still costs time. | Keep one LRU cache per GPU, warmed with the blocks prefill already picked. |
| A CPU that issues a flood of tiny reads becomes the bottleneck. | The GPU writes NVMe commands to the remote SSD over RDMA. Neither CPU touches a read. |

!!! note "中譯"

    MFlashKV 最好懂的方式是當成一條鏈：每個解法都會留下新問題，下一個設計零件就是在回答它。

    | 問題 | 解法 |
    |---|---|
    | agent 的 session 加起來有幾十 TB 的 KV，顯卡記憶體和主記憶體都放不下 | 完整歷史放到遠端 SSD 池；稀疏注意力每一步只讀少數幾塊 |
    | 讀一次 SSD 要幾十微秒，一層要讀上百次 | 提前去讀，讓讀取和計算重疊 |
    | 一層要開始算才知道要哪些塊；用前一層去猜會漏 | 訓練模型提前兩層就選好，選的直接當最終答案 |
    | 挑選要掃整段歷史，索引還佔滿顯卡記憶體 | 用可學習的權重把四個索引 key 合成一個，再存成 FP4 |
    | SSD 一次讀一整頁 4 KiB | 調整 KV 的形狀，讓 16 個 token 剛好填滿一頁 |
    | 每次讀取還是要時間 | 每張 GPU 一個 LRU 快取，用 prefill 已經選過的區塊預熱 |
    | CPU 發大量的小讀取，自己變成瓶頸 | GPU 透過 RDMA 直接把 NVMe 命令寫到遠端 SSD，兩邊 CPU 都不經手 |

## 1 · How much KV agent sessions keep
*一、agent session 要留多少 KV*

Every token stores a key and a value at every layer. This store is the KV cache, and it grows with the conversation. Sparse attention keeps each step cheap. A small indexer in each layer scores the whole history and picks a few top blocks, and attention reads only those blocks.

A coding agent reasons, calls a tool, appends the output and repeats. After a few dozen rounds, one session holds hundreds of thousands of tokens. In MiniMax's DeepSWE traces, a median session's KV is 5.48 GB. A session that waits for a tool must keep its KV. If it drops the KV, the next turn recomputes the whole history.

One serving unit of two machines keeps thousands of these sessions at once, which needs 9.4 to 21.9 TB of KV. That is several times the unit's host memory (host DRAM), and GPU memory (HBM) is far smaller.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/cost-capacity.png" width="1329" height="523" alt="Per-token speed against KV storage capacity: all-HBM at about 100 GB, HiSparse and ECHO in host DRAM at about 4 TB, Janus on local SSDs at about 10 TB, MFlashKV on a disaggregated SSD pool at PB scale, with cost per GB for each tier" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> Each design sits at a different point of capacity and cost. MFlashKV aims for PB-scale KV at close to HBM speed.<br>每種做法落在不同的容量和成本；MFlashKV 的目標是 PB 級容量、接近 HBM 的速度。<span class="pb-cap-src">Source: MFlashKV paper, Figure 1.</span></figcaption>
</figure>

!!! note "中譯"

    每個 token 在每一層都要存一份 key 和 value，這就是 KV 快取，它跟著對話長大。稀疏注意力讓每一步都便宜：每一層有個小 indexer 替整段歷史評分，挑出分數最高的幾塊，attention 只讀這幾塊。

    寫程式的 agent 會推理、呼叫工具、把輸出接回去，然後重複。幾十輪下來，一個 session 有幾十萬個 token。MiniMax 的 DeepSWE 紀錄裡，一個 session 的 KV 中位數是 5.48 GB。等工具回傳的 session 必須留著 KV，丟掉的話，下一輪要把整段歷史重算一次。

    兩台機器組成的服務單元同時掛著上千個這樣的 session，需要 9.4 到 21.9 TB 的 KV。這是這組機器主記憶體（host DRAM）的好幾倍，顯卡記憶體（HBM）更是小得多。

**Numbers in this section** · 本節數字

| Number | What it measures<br>代表什麼 |
|---|---|
| 5.48 GB | Median KV of one DeepSWE session<br>一個 DeepSWE session 的 KV 中位數 |
| 1,700 to 4,000 | Sessions a two-node serving unit hosts at once (Little's law estimate)<br>兩台機器的服務單元同時掛著的 session 數（Little's law 估算） |
| 9.4 to 21.9 TB | KV those sessions need<br>這些 session 需要的 KV |
| 2.4 to 5.5× | That KV against the unit's 4 TB of host DRAM<br>這些 KV 是 4 TB 主記憶體的幾倍 |
| about 100 GB | HBM on one GPU, mostly taken by weights<br>一張 GPU 的 HBM，大半放權重 |
| 3T class | Parameter count of MiniMax-M4<br>MiniMax-M4 的參數規模 |

## 2 · Storage tiers: capacity, price and read latency
*二、儲存層級：容量、價格和讀取延遲*

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_tiers.png" width="1920" height="1200" class="pb-diagram" alt="Three storage tiers against 9.4 to 21.9 TB of KV: GPU HBM about 100 GB per GPU at 220 dollars per GB does not fit; host DRAM 4 TB per unit at 10 to 34 dollars per GB is 2.4 to 5.5 times too small; an SSD pool at PB scale and 1.25 dollars per GB fits, but each read takes 32 to 66 microseconds" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> Only the SSD pool fits, and it is the cheapest tier. Its cost is read latency.<br>只有 SSD 池放得下，而且最便宜；代價是讀取延遲。<span class="pb-cap-src">Drawn by Wayne, from the MFlashKV paper, Section 1 and Table 1.</span></figcaption>
</figure>

The SSD is the only tier that fits, and per gigabyte it costs about 176 times less than HBM. A storage node holds a row of drives, and several nodes form a pool that reaches petabytes.

The cost is latency. One 4 KiB read from a remote SSD takes 65.6 µs at the median. Each decode step generates one token, and a layer in that step needs hundreds of blocks. M4 has dozens of layers. If every read waits for the one before it, every layer stalls.

Sparse attention makes the SSD possible. M4 groups 16 consecutive tokens into one block, and each query token picks its top 128 blocks. One request's picks for one layer and step land on about 300 distinct blocks. The rest of a history of hundreds of thousands of tokens can remain on the SSD until a layer picks it.[^paper]

!!! note "中譯"

    放得下的只有 SSD，而且每 GB 比 HBM 便宜大約 176 倍。一台儲存節點可以插一排硬碟，好幾台組成一個池，容量可以到 PB 級。

    代價是延遲。從遠端 SSD 讀一塊 4 KiB 的中位數是 65.6 µs。每個 decode 步生成一個 token，這一步裡的一層要讀上百塊，M4 又有幾十層。如果每次讀取都要等上一次讀完，每一層都會卡住。

    讓 SSD 可行的是稀疏注意力。M4 以 16 個連續 token 為一塊，每個 query token 挑分數最高的 128 塊。一個 request 在一層一步的選擇只落在大約 300 個不同的區塊上。幾十萬個 token 的歷史裡，其他部分都可以先放在 SSD 上，等哪一層挑中再讀。

**Numbers in this section** · 本節數字

| Number | What it measures<br>代表什麼 |
|---|---|
| $220, $10 to 34, $1.25 | Price per GB of HBM, host DRAM and SSD<br>HBM、主記憶體、SSD 每 GB 的價格 |
| 32.3 µs | Median 4 KiB read from a local SSD<br>本機 SSD 讀一塊 4 KiB 的中位數 |
| 65.6 µs | Median 4 KiB read from a remote SSD<br>遠端 SSD 讀一塊 4 KiB 的中位數 |
| 802.1 µs | 16 remote reads completed one after another, about one decode layer<br>16 次遠端讀取一個接一個完成，大約是 decode 一層的時間 |
| 16 tokens, 128 blocks | Block size, and blocks each query token picks<br>每塊的 token 數，以及每個 query token 挑的塊數 |
| 294 to 311 | Distinct blocks one request picks per layer and step<br>一個 request 每層每步實際挑中的不同區塊數 |

## 3 · Prefetching needs the read set early
*三、預取要先知道讀什麼*

The usual way to hide a slow read is to start it early. While the GPU computes earlier layers, the SSD reads what a later layer needs. Neither side waits for the other.

That plan works only if the system knows what to fetch before the layer runs. Sparse attention does not give that. Layer 20's blocks come from layer 20's indexer, and that indexer needs layer 20's input. The system learns what to read at the moment it needs the data.

Janus, the closest earlier system, guesses.[^janus] It feeds layer 19's hidden state, the vector passed between layers, into layer 20's indexer. It prefetches the guessed blocks. When layer 20 runs, the indexer runs again on the true input. Any block the guess missed needs a corrective read right then.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/janus.png" width="1329" height="579" alt="Janus with a fixed model: layer l minus 1 applies layer l's indexer to its own hidden state to predict and prefetch blocks from local SSD, then layer l recomputes its exact top-k and issues fix-up reads for missed blocks" loading="lazy" decoding="async">
  <figcaption><strong>Figure 3.</strong> Janus prefetches from a prediction one layer early, then fixes the blocks it missed.<br>Janus 提前一層用預測先讀，再補讀猜漏的區塊。<span class="pb-cap-src">Source: MFlashKV paper, Figure 2.</span></figcaption>
</figure>

MiniMax tried this on M4 and found three problems.[^paper]

1. **The guess misses blocks.** Every missed block becomes a corrective read just before attention.
2. **The indexer runs twice.** Even after a perfect guess, attention waits for the second, exact pass.
3. **One layer of lead is too short for a remote read.** A guess from further back gives more time but worse picks. With picks from two layers back and no retraining, RULER-32K multi-key accuracy drops from 81.8% to 70.2%.

So the system is stuck. A pick early enough to hide a remote read is inaccurate, and an accurate pick comes too late.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_timings.png" width="2400" height="1280" class="pb-diagram" alt="Three schematic timelines for one offloaded layer: select then read leaves the GPU waiting; Janus guesses before layer l minus 1, prefetches, then waits on fix reads; MFlashKV selects beside layer l minus 2's MoE and hides the read behind layer l minus 1" loading="lazy" decoding="async">
  <figcaption><strong>Figure 4.</strong> Where the wait goes in each design. Block widths are schematic.<br>三種做法各自在哪裡等待；方塊寬度只是示意。<span class="pb-cap-src">Drawn by Wayne, after Figures 2 and 8 of the MFlashKV paper.</span></figcaption>
</figure>

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/training-free.png" width="1329" height="512" alt="Training-free lookahead on MiniMax-M4: a CDF of omitted selections per layer for the 1-A, 2-M and 2-A sources, and RULER-32K multi-key accuracy dropping when attention uses early selections without correction" loading="lazy" decoding="async">
  <figcaption><strong>Figure 5.</strong> Without retraining, an earlier hidden state misses blocks, and using its picks directly costs accuracy.<br>不重新訓練的話，用更早的狀態會挑漏，直接用它的結果準確度會掉。<span class="pb-cap-src">Source: MFlashKV paper, Figure 5.</span></figcaption>
</figure>

!!! note "中譯"

    要藏住慢的讀取，一般做法是提早開始：GPU 在算前面幾層的時候，SSD 同時把後面某一層要用的區塊讀進來，兩邊都不用等。

    這個做法要先知道讀什麼，稀疏注意力偏偏給不了。第 20 層要哪些塊，由第 20 層的 indexer 決定，而它需要第 20 層的輸入。系統知道要讀什麼的時候，也就是要用資料的時候。

    最接近的前作 Janus 選擇用猜的。它把第 19 層的隱藏狀態（層與層之間傳遞的向量）餵給第 20 層的 indexer，照猜出來的結果先讀。第 20 層真的開始時，再用真正的輸入把 indexer 跑一次，猜漏的區塊當場補讀。

    MiniMax 在 M4 上試了，遇到三個問題：

    1. **會猜漏。** 每漏一塊，就是 attention 之前的一次補讀。
    2. **indexer 要跑兩次。** 就算全猜對，attention 還是得等第二次精確的挑選跑完。
    3. **提前一層，不夠藏住遠端讀取。** 往更前面猜，時間多了，猜得卻更差。不重新訓練、直接用前兩層的資料挑，RULER-32K 多鍵檢索的準確率從 81.8% 掉到 70.2%。

    於是卡住了：提前到足以藏住遠端讀取，就不準；要準，就來不及。

**Numbers in this section** · 本節數字

| Number | What it measures<br>代表什麼 |
|---|---|
| 12.4% | True picks a one-layer-back guess omits in the median layer<br>用前一層猜時，中位數那一層漏掉的比例 |
| 47% to 54% | Picks the early guesses omit in the worst layers<br>最差的幾層，提早猜漏掉的比例 |
| 81.8% → 70.2% | RULER-32K multi-key accuracy with untrained two-layer-back picks<br>不重新訓練、用前兩層挑時的 RULER-32K 多鍵準確率 |

## 4 · Two-layer lookahead: the model picks early
*四、提前兩層：讓模型自己提早選*

Janus guesses because the serving system treats the model as a black box. Somebody else trained it, and layer 20 picks from layer 20's input. MiniMax trains its own model, so it changed that rule.

The hidden state two layers back is already close to a layer's input. The paper measured a cosine similarity of 0.85 to above 0.90 after the target layer's normalization. So in M4, layer ℓ's indexer reads layer ℓ−2's hidden state from just before its MoE block, and its pick is final. There is no second pass and nothing to fix.

The 11.6-point drop in the previous section came from a model that had never seen this input. MiniMax continued training an intermediate M4 checkpoint on it. A training-only KL term keeps the early pick close to what attention wants.[^paper][^msa2] The model always learned which blocks to pick, so it learns to pick well from this earlier input too.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/lookahead.png" width="1329" height="626" alt="Two-layer lookahead: layer l's index branch takes layer l-2's detached pre-MoE residual through a stop gradient, normalization and projection, scores blocks over FP4 pooled keys in HBM, and passes top-k IDs to sparse attention in the main branch; a KL term is used only in training" loading="lazy" decoding="async">
  <figcaption><strong>Figure 6.</strong> Layer ℓ's index branch reads layer ℓ−2's hidden state through a stop gradient. Its top-k goes straight to attention.<br>第 ℓ 層的索引分支透過 stop gradient 讀第 ℓ−2 層的隱藏狀態，選出的 Top-k 直接交給 attention。<span class="pb-cap-src">Source: MFlashKV paper, Figure 7.</span></figcaption>
</figure>

The lookahead gives each read about a layer and a half. Each layer has an attention part and an MoE (mixture of experts) part. When layer ℓ−2 finishes attention, layer ℓ's indexer starts on a side stream, next to ℓ−2's MoE block. With experts spread over many GPUs, that block spends much of its time in all-to-all communication, so compute units are mostly idle. The reads start as soon as the pick is done and overlap all of layer ℓ−1. The pick uses the MoE block's time, and the fetch uses a full layer.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/schedule.png" width="1329" height="331" alt="Schedule of an offloaded layer: indexer l runs on layer l-2's pre-MoE state beside the MoE block, the KV fetch issues after it and finishes just before layer l's attention, covering layer l-1" loading="lazy" decoding="async">
  <figcaption><strong>Figure 7.</strong> The indexer for layer ℓ runs beside layer ℓ−2's MoE, and the fetch spans layer ℓ−1.<br>第 ℓ 層的 indexer 跟第 ℓ−2 層的 MoE 並行，讀取橫跨整個第 ℓ−1 層。<span class="pb-cap-src">Source: MFlashKV paper, Figure 8.</span></figcaption>
</figure>

!!! note "中譯"

    Janus 只能猜，是因為服務系統把模型當黑盒子：模型是別人訓練的，第 20 層就是用第 20 層的輸入來挑。MiniMax 的模型是自己訓練的，所以乾脆改掉這條規則。

    往前兩層的隱藏狀態已經很接近該層的輸入：經過目標層的正規化之後，論文量到的餘弦相似度在 0.85 到 0.90 以上。所以在 M4 裡，第 ℓ 層的 indexer 直接讀第 ℓ−2 層進 MoE 之前的隱藏狀態，挑出來的就是最終答案。不跑第二次，也沒有東西要補。

    上一節掉了 11.6 個百分點，是因為模型從沒看過這種輸入。MiniMax 拿 M4 的中間 checkpoint 用這個輸入續訓，訓練時另外加一個 KL 項，讓提早的選擇貼近 attention 真正需要的區塊。要挑哪些塊本來就是模型學出來的，所以它也能學會從更早的輸入挑好。

    這樣每次讀取大約多出一層半的時間。每一層分成 attention 和 MoE（混合專家）兩段。第 ℓ−2 層算完 attention，第 ℓ 層的 indexer 就在旁邊的 stream 開始挑，和第 ℓ−2 層的 MoE 同時跑。專家分散在多張 GPU 上時，MoE 有很多時間花在 all-to-all 通訊，計算單元大多閒著。挑完馬上發出讀取，讀取和整個第 ℓ−1 層重疊。挑選用掉 MoE 那段時間，讀取用掉一整層。

## 5 · A fast, small index
*五、又快又小的索引*

The pick must now finish inside layer ℓ−2's MoE block. Sparse attention made attention cheap, but the indexer still scores every position in the history. Its cost grows with context while the MoE time stays fixed. At a 1M-token history and batch 64, the indexer takes more than half of a layer's decode time. Its index keys also become the largest part of each request's KV in HBM.[^paper]

The fix is a smaller index. Merge every four adjacent index keys into one, and the indexer scores a quarter as many positions. A plain average fails. Each token gets the same weight, so a key token next to three filler tokens keeps only a quarter of its weight.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_softmax_pool.png" width="1920" height="1280" class="pb-diagram" alt="Merging four index keys for the tokens my, cat, is and Miso: an average gives each key weight 0.25, so Miso keeps 25 percent; Softmax Pool scores each key with a learned probe and gives Miso weight 0.84; the weights are illustrative" loading="lazy" decoding="async">
  <figcaption><strong>Figure 8.</strong> An average dilutes the one key that matters. Softmax Pool keeps its weight. The weights are illustrative.<br>平均會稀釋真正重要的那個 key，Softmax Pool 保住它的份量；圖中權重是示意。<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

Softmax Pool weights the four keys before it merges them. Each layer has a learned probe vector. The probe takes a dot product with each key, and a softmax turns the scores into weights. The merged key is the weighted sum. This is a small attention over four keys, so the key that matters keeps its weight.

MFlashKV stores the merged keys in FP4. Together, the two steps make one block's index 14.2 times smaller. The scan fits in the MoE time, and the whole index stays in HBM, so a pick never reads the SSD.[^paper]

!!! note "中譯"

    現在挑選必須在第 ℓ−2 層的 MoE 那段時間內做完。稀疏注意力讓 attention 變便宜，但 indexer 還是要替歷史裡的每個位置評分。它的成本隨 context 變長，MoE 的時間卻是固定的。歷史到 100 萬 token、batch 64 時，indexer 佔掉一層 decode 時間的一半以上。它的索引 key 也變成每個 request 留在 HBM 的 KV 裡最大的一部分。

    解法是縮小索引。每四個相鄰的索引 key 合成一個，indexer 要評分的位置就只剩四分之一。直接平均行不通：每個 token 的份量一樣，一個關鍵 token 夾在三個虛詞旁邊，只剩四分之一的份量。

    Softmax Pool 先加權再合併。每一層有一個可學習的探針向量，分別和四個 key 做內積，再經過 softmax 變成權重，合併後的 key 就是加權和。這是只在四個 key 之間做的小型 attention，重要的 key 保住它的份量。

    合併後的 key 存成 FP4。兩步加起來，一個區塊的索引小了 14.2 倍。掃描塞得進 MoE 那段時間，整份索引也能常駐 HBM，挑選時完全不用讀 SSD。

**Numbers in this section** · 本節數字

| Number | What it measures<br>代表什麼 |
|---|---|
| 56% | Indexer share of a layer's decode time at a 1M-token history, batch 64<br>歷史 100 萬 token、batch 64 時，indexer 佔一層 decode 時間的比例 |
| 53% to 95% | Index keys' share of each request's HBM KV once main KV moves to SSD<br>主要 KV 搬去 SSD 後，索引 key 佔每個 request HBM KV 的比例 |
| 81.8% → 28.2% | RULER-32K multi-key accuracy with a plain average<br>直接平均時的 RULER-32K 多鍵準確率 |
| 4,096 B → 288 B | One block's index, FP16 before and pooled FP4 after (14.2×)<br>一個區塊的索引：FP16 原本大小，和合併後的 FP4（小 14.2 倍） |

## 6 · One block, one SSD page
*六、一個區塊剛好一頁*

An NVMe SSD reads in 4 KiB pages. A request for one byte still reads the whole page, and a 2 KiB read takes about as long as a 4 KiB read. M4 picks 16-token blocks. The best case is a block that fills exactly one page: 4,096 / 16 = 256 bytes per token per layer.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_page_fit.png" width="1920" height="1240" class="pb-diagram" alt="One token's stored vector has 256 dimensions in FP8, 256 bytes: the first 64 dimensions carry rotary position, the key uses all 256 and the value uses the last 192; 16 tokens of 256 bytes make 4,096 bytes, one 4 KiB SSD page and one read" loading="lazy" decoding="async">
  <figcaption><strong>Figure 9.</strong> One shared 256-byte vector per token, and 16 tokens per 4 KiB page.<br>每個 token 一份 256 位元組的共用向量，16 個 token 一頁 4 KiB。<span class="pb-cap-src">Drawn by Wayne, from the MFlashKV paper, Section 5.4.</span></figcaption>
</figure>

MiniMax shaped the model to hit 256 bytes. All 128 query heads share one stored vector per token, and the key and the value share it too. The vector has 256 dimensions. The key uses all 256, with rotary position on the first 64. The value uses the last 192, so there is no separate value copy. At FP8, one token is 256 bytes, and 16 tokens make 4 KiB.[^paper]

The model's selection unit, the HBM cache slot and the SSD page now have the same size. One missed block is one aligned read with no wasted bytes.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/block-layout.png" width="1329" height="526" alt="One 16-token block on the read path: the index branch pools 16 FP16 index keys into 4 FP4 keys with Softmax Pool and stays in HBM; the main branch stores 16 tokens of 256-dimensional FP8 shared KV, 4 KiB, on SSD, read once per miss into one HBM slot" loading="lazy" decoding="async">
  <figcaption><strong>Figure 10.</strong> The paper's view of one block: a small pooled index in HBM, and 4 KiB of KV on SSD.<br>論文裡的一個區塊：HBM 裡一份精簡的索引，SSD 上 4 KiB 的 KV。<span class="pb-cap-src">Source: MFlashKV paper, Figure 9.</span></figcaption>
</figure>

!!! note "中譯"

    NVMe SSD 以 4 KiB 的頁為單位讀取，只要一個位元組也會讀整頁，而且讀 2 KiB 和讀 4 KiB 的時間差不多。M4 以 16 個 token 為一塊來挑，最理想的是一塊剛好填滿一頁：4,096 / 16 = 每個 token 每一層 256 位元組。

    MiniMax 為了湊出 256 位元組改了模型。128 個 query head 共用每個 token 的同一份向量，key 和 value 也共用。這份向量有 256 維：key 用全部 256 維，前 64 維加上旋轉位置編碼；value 用後面 192 維，不另存一份。用 FP8 存，一個 token 剛好 256 位元組，16 個 token 就是 4 KiB。

    於是模型挑選的單位、HBM 快取的格子、SSD 的頁，三者一樣大。沒命中一塊，就是一次對齊的讀取，一個位元組都不浪費。

## 7 · One cache pool, warmed from prefill
*七、一個快取池，用 prefill 預熱*

Picks repeat heavily. The next step picks about two-thirds of the current blocks again, so the working set is small and changes slowly. Each decode GPU gives all its spare HBM to one exact LRU pool, which evicts the least recently used block first. Every layer and every request share the pool. Against per-layer or per-request slices of the same size, the shared pool keeps the worst layers' hit rates highest. Those worst layers decide whether a batch of misses fits in the fetch window.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/pool-scopes.png" width="1329" height="670" alt="Per-layer hit rate for four exact-LRU pooling scopes and an infinite cache: the global pool tracks the infinite cache most closely, and lifts the worst layers the most" loading="lazy" decoding="async">
  <figcaption><strong>Figure 11.</strong> Per-layer hit rate under four pool scopes. One global pool lifts the worst layers most.<br>四種快取切法下每一層的命中率；一個全域池最能拉高最差的那幾層。<span class="pb-cap-src">Source: MFlashKV paper, Figure 10.</span></figcaption>
</figure>

Prefill is the pass that reads the whole prompt before decoding starts. A request fresh from prefill has a cold cache, but prefill already ran every layer's indexer. MFlashKV records the blocks that the last prompt tokens picked and loads them before the first decode step. This raises the per-request hit rate from 81.6% to 90.5%.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/warm-up.png" width="1329" height="509" alt="Cache warm-up: hit rate over the first 20 decode steps for no warm-up, random, recent and top-k union preloads, and step-1 hit rate against preload volume, where prefill's own top-k selections reach the highest step-1 hit rate for the least data" loading="lazy" decoding="async">
  <figcaption><strong>Figure 12.</strong> A cache seeded with prefill's own picks beats random or recent blocks by a wide margin.<br>用 prefill 自己選過的區塊預熱，比隨機或最近的區塊好得多。<span class="pb-cap-src">Source: MFlashKV paper, Figure 11.</span></figcaption>
</figure>

!!! note "中譯"

    選擇的重複度很高：下一步會重選目前大約三分之二的區塊，所以工作集小、變化慢。每張 decode GPU 把剩下的 HBM 全部當成一個精確 LRU 池（最久沒用的區塊先淘汰），所有層、所有 request 共用。和同樣大小的「每層切一塊」「每個 request 切一塊」相比，共用池最能拉高最差那幾層的命中率。一批沒命中的讀取塞不塞得進讀取時間窗，就看這幾層。

    prefill 是開始生成之前，把整段提示詞讀過一遍的階段。剛從 prefill 進來的 request 快取是冷的，但 prefill 已經跑過每一層的 indexer。MFlashKV 記下最後一段提示詞 token 挑過哪些區塊，在第一個 decode 步之前先載入。這讓每個 request 的命中率從 81.6% 升到 90.5%。

**Numbers in this section** · 本節數字

| Number | What it measures<br>代表什麼 |
|---|---|
| about two-thirds | Blocks the next step picks again<br>下一步重選的區塊比例 |
| 512 | Prompt tokens whose picks seed the cache<br>拿來預熱的提示詞 token 數 |
| 81.6% → 90.5% | Per-request hit rate without and with warm-up<br>預熱前後每個 request 的命中率 |
| 25% | Fewer decode-time SSD reads after warm-up<br>預熱後 decode 期間少掉的 SSD 讀取 |

## 8 · Why the CPU becomes the bottleneck
*八、CPU 為什麼變成瓶頸*

The last bottleneck is the CPU. A host reads an NVMe SSD in four steps:

1. It writes a command into a submission queue (SQ): which blocks to read and where in memory to put them.
2. It writes the SSD controller's doorbell register to signal new work.
3. The controller fetches the command and writes the data into memory by DMA (direct memory access), with no CPU copy.
4. The controller writes a completion entry into a completion queue (CQ) and raises an interrupt.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_nvme_paths.png" width="1920" height="1720" class="pb-diagram" alt="Two paths for one 4 KiB read. Usual path: the storage CPU writes the command and rings the doorbell, the SSD writes the page by DMA and the CPU takes the interrupt, then the CPU forwards the data to GPU HBM. MFlashKV: the GPU writes the command and rings the doorbell over RDMA, the SSD fetches the command and reads the page into a staging slot, and RDMA copies it into HBM; both CPUs only initialize the queues" loading="lazy" decoding="async">
  <figcaption><strong>Figure 13.</strong> On the usual path a CPU handles every read. In MFlashKV the GPU drives the remote queue.<br>一般做法每次讀取都經過 CPU；MFlashKV 由 GPU 直接操作遠端佇列。<span class="pb-cap-src">Drawn by Wayne, from the MFlashKV paper, Sections 3 and 7.</span></figcaption>
</figure>

DMA removes the CPU from the data copy. The CPU still writes every command, rings every doorbell, takes every interrupt and checks every completion. For one large file, that work is small. Sparse attention needs a flood of scattered 4 KiB reads in every decode step.

The paper drove eight local SSDs with fio. The read rate stops at 20.6M IOPS, and more jobs only raise CPU use, from 27.8 to 42.4 cores. A remote SSD adds a CPU relay on the storage node. That CPU also buffers the data in host memory and forwards it to the GPU.[^paper]

!!! note "中譯"

    最後一個瓶頸是 CPU。主機讀 NVMe SSD 分四步：

    1. 把命令寫進提交佇列（SQ）：讀哪幾塊、放到記憶體哪裡。
    2. 寫一下 SSD 控制器的門鈴暫存器，通知有新工作。
    3. 控制器取出命令，用 DMA（直接記憶體存取）把資料寫進記憶體，不用 CPU 複製。
    4. 控制器在完成佇列（CQ）寫一筆完成紀錄，發出中斷。

    有 DMA，資料就不用 CPU 搬。但每一道命令、每一次按門鈴、每一個中斷、每一筆完成紀錄，還是 CPU 在處理。讀一個大檔案時這點工作不多；稀疏注意力卻是每個 decode 步大量散落的 4 KiB 小讀取。

    論文用 fio 驅動八顆本機 SSD：讀取速率停在 2,060 萬 IOPS，再加 job 只會讓 CPU 用量從 27.8 核升到 42.4 核。遠端 SSD 還要多一層儲存節點上的 CPU 轉送，那顆 CPU 也要先把資料放進主記憶體，再轉給 GPU。

**Numbers in this section** · 本節數字

| Number | What it measures<br>代表什麼 |
|---|---|
| 205.9 MB | SSD reads per GPU in one decode step, at the largest batch the paper ran (about 50,000 pages)<br>論文跑過最大的 batch 下，每張 GPU 每個 decode 步的 SSD 讀取量（大約五萬頁） |
| 20.6M IOPS | Where CPU-driven 4 KiB reads on eight SSDs stop<br>CPU 驅動八顆 SSD 讀 4 KiB 的上限 |
| 27.8 → 42.4 cores | CPU use when the fio jobs double, with no gain<br>fio job 加倍時的 CPU 用量，吞吐沒有增加 |

## 9 · The GPU issues reads over RDMA
*九、GPU 透過 RDMA 自己發讀取*

MFlashKV removes the CPU from each read. A kernel module on the storage node takes control of the NVMe controller. It exposes the queues, the doorbells and one 4 KiB staging slot per queue entry as RDMA memory. RDMA lets one machine read and write another machine's memory through the network card, without that machine's CPU.

The GPU then builds 64-byte NVMe commands. It writes them into the remote submission queue and rings the doorbell over RDMA. The SSD writes pages into the staging slots, and RDMA copies them into HBM. After setup, neither CPU touches a read.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/io-path.png" width="1329" height="682" alt="Sequence diagram of one read: the issue kernel writes SQEs and rings the SQ-tail doorbell over RDMA, the SSD fetches commands and writes 4 KiB pages and CQEs on its own, then the finish kernel reads CQEs and pages back into HBM and rings the CQ-head doorbell" loading="lazy" decoding="async">
  <figcaption><strong>Figure 14.</strong> The issue kernel posts commands and returns. The SSD works alone. The finish kernel collects completions and data before attention.<br>issue kernel 寫完命令就返回，SSD 自己做，finish kernel 在 attention 之前收回完成紀錄和資料。<span class="pb-cap-src">Source: MFlashKV paper, Figure 12.</span></figcaption>
</figure>

The GPU side has its own problem: a kernel has no interrupt to sleep on. In earlier GPU-driven storage such as BaM, each thread submits a read and then polls the completion queue. The thread holds compute for the whole read. MFlashKV splits a read into two kernels instead:

1. The issue kernel writes the commands, rings the doorbell and returns. The GPU continues with layer ℓ−1.
2. Just before layer ℓ's attention, the finish kernel checks the completion queue and moves the pages into their reserved HBM slots.

Between the two kernels, the SSD reads and the GPU computes. The commands also leave in batches. Sixteen remote reads completed one by one take 802.1 µs. Sixty-four reads submitted as one batch take 137.0 µs. The miss list and the request count live in GPU memory, so the whole sequence fits in a CUDA graph.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/architecture.png" width="1329" height="379" alt="MFlashKV architecture: the indexer on the serving GPU picks top-k KV block IDs from layer l-2's state, the cache planner looks them up in an HBM LRU, and the GPU-driven I/O engine reads the misses from NVMe SSDs on a remote storage pool" loading="lazy" decoding="async">
  <figcaption><strong>Figure 15.</strong> All the pieces together: pick early, check the HBM cache, and read the misses from the remote SSD pool.<br>所有零件合起來：提早選好、查 HBM 快取、沒命中的直接從遠端 SSD 池讀。<span class="pb-cap-src">Source: MFlashKV paper, Figure 6.</span></figcaption>
</figure>

!!! note "中譯"

    MFlashKV 把 CPU 從每次讀取裡拿掉。儲存節點上的核心模組接管 NVMe 控制器，把佇列、門鈴和每個佇列項目一格 4 KiB 的暫存槽開放成 RDMA 記憶體。RDMA 讓一台機器透過網路卡直接讀寫另一台機器的記憶體，不經過對方的 CPU。

    GPU 自己組 64 位元組的 NVMe 命令，用 RDMA 寫進遠端的提交佇列，再按門鈴。SSD 把資料寫進暫存槽，RDMA 再把資料搬進 HBM。初始化之後，兩邊 CPU 都不碰任何一次讀取。

    GPU 這邊也有自己的問題：kernel 沒有中斷可以等。BaM 這類較早的 GPU 發起儲存存取，每個執行緒送出讀取後就一直輪詢完成佇列，整段讀取期間都佔著計算資源。所以 MFlashKV 把一次讀取拆成兩個 kernel：

    1. issue kernel 寫完命令、按完門鈴就返回，GPU 繼續算第 ℓ−1 層。
    2. 到第 ℓ 層 attention 之前，finish kernel 再去查完成佇列，把資料搬進事先留好的 HBM 格子。

    兩個 kernel 之間，SSD 在讀，GPU 在算。命令也是成批送出：16 次遠端讀取一個接一個完成要 802.1 µs，64 次一起送出只要 137.0 µs。缺漏清單和請求數量都放在 GPU 記憶體裡，整段流程可以錄進 CUDA graph。

## 10 · Results
*十、效果*

MiniMax replayed 429 real DeepSWE coding-agent sessions on M4.[^paper]

1. **While the KV fits in HBM, offloading costs almost nothing.** At 768 sessions, MFlashKV reaches 99.3% of all-HBM throughput.
2. **Past that point, MFlashKV keeps scaling.** The all-HBM setup must recompute evicted histories and stops growing. MFlashKV keeps adding sessions and throughput.
3. **Against Janus on the same SSDs,** MFlashKV delivers 1.5 to 1.8 times the throughput at about half the median time per output token.
4. **Against HiSparse, which keeps the history in host DRAM,** peak end-to-end throughput is 25.3% higher. The SSD version wins on capacity. The paper also built a DRAM version of MFlashKV with the same lookahead and cache. GPU copy kernels read its host memory. At equal batch it runs about as fast as the SSD version. It fills each node's 1.4 TB store and stops there, while the SSD pool keeps admitting larger batches.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/end-to-end.png" width="1329" height="448" alt="End-to-end metrics at 768, 1,152, 1,536 and 1,920 concurrent sessions for HBM, MFlashKV on SSD, MFlashKV on DRAM, Janus and HiCache: batch size, throughput, TPOT percentiles, read stall and completion rate" loading="lazy" decoding="async">
  <figcaption><strong>Figure 16.</strong> End-to-end results as concurrency grows past what fits in HBM.<br>同時服務的 session 數超過 HBM 容量之後的端到端結果。<span class="pb-cap-src">Source: MFlashKV paper, Figure 13.</span></figcaption>
</figure>

!!! note "中譯"

    MiniMax 用 429 個真實的 DeepSWE 寫程式 agent session，在 M4 上重播測試。

    1. **KV 還放得下 HBM 時，offload 幾乎沒有成本。** 768 個 session 時，MFlashKV 的吞吐量是全放 HBM 的 99.3%。
    2. **超過之後，MFlashKV 還能繼續成長。** 全放 HBM 的做法要重算被踢掉的歷史，停在原地；MFlashKV 可以繼續加 session，吞吐量跟著往上。
    3. **和用同一批 SSD 的 Janus 比，** 吞吐量是它的 1.5 到 1.8 倍，每個輸出 token 的中位數時間大約砍半。
    4. **和把歷史放在主記憶體的 HiSparse 比，** 峰值端到端吞吐量高 25.3%，SSD 版贏在容量。論文另外做了一個 DRAM 版的 MFlashKV，保留同樣的前瞻和快取，用 GPU 的複製 kernel 讀主記憶體。同樣的 batch 下它和 SSD 版差不多快，但每台機器 1.4 TB 的空間塞滿就停了，SSD 池還能繼續收更大的 batch。

## 11 · Limits
*十一、限制*

1. **The numbers come from MiniMax,** measured on their cluster with their model. Janus was built for append prefill on local SSDs and reported high recall on its own models. The paper reimplements Janus for decode on M4 over a remote pool, a setting Janus was not designed for.[^janus]
2. **The repo contains only the I/O engine.**[^repo] The engine lets GPU (CUDA) and Ascend 950 kernels read and write 4 KiB blocks on NVMe SSDs, under the MIT license. The indexer, the lookahead model, the cache planner and the training recipe are not in the repo. It is not a plug-in for vLLM or SGLang.
3. **Most of the gain needs training.** Two-layer lookahead, Softmax Pool and the shared 256-dimension KV are all model changes. They do not work on someone else's checkpoint.
4. **Deployment is heavy.** The remote path needs Hopper-class or newer GPUs and RoCE network cards. The kernel module controls the SSDs while it runs. The repo's Ascend 950 backend reaches only SSDs on the same host.

!!! note "中譯"

    1. **數字是 MiniMax 自己量的**，在他們的叢集、用他們的模型。Janus 原本是為本機 SSD 上的 append prefill 設計，在它自己的模型上回報的召回率很高。論文在 M4 的 decode 和遠端 SSD 池上重新實作 Janus，這不是 Janus 原本的使用情境。
    2. **repo 只有 I/O 引擎。** 它讓 GPU（CUDA）和昇騰 950 的 kernel 讀寫 NVMe SSD 上的 4 KiB 區塊，MIT 授權。indexer、前瞻模型、快取規劃和訓練方法都不在 repo 裡，它也不是 vLLM 或 SGLang 裝上就能用的外掛。
    3. **大部分的效果要靠訓練。** 兩層前瞻、Softmax Pool、共用的 256 維 KV 都是模型上的改動，沒辦法套在別人的 checkpoint 上。
    4. **部署門檻高。** 遠端路徑要 Hopper 以上的 GPU 和 RoCE 網路卡，模組執行期間 SSD 整顆歸它管。repo 裡的昇騰 950 後端只能讀同一台主機上的 SSD。

## Model and storage co-design
*模型和儲存的協同設計*

None of these pieces is new on its own. The industry already had prefetching, caching, quantization, page-sized blocks and GPUs that drive NVMe. MFlashKV lets the storage shape the model. The pick is timed to the SSD's latency, and the KV is sized to the SSD's page. The paper's title calls this model and storage infrastructure co-design.

!!! note "中譯"

    單獨看，每一招都不新：預取、快取、量化、按頁對齊，甚至讓 GPU 直接驅動 NVMe，業界早就有了。MFlashKV 讓儲存反過來決定模型的樣子：挑選的時機照 SSD 的延遲設計，KV 的大小照 SSD 的頁設計。論文標題把這叫做模型和儲存基礎設施的協同設計。

## My questions from reading the paper
*我自己讀論文時的疑問*

**Other systems offload KV to SSD too.** LMCache can spill KV to local disk, SGLang HiCache works with outside storage backends, and Janus keeps sparse KV on SSDs.[^lmcache][^hicache] SSD use does not separate them. The difference is when the system learns what to read, and how much time is left to read it. LMCache and HiCache reload a whole session when it resumes, so the read set is known up front. MFlashKV reads a few hundred scattered blocks per layer per step, and it decides about a layer and a half before it needs them.

**MFlashKV does not apply SGLang's design to LMCache.** I read it that way at first, and I was wrong. In the paper, LMCache appears only as related work, and SGLang's HiCache and HiSparse are baselines. HiSparse is merged into upstream SGLang and keeps sparse KV in host DRAM.[^hisparse] On a model like M4, it fetches a layer's misses only after that layer has picked. MFlashKV picks two layers early, pools the cache across layers and replaces DRAM with a remote SSD pool. The repo contains no SGLang or LMCache code. Its real ancestor is Janus.

**The picture I keep in my head** is virtual memory. HBM is RAM, the SSD pool is swap, and a 4 KiB block is a page.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_os_analogy.png" width="2400" height="1520" class="pb-diagram" alt="Table pairing each KV serving design with an operating system or database idea: all-HBM is no swap, LMCache and HiCache are whole-process swap, HiSparse is demand paging backed by DRAM, Janus is a hardware prefetcher, MFlashKV is compiler-inserted software prefetch; components map to B-tree pages, a unified page cache and SPDK plus RDMA" loading="lazy" decoding="async">
  <figcaption><strong>Figure 17.</strong> Each design next to the operating system or database idea it resembles.<br>每種做法對應到哪個作業系統或資料庫的概念。<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

In that picture, Janus is a hardware prefetcher that guesses from outside the program. MFlashKV is a compiler that inserts prefetch instructions, so the program announces its own accesses. A page-sized block is the B-tree habit, and the shared pool is a unified page cache. SPDK also gives NVMe queues to something other than the kernel driver.[^spdk]

The analogy fails in one place. A compiler can insert prefetches because the access pattern is in the code. Which KV blocks a layer wants depends on the content. Here continued training plays the compiler, which is why the method works only on a model you train yourself.

!!! note "中譯"

    **其他系統也把 KV 卸到 SSD。** LMCache 能把 KV 存到本機硬碟，SGLang HiCache 支援外接儲存後端，Janus 把稀疏 KV 放在 SSD。所以「有沒有用 SSD」分不出它們。差別在於：什麼時候知道要讀什麼，知道之後還剩多少時間去讀。LMCache 和 HiCache 在 session 回來時整段搬回，要讀什麼事前就知道。MFlashKV 每一層每一步讀幾百塊散落的區塊，而且在要用之前大約一層半才決定。

    **MFlashKV 並沒有拿 SGLang 的設計去改 LMCache。** 我一開始這樣理解，後來發現理解錯了。論文裡 LMCache 只出現在相關研究，SGLang 的 HiCache 和 HiSparse 是比較用的 baseline。HiSparse 已經合併進 SGLang 主線，把稀疏 KV 放在主記憶體；在 M4 這種模型上，它要等每一層挑完才去拿缺的區塊。MFlashKV 提前兩層挑、快取跨層共用，並用遠端 SSD 池取代主記憶體。repo 裡也沒有任何 SGLang 或 LMCache 的程式碼。真正的前一代是 Janus。

    **我腦中的圖像**是虛擬記憶體：HBM 是 RAM，SSD 池是 swap，一個 4 KiB 區塊是一個 page。

    這樣看，Janus 是從程式外面猜的硬體預取器，MFlashKV 是編譯器插入 prefetch 指令，讓程式自己宣告要存取什麼。區塊大小剛好一頁是 B-tree 的習慣，共用的快取池是統一的 page cache，SPDK 也是把 NVMe 佇列交給核心驅動以外的程式操作。

    類比在一個地方失準。編譯器能插 prefetch，是因為存取模式寫在程式碼裡；一層要哪些 KV 區塊卻取決於內容。這裡由續訓扮演編譯器，所以這個方法只能用在自己訓練的模型上。

## Terms
*名詞表*

| Term | 中譯 |
|---|---|
| KV cache<br>KV 快取 | 每個 token 在每一層算出的 key 和 value，存起來給之後的 token 用。對話越長越大 |
| Prefill / decode<br>預填 / 解碼 | 一次讀完整段提示詞 / 一個一個生成 token。這篇的逐層讀取發生在 decode |
| Sparse attention<br>稀疏注意力 | 每一層只看挑出來的一小部分歷史，不看全部 |
| Indexer<br>索引器 | 每一層裡的小模組，替整段歷史評分，挑出 Top-k 個區塊 |
| Block<br>KV 區塊 | 16 個 token 的 KV 綁成一塊，挑選、快取、讀取都以塊為單位 |
| HBM<br>顯卡記憶體 | GPU 上的記憶體，最快、最貴、最小 |
| Host DRAM<br>主記憶體 | 伺服器的一般記憶體，比 HBM 便宜，一台機器有上限 |
| Disaggregated SSD pool<br>分離式 SSD 池 | 放在獨立儲存節點上的一群 SSD，任何一張 GPU 都讀得到 |
| MoE, all-to-all<br>混合專家、全對全通訊 | 專家分散在多張 GPU 上，算 MoE 時要互傳資料，這段時間計算單元多半閒著 |
| Hidden state<br>隱藏狀態 | 層與層之間傳遞的向量，indexer 用它來評分 |
| Lookahead<br>前瞻 | 用前面某一層的狀態，提早決定後面那一層要讀什麼 |
| Corrective read<br>補讀 | 猜錯之後臨時補發的讀取，會卡在關鍵路徑上 |
| DMA / RDMA<br>直接記憶體存取 / 遠端直接記憶體存取 | 裝置自己把資料寫進記憶體，不用 CPU 搬，RDMA 是跨機器的版本，不經過對方 CPU |
| SQ, CQ, doorbell<br>提交佇列、完成佇列、門鈴 | NVMe 的工作方式：命令放進 SQ，寫門鈴通知 SSD，做完的結果出現在 CQ |
| Exact LRU<br>精確 LRU | 嚴格依照最近使用的先後順序淘汰，最久沒用的先丟 |

[^video]: 轩辕的编程宇宙, "GPU被卡脖子，MiniMax把KV Cache放到硬盘，绝地反击，一个动画彻底搞懂！", YouTube, 2026-12-10. This post follows its order of topics; the wording, examples and figures here are mine, and every number was rechecked against the paper.
[^paper]: Xu et al., "MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving", MiniMax, 2026, `docs/MFlashKV-MiniMax.pdf` in the repo. Used for the design, the figures and every number unless another note says otherwise.
[^repo]: [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV), MIT license. Used for the I/O engine, hardware requirements and release scope.
[^janus]: [He et al., "Efficient Agentic LLM Serving over SSD-based Sparse KV Storage"](https://arxiv.org/abs/2609.36938), the Janus paper, as cited and reimplemented in the MFlashKV paper.
[^msa2]: [Lai et al., "MiniMax Sparse Attention 2"](https://arxiv.org/abs/2612.07395), which the MFlashKV paper points to for model-level ablations and training details.
[^lmcache]: [LMCache docs, Local storage](https://docs.lmcache.ai/kv_cache/local_storage.html): disk offload is opt-in, and prefetch moves KV from disk into CPU memory.
[^hicache]: [SGLang HiCache: fast hierarchical KV caching with your favorite storage backends](https://lmsys.org/blog/2025-09-10-sglang-hicache/), LMSYS blog, cited by the MFlashKV paper as a baseline.
[^hisparse]: [Xie et al., "HiSparse: Scaling sparse-attention decoding with hierarchical KV cache management"](https://arxiv.org/abs/2608.07009). The abstract says HiSparse is merged into upstream SGLang.
[^spdk]: [SPDK, Getting Started](https://spdk.io/doc/getting_started.html): NVMe devices must be unbound from the native kernel drivers before an SPDK application runs, and `scripts/setup.sh` automates it.
