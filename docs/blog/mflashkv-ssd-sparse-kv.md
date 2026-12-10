---
description: "MiniMax's MFlashKV keeps sparse attention KV on a remote SSD pool by training the model to pick each layer's reads two layers early. How it differs from LMCache, SGLang HiCache, HiSparse and Janus, explained with operating system analogies."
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

**Sources:** the MFlashKV paper and repo[^paper][^repo] | the Janus paper[^janus] | LMCache docs[^lmcache] | SGLang HiCache[^hicache] | SPDK docs[^spdk]

**Watch first:** [an animated walkthrough by 轩辕的编程宇宙](https://www.youtube.com/watch?v=jlzn0KLOFik) (Chinese)

!!! note "中譯"

    **來源**：MFlashKV 論文與 repo｜Janus 論文｜LMCache 文件｜SGLang HiCache｜SPDK 文件

    **建議先看**：軒轅的編程宇宙的動畫講解（中文）。

??? info "閱讀說明"

    1. 英文段落在上，`中譯` 框在下，標題下方的斜體是中文標題。
    2. 標「Source: MFlashKV paper」的圖是論文原圖，只裁掉原本的圖說；標「Wayne」的圖是我畫的，原始檔在 repo 的 `tools/figs/`。
    3. 作業系統類比和廚房比喻是我自己的整理，不是論文的說法。類比在哪裡會失準，最後一節有寫。
    4. 數字刻意少放，只留結構上的數字（16 個 token、4 KiB、兩層）。實驗數字請看論文第 8 節。
    5. 這篇在 2026-12-10 依照我讀完論文後的疑問重寫：「不都是 SSD offload 嗎？」「是不是拿 SGLang 的設計去改 LMCache？」這兩個問題各有一節回答。

## At a glance
*一頁看懂*

1. An agent session keeps its whole KV history, and only an SSD pool is big and cheap enough to hold thousands of them. The hard part is reading from it fast enough.
2. Other systems offload KV too. LMCache and SGLang HiCache bring a whole session's KV back when it resumes. HiSparse, also in SGLang, keeps sparse KV in host DRAM and fetches each layer's misses after that layer has picked. Janus reads from SSD, guessing from an earlier layer and fixing the misses.
3. MFlashKV retrains the model so each layer's pick is made two layers early and is already final. The SSD read then hides behind layer ℓ−1.
4. Three more pieces make each read cheap: a 16-token block is exactly one 4 KiB SSD page, one LRU pool per GPU absorbs most picks, and the GPU drives remote NVMe queues with neither CPU in the loop.
5. In operating system terms, Janus is a hardware prefetcher and MFlashKV is a compiler inserting software prefetches. Here the compiler is continued training.
6. The price: it only works on a model you train yourself, and the storage node hands its SSDs to a kernel module.

!!! note "中譯"

    1. agent 的一個 session 會留著完整的 KV 歷史，上千個 session 加起來，只有 SSD 池夠大又夠便宜。難的是讀得夠快。
    2. 其他系統也做 offload。LMCache 和 SGLang HiCache 在 session 回來時把整段 KV 搬回來；同樣在 SGLang 裡的 HiSparse 把稀疏 KV 放在主記憶體，每一層挑完才去拿缺的區塊；Janus 從 SSD 讀，用前一層去猜，猜漏再補。
    3. MFlashKV 重新訓練模型，讓每一層提前兩層就選好，而且選的就是最終答案。SSD 讀取就藏在第 ℓ−1 層的計算後面。
    4. 另外三個零件讓每次讀取變便宜：16 個 token 剛好一個 4 KiB 的 SSD 頁、每張 GPU 一個共用的 LRU 池接住大部分的選擇、GPU 直接驅動遠端 NVMe 佇列，兩邊 CPU 都不經手。
    5. 用作業系統的話說，Janus 是硬體預取器，MFlashKV 是編譯器插入軟體預取指令；這裡的「編譯器」是續訓。
    6. 代價：只適用自己訓練的模型，儲存節點的 SSD 要整顆交給核心模組。

## The question
*問題*

Most serious serving stacks already offload KV to SSD in some form. So what does MFlashKV do that the others cannot, and what does it give up to do it?

!!! note "中譯"

    認真的推論服務系統大多已經用某種方式把 KV 卸到 SSD。那 MFlashKV 做到了什麼別人做不到的事？為此又付出了什麼？

## Terms first
*先懂名詞*

| Term | 中譯 |
|---|---|
| KV cache<br>KV 快取 | 每個 token 在每一層算出的 key 和 value，存起來給之後的 token 用。對話越長越大 |
| Prefill / decode<br>預填 / 解碼 | 一次讀完整段輸入 / 一個一個生成 token。這篇講的讀取都發生在 decode |
| Sparse attention<br>稀疏注意力 | 每一層只看挑出來的一小部分歷史，不看全部 |
| Indexer<br>索引器 | 每一層裡的小模組，替整段歷史打分，挑出 Top-k 個 block |
| Block<br>KV 區塊 | 16 個 token 的 KV 綁成一塊，挑選、快取、讀取都以塊為單位 |
| HBM<br>顯卡記憶體 | GPU 上的記憶體，最快、最貴、最小 |
| Host DRAM<br>主機記憶體 | 伺服器的一般記憶體，比 HBM 便宜，一台機器有上限 |
| Disaggregated SSD pool<br>分離式 SSD 池 | 放在獨立儲存節點上的一群 SSD，任何一張 GPU 都讀得到 |
| MoE, all-to-all<br>混合專家、全對全通訊 | 專家分散在多張 GPU 上，算 MoE 時要互傳資料，這段時間計算單元多半閒著 |
| Hidden state, residual<br>隱藏狀態、殘差 | 層與層之間傳遞的向量；indexer 用它來打分 |
| Lookahead<br>前瞻 | 用前面某一層的狀態，提早決定後面那一層要讀什麼 |
| Corrective read<br>補讀 | 猜錯之後臨時補發的讀取，會卡在關鍵路徑上 |
| Critical path<br>關鍵路徑 | 一步裡必須依序完成的那條路，上面任何等待都會直接拉長延遲 |
| RDMA<br>遠端直接記憶體存取 | 一台機器直接讀寫另一台的記憶體，不經過對方 CPU |
| SQ, CQ, doorbell<br>提交佇列、完成佇列、門鈴 | NVMe 的工作方式：命令放進 SQ，寫門鈴通知 SSD，做完的結果出現在 CQ |
| Staging slot<br>暫存槽 | 儲存端每個 SQ 項目配一格 4 KiB 的空間，SSD 先把資料寫到這裡 |
| CUDA graph<br>CUDA 計算圖 | 把一串 GPU 工作錄起來重播，執行中不用 CPU 每步介入 |
| Exact LRU<br>精確 LRU | 嚴格依照最近使用的先後順序淘汰，最久沒用的先丟 |

## In plain words
*白話版：一間廚房*

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_kitchen.png" width="2400" height="1400" class="pb-diagram" alt="Kitchen analogy: cutting board is GPU HBM, fridge is host DRAM, warehouse is the SSD pool; guess and fix makes the chef wait, listing two steps ahead lets the runner fetch while the chef cooks" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> Where the notes can live, and two ways to fetch them in time.<br>筆記可以放哪裡，以及兩種「來得及拿到」的做法。<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

Think of the model as a chef and the KV cache as notes on everything said so far. Every new word needs a look back at some of those notes. The cutting board (HBM) is right at hand but tiny. The fridge (host DRAM) is a few steps away and bigger, but still expensive, and each kitchen has its own. The warehouse (the SSD pool) is in the next building. It holds everything and every kitchen shares it, but each trip is slow.

Only the warehouse is big enough. The good news is that each step needs only a handful of notes. The bad news is that the chef finds out which ones only when the step starts, and by then a trip to the warehouse is too late.

Janus has someone guess the next step's list a step early and run to the warehouse. When the guess misses, the runner goes again and the chef stands waiting. MFlashKV trains the chef to write the list two steps ahead, and to write the real list rather than a guess. The runner has a whole step of cooking time to fetch it.

!!! note "中譯"

    把模型想成廚師，KV 快取是記錄前面所有內容的筆記。每說一個新字，都要回頭翻其中一部分。砧板（HBM）伸手就拿到，但很小；冰箱（主記憶體）走兩步，大一些，但還是貴，而且每間廚房各有一台；倉庫（SSD 池）在隔壁大樓，什麼都放得下、所有廚房共用，但每趟都很慢。

    只有倉庫放得下。好消息是每一步只需要少數幾份筆記；壞消息是廚師要等那一步開始才知道是哪幾份，這時再跑倉庫就來不及了。

    Janus 的做法是請人提前一步猜清單、先跑倉庫；猜漏了就再跑一趟，廚師只能站著等。MFlashKV 則是訓練廚師提前兩步就寫好清單，而且寫的是真正的清單，不是猜的。搬運員有一整步的做菜時間可以去拿。

## The map
*總架構：用作業系統來對照*

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_os_analogy.png" width="2400" height="1520" class="pb-diagram" alt="Table pairing each KV serving design with an operating system or database idea: all-HBM is no swap, LMCache and HiCache are whole-process swap, HiSparse is demand paging backed by DRAM, Janus is a hardware prefetcher, MFlashKV is compiler-inserted software prefetch; components map to B-tree pages, a unified page cache and SPDK plus RDMA" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> Each design next to the operating system or database idea it resembles.<br>每種做法對應到哪個作業系統或資料庫的概念。<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

The model I keep in my head is virtual memory. HBM is RAM, the SSD pool is swap, and each 4 KiB KV block is a page. One layer's attention is one access to a batch of pages.

Seen that way, the designs line up with ideas from an operating systems course. Keeping everything in HBM is running without swap: when memory runs out, the process is killed and restarted, which here means recomputing the history. LMCache and HiCache swap a whole process in when it resumes. HiSparse is demand paging backed by DRAM. Janus is a hardware prefetcher that watches from outside and guesses. MFlashKV changes the program itself so it announces its accesses ahead of time, the way a compiler inserts prefetch instructions.

The smaller pieces have well known ancestors too: sizing a block to a disk page is what B-trees do, one shared cache pool is a unified page cache, and letting something other than the kernel drive NVMe queues is what SPDK does.

!!! note "中譯"

    我腦中的模型是虛擬記憶體：HBM 是 RAM，SSD 池是 swap，每個 4 KiB 的 KV 區塊是一個 page，一層的 attention 就是對一批 page 的一次存取。

    這樣看，各種做法剛好對上作業系統課學過的東西。全部放 HBM 等於不開 swap：記憶體不夠時行程被殺掉重跑，在這裡就是整段歷史重算。LMCache 和 HiCache 是行程恢復時整個換入。HiSparse 是後備在 DRAM 的需求分頁。Janus 是硬體預取器，從外面觀察、用猜的。MFlashKV 則是改程式本身，讓它提前宣告要存取什麼，就像編譯器插入 prefetch 指令。

    幾個小零件也都有老前輩：把區塊大小設成剛好一頁是 B-tree 的做法；一個共用的快取池是統一的 page cache；讓核心以外的東西直接操作 NVMe 佇列，是 SPDK 在做的事。

## Part 1 · The problem
*第一部分：問題在哪*

The workload is agent sessions. A coding agent reasons, calls a tool, appends the output and goes again, so its KV history only grows. A session paused on a tool call still holds all of it. With thousands of sessions on a serving unit, the retained KV runs to tens of terabytes, several times the host DRAM of the machines serving it.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/cost-capacity.png" width="1329" height="523" alt="Per-token speed against KV storage capacity: all-HBM at about 100 GB, HiSparse and ECHO in host DRAM at about 4 TB, Janus on local SSDs at about 10 TB, MFlashKV on a disaggregated SSD pool at PB scale, with cost per GB for each tier" loading="lazy" decoding="async">
  <figcaption><strong>Figure 3.</strong> Each design sits at a different point of capacity and cost; MFlashKV aims for PB-scale KV at HBM-level speed.<br>每種做法落在不同的容量和成本；MFlashKV 的目標是 PB 級容量、接近 HBM 的速度。<span class="pb-cap-src">Source: MFlashKV paper, Figure 1.</span></figcaption>
</figure>

Sparse attention keeps each step cheap. A small indexer in every layer scores the whole history and picks the top-k blocks, and attention reads only those. Two facts about that indexer shape everything below. It needs the layer's own hidden state, so a layer's read set does not exist until that layer runs. And the picks change every step, so the full history has to stay reachable even though most of it is idle at any moment.

!!! note "中譯"

    工作負載是 agent session。寫程式的 agent 會推理、呼叫工具、把輸出接回去再繼續，所以 KV 歷史只會越來越長；等工具回傳的 session 也得留著全部。一個服務單元同時掛著上千個 session，保留的 KV 有幾十 TB，是這些機器主記憶體總量的好幾倍。

    稀疏注意力讓每一步都便宜：每一層有個小 indexer 替整段歷史打分、挑出 Top-k 個 block，attention 只讀這些。關於 indexer 的兩件事決定了後面所有設計：它需要該層自己的 hidden state，所以一層要讀什麼，要等那一層開始算才存在；而且每一步挑的都不同，所以就算大部分歷史當下用不到，也得一直放在讀得到的地方。

## Part 2 · What came before
*第二部分：過去的做法*

### Aren't they all SSD offload?
*不都是 SSD offload 嗎？*

Mostly, yes. LMCache can spill KV to a local disk,[^lmcache] SGLang HiCache works with outside storage backends,[^hicache] and Janus keeps sparse KV on SSDs.[^janus] Whether a system touches an SSD does not separate them. What separates them is when the system learns what to read, and how much time it then has to read it.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_shapes.png" width="2400" height="1120" class="pb-diagram" alt="Two panels: whole-session reload moves one session's whole KV in order into HBM once per turn; per-step sparse fetch picks a few scattered 4 KiB blocks from the SSD pool into an HBM cache every step and every layer" loading="lazy" decoding="async">
  <figcaption><strong>Figure 4.</strong> Two kinds of offload: move the whole session once, or pick a few scattered blocks every step.<br>兩種 offload：整段一次搬回，或每一步挑幾塊散落的區塊。<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

LMCache, Mooncake and SGLang HiCache are built for dense attention and prefix reuse. When a session comes back, its whole cached KV is loaded back, layer by layer alongside the forward pass, and the model then works from HBM. The read set is known up front because it is everything. LMCache's disk backend can also prefetch into CPU memory ahead of time.[^lmcache] This works as long as HBM can hold the whole session.

MFlashKV's problem is the other shape. Every decode step, every layer picks the top 128 blocks for each query token, a few hundred distinct 4 KiB blocks scattered across the history in the paper's setup. They are decided only when that layer runs, and they must land within about one layer's compute, under a millisecond. The paper says this directly: storage systems for dense KV assume the read set is known before execution, and sparse attention breaks that assumption.[^paper]

!!! note "中譯"

    大致上是。LMCache 能把 KV 存到本機硬碟，SGLang HiCache 支援外接儲存後端，Janus 把稀疏 KV 放在 SSD。所以「有沒有用 SSD」分不出它們。真正的差別是：什麼時候知道要讀什麼，知道之後還剩多少時間去讀。

    LMCache、Mooncake 和 SGLang HiCache 是為一般的密集注意力和前綴重用設計的。session 回來時，整份快取的 KV 跟著前向計算一層一層搬回，之後模型就在 HBM 上算。要讀什麼事前就知道，因為是全部。LMCache 的硬碟後端也能提前預取到 CPU 記憶體。只要 HBM 放得下整段 session，這就行得通。

    MFlashKV 面對的是另一種形狀：每個 decode 步、每一層都要替每個 query token 挑 128 塊；在論文的設定下，每一層每一步是幾百塊散在整段歷史裡的 4 KiB 區塊。要算到那一層才知道是哪些，而且要在大約一層的計算時間內送到，不到一毫秒。論文直接點明：為密集 KV 設計的儲存系統假設執行前就知道讀取集合，稀疏注意力打破了這個假設。

### Is this SGLang's design applied to LMCache?
*是不是拿 SGLang 的設計去改 LMCache？*

That was my first reading, and it is not right. LMCache appears in the paper only in the background and related work, as an example of whole-prefix reuse, of reads issued by the CPU, and of pipelining KV loads with layer-wise compute. SGLang's HiCache and HiSparse appear as baselines. HiCache keeps evicted sessions in host DRAM between turns and restores them before the next turn, which makes it LMCache's kind of offload. HiSparse, which is merged into upstream SGLang, is the sparse attention version. On a model like M4, whose layers pick independently, it fetches a layer's misses from DRAM only after that layer's own selection, and it gives each layer a fixed cache quota. For models that share selections across layers, HiSparse can prefetch the next layer's blocks.[^paper][^hisparse]

MFlashKV goes the other way on each of those points: it selects two layers early, pools the cache across layers, and drops the DRAM tier for a remote SSD pool. The released repo contains no SGLang or LMCache code either. The closer ancestor is Janus, which already served sparse KV from SSD.

!!! note "中譯"

    這是我一開始的理解，但不對。論文裡 LMCache 只出現在背景和相關研究，被當成「整段前綴重用」「由 CPU 發讀取」「KV 載入和逐層計算重疊」的例子。SGLang 的 HiCache 和 HiSparse 則是比較用的 baseline。HiCache 在兩輪之間把被踢出的 session 放在主記憶體，下一輪開始前整段搬回，跟 LMCache 是同一類。HiSparse 已經合併進 SGLang 主線，是稀疏注意力版本。在 M4 這種每層各自挑選的模型上，它要等每一層挑完才從 DRAM 拿缺的區塊，而且每層的快取切成固定配額；如果模型的各層共用選擇，HiSparse 可以預取下一層的區塊。

    MFlashKV 在這幾點上都反著做：提前兩層選、快取跨層共用、拿掉 DRAM 這一層直接用遠端 SSD 池。開源的 repo 裡也沒有任何 SGLang 或 LMCache 的程式碼。真正的前一代是 Janus，它已經從 SSD 服務稀疏 KV。

### Janus: guess, then fix
*Janus：先猜再補*

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/janus.png" width="1329" height="579" alt="Janus with a fixed model: layer l minus 1 applies layer l's indexer to its own hidden state to predict and prefetch blocks from local SSD, then layer l recomputes its exact top-k and issues fix-up reads for missed blocks" loading="lazy" decoding="async">
  <figcaption><strong>Figure 5.</strong> Janus prefetches from a prediction one layer early, then fixes up the blocks it missed.<br>Janus 提前一層用預測先讀，再補讀猜漏的區塊。<span class="pb-cap-src">Source: MFlashKV paper, Figure 2.</span></figcaption>
</figure>

Janus leaves the model alone and runs each target layer's indexer twice. The first pass feeds it an earlier layer's hidden state, guesses the read set and prefetches it from local SSD. The second pass uses the layer's own hidden state to get the exact top-k, and any block the guess missed is fetched with a corrective read.[^janus] It works on any checkpoint, which is a real advantage. The cost is that every miss puts an SSD read back on the critical path, and the indexer runs twice.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/fig_timings.png" width="2400" height="1280" class="pb-diagram" alt="Three schematic timelines for one offloaded layer: select then read leaves the GPU waiting; Janus guesses before layer l minus 1, prefetches, then waits on fix reads; MFlashKV selects beside layer l minus 2's MoE and hides the read behind layer l minus 1" loading="lazy" decoding="async">
  <figcaption><strong>Figure 6.</strong> Where the wait goes in each design. Block widths are schematic.<br>三種做法各自在哪裡等待；方塊寬度只是示意。<span class="pb-cap-src">Drawn by Wayne, after Figures 2 and 8 of the MFlashKV paper.</span></figcaption>
</figure>

### Why not just guess from further back?
*為什麼不乾脆從更前面猜？*

Looking further back gives the read more time, so the obvious move is to predict from two layers earlier. The paper tried exactly that on M4 without retraining. The earlier hidden state is far enough from what the indexer was trained on that the guesses miss a noticeable share of the blocks the layer really wants. If attention uses the guess without fixing it, long-context retrieval accuracy drops. If the misses are fixed, the reads land back on the critical path.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/training-free.png" width="1329" height="512" alt="Training-free lookahead on MiniMax-M4: a CDF of omitted selections per layer for the 1-A, 2-M and 2-A sources, and RULER-32K multi-key accuracy dropping when attention uses early selections without correction" loading="lazy" decoding="async">
  <figcaption><strong>Figure 7.</strong> Without retraining, an earlier hidden state misses blocks, and using its picks directly costs accuracy.<br>不重新訓練的話，用更早的狀態會挑漏，直接用它的結果準確度會掉。<span class="pb-cap-src">Source: MFlashKV paper, Figure 5.</span></figcaption>
</figure>

That is the dilemma MFlashKV starts from: early enough to hide a remote read means inaccurate, and accurate means too late.

!!! note "中譯"

    Janus 不改模型，每個目標層的 indexer 跑兩次。第一次餵前一層的 hidden state，猜出讀取集合，先從本機 SSD 預取；第二次用該層自己的 hidden state 算出確切的 Top-k，猜漏的區塊用補讀拿。它能用在任何現成模型上，這是真正的優點；代價是每次猜漏都把 SSD 讀取放回關鍵路徑，而且 indexer 要跑兩次。

    往更前面看，讀取的時間就更多，所以直覺做法是從前兩層去預測。論文在 M4 上不重新訓練直接試了：更早的 hidden state 跟 indexer 訓練時看到的差得夠多，會漏掉不少該層真正要的區塊。如果 attention 直接用猜的結果，長文檢索的準確度會掉；如果補讀，讀取又回到關鍵路徑上。

    這就是 MFlashKV 的出發點：提前到足以藏住遠端讀取，就不準；要準，就太晚。

## Part 3 · MFlashKV in four pieces
*第三部分：MFlashKV 的四個零件*

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/architecture.png" width="1329" height="379" alt="MFlashKV architecture: the indexer on the serving GPU picks top-k KV block IDs from layer l-2's state, the cache planner looks them up in an HBM LRU, and the GPU-driven I/O engine reads the misses from NVMe SSDs on a remote storage pool" loading="lazy" decoding="async">
  <figcaption><strong>Figure 8.</strong> The serving GPU selects blocks early, checks its HBM cache, and reads the misses straight from the remote SSD pool.<br>服務端 GPU 提早選好區塊、查 HBM 快取，沒命中的直接從遠端 SSD 池讀。<span class="pb-cap-src">Source: MFlashKV paper, Figure 6.</span></figcaption>
</figure>

### 1. Two-layer lookahead
*一、提前兩層選擇*

Layer ℓ's indexer takes layer ℓ−2's hidden state from just before its MoE block, detached from the gradient, and passes it through layer ℓ's own normalization and index projection. Attention uses the result as is. There is no second pass and nothing to fix, because the model was trained on this input: MiniMax adapted an intermediate M4 checkpoint through continued training, with a training-only KL term that keeps the early selection close to what attention wants.[^paper][^msa2]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/lookahead.png" width="1329" height="626" alt="Two-layer lookahead: layer l's index branch takes layer l-2's detached pre-MoE residual through a stop gradient, normalization and projection, scores blocks over FP4 pooled keys in HBM, and passes top-k IDs to sparse attention in the main branch; a KL term is used only in training" loading="lazy" decoding="async">
  <figcaption><strong>Figure 9.</strong> Layer ℓ's index branch reads layer ℓ−2's residual through a stop gradient; its top-k goes straight to attention.<br>第 ℓ 層的索引分支透過 stop gradient 讀第 ℓ−2 層的殘差，選出的 Top-k 直接交給 attention。<span class="pb-cap-src">Source: MFlashKV paper, Figure 7.</span></figcaption>
</figure>

The tap point is a scheduling choice. Under expert parallelism, the MoE block's all-to-all leaves the GPU's compute mostly idle. Running the indexer and cache planner on a side stream there costs the main stream almost nothing, and the read then has all of layer ℓ−1 to complete. Tapping one layer later has no idle MoE window to hide in. Tapping before layer ℓ−2's attention adds drift without improving the schedule.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/schedule.png" width="1329" height="331" alt="Schedule of an offloaded layer: indexer l runs on layer l-2's pre-MoE state beside the MoE block, the KV fetch issues after it and finishes just before layer l's attention, covering layer l-1" loading="lazy" decoding="async">
  <figcaption><strong>Figure 10.</strong> The indexer for layer ℓ runs beside layer ℓ−2's MoE, and the fetch spans layer ℓ−1.<br>第 ℓ 層的 indexer 跟第 ℓ−2 層的 MoE 並行，讀取橫跨整個第 ℓ−1 層。<span class="pb-cap-src">Source: MFlashKV paper, Figure 8.</span></figcaption>
</figure>

In the operating system picture, this is the step from a hardware prefetcher to software prefetch. A prefetcher guesses from outside the program. A compiler that inserts prefetch instructions lets the program say what it will touch, so nothing is guessed. Continued training plays the compiler.

!!! note "中譯"

    第 ℓ 層的 indexer 改吃第 ℓ−2 層進 MoE 之前的 hidden state（切斷梯度），再經過第 ℓ 層自己的正規化和 index 投影。attention 直接用這個結果，沒有第二次選擇，也沒有東西要補，因為模型就是在這個輸入上訓練的：MiniMax 拿 M4 的中間 checkpoint 續訓，訓練時另外加一個 KL 項，讓提早的選擇貼近 attention 真正想要的。

    分支點的位置是排程上的選擇。在專家平行下，MoE 的 all-to-all 期間 GPU 的計算單元大多閒著；把 indexer 和快取規劃放在那段時間的 side stream 上跑，對主線幾乎沒有成本，讀取就有一整個第 ℓ−1 層的時間。晚一層取，沒有 MoE 空檔可以躲；早到第 ℓ−2 層的 attention 之前，表徵偏移更大，排程卻沒有變好。

    用作業系統的話說，這是從硬體預取器跨到軟體預取。預取器從程式外面猜；編譯器插入 prefetch 指令，讓程式自己說要存取什麼，就不用猜。續訓扮演的就是編譯器。

### 2. A small index and a page-sized block
*二、精簡的索引和剛好一頁的區塊*

The selection has to fit inside the MoE window, but the indexer scans the whole history, so its cost grows with context while the window stays fixed. MFlashKV shrinks the index with Softmax Pool: a learned probe weights each group of four adjacent index keys and merges them into one, so high-scoring keys keep their weight instead of being averaged away, and the pooled keys are stored in FP4. The whole index then stays resident in HBM, and a scan touches a quarter of the keys.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/block-layout.png" width="1329" height="526" alt="One 16-token block on the read path: the index branch pools 16 FP16 index keys into 4 FP4 keys with Softmax Pool and stays in HBM; the main branch stores 16 tokens of 256-dimensional FP8 shared KV, 4 KiB, on SSD, read once per miss into one HBM slot" loading="lazy" decoding="async">
  <figcaption><strong>Figure 11.</strong> One 16-token block: a small pooled index in HBM, and 4 KiB of KV on SSD that is exactly one read.<br>一個 16 token 的區塊：HBM 裡一份精簡的索引，SSD 上剛好一次讀取的 4 KiB KV。<span class="pb-cap-src">Source: MFlashKV paper, Figure 9.</span></figcaption>
</figure>

The main KV is laid out for the SSD. All query heads share one stored vector per token. Its first part carries the rotary position for the key, and the rest serves as both key and value, so there is no separate value copy. Sixteen tokens of it make exactly 4 KiB, one SSD page. The model's block, the HBM cache slot and the SSD page are the same unit, and one miss is one aligned read with nothing wasted.[^paper]

This is the B-tree habit of sizing a node to a disk page, applied to a model. The difference is that the model architecture now follows the storage, which is only possible when you design the model.

!!! note "中譯"

    選擇必須塞進 MoE 的空檔，但 indexer 要掃整段歷史，成本隨 context 變長而增加，空檔卻是固定的。MFlashKV 用 Softmax Pool 縮小索引：一個可學習的 probe 對每四個相鄰的 index key 加權、合成一個，高分的 key 保住權重，不會被平均掉；合成後的 key 存成 FP4。整份索引因此能常駐 HBM，每次掃描只碰四分之一的 key。

    主要的 KV 照 SSD 來排。所有 query head 共用每個 token 一份向量：前段帶旋轉位置編碼當 key，後段同時當 key 和 value，不必另存一份 value。16 個 token 剛好 4 KiB，一個 SSD 頁。模型的區塊、HBM 的快取格、SSD 的頁是同一個單位，一次沒命中就是一次對齊的讀取，沒有浪費。

    這是 B-tree 把節點大小設成一個磁碟頁的習慣，用在模型上。不同的是，現在模型架構要配合儲存，只有自己設計模型才做得到。

### 3. One LRU pool per GPU, warmed from prefill
*三、每張 GPU 一個 LRU 池，用 prefill 預熱*

Selections repeat heavily from one step to the next, so the working set is small and moves slowly. MFlashKV gives each decode GPU one exact LRU pool over all the HBM left after weights, runtime buffers, the compressed index and the first two layers' KV, shared across layers and requests. The paper compares this with per-layer and per-request partitions of the same total size, and the shared pool keeps the worst layers' hit rates highest.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/pool-scopes.png" width="1329" height="670" alt="Per-layer hit rate for four exact-LRU pooling scopes and an infinite cache: the global pool tracks the infinite cache most closely, and lifts the worst layers the most" loading="lazy" decoding="async">
  <figcaption><strong>Figure 12.</strong> Per-layer hit rate under four pool scopes; one global pool lifts the worst layers most.<br>四種快取切法下每一層的命中率；一個全域池最能拉高最差的那幾層。<span class="pb-cap-src">Source: MFlashKV paper, Figure 10.</span></figcaption>
</figure>

Two details make it work on a GPU. Recency is kept in an array of 256-slot descriptors rather than a linked list over millions of slots, which would be pointer chasing. Freeing a history bumps a generation counter, so its blocks expire as they reach the cold end instead of being cleared one by one.

A request arriving from prefill starts with a cold cache. MFlashKV records which blocks the last few hundred prompt tokens selected during prefill and loads those before the first decode step. Random or most-recent blocks help much less, because the blocks that matter can sit anywhere in the history.[^paper]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/warm-up.png" width="1329" height="509" alt="Cache warm-up: hit rate over the first 20 decode steps for no warm-up, random, recent and top-k union preloads, and step-1 hit rate against preload volume, where prefill's own top-k selections reach the highest step-1 hit rate for the least data" loading="lazy" decoding="async">
  <figcaption><strong>Figure 13.</strong> Seeding the cache with prefill's own selections beats random or recent blocks by a wide margin.<br>用 prefill 自己選過的區塊預熱，比隨機或最近的區塊好得多。<span class="pb-cap-src">Source: MFlashKV paper, Figure 11.</span></figcaption>
</figure>

The analogy is a unified page cache, or a database's shared buffer pool, against giving every program its own fixed slice of memory.

!!! note "中譯"

    相鄰兩步的選擇高度重疊，所以工作集很小、變化很慢。MFlashKV 讓每張 decode GPU 把放完權重、執行期緩衝、壓縮索引和前兩層 KV 之後剩下的 HBM，全部當成一個精確 LRU 池，所有層、所有 request 共用。論文拿同樣總容量的「每層切」「每個 request 切」來比，共用池最能拉高最差那幾層的命中率。

    要在 GPU 上做到，有兩個細節。最近使用的順序用一串 256 格的 descriptor 陣列記錄，而不是在幾百萬格上維護 linked list，那會變成 pointer chasing。釋放一段歷史時只把 generation 計數加一，它的區塊走到冷端時自然失效，不必一塊一塊清。

    剛從 prefill 進來的 request，快取是冷的。MFlashKV 在 prefill 時記下最後幾百個 prompt token 選過哪些區塊，在第一個 decode 步之前先載入。隨機或最近的區塊幫助小得多，因為重要的區塊可能散在歷史的任何地方。

    類比是統一的 page cache，或資料庫共用的 buffer pool，對照每個程式各分一塊固定記憶體的做法。

### 4. The GPU drives remote NVMe queues
*四、GPU 直接驅動遠端 NVMe 佇列*

The usual path to a remote SSD runs through a CPU on the storage node: it receives the request, reads the SSD into host memory and sends the data back. Every small random read costs CPU time, and at high IOPS the CPU saturates. GPU-initiated storage work such as BaM removed the CPU for local SSDs, but remote SSDs still went through NVMe-oF or a CPU relay.[^paper]

In MFlashKV, a kernel module on the storage node takes over the NVMe controller, creates submission and completion queues with one 4 KiB staging slot per queue entry, and exposes five regions over RDMA: the submission queue, the completion queue, the staging buffer and the two doorbells.[^paper][^repo]

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/io-path.png" width="1329" height="682" alt="Sequence diagram of one read: the issue kernel writes SQEs and rings the SQ-tail doorbell over RDMA, the SSD fetches commands and writes 4 KiB pages and CQEs on its own, then the finish kernel reads CQEs and pages back into HBM and rings the CQ-head doorbell" loading="lazy" decoding="async">
  <figcaption><strong>Figure 14.</strong> The issue kernel posts commands and returns, the SSD works alone, and the finish kernel collects completions and data before attention.<br>issue kernel 寫完命令就走，SSD 自己做，finish kernel 在 attention 之前收回完成紀錄和資料。<span class="pb-cap-src">Source: MFlashKV paper, Figure 12.</span></figcaption>
</figure>

A read is split across two kernels. The issue kernel builds 64-byte NVMe commands on the GPU, writes them into the remote queue over RDMA, rings the doorbell, and returns to computing layer ℓ−1. The SSD fetches the commands and writes the pages into the staging slots on its own. Just before layer ℓ needs the data, the finish kernel pulls the completions and the pages back into HBM in one RDMA chain and rings the completion doorbell. Neither CPU touches a read, and because the miss list and request count live in device memory, the whole sequence can be captured in a CUDA graph.

The closest familiar tool is SPDK, which also unbinds NVMe devices from the kernel driver so a user-space program can drive the queues directly.[^spdk] MFlashKV moves the queue driver onto a GPU in another machine, reached over RDMA.

!!! note "中譯"

    讀遠端 SSD 的一般路徑要經過儲存節點的 CPU：它收請求、把 SSD 的資料讀到主機記憶體、再傳回去。每次小量隨機讀取都花 CPU 時間，IOPS 一高 CPU 就飽和。BaM 這類 GPU 發起的儲存存取已經替本機 SSD 拿掉 CPU，但遠端 SSD 還是要走 NVMe-oF 或 CPU 轉送。

    MFlashKV 在儲存節點上用一個核心模組接管 NVMe 控制器，建立提交和完成佇列，每個佇列項目配一格 4 KiB 的暫存槽，並透過 RDMA 開放五塊區域：提交佇列、完成佇列、暫存區、兩個門鈴。

    一次讀取拆成兩個 kernel。issue kernel 在 GPU 上組好 64 位元組的 NVMe 命令，用 RDMA 寫進遠端佇列、按門鈴，就回去算第 ℓ−1 層。SSD 自己去拿命令，把資料寫進暫存槽。到第 ℓ 層要用之前，finish kernel 用一串 RDMA 把完成紀錄和資料一起拉回 HBM，再寫一次完成門鈴。兩邊 CPU 都不碰任何一次讀取；而且缺漏清單和請求數量都放在 GPU 記憶體裡，整段流程可以錄進 CUDA graph。

    最接近的熟悉工具是 SPDK：它也是把 NVMe 從核心驅動解綁，讓使用者空間的程式直接操作佇列。MFlashKV 把操作佇列的角色搬到另一台機器的 GPU 上，透過 RDMA 連過去。

## Part 4 · What the repo contains
*第四部分：repo 裡有什麼*

The GitHub repo is the I/O engine on its own, under the MIT license.[^repo] It has no notion of a KV cache. It lets accelerator kernels read and write 4 KiB blocks on NVMe SSDs, with a CUDA backend and an Ascend 950 backend that share one descriptor layout.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/repo-readme.png" width="1916" height="1243" alt="MFlashKV README: badges for MIT license, C++17, CUDA SM90+, Ascend 950 AIV and NVMe 4 KiB, a summary of IoLink and the two-stage submit and finish, and a table of the NVIDIA CUDA and Ascend 950 AIV data paths" loading="lazy" decoding="async">
  <figcaption><strong>Figure 15.</strong> The repo README as of 2026-12-08: one engine, two accelerator backends. A commit on 2026-12-09 added a local NVMe path to the CUDA row.<br>2026-12-08 的 repo README：一個引擎，兩種加速器後端。2026-12-09 的一個 commit 在 CUDA 那列加上了本機 NVMe 路徑。<span class="pb-cap-src">Source: <a href="https://github.com/MiniMax-AI/MFlashKV">MiniMax-AI/MFlashKV</a>.</span></figcaption>
</figure>

The shared header `include/mflashkv/batch.hpp` is small and worth reading. An `IoRequest` is pinned at 24 bytes by a `static_assert`: a block number, a device address and an RDMA key. An `IoStatus` needs 8 bytes but is padded to 64 with `alignas(64)`. The repo's comment gives the reason: one result per AIV cache line, where AIV is the Ascend vector core, so adjacent results never share a line. The request count is a pointer into device memory, which is what lets a graph replay on a new batch without the host rebuilding it.

The indexer, the lookahead model, the cache planner and the training recipe are not in the repo. Using this in a serving framework means building selection and cache management yourself. The README says taking over the controller keeps the data on the SSD, but Linux loses access to it while the module runs, and a write overwrites raw blocks, so the write example belongs on a dedicated offline SSD.

!!! note "中譯"

    GitHub repo 只有 I/O 引擎本身，MIT 授權。它沒有 KV 快取的概念，只讓加速器的 kernel 讀寫 NVMe SSD 上的 4 KiB 區塊；CUDA 和昇騰 950 兩個後端共用同一套描述符格式。

    共用的標頭檔 `include/mflashkv/batch.hpp` 很短，值得一讀。`IoRequest` 用 `static_assert` 鎖在 24 位元組：區塊編號、裝置位址、RDMA key。`IoStatus` 只需要 8 位元組，卻用 `alignas(64)` 撐滿 64。repo 的註解寫了原因：每個結果佔一條 AIV cache line（AIV 是昇騰的向量核心），相鄰的結果不會擠在同一條 cache line 上。請求數量是指向 GPU 記憶體的指標，所以同一張 graph 可以直接重播在新的一批請求上，host 不必重建。

    indexer、前瞻模型、快取規劃和訓練方法都不在 repo 裡。要接進推論框架，選擇和快取管理得自己做。README 說接管控制器不會清掉 SSD 上的資料，但模組執行期間 Linux 讀不到這顆硬碟；而寫入會直接蓋掉磁區，所以寫入範例要用專用的離線 SSD。

## Part 5 · What the results show
*第五部分：實驗結果*

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/mflashkv/end-to-end.png" width="1329" height="448" alt="End-to-end metrics at 768, 1,152, 1,536 and 1,920 concurrent sessions for HBM, MFlashKV on SSD, MFlashKV on DRAM, Janus and HiCache: batch size, throughput, TPOT percentiles, read stall and completion rate" loading="lazy" decoding="async">
  <figcaption><strong>Figure 16.</strong> End-to-end results as concurrency grows past what fits in HBM.<br>並行數超過 HBM 容量之後的端到端結果。<span class="pb-cap-src">Source: MFlashKV paper, Figure 13.</span></figcaption>
</figure>

While the KV still fits in HBM, MFlashKV runs at about the same throughput as keeping everything in HBM, so the offload itself costs little. Once sessions outgrow HBM, the all-HBM setup has to recompute evicted histories and collapses. HiCache restores whole histories from host DRAM, and the copying keeps its throughput flat. The paper's own DRAM variant of MFlashKV, which keeps the lookahead and the pool but swaps the SSDs for host memory, fills its DRAM and stops there. MFlashKV keeps scaling, and against Janus on the same SSDs it spends a small fraction of the time waiting on reads.[^paper]

!!! note "中譯"

    KV 還放得下 HBM 時，MFlashKV 的吞吐量跟全部放 HBM 差不多，offload 本身幾乎沒有成本。session 多到 HBM 放不下之後，全放 HBM 的做法要重算被踢掉的歷史，直接崩掉；HiCache 從主記憶體整段搬回歷史，搬運讓它的吞吐量停在原地。論文自己做了一個 DRAM 版的 MFlashKV（保留前瞻和快取池，只把 SSD 換成主記憶體），塞滿 DRAM 就停在那裡。MFlashKV 還能繼續往上；跟用同一批 SSD 的 Janus 比，等讀取的時間只剩一小部分。

## Costs, and where the analogy breaks
*代價，以及類比在哪裡失準*

The software prefetch analogy fails in one place, and it is the important one. A compiler can insert prefetches because the access pattern is written in the program: walk an array and the next address is computable. Which KV blocks a layer wants depends on the content, so nothing in the code predicts it. MFlashKV gets around this because a hidden state two layers back is already close to the target layer's input, and continued training closes the rest of the gap. The "compiler" is training, not static analysis. That is also why it cannot be applied to a model you did not train, just as you cannot recompile a program without its source.

The rest of the cost is deployment. The remote path needs Hopper-class or newer GPUs and RoCE NICs, and the SSDs are given over entirely to the kernel module. The repo's Ascend 950 backend only reaches an SSD on the same host. It is built for multi-node serving by a team that trains its own model, which is why general frameworks like SGLang and LMCache, which must run any model, do not go this way.

One caveat on the evaluation: Janus was designed for append prefill on local SSDs and reported high recall on its own models. The paper reimplements it for decode on M4 over the remote pool, which is not the setting Janus was built for.[^paper][^janus]

!!! note "中譯"

    軟體預取的類比在一個地方失準，而且是最重要的地方。編譯器能插入 prefetch，是因為存取模式寫在程式裡：走訪陣列，下一個位址算得出來。一層要讀哪些 KV 區塊卻取決於內容，程式碼裡沒有任何東西能預測。MFlashKV 能繞過去，是因為前兩層的 hidden state 已經很接近目標層的輸入，剩下的差距由續訓補上。它的「編譯器」是訓練，不是靜態分析。這也是它不能套到別人訓練的模型上的原因，就像拿不到原始碼的程式沒辦法重新編譯。

    其餘的代價在部署：遠端路徑要 Hopper 以上的 GPU 和 RoCE 網卡，SSD 要整顆交給核心模組；repo 裡的昇騰 950 後端只能讀同一台主機上的 SSD。它是為自己訓練模型、跑多節點服務的團隊設計的。SGLang、LMCache 這類必須能跑任何模型的通用框架，不會走這條路。

    評估上有一點要注意：Janus 原本是為本機 SSD 上的 append prefill 設計，在它自己的模型上回報的召回率很高；論文是在 M4 的 decode 和遠端 SSD 池上重新實作它，不是 Janus 原本的使用情境。

[^paper]: Xu et al., "MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving", MiniMax, 2026, `docs/MFlashKV-MiniMax.pdf` in the repo. Used for the design, the figures and the results unless another note says otherwise.
[^repo]: [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV), MIT license. Used for the I/O engine, `include/mflashkv/batch.hpp`, hardware requirements and release scope.
[^janus]: [He et al., "Efficient Agentic LLM Serving over SSD-based Sparse KV Storage"](https://arxiv.org/abs/2609.36938), the Janus paper, as cited and reimplemented in the MFlashKV paper.
[^msa2]: [Lai et al., "MiniMax Sparse Attention 2"](https://arxiv.org/abs/2612.07395), which the MFlashKV paper points to for model-level ablations and training details.
[^lmcache]: [LMCache docs, Local storage](https://docs.lmcache.ai/kv_cache/local_storage.html): disk offload is opt-in, and prefetch moves KV from disk into CPU memory.
[^hicache]: [SGLang HiCache: fast hierarchical KV caching with your favorite storage backends](https://lmsys.org/blog/2025-09-10-sglang-hicache/), LMSYS blog, cited by the MFlashKV paper as a baseline.
[^hisparse]: [Xie et al., "HiSparse: Scaling sparse-attention decoding with hierarchical KV cache management"](https://arxiv.org/abs/2608.07009). The abstract says HiSparse is merged into upstream SGLang.
[^spdk]: [SPDK, Getting Started](https://spdk.io/doc/getting_started.html): NVMe devices must be unbound from the native kernel drivers before an SPDK application runs, and `scripts/setup.sh` automates it.
