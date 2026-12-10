---
description: "My study notes on Lauren Tan's (poteto) pstack: the seven layers a rule for a coding agent can live in, the loops that move rules between them, the task flow, and a glossary."
date: "2026-12-08"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/poteto-seven-layers/fig_poteto_framework.png"
tags:
  - Agents
  - Architecture
  - Evals
---

# poteto's method: pstack and agent-facing text
*poteto 方法論：pstack 與給 agent 看的文字*

**Sources:** [pstack on GitHub](https://github.com/cursor/plugins/tree/main/pstack) (MIT, Copyright (c) 2026 Lauren Tan) | [pstack guide](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/README.md) at commit `aa9d1df` (2026-12-04) | [her X posts, 2026-08-17 to 2026-12-08](https://x.com/poteto) | [more posts, 2026-06-12 to 2026-12-06](https://x.com/poteto) | [AIE talk transcript](https://www.youtube.com/watch?v=O_zcc6Xl12g)

!!! note "中譯"

    **來源**：GitHub 上的 pstack（MIT 授權，Copyright (c) 2026 Lauren Tan）｜[pstack guide](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/README.md)，commit `aa9d1df`（2026-12-04）｜[她的 X 貼文，2026-08-17 到 2026-12-08](https://x.com/poteto)｜[補收的貼文，2026-06-12 到 2026-12-06](https://x.com/poteto)｜[AIE 演講逐字稿](https://www.youtube.com/watch?v=O_zcc6Xl12g)


??? info "閱讀說明"

    寫法照 CS329Z 的 concept 頁：英文段落在上，`中譯` callout 在下，標題下方的斜體是中文標題。

    1. 引號裡的英文是 pstack 原文，一字不改；沒有引號的英文是我的摘要。
    2. 「The framework」一節的 24 條英文是我整理 X 貼文時寫的一句話摘要，不是推文原文（有引號的部分才是原文）。第 14 到 24 條是 2026-12-10 補收的。
    4. 每節開頭的 **Source** 標出原文出處；pstack 的部分連到 GitHub 上同一個 commit 的檔案，點進去可以對照。
    6. 姊妹篇 [Agent harness面試準備](../agent-harness-design-frame/)：這篇放知識（她說了什麼、每層有什麼），那篇放答法（面試時怎麼用這些收斂問題）。兩篇互相連結。
    5. 全篇照總架構排：四個部分、七層、三個迴圈。七層出自她的演講；四部分的分法、每條貼文的標記、每層放哪些工具和原則，是我的整理，不是她的原話。

## At a glance
*一頁看懂*

1. Most text written for agents is a liability: enforce what code can enforce, and keep the rest only if a blinded eval shows it helps.
2. Part 1: you can only ask for what you can name, so bring a done check and the right words.
3. Part 2: seven layers check every change; put each rule in the highest layer that can hold it, and leave agent judgment last.
4. Part 3: `/correct` moves repeated mistakes up the layers, `/no-prose` prunes the text, and the Eval playbook decides what stays.
5. Part 4: `/poteto-mode` runs each task through understand, design, build, verify and ship, using the layers as its checks.
6. On "software factory": she calls it a meaningless term. Her answer is this whole stack, built as code you own; her list of techniques for each layer is in Terms first.

!!! note "中譯"

    1. 大部分寫給 agent 的文字是負債：程式能強制的就用程式強制，其餘文字只有盲測證明有幫助才留。
    2. 第一部分：你只能要求你叫得出名字的東西，所以要帶完成檢查和對的詞。
    3. 第二部分：每個改動都經過七層檢查；規則放在能承載它的最高層，agent 的判斷放最後。
    4. 第三部分：`/correct` 把反覆的錯往上層修，`/no-prose` 修剪文字，Eval playbook 決定留什麼。
    5. 第四部分：`/poteto-mode` 帶每個任務走理解、設計、建置、驗證、出貨，用七層當檢查。
    6. 關於「軟體工廠」：她說這個詞已經沒有意義。她的答案就是這整套七層，用你自己擁有的程式碼做出來；每一層的具體技巧清單在「先懂名詞」。

## The question
*問題*

Rules files, skills and docs written for agents keep growing. Which of those sentences actually change what an agent does, and what should replace the ones that don't?

!!! note "中譯"

    寫給 agent 看的規則檔、skill 和文件越寫越多。這些句子裡，哪些真的改變了 agent 的行為？沒作用的那些，應該換成什麼？


## Terms first
*先懂名詞*

All the vocabulary of this note sits here, before the method: five basic words, the twelve words from her [2026-12-03 post](https://x.com/poteto/status/2128224903812006072), her techniques for each layer, and the full glossary. The sections after this use these words without explaining them again.

!!! note "中譯"

    這篇的所有名詞都集中在這裡，放在方法之前：五個基本字、她 [2026-12-03 貼文](https://x.com/poteto/status/2128224903812006072)的 12 個詞、她每一層的技巧、完整名詞表。後面各節直接用這些詞，不再重複解釋。

### Five words to know first
*先懂這五個字*

| Term | 中譯 |
|---|---|
| Agent-facing prose<br>給 agent 看的文字 | 人寫給 AI 讀、AI 讀了會照做的文字：`CLAUDE.md`、`AGENTS.md`、`.cursor/rules`、`SKILL.md`、架構文件 |
| Unstructured text<br>非結構化文字 | 自然語言寫的規則。對照組是型別、lint、測試、腳本：違反時後者會失敗，前者不會 |
| Skill<br>技能包 | 一個資料夾加一份 `SKILL.md`，需要時才載入（on-demand），不像根檔案每次都載入（always-on） |
| Lint<br>程式碼靜態檢查 | 靜態檢查程式，掃到違規就報錯；poteto 要求錯誤訊息直接說出該怎麼改 |
| Eval<br>評測 | 用固定任務測 agent 的表現，比較兩個版本的指示哪個好 |

### Learn new words
*學新詞彙：你只能要求你想像得到的東西*

![kxians-poteto-screenshot](/assets/blog/poteto-seven-layers/kxians-poteto-screenshot.jpg){ width="700" }
*poteto 2026-12-03 原貼文（X 的中文翻譯截圖，來自 [Kxians 的轉貼](https://x.com/xulijian1994/status/2129744718510924188)；他依這篇整理了 85 個 vibe coding 詞彙）*

**Source:** X post, 2026-12-03 ([original](https://x.com/poteto/status/2128224903812006072)) | [guide 02](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/02-poteto-mode.md) (`/reframe`)

"[learn new words. you can only ask for what you can imagine](https://x.com/poteto/status/2128224903812006072)" Her follow-up: "[try pstack's /reframe to help you learn and use these words!](https://x.com/poteto/status/2128227297828421937)" Knowing the expert word for a thing is how you ask an agent for it; `/reframe` gives 8 to 12 such terms for your own description and rewrites it with them.

!!! note "中譯"

    「[學新詞彙。你只能要求你想像得到的東西。](https://x.com/poteto/status/2128224903812006072)」她接著回：「[試試 pstack 的 /reframe，幫你學會並用上這些詞！](https://x.com/poteto/status/2128227297828421937)」知道一件事的專家用語，才有辦法跟 agent 要它；`/reframe` 會針對你的描述給 8 到 12 個這種詞，再用它們改寫你的描述。

The twelve words, grouped by field (the grouping and explanations are mine; X's automatic translation of several is wrong, for example "information scent" is not 資訊香氣 and "liveness" is not 活力):

!!! note "中譯"

    這 12 個詞依領域分組（分組和解釋是我寫的；X 自動翻譯有好幾個是錯的，例如 information scent 不是「資訊香氣」，liveness 也不是「活力」）：

<table style="width:100%;table-layout:fixed">
<colgroup><col style="width:16%"><col style="width:24%"><col style="width:60%"></colgroup>
<thead><tr><th style="text-align:center;white-space:normal;overflow:visible;text-overflow:clip;">領域 Field</th><th style="text-align:center;white-space:normal;overflow:visible;text-overflow:clip;">詞 Word</th><th style="text-align:center;white-space:normal;overflow:visible;text-overflow:clip;">白話解釋</th></tr></thead>
<tbody>
<tr><td rowspan="3" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Game feel</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">遊戲手感</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">coyote time</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">土狼時間</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">角色走出平台邊緣後，還有幾個影格可以起跳。讓操作感覺寬容，不像判定很硬</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">hitstop</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">打擊停頓</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">打中的瞬間畫面停頓幾個影格，讓打擊感變重</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">impact frame</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">衝擊影格</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">撞擊瞬間插入一兩張誇張、高對比的影格（動畫常用），強調力道</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="5" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">UX</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">使用者體驗</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">perceived latency</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">感知延遲</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">使用者「感覺」到的等待時間，跟實際量到的不同；立刻給回饋、骨架畫面都能讓它變短</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">optimistic UI</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">樂觀式介面</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">先假設伺服器會成功，馬上更新畫面；真的失敗再退回並提示</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">graceful degradation</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">優雅降級</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">某部分壞掉或不支援時，整體還能用，只是少了一些功能</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">progressive disclosure</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">漸進式揭露</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">先只給現在需要的選項，進階的等使用者要時才展開</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">information scent</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">資訊線索</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">連結文字、標題給使用者的線索，讓他判斷「往這走找得到我要的東西嗎」</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="1" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Formal methods</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">形式方法</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">liveness</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">活性</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">「好事終究會發生」的性質，例如每個請求最後都會被處理。對照 safety：「壞事永遠不發生」</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="2" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Concurrency</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">並行</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">deadlock freedom</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">無死結</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">系統永遠不會走到所有人都在等別人、誰都動不了的狀態</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">linearizability</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">線性一致性</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">並行的操作看起來像是在各自呼叫到回傳之間的某一瞬間一次完成，而且順序符合真實時間</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="1" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Logic</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">邏輯</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">vacuously true</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">空真（空集合下成立）</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">「全部都成立」因為集合是空的而成立。例如「所有測試都通過」，其實一個測試都沒跑；agent 回報通過時特別要防這個</td></tr>
</tbody>
</table>

### Her technique list, layer by layer
*她列的技巧清單：每一層具體用什麼*

**Source:** [her post of 2026-12-08](https://x.com/poteto/status/2130046873268334977) (extracted from her [AIE talk](https://www.youtube.com/watch?v=O_zcc6Xl12g))

She calls it "[a big (not exhaustive) list of things i extracted from my AIE talk you can ask your agents to research for you and explain](https://x.com/poteto/status/2130046873268334977)." The headings she gives the layers: codebase shape "(the right thing is the easy thing)", static analysis "(catches problems before anything runs)", testing "(checks behavior on examples)", formal methods "(proves behavior on all inputs)", runtime "(checks what actually happens in production)", and the feedback loop "(what makes all of the above usable by agents)". The techniques are quoted as she wrote them; the explanations are mine.

!!! note "中譯"

    她說這是「[從我的 AIE 演講摘出來的一大份（不完整的）清單，你可以叫 agent 幫你研究並解釋](https://x.com/poteto/status/2130046873268334977)」。她給每層的副標：codebase 形狀「（對的做法就是簡單的做法）」、靜態分析「（任何東西跑之前就抓到問題）」、測試「（用例子檢查行為）」、形式驗證「（證明所有輸入的行為）」、runtime「（檢查正式環境實際發生什麼）」、回饋迴圈「（讓上面這些都能被 agent 用上）」。技巧照她原文；中文解釋是我寫的。這些也是上面「學新詞彙」的延伸：叫得出名字，才要得到。

<table style="width:100%;table-layout:fixed">
<colgroup><col style="width:16%"><col style="width:34%"><col style="width:50%"></colgroup>
<thead><tr><th style="text-align:center;white-space:normal;overflow:visible;text-overflow:clip;">層 Layer</th><th style="text-align:center;white-space:normal;overflow:visible;text-overflow:clip;">技巧 Technique（她的原文）</th><th style="text-align:center;white-space:normal;overflow:visible;text-overflow:clip;">白話解釋</th></tr></thead>
<tbody>
<tr><td rowspan="4" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">1 Codebase shape</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">程式碼庫形狀</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Type systems, making illegal states unrepresentable, refinement types</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">型別系統、讓非法狀態無法表示、精煉型別</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">型別系統；讓不合法的狀態根本寫不出來；refinement type：在型別上加條件，例如「大於 0 的整數」</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Refactoring, deep modules, clear module boundaries</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">重構、深模組、清楚的模組邊界</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">重構；deep module：介面小、背後做很多事的模組；模組之間邊界清楚</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Codemods for repo-wide changes, done with tools that edit the syntax tree instead of find-and-replace</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">程式化批次改碼（改語法樹，不用搜尋取代）</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">codemod：用程式批次改整個 repo，改的是語法樹，不是文字搜尋取代，所以不會誤改</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Deleting dead code and legacy APIs so agents can't copy the wrong pattern</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">刪除死碼和舊 API</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">刪掉死碼和舊 API，agent 就抄不到錯的寫法</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="3" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">2 Static analysis</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">靜態分析</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Type checking, custom lint rules, formatters</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">型別檢查、自訂 lint 規則、格式化工具</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">型別檢查、自訂 lint 規則、自動排版工具</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Architecture and import-boundary checks, dependency rules</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">架構與 import 邊界檢查、依賴規則</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">架構和 import 邊界檢查，例如畫面層不准直接 import 資料庫；模組之間的依賴規則</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Dead code and unused-export detection</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">死碼與未使用 export 偵測</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">找出沒人呼叫的程式和沒人用的 export</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="5" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">3 Testing</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">測試</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Integration, and end-to-end tests (less unit tests)</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">整合測試、端到端測試（少寫單元測試）</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">整合測試、端到端測試；單元測試少寫一點</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Snapshot/expect and golden tests</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">快照測試、黃金檔測試</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">把輸出存成檔案當標準答案，之後每次都拿來比對</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Property-based testing, fuzzing</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">性質測試、模糊測試</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">性質測試：不寫具體例子，寫「所有輸入都要成立」的規則，由工具自動產生大量輸入；fuzzing：丟大量隨機或畸形的輸入找當機</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Model-based testing, differential testing (comparing two implementations), contract tests</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">模型測試、差分測試、契約測試</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">模型測試：拿簡化的模型當對照；差分測試：同一個輸入給兩種實作，結果要一樣；契約測試：檢查服務之間約定好的介面</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Mutation testing, which checks whether your tests would actually catch a bug</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">突變測試</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">突變測試：故意把程式改壞（例如 <code>&lt;</code> 改成 <code>&lt;=</code>），看測試抓不抓得到；抓不到代表測試太弱</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="3" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">4 Formal methods</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">形式方法</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Model checking with TLA+</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">用 TLA+ 做模型檢查</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">用 TLA+ 寫設計的小模型，工具窮舉所有執行順序找錯</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Proof assistants like Lean or Coq</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">證明輔助工具（Lean、Coq）</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">證明輔助工具：用數學證明程式的性質</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">SMT solvers like Z3, design by contract</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">SMT 求解器（Z3）、契約式設計</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">SMT solver：自動判斷一組邏輯條件能不能同時成立；design by contract：函式寫明前置條件、後置條件和不變量</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="3" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">5 Runtime</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">執行時</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Runtime verification, assertions, invariants</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">執行時驗證、斷言、不變量</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">執行時檢查：斷言和不變量，一違反就立刻報錯</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Deterministic simulation testing (FoundationDB and Antithesis do this), record and replay</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">確定性模擬測試、錄製與重播</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">確定性模擬測試：把網路、時間、隨機都放進可重現的模擬器跑大量情境，出錯能完整重播；record and replay：錄下真實執行，之後重播除錯</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Observability and tracing, feature flags, canary releases</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">可觀測性與追蹤、功能開關、金絲雀發布</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">可觀測性和追蹤；功能開關；金絲雀發布：新版先給一小部分使用者</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="2" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">6 Feedback loop</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">回饋迴圈</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">CI gates, hermetic and reproducible builds, sandboxed environments</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">CI 關卡、封閉且可重現的建置、沙盒環境</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">CI 關卡；hermetic build：建置不依賴外部環境，每次結果都一樣；沙盒環境</td></tr>
<tr><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Fast test loops, evals</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">快速測試迴圈、評測</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">很快就跑完的測試迴圈；eval</td></tr>
<tr style="border-top:2px solid var(--text-faint)"><td rowspan="1" style="vertical-align:middle;text-align:center;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">7 Agent judgment</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">agent 判斷</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;"><b style="white-space:normal">Rules, skills, prompts, and code review, only for things no tool above can decide</b><br><span style="color:var(--text-muted);font-size:0.88em;white-space:normal">規則、技能包、提示詞、程式碼審查</span></td><td style="vertical-align:middle;white-space:normal;overflow:visible;text-overflow:clip;">規則、skill、prompt、code review，只用在上面工具都判斷不了的事</td></tr>
</tbody>
</table>

### Glossary
*名詞解釋：文字治理、實驗、工作流*

#### Governing agent text
*文字治理*

| Term | 中譯 |
|---|---|
| Claim<br>主張（一句規則） | 指示檔裡的一句規則。分類和刪除以一句為單位，不以檔案為單位 |
| Restates code<br>重述程式 | 重述程式已經表達的事，直接刪 |
| Mechanically enforceable<br>可機械化強制 | 能寫成檢查、自動判定對錯的規則 |
| Irreducible judgment<br>無法化約的判斷 | 沒有工具能判定、只能靠 agent 判斷的規則；跟還沒有強制程式的 guardrail 一樣可以留成文字 |
| Always-on / on-demand<br>常駐載入 / 按需載入 | 每次都載入的根檔案 / 需要時才載入的 skill；任務專屬的判斷放後者 |
| Path-scoped rule<br>路徑限定規則 | 只有動到特定路徑時才載入的規則 |
| Mistake class<br>錯誤類別 | 同一種錯的集合，發生兩次才算 |
| Rule table<br>規則表 | 每條規則配上強制它的東西，沒人強制的規則一眼可見 |
| Repeat<br>重犯 | 規則已經寫了、沒有強制、又被犯，代表要修到最高可行的那一層 |
| Fail only when a change adds more<br>只在新增時失敗（棘輪） | 壞模式已經普遍時，lint 只在新改動讓它變多時失敗（`/correct` 第 2 層；常有人叫 ratchet，pstack 沒用這個字） |
| Guardrail<br>護欄 | 營運、資安、風險類規則；沒有真的強制程式前不刪 |
| ADR<br>架構決策紀錄 | Architecture Decision Record，架構決策紀錄 |
| Slop / deslop / unslop<br>AI 冗餘 / 清程式冗餘 / 清文字冗餘 | AI 產生的冗餘；deslop 清程式（`cursor-team-kit`），unslop 清文字（pstack） |
| Comment Sicko<br>註解潔癖審查員 | `/no-comments` 叫出來的唯讀 reviewer，只留授權標頭、公開 API 文件、外部依賴逼出來的行為等少數註解 |

#### Experiments and evals
*實驗與評估*

| Term | 中譯 |
|---|---|
| Ablation<br>消融實驗 | 消融：拿掉一部分看表現有沒有變差，藉此知道那部分有沒有用 |
| Conditions A / B / C<br>條件 A / B / C | 完整指示 / 只留領域相關 / 最精簡、零 skill |
| Pre-registration<br>預先登記 | 跑之前寫死變體、任務、評分、門檻，避免看到結果才改標準 |
| Prune rule<br>刪除規則 | 預先登記的刪除門檻，例如大集合中位數沒贏 2 分就刪 |
| Replicate<br>重複試驗 | 同條件再跑一次全新的 session；LLM 有隨機性，一次不算數 |
| Leave-one-out<br>逐一剔除 | 一次拿掉一條，找出哪條其實沒作用 |
| Blinding<br>盲化 | candidate 不知道自己在被測，judge 不知道誰是誰 |
| Observer effect<br>觀察者效應 | agent 知道被測就表現不同；盲化就是在防這個 |
| Organic prompt<br>自然的提示詞 | 像真的使用者會打的 prompt |
| Chain-eliciting cue<br>誘導自述的提示 | 誘導 agent 自己報告「我用了哪些規則」的提示，要避免 |
| Sanitized<br>去識別化 | 目錄、檔名洗成一般專案的樣子 |
| Candidate / judge<br>受測者 / 評審 | 被測的 agent / 評分的模型，judge 用別家廠商 |
| Deterministic check<br>確定性檢查 | 程式判定的檢查，優先於 judge |
| Rubric<br>評分準則 | 主觀部分的評分準則，3 到 6 條 |
| Pilot<br>試跑 | 正式跑之前先試一次 baseline |
| Ceiling / floor effect<br>天花板 / 地板效應 | 大家都滿分或都零分，比不出差別 |
| Negative control<br>陰性對照 | 不該觸發的任務，用來抓改動有沒有過度觸發 |
| `pass^k`<br>k 次全過率 | k 次全部通過的比率，比單次通過率嚴格 |
| Inconclusive<br>無法下結論 | 差距在雜訊內，不下結論 |
| Position / verbosity bias<br>位置 / 長度偏誤 | judge 偏好放前面的或比較長的答案 |
| Intention-to-treat / per-protocol<br>意向治療分析 / 符合計畫書分析 | 全部指派的執行都算 / 只算照規定完成的；先報前者 |
| Contamination<br>污染 | candidate 偷看 git 歷史、別的分支或別的執行 |
| Hillclimb<br>爬坡優化 | 對一個數字一次試一個假設，量測工具凍結，贏了留、其他 revert |
| Frozen harness<br>凍結的量測工具 | 爬坡期間不改的量測工具，避免改尺來配合結果 |

#### Workflow and execution
*工作流與執行*

| Term | 中譯 |
|---|---|
| Operator<br>操作者 | 整個執行替他工作的那個人，不是寫 kickoff 的 agent |
| Playbook<br>作業手冊 | 一類任務的固定步驟，會被抄進 todo list |
| Principle / leaf skill<br>原則 / 葉節點技能包 | 24 條命名原則；每條是一個 leaf skill，引用前要讀過 |
| `worker.md`<br>worker 守則檔 | 每個被派出去的 agent 第一件事要讀的檔；kickoff 的標準就是全部標準，不自己加關卡 |
| Kickoff / brief<br>任務交辦說明 | 交給 subagent 的任務說明 |
| Done check / finish condition<br>完成檢查 / 完成條件 | 能 pass 或 fail 的完成條件 |
| Session override<br>本次授權覆寫 | 「我去睡了」「跑到完」這類話，讓 agent 不再停下來問 |
| Escape hatch<br>逃生口 | 真的卡死時停下並寫原因，避免整晚亂改目標 |
| Decision log<br>決策紀錄 | `decisions.tsv`，每個決策一行 |
| Plateau<br>停滯 | 迴圈沒進展；要轉向，不能偷偷放寬完成條件 |
| Worktree / cloud subagent<br>工作樹 / 雲端子代理 | 同一 repo 的另一個工作目錄 / 在雲端 VM 跑、有自己分支的 subagent |
| Custom Mode<br>自訂模式 | Cursor 裡讓 `/poteto-mode` 每一輪都留在 context 的模式 |
| Panel<br>評審小組 | 多個不同廠商模型組成的評審或設計小組 |
| Base / graft<br>底稿 / 嫁接 | `/arena` 選出的底稿 / 從其他候選嫁接過來的好點子 |
| Slice / race arm<br>工作切片 / 賽跑分支 | `/swarm` 切出的獨立工作片 / 事先宣告選擇規則的賽跑分支 |
| Verification skill / feature map<br>驗證技能包 / 功能地圖 | 教 agent 像使用者一樣操作 app 並留證據的 skill / 它的功能索引 |
| Formal verification / counterexample<br>形式驗證 / 反例 | 用 TLA+ 或 Lean 4 確認一個性質在範圍內都成立 / 找到的反例步驟 |
| Statechart<br>狀態圖 | 從 TLA+ 模型畫出的 Mermaid 狀態圖，給 PM 和設計師看 |
| Blast radius<br>影響範圍 | 一個改動可能在 diff 以外弄壞什麼；用跑程式證明「它安全」所依賴的那個事實 |
| Merge-ready<br>可合併 | Babysit 的終點：衝突、review、CI 都處理完，但不合併 |
| Contiguous verified run<br>連續驗證段 | Shipping 只合併從底部連續驗證過的 PR |
| Autopilot-full / Autopilot-stack<br>全自動到合併 / 自動到驗證完 | 整排 PR 跑到合併 / 跑到驗證完、留給你合併 |
| `/bro`, `/ketchup`<br>白話重述 / 進度補課 | 把上一則回覆講成白話 / 告訴你離開後發生了什麼、哪些決定在等你 |

## The framework
*總架構：四個部分、七層、三個迴圈*

![fig_poteto_framework](/assets/blog/poteto-seven-layers/fig_poteto_framework.png){ .pb-diagram }
*我畫的總架構圖：七層出自她的演講（下面[第 12 條](https://x.com/poteto/status/2130046873268334977)），四個部分和每個 skill 放在哪裡是我的整理*

**Source:** her X posts, each linked in the lists below | X post, 2026-12-03 | [no-prose](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/no-prose/SKILL.md) | [pstack guide](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/README.md)

Most agent-facing text is a liability. Enforce what can be enforced in code, and keep the rest only if a blinded eval shows it helps.

!!! note "中譯"

    大部分寫給 agent 看的文字是負債。能用程式強制的就用程式強制，剩下的文字只有在盲測證明有幫助時才留下。

Everything she has posted and packaged fits one system with four parts. The posts, folded below, are tagged with the part they belong to.

1. **What you bring.** A prompt with a goal, a done check and the right words. You can only ask for what you can name.
2. **The stack.** Seven layers check every change, from codebase shape down to agent judgment. The higher a rule sits, the less it depends on anyone reading it. Human review sits outside the ranking.
3. **The loops.** `/correct` moves a repeated mistake up the stack, `/no-prose` prunes the text in layer 7, and the Eval playbook decides which text stays.
4. **The task flow.** `/poteto-mode` routes each task through understand, design, build, verify and ship, and the stack supplies the checks at each step.

!!! note "中譯"

    她發過的貼文和 pstack 裡的東西，可以收成一個四部分的系統。下面折疊的貼文清單，每條都標了屬於哪一部分。

    1. **你帶來什麼。** prompt 要有目標、完成檢查、對的詞。你叫不出名字的東西，就要求不到。
    2. **七層堆疊。** 每個改動都經過七層檢查，從 codebase 形狀到最後的 agent 判斷。規則放得越高，越不需要有人讀它。人工 review 不在排名裡。
    3. **三個迴圈。** `/correct` 把反覆出現的錯往上層修，`/no-prose` 修剪第 7 層的文字，Eval playbook 決定哪些文字留下。
    4. **任務流程。** `/poteto-mode` 帶每個任務走過理解、設計、建置、驗證、出貨，每一步的檢查都由七層提供。

| Part | Question it answers | pstack pieces | Posts below | 中譯 |
|---|---|---|---|---|
| 1 What you bring | What can I ask for? | the five-part prompt, `/in-your-own-words`, `/reframe`, `/sharpen` | [8](https://x.com/poteto/status/2128224903812006072), [16](https://x.com/poteto/status/2104744961904394699), [22](https://x.com/poteto/status/2126754224843473374), [23](https://x.com/poteto/status/2127183911050690606) | 我能要求什麼？ |
| 2 The stack | Where should a rule live? | `/architect`, types, lints, `/tdd`, formal verification skills, verification skill, CI | [1](https://x.com/poteto/status/2089067865098113024), [4](https://x.com/poteto/status/2110149626133438732), [6](https://x.com/poteto/status/2111133080526495985), [10](https://x.com/poteto/status/2129498256610832769), [12](https://x.com/poteto/status/2130046873268334977), [13](https://x.com/poteto/status/2130101150418346219), [17](https://x.com/poteto/status/2109699980248408574), [18](https://x.com/poteto/status/2117043478140276847), [20](https://x.com/poteto/status/2118416074601545968), [21](https://x.com/poteto/status/2121646643124809848) | 一條規則該放在哪一層？ |
| 3 The loops | How does a rule move up, or die? | `/correct`, `/no-prose`, Eval playbook, `/reflect` | [2](https://x.com/poteto/status/2093182292915298366), [3](https://x.com/poteto/status/2094287476840124811), [5](https://x.com/poteto/status/2110161793331208527), [7](https://x.com/poteto/status/2126374995098288438), [9](https://x.com/poteto/status/2128593148456898836), [11](https://x.com/poteto/status/2129636897622516071), [14](https://x.com/poteto/status/2065261102888575028), [15](https://x.com/poteto/status/2090546476464451907) | 規則怎麼往上移，或被刪掉？ |
| 4 The task flow | How does one task run? | `/poteto-mode`, 22 playbooks, overnight loop | guide 02 to 07, [19](https://x.com/poteto/status/2117437607940681849) | 一個任務怎麼跑完？ |

??? quote "Her posts 1 to 13, one line each, newest last (click to open)"

    1. Order of value for a correction: eliminate by architecture, then a lint or test in CI, then a skill or rule, then human review, last. ([2026-08-17](https://x.com/poteto/status/2089067865098113024)) → *Part 2, the order*
    2. Start with zero skills. Add only the ones that measurably make the agent better, and compare them scientifically. ([2026-08-28](https://x.com/poteto/status/2093182292915298366)) → *Part 3, Eval*
    3. The best memory is the one you did not need. A memory that says "use X, not Y" should be a lint against Y plus a finished migration. ([2026-08-31](https://x.com/poteto/status/2094287476840124811)) → *Part 3, `/correct` to layer 2*
    4. Delete most code comments. Agents copy what exists, so a workaround comment spreads like a weed. ([2026-10-14](https://x.com/poteto/status/2110149626133438732)) → *Part 2, layer 1*
    5. For a migration, add a lint that blocks new uses of the old pattern, then rewrite the rest. Never a deprecation comment. ([2026-10-14](https://x.com/poteto/status/2110161793331208527)) → *Part 3, `/correct` to layer 2*
    6. Inverse pyramid of effort: codebase improvements, then static analysis, then prose used minimally (keep a verification skill), then human review. ([2026-10-17](https://x.com/poteto/status/2111133080526495985)) → *Part 2, the order*
    7. Agents may update a skill when they fix something stale. Any other skill change runs an eval first. ([2026-11-28](https://x.com/poteto/status/2126374995098288438)) → *Part 3, Eval*
    8. "learn new words. you can only ask for what you can imagine" ([2026-12-03](https://x.com/poteto/status/2128224903812006072)) → *Part 1*
    9. Most if not all unstructured text in a codebase is a liability. Evals may show it hurts. Make it obvious in code so no text is needed. ([2026-12-04](https://x.com/poteto/status/2128593148456898836)) → *Part 3, `/no-prose`*
    10. Deterministic constraints and guardrails cost far fewer tokens than a pile of rules and skills. ([2026-12-06](https://x.com/poteto/status/2129498256610832769)) → *Part 2, why the order*
    11. Eval whether ADRs help or hurt your agents. ([2026-12-07](https://x.com/poteto/status/2129636897622516071)) → *Part 3, Eval*
    12. Seven layers, from her [AIE talk "All Code Is Slop (Except Mine)"](https://www.youtube.com/watch?v=O_zcc6Xl12g): codebase shape, static analysis, testing, formal methods, runtime, feedback loop (CI gates, evals), and last agent judgment (rules, skills, prompts, review), "only for things no tool above can decide". That last sliver must be eval-ed. ([2026-12-08](https://x.com/poteto/status/2130046873268334977)) → *Part 2, the seven layers*
    13. Models will absorb more of the harness, so treat rules and skills as temporary bugfixes for model behavior. The codebase is the team's shared memory: deterministic checks hold the same bar for every builder, however they prompt. ([2026-12-08](https://x.com/poteto/status/2130075631274623336), [2026-12-08](https://x.com/poteto/status/2130101150418346219)) → *Part 2, layer 7 and layer 1*

    !!! note "中譯"

        她的貼文，每條一句，越後面越新：

        1. 修正的價值順序：用架構消除 > CI 裡的 lint 或測試 > skill 或規則 > 人工 review（最後）。（[2026-08-17](https://x.com/poteto/status/2089067865098113024)） → *第二部分，順序*
        2. 從零個 skill 開始，只加量得出來讓 agent 變好的，用科學方法比。（[2026-08-28](https://x.com/poteto/status/2093182292915298366)） → *第三部分，Eval*
        3. 最好的記憶是你不需要的記憶。一條「用 X 不要用 Y」的記憶，應該變成一條擋 Y 的 lint，再把遷移做完。（[2026-08-31](https://x.com/poteto/status/2094287476840124811)） → *第三部分，`/correct` 修到第 2 層*
        4. 刪掉大部分程式註解。agent 會複製已有的東西，一條 workaround 註解會像雜草一樣擴散。（[2026-10-14](https://x.com/poteto/status/2110149626133438732)） → *第二部分，第 1 層*
        5. 遷移時先加一條擋新用法的 lint，再改寫剩下的；不要寫 deprecation 註解。（[2026-10-14](https://x.com/poteto/status/2110161793331208527)） → *第三部分，`/correct` 修到第 2 層*
        6. 倒金字塔：先改善 codebase，再靜態分析，文字最少量（但要留一個 verification skill），最後才是人工 review。（[2026-10-17](https://x.com/poteto/status/2111133080526495985)） → *第二部分，順序*
        7. agent 修過時內容時可以直接改 skill；其他 skill 改動要先跑 eval。（[2026-11-28](https://x.com/poteto/status/2126374995098288438)） → *第三部分，Eval*
        8. 「學新詞彙。你只能要求你想像得到的東西。」（[2026-12-03](https://x.com/poteto/status/2128224903812006072)） → *第一部分*
        9. codebase 裡大部分（甚至全部）非結構化文字是負債；eval 可能顯示它反而有害。讓程式本身說明白，就不需要文字。（[2026-12-04](https://x.com/poteto/status/2128593148456898836)） → *第三部分，`/no-prose`*
        10. 確定性的限制和護欄，比一堆規則和 skill 省很多 token。（[2026-12-06](https://x.com/poteto/status/2129498256610832769)） → *第二部分，為什麼這樣排*
        11. 架構決策紀錄（ADR）對 agent 是幫忙還是扯後腿，也要 eval。（[2026-12-07](https://x.com/poteto/status/2129636897622516071)） → *第三部分，Eval*
        12. 七層，出自她在 [AIE 的演講 "All Code Is Slop (Except Mine)"](https://www.youtube.com/watch?v=O_zcc6Xl12g)：codebase 形狀、靜態分析、測試、形式驗證、runtime、回饋迴圈（CI gate、eval），最後才是 agent 的判斷（規則、skill、prompt、review），「只留給上面工具都決定不了的事」。這最後一小片也要做 eval。（[2026-12-08](https://x.com/poteto/status/2130046873268334977)） → *第二部分，七層本身*
        13. 模型會吸收越來越多 harness 的工作，所以規則和 skill 是修模型行為的暫時 bugfix。codebase 是團隊共用的記憶：確定性的檢查對每個寫 code 的人用同一條標準，不管他怎麼下 prompt。（[2026-12-08](https://x.com/poteto/status/2130075631274623336), [2026-12-08](https://x.com/poteto/status/2130101150418346219)） → *第二部分，第 7 層和第 1 層*

??? quote "Posts 14 to 24, added 2026-12-10, newest last (click to open)"

    14. Start with nothing: no plugins, skills or AGENTS.md. Prompt, watch the failure modes, codify the repeats into skills, or better, into lint rules or code structure. ([2026-06-12](https://x.com/poteto/status/2065261102888575028)) → *Part 3, `/correct` and Eval*
    15. "every team needs a gardener": someone watching the PR stream for smells. "every weed you pull becomes a rule, so it can't grow back." ([2026-08-21](https://x.com/poteto/status/2090546476464451907)) → *Part 3, `/correct`*
    16. "restate in your own words what you think my goals are and what the problem i'm trying to solve is", one of her most used prompts. pstack ships it as `/in-your-own-words`. ([2026-09-29](https://x.com/poteto/status/2104744961904394699)) → *Part 1*
    17. "your codebase is memory": every mistake you see agents make must become a constraint, or they keep repeating it. Better still, make the anti-pattern impossible. "forget rules and skills. you can add those later." ([2026-10-13](https://x.com/poteto/status/2109699980248408574)) → *Part 2, layer 1*
    18. Her game tibo.dog: a lint rule for every issue she found, a formal verification skill for each major system, context in file paths (code in `.hot.ts` files may not allocate), comments banned by a lint rule. ([2026-11-02](https://x.com/poteto/status/2117043478140276847)) → *Part 2, layers 1, 2 and 4*
    19. Adversarial reviews are "mostly a waste of tokens". Spend them on empirical plus formal verification; pstack now uses `/interrogate` less. ([2026-11-03](https://x.com/poteto/status/2117437607940681849)) → *Part 4, design*
    20. Formal methods prove the code matches a spec, not that the spec is right. Pair model checking with running the code, and layer it with guardrails and empirical checks. ([2026-11-06](https://x.com/poteto/status/2118416074601545968)) → *Part 2, layer 4*
    21. "quick fixes considered harmful": a bandaid gets copied by the next agent, so sometimes ask for the root cause fix even when it is more invasive. ([2026-11-15](https://x.com/poteto/status/2121646643124809848)) → *Part 2, layer 1*
    22. "your prompts should feel a little delusional": "make this 100x faster", "delete half the codebase without breaking anything". ([2026-11-29](https://x.com/poteto/status/2126754224843473374)) → *Part 1*
    23. Sprinkle "empirical(ly)" into prompts: "be empirical", "prove empirically". ([2026-11-30](https://x.com/poteto/status/2127183911050690606)) → *Part 1*
    24. "[centralized software factories are planned economies](https://x.com/poteto/status/2129382835240710394)" and "[bet on individual excellence instead](https://x.com/poteto/status/2129382835240710394)". ([2026-12-06](https://x.com/poteto/status/2129382835240710394)) → *The software factory debate*

    !!! note "中譯"

        2026-12-10 補收的貼文，越後面越新：

        14. 從零開始：不裝 plugin、不裝 skill，也不寫 AGENTS.md。直接下 prompt，觀察失敗模式，重複出現的才寫成 skill；更好的是寫成 lint 規則，或調整程式結構讓錯誤不可能發生。（[2026-06-12](https://x.com/poteto/status/2065261102888575028)） → *第三部分，`/correct` 和 Eval*
        15. 「每個團隊都需要一個園丁」：有人盯著流進 codebase 的 PR，注意各種壞味道。「每拔掉一根雜草，就把它變成一條規則，讓它長不回來。」（[2026-08-21](https://x.com/poteto/status/2090546476464451907)） → *第三部分，`/correct`*
        16. 「用你自己的話重述你認為我的目標是什麼、我想解決的問題是什麼」，她最常用的 prompt 之一。pstack 把它做成 `/in-your-own-words`。（[2026-09-29](https://x.com/poteto/status/2104744961904394699)） → *第一部分*
        17. 「你的 codebase 就是記憶」：看到 agent 犯的每個錯，都要變成一條限制，不然它會一直重複。更好的是讓那種反模式根本寫不出來。「先忘掉規則和 skill，那些之後再加。」（[2026-10-13](https://x.com/poteto/status/2109699980248408574)） → *第二部分，第 1 層*
        18. 她的遊戲 tibo.dog：每找到一個問題就加一條 lint 規則，每個主要系統一個形式驗證 skill，把上下文放進檔名（`.hot.ts` 檔裡的程式不准配置記憶體），註解由 lint 規則禁止。（[2026-11-02](https://x.com/poteto/status/2117043478140276847)） → *第二部分，第 1、2、4 層*
        19. 對抗式 review「大多是浪費 token」。把 token 花在實證加形式驗證上；pstack 已經減少使用 `/interrogate`。（[2026-11-03](https://x.com/poteto/status/2117437607940681849)） → *第四部分，設計*
        20. 形式驗證證明的是程式符合 spec，不是 spec 本身正確。model checking 要和實際跑程式配在一起，再跟護欄、實證檢查疊成多層。（[2026-11-06](https://x.com/poteto/status/2118416074601545968)） → *第二部分，第 4 層*
        21. 「快速修補有害」：創可貼式的修補會被下一個 agent 複製，所以有時要請它修根因，即使改動比較大。（[2026-11-15](https://x.com/poteto/status/2121646643124809848)） → *第二部分，第 1 層*
        22. 「你的 prompt 應該有點妄想」：「讓它快 100 倍」「刪掉一半的 codebase 而且什麼都不壞」。（[2026-11-29](https://x.com/poteto/status/2126754224843473374)） → *第一部分*
        23. 在 prompt 裡撒上「empirical(ly)」：「be empirical」「prove empirically」。（[2026-11-30](https://x.com/poteto/status/2127183911050690606)） → *第一部分*
        24. 「[集中式軟體工廠是計畫經濟](https://x.com/poteto/status/2129382835240710394)」，以及「[改押注在個人的卓越上](https://x.com/poteto/status/2129382835240710394)」。（[2026-12-06](https://x.com/poteto/status/2129382835240710394)） → *軟體工廠之爭*

pstack is how she packages this. It ships 60 skills (24 principles and 36 working skills), and `/poteto-mode` routes each task to one of 22 playbooks. The guide adds the reason human review sits outside the ranking: "A reviewer who must catch the same mistake on every PR is the problem this fixes."

!!! note "中譯"

    pstack 是她把這套做法打包的形式：60 個 skill（24 條原則、36 個工作 skill），`/poteto-mode` 把每個任務分派到 22 個 playbook 之一。guide 也說明了人工 review 為什麼不在排名裡：「同一個錯要 reviewer 每個 PR 都抓，這本身就是要修的問題。」

## The software factory debate
*軟體工廠之爭：為什麼這整套就是她的答案*

**Source:** [her posts on "software factory", 2026-11-06 to 2026-12-08](https://x.com/poteto) | [post 24](https://x.com/poteto/status/2129382835240710394)

![eno-reyes-factory-diagram](/assets/blog/poteto-seven-layers/eno-reyes-factory-diagram.jpg)
*賣工廠那一方的圖：Eno Reyes（Factory 公司）在 2026-11-07 的[討論串](https://x.com/poteto/status/2118904450106654888)裡貼的流程，訊號 → 分派 → Droid 建置 → 驗證 → 出貨與觀察，上面有人訂規則和自主等級 L1 到 L4*

![poteto-inverse-pyramid](/assets/blog/poteto-seven-layers/poteto-inverse-pyramid.png)
*poteto 的倒金字塔：codebase、靜態分析、驗證、文字，最後才是人工 review（同一串討論）*

In November and December 2026 a debate ran on X over "software factories": systems, often sold by vendors, that turn signals into shipped code with agents. Her position, in her words:

1. **The term is empty.** An earlier post, 2026-11-06: "[hot take: you don't need a software factory, and i don't love the term. it's just marketing](https://x.com/poteto/status/2118613050462728659)" and "[all you need is good software engineering and investing your tokens in the right places. the more deterministic the better (and token efficient)](https://x.com/poteto/status/2118613050462728659)". A month later it is "[a term that has been so semantically diffused to become a meaningless weasel word.](https://x.com/poteto/status/2130046873268334977)" Also: "[it is the web 2.0 of the agentic era](https://x.com/poteto/status/2129695258489590050)", and "[so is vim a software factory?](https://x.com/poteto/status/2130072941622677553)"
2. **Talk about techniques instead.** "[most of these techniques push agent judgment into determinism, leading to more predictable results, and much more token efficiency as your codebase governs itself. and it doesn't lock you into any vendor's proprietary products, since it's code you own yourself.](https://x.com/poteto/status/2130046873268334977)" Her list of those techniques, sorted into the seven layers, is in [Terms first](#her-technique-list-layer-by-layer). She closes the post with: *[the best "factories" are the ones you build and design yourself with your own code!](https://x.com/poteto/status/2130046873268334977)*
3. **Centralized factories carry old habits.** "[centralized factories are for teams that want to bring their pre-agent bureaucracy into their agentic era](https://x.com/poteto/status/2129698467220197418)". And "[the floor is rising, but so is the ceiling](https://x.com/poteto/status/2129698467220197418)". Her shortest version, 2026-12-06: "[centralized software factories are planned economies](https://x.com/poteto/status/2129382835240710394)" and "[bet on individual excellence instead](https://x.com/poteto/status/2129382835240710394)" ([post 24](https://x.com/poteto/status/2129382835240710394)).
4. **Culture decides as much as tools.** "[for example the idea that every engineer gets a strict $100 a month token budget, not giving them the best tools or severely restricting what those tools can do (IT jail) will only result in a failed AI transformation.](https://x.com/poteto/status/2130176937515450725)" And "[true AI transformation imo is as much about this culture change as it is with adopting the technology](https://x.com/poteto/status/2130176937515450725)".
5. **Receipts.** "[the grok bot team (not just me) merged 11k PRs last month, and we release a new stable version of the client at least once a day.](https://x.com/poteto/status/2118904450106654888)" It is "[not a dark factory with no humans involved, or a centralized one where the process is very structured.](https://x.com/poteto/status/2118904450106654888)" The talk's description gives "[11,000 pull requests in one month, with a revert rate around 0.5%.](https://www.youtube.com/watch?v=O_zcc6Xl12g)"
6. **Old tools, new time.** "[fundamentally these are tools we’ve had but never had the time to explore and deploy, until now!](https://x.com/poteto/status/2118904450106654888)"

!!! note "中譯"

    2026 年 11、12 月，X 上在吵「軟體工廠」：用 agent 把各種訊號（工單、警報、使用者回報）自動變成上線程式的系統，常常是廠商在賣。她的立場，用她的話：

    1. **這個詞是空的。** 她較早的一篇，2026-11-06：「[說個可能不受歡迎的看法：你不需要軟體工廠，我也不喜歡這個詞，它只是行銷](https://x.com/poteto/status/2118613050462728659)」，以及「[你需要的只是好的軟體工程，把 token 花在對的地方。越確定性越好（也越省 token）](https://x.com/poteto/status/2118613050462728659)」。一個月後，它是「[語意被稀釋到變成毫無意義的空話的詞](https://x.com/poteto/status/2130046873268334977)」。還有：「[它是 agent 時代的 web 2.0](https://x.com/poteto/status/2129695258489590050)」，以及「[那 vim 也算軟體工廠嗎？](https://x.com/poteto/status/2130072941622677553)」
    2. **改談具體技巧。**「[這些技巧大多把 agent 的判斷推向確定性，結果更可預測，而且 codebase 自己管自己，token 效率高很多。它也不會把你綁在任何廠商的專有產品上，因為那是你自己擁有的程式碼。](https://x.com/poteto/status/2130046873268334977)」她把這些技巧分到七層的清單，在[先懂名詞](#her-technique-list-layer-by-layer)。她的結尾：*[最好的「工廠」，是你用自己的程式碼親手打造和設計的那一個！](https://x.com/poteto/status/2130046873268334977)*
    3. **集中式工廠帶著舊習慣。**「[集中式工廠是給想把 agent 之前的官僚流程帶進 agent 時代的團隊用的](https://x.com/poteto/status/2129698467220197418)」。還有「[底線在上升，天花板也在上升](https://x.com/poteto/status/2129698467220197418)」。她最短的版本，2026-12-06：「[集中式軟體工廠是計畫經濟](https://x.com/poteto/status/2129382835240710394)」，以及「[改押注在個人的卓越上](https://x.com/poteto/status/2129382835240710394)」（[第 24 條](https://x.com/poteto/status/2129382835240710394)）。
    4. **文化跟工具一樣關鍵。**「[例如每個工程師每月嚴格只有 100 美元 token 預算、不給最好的工具，或嚴重限制工具能做的事（IT 監獄），只會讓 AI 轉型失敗。](https://x.com/poteto/status/2130176937515450725)」還有「[我認為真正的 AI 轉型，文化改變和採用技術一樣重要](https://x.com/poteto/status/2130176937515450725)」。
    5. **拿出證據。**「[Grok Bot 團隊（不只我）上個月合併了 1.1 萬個 PR，客戶端每天至少出一個穩定版。](https://x.com/poteto/status/2118904450106654888)」它「[不是沒有人參與的黑暗工廠，也不是流程高度結構化的集中式工廠](https://x.com/poteto/status/2118904450106654888)」。演講的介紹寫著「[一個月 11,000 個 PR，revert 率約 0.5%](https://www.youtube.com/watch?v=O_zcc6Xl12g)」。
    6. **舊工具，現在終於有時間用。**「[這些其實是我們一直都有、但從來沒時間研究和部署的工具，直到現在！](https://x.com/poteto/status/2118904450106654888)」

How the two pictures line up (my reading, not hers): the vendor diagram is a pipeline, the order in which work moves. Her stack says where the checks inside that pipeline should live, and that most of them should be code you own rather than a product you buy. The "Validate" column in the vendor picture is her layers 2 to 6.

!!! note "中譯"

    兩張圖怎麼對起來（我的解讀，不是她的話）：廠商的圖是一條流水線，講工作依什麼順序移動。她的七層講的是流水線裡的檢查該放在哪，而且大部分應該是你自己擁有的程式碼，不是買來的產品。廠商圖裡的「Validate」那一欄，就是她的第 2 到 6 層。

In an interview, this debate becomes a question of its own: see [build or buy a software factory](../agent-harness-design-frame/#follow-up-build-or-buy-a-software-factory).

!!! note "中譯"

    面試時這場爭論本身就可能是一題：見 [自己做還是買軟體工廠](../agent-harness-design-frame/#follow-up-build-or-buy-a-software-factory)。

## Part 1 · What you bring
*第一部分：你帶來什麼*

**Source:** [guide 02](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/02-poteto-mode.md) | posts [16](https://x.com/poteto/status/2104744961904394699), [22](https://x.com/poteto/status/2126754224843473374), [23](https://x.com/poteto/status/2127183911050690606)

A useful prompt carries up to five things:

1. The goal.
2. The done check ("It must be able to pass or fail").
3. The proof you want to see (real command output, a video, the stored value, a before-and-after number).
4. What you already know (a symptom, a repro step, a log line).
5. The real constraints ("repro first", "don't change any code yet", "zero behavior change", "let me review before proceeding").

Leave out the how, including a list of skills. Leave out your theory of the cause at first: "A stated guess narrows the search to wherever you pointed." Let the agent restate the problem first. Say "new task" when you switch subjects, or a mode mid-Feature "tends to treat your question as the next feature step".

!!! note "中譯"

    好的 prompt 最多帶五件事：

    1. 目標。
    2. 完成檢查（「要能 pass 或 fail」）。
    3. 想看的證據（真的指令輸出、影片、寫進去的值、前後數字）。
    4. 已知資訊（症狀、重現步驟、log）。
    5. 真正的限制（「先重現」「先不要改 code」「零行為改變」「讓我先 review」）。

    不要寫怎麼做，也不要列一串 skill。一開始不要寫你猜的原因：「說出來的猜測會把搜尋範圍縮到你指的地方。」先讓 agent 用自己的話重述問題。換題目時說 "new task"，不然還在 Feature 流程中的 mode「容易把你的問題當成下一個功能步驟」。

Three of her posts are prompts she uses herself:

1. **Restate first.** "restate in your own words what you think my goals are and what the problem i'm trying to solve is". She called it "one of my most used prompts", and added: "just yap for 10 minutes over voice and then ask it to restate the problem and your goals" ([post 16](https://x.com/poteto/status/2104744961904394699)). pstack ships it as `/in-your-own-words`; [guide 02](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/02-poteto-mode.md) explains why: "A misreading shows up in the restatement, before any code exists."
2. **Aim high.** "your prompts should feel a little delusional": "make this 100x faster", "delete half the codebase without breaking anything", "turn every bug we've ever fixed into a property test", "find all implicit invariants, formally prove them or find counterexamples" ([post 22](https://x.com/poteto/status/2126754224843473374)).
3. **Ask for evidence.** "it’s kind of a cheat code to sprinkle in “empirical(ly)” into your prompts": "be empirical", "prove empirically" ([post 23](https://x.com/poteto/status/2127183911050690606)).

A delusional goal still needs the done check from the list above, or there is no way to tell whether it was met (my reading, not hers).

!!! note "中譯"

    她有三條貼文，是她自己在用的 prompt：

    1. **先重述。**「用你自己的話重述你認為我的目標是什麼、我想解決的問題是什麼」。她說這是「我最近最常用的 prompt 之一」，還補了一句：「用語音隨便講 10 分鐘，再叫它重述問題和你的目標」（[第 16 條](https://x.com/poteto/status/2104744961904394699)）。pstack 把它做成 `/in-your-own-words`；[guide 02](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/02-poteto-mode.md) 說明原因：「理解錯了會在重述裡露出來，那時還沒有任何程式碼。」
    2. **目標放大。**「你的 prompt 應該有點妄想」：「讓它快 100 倍」「刪掉一半的 codebase 而且什麼都不壞」「把我們修過的每個 bug 都變成 property test」「找出所有隱含的不變量，形式證明它們，或找出反例」（[第 22 條](https://x.com/poteto/status/2126754224843473374)）。
    3. **要證據。**「在 prompt 裡撒上『empirical(ly)』有點像作弊碼」：「be empirical」「prove empirically」（[第 23 條](https://x.com/poteto/status/2127183911050690606)）。

    妄想的目標還是要配上面清單裡的完成檢查，不然無從判斷有沒有做到（這是我的解讀，不是她的話）。

The twelve words from her post are in [Terms first](#learn-new-words).

!!! note "中譯"

    她貼文裡的 12 個詞在[先懂名詞](#learn-new-words)。

## Part 2 · The stack
*第二部分：七層堆疊*

**Source:** [post 12](https://x.com/poteto/status/2130046873268334977) (2026-12-08, from [the AIE talk](https://www.youtube.com/watch?v=O_zcc6Xl12g)) | [correct/SKILL.md](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/correct/SKILL.md) | [guide 08](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/08-principles.md)

Layers 1 to 6 fail by themselves; layer 7 does nothing when an agent skips it. A rule goes in the highest layer that can hold it. Which pstack pieces and principles sit in each layer is my mapping; the post numbers refer to the list above.

!!! note "中譯"

    第 1 到 6 層違反了會自己失敗；第 7 層被 agent 跳過時什麼都不會發生。規則放在能承載它的最高層。每層放了哪些 pstack 工具和原則是我的對應，貼文編號對照上面的清單。

| Layer | What it stops | pstack pieces and principles | Posts | 中譯 |
|---|---|---|---|---|
| 1 Codebase shape | A change that looks right from one file but is wrong for the repo | `/architect`; Model the Domain, Migrate Callers Then Delete Legacy APIs, Separate Before Serializing Shared State; delete old ways, dead code and workaround comments an agent would copy | [4](https://x.com/poteto/status/2110149626133438732), 13 | | 架構讓錯的改法寫不出來：每份 state 一個 owner、舊做法刪乾淨、不留會被抄的註解 |
| 2 Static analysis | Bad states that still compile | Type System Discipline; a lint whose message names the replacement; fail only when a change adds more | [3](https://x.com/poteto/status/2094287476840124811), [5](https://x.com/poteto/status/2110161793331208527), 10 | | 型別和 lint 擋下；lint 訊息直接說要改用什麼 |
| 3 Testing | Behavior that breaks without anyone noticing | `/tdd`; Test Behavior, Not Implementation | | 測行為不測實作；行為壞了就失敗 |
| 4 Formal methods | Paths tests rarely reach: overlapping retries, a lock that expires mid-write | TLA+ and Lean 4 skills; the words liveness, deadlock freedom, linearizability | 12 | | 用 TLA+ 或 Lean 4 證明性質；Part 1 的 liveness、deadlock freedom、linearizability 就是這層的詞 |
| 5 Runtime | Bad input and half-finished steps in a running system | Boundary Discipline, Make Operations Idempotent | | 在系統邊界檢查輸入，步驟重跑幾次結果都一樣 |
| 6 Feedback loop | Regressions between changes | CI gates, evals, the verification skill, `/benchmark-checklist`; Prove It Works | CI、eval、verification skill 每次改動都重跑 |
| 7 Agent judgment | Only what no tool above can decide | rules, skills, prompts, review; must be eval-ed | [2](https://x.com/poteto/status/2093182292915298366), [9](https://x.com/poteto/status/2128593148456898836), [12](https://x.com/poteto/status/2130046873268334977), 13 | | 規則、skill、prompt；上面都判斷不了才用，而且要 eval；是修模型行為的暫時 bugfix |
| Outside: human review | A mistake no layer has caught yet | "A reviewer who must catch the same mistake on every PR is the problem this fixes." | [1](https://x.com/poteto/status/2089067865098113024), 6 | | 不在排名裡；同一個錯每個 PR 都要人抓，就是要修的問題 |

### Each layer, briefly
*每一層在做什麼*

**Source:** [correct/SKILL.md](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/correct/SKILL.md) | [guide 08](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/08-principles.md) | [guide 06](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/06-verify-and-ship.md)

1. **Codebase shape.** "Give each piece of state one owner and each task one supported way. Hide internals so the wrong import fails." Agents copy the nearest example, so whatever the repo makes easy is what they repeat.
2. **Static analysis.** Type System Discipline "makes illegal states unrepresentable." When bad code still compiles, a lint names the file, type or function to use instead, and fails only on new uses if the pattern is already common.
3. **Testing.** Test Behavior, Not Implementation "asserts what the code's users can observe, so a test fails when that behavior breaks and survives a change to the internals."
4. **Formal methods.** "Whether events can happen in a bad order suits a model checker over a small model of the design, and TLA+ is the default for that in any language." The property is shown failing on a broken variant first.
5. **Runtime.** Boundary Discipline "validates at the boundary and trusts internal types." Make Operations Idempotent "converges retries on the same end state."
6. **Feedback loop.** "Run the same command locally and in CI." Each new check is proven to fail on a real past mistake, and evals and the verification skill rerun on every change.
7. **Agent judgment.** "Write docs or agent rules last, only for judgment calls. Nothing fails when an agent skips them." She calls rules and skills temporary bugfixes for model behavior ([post 13](https://x.com/poteto/status/2130075631274623336)).

!!! note "中譯"

    1. **Codebase 形狀。**「每份 state 一個 owner，每件事一種支援的做法。把內部藏起來，讓錯的 import 直接失敗。」agent 會抄最近的範例，repo 讓什麼變簡單，它就重複什麼。
    2. **靜態分析。** Type System Discipline「讓非法狀態無法表示」。壞程式還能編譯過時，用 lint 點名該改用的檔案、型別或函式；壞模式已經普遍的話，只擋新增的用法。
    3. **測試。** Test Behavior, Not Implementation「斷言使用者看得到的行為：行為壞了測試就失敗，只改內部時測試照樣通過。」
    4. **形式驗證。**「事件會不會以壞的順序發生，適合用 model checker 檢查設計的小模型；不管什麼語言，預設都用 TLA+。」先讓性質在故意弄壞的版本上失敗。
    5. **Runtime。** Boundary Discipline「在邊界驗證，內部信任型別」。Make Operations Idempotent「重試幾次都收斂到同一個結果」。
    6. **回饋迴圈。**「本機和 CI 跑同一個指令。」每個新檢查都要證明它在真實的舊錯誤上會失敗；eval 和 verification skill 每次改動都重跑。
    7. **Agent 判斷。**「文件或 agent 規則最後才寫，只給判斷題。agent 跳過它們時，什麼都不會失敗。」她說規則和 skill 是修模型行為的暫時 bugfix（[第 13 條](https://x.com/poteto/status/2130075631274623336)）。

### Why this order
*為什麼這樣排*

Each step down depends more on someone reading text. A lint fails by itself; a rule in an instruction file fails silently ("Nothing fails when an agent skips them."). Agents copy the nearest example, so a workaround comment spreads ([post 4](https://x.com/poteto/status/2110149626133438732)). Deterministic checks cost fewer tokens than rules and skills ([post 10](https://x.com/poteto/status/2129498256610832769)), and they hold every builder to the same bar however they prompt ([post 13](https://x.com/poteto/status/2130101150418346219)).

!!! note "中譯"

    為什麼這樣排：越往下，越依賴有人讀文字。lint 自己會失敗；指示檔裡的規則被跳過時不會有任何聲音（「agent 跳過它時，什麼都不會失敗。」）。agent 會抄最近的範例，所以一條 workaround 註解會擴散（[第 4 條](https://x.com/poteto/status/2110149626133438732)）。確定性的檢查比規則和 skill 省 token（[第 10 條](https://x.com/poteto/status/2129498256610832769)），而且不管每個人怎麼下 prompt，都用同一條標準（[第 13 條](https://x.com/poteto/status/2130101150418346219)）。

### Examples from her posts
*她貼文裡的例子*

**Source:** posts [17](https://x.com/poteto/status/2109699980248408574), [18](https://x.com/poteto/status/2117043478140276847), [20](https://x.com/poteto/status/2118416074601545968), [21](https://x.com/poteto/status/2121646643124809848)

1. **Layer 1, the codebase is memory.** "yes, your codebase is a form of memory to agents! agents love extending what already exists." Every mistake an agent makes has to become a constraint, and "an even better direction is to refactor/rewrite your code such that agent anti-patterns become categorically impossible" ([post 17](https://x.com/poteto/status/2109699980248408574)).
2. **Layer 1, no bandaids.** "quick fixes considered harmful: you might be making your agents write worse code when you ask for the smallest or quickest possible change". The bandaid gets copied by the next agent, and "agents change this calculus. sometimes you want it to fix the root cause instead even if it’s more invasive" ([post 21](https://x.com/poteto/status/2121646643124809848)).
3. **Layers 1, 2 and 4 in one project.** Her game tibo.dog, about 1,150 PRs in four days ([post 18](https://x.com/poteto/status/2117043478140276847)):
    1. "every time i found an issue in the code i asked bot to make a lint rule against it"
    2. "i put context into the filepaths: code that runs every frame or every tick gets a .hot.ts extension, and a lint rule bans allocating in it (no object literals, closures, new, etc.), so the game loop creates almost no garbage and GC doesn't cause stutters"
    3. "there are many formal verification skills, one for each major system"
    4. "comments are banned by a lint rule. if code needs explaining, the fix is a better name or a test"
4. **Layer 4, what a proof does not cover.** Formal methods "cannot guarantee your code is bug free, only that it matches the spec under certain assumptions, and the specs come from what people want, not math." With TLA+ "the spec isn't your actual code so there's always a risk of drift", so "i tend to pair it with empirical verification (running the code) also to confirm it's real". Her summary is the stack itself: "constraints and guardrails (types, lint rules, api design, refactoring), empirical verification (tests, evals, real usage), and formal verification for the parts that really need it" ([post 20](https://x.com/poteto/status/2118416074601545968)).

!!! note "中譯"

    1. **第 1 層：codebase 就是記憶。**「沒錯，codebase 對 agent 來說是一種記憶！agent 很愛擴充已經存在的東西。」agent 犯的每個錯都要變成一條限制，而且「更好的方向是重構或重寫程式，讓 agent 的反模式根本不可能出現」（[第 17 條](https://x.com/poteto/status/2109699980248408574)）。
    2. **第 1 層：不要創可貼。**「快速修補有害：你要求最小或最快的改動時，可能正在讓 agent 寫出更差的程式」。創可貼會被下一個 agent 複製，而「agent 改變了這筆帳。有時你會想讓它修根因，即使改動比較大」（[第 21 條](https://x.com/poteto/status/2121646643124809848)）。
    3. **一個專案用到第 1、2、4 層。** 她的遊戲 tibo.dog，四天大約 1,150 個 PR（[第 18 條](https://x.com/poteto/status/2117043478140276847)）：
        1. 「每次在程式裡發現問題，我就請 bot 加一條擋它的 lint 規則」
        2. 「我把上下文放進檔案路徑：每一幀或每個 tick 都會跑的程式用 .hot.ts 副檔名，lint 規則禁止在裡面配置記憶體（不准物件字面值、closure、new 等），所以遊戲迴圈幾乎不產生垃圾，GC 不會造成卡頓」
        3. 「有很多形式驗證 skill，每個主要系統一個」
        4. 「註解由 lint 規則禁止。程式需要解釋的話，解法是更好的命名或一個測試」
    4. **第 4 層：證明涵蓋不到什麼。** 形式驗證「不能保證程式沒有 bug，只能保證在某些假設下符合 spec，而 spec 來自人想要什麼，不是數學。」用 TLA+ 時「spec 不是你真正的程式，所以永遠有漂移的風險」，所以「我通常會再配上實證驗證（實際跑程式），確認問題是真的」。她的結論就是這整個堆疊：「限制和護欄（型別、lint 規則、API 設計、重構）、實證驗證（測試、eval、真實使用），以及只對真正需要的部分做形式驗證」（[第 20 條](https://x.com/poteto/status/2118416074601545968)）。

### Examples from the AIE talk
*AIE 演講裡的例子*

**Source:** [AIE talk transcript](https://www.youtube.com/watch?v=O_zcc6Xl12g) ("All Code Is Slop (Except Mine)", YouTube automatic captions; times link to the video)

The talk draws the inverse pyramid in bands: two deterministic layers (API design, architecture and refactoring; lint rules, type systems, compilers and tests), then runtime and formal verification, then "a little bit of prose". The seven layers above are the list she "extracted from my AIE talk" in her 2026-12-08 post.

1. **Ban what needs nuance (layer 1).** "anything that requires nuance to use well often leads to slop" [5:15](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=315s). Dune, the client framework of Grok Bot, bans React's `useEffect` in product code and allows it only inside some Dune APIs, so "this problem has now been categorically eliminated, and we never need to catch that during code review again" [5:55](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=355s).
2. **Context through directory structure (layer 2).** In Cursor, agents imported main thread code into the renderer, which caused long tasks and jank. Grok Bot keeps the Electron renderer and main code in two top-level directories, and imports between them "are forbidden or banned by our dependency graph analyzer and some lint rules" [6:36](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=396s).
3. **Markdown as an excuse (layer 7).** Agents use docs, comments, rules or skills "as a place to write down their justifications for not doing the right thing", and "they'll over rotate on some small correction that you made" [6:57](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=417s).
4. **Ban comments (layer 1).** "we decided to just ban 99% of comments", because they go stale, give an agent "an escape hatch to justify not doing the right thing", and "they're not enforceable" [8:22](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=502s).
5. **Lint messages that point at the root cause (layer 2).** Their lint rules give error messages "telling the agent to fix the root cause" instead of patching around it [9:02](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=542s).
6. **Review shrinks (outside the ranking).** Turn every correction into a check often enough and there is nothing left to review, so agents merge most of their own PRs [9:23](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=563s). "our code review process has now really shrunk into looking at verification artifacts instead": videos, screenshots, diagrams, formal verification [9:45](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=585s).
7. **Verification takes the tokens (layer 6).** She quotes Cindy, who "says that 70% of her daily tokens go into verification" [11:53](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=713s), and adds "most of my token usage goes to verification" [12:13](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=733s).
8. **Automate last.** "start with a lint rule to prevent new occurrences of anti-patterns and then clean up those old patterns as well". Then "if your inner coding loop produces slop, then automating that loop just produces more slop" [15:21](https://www.youtube.com/watch?v=O_zcc6Xl12g&t=921s).

!!! note "中譯"

    演講裡的倒金字塔分成幾段：兩層確定性的（API 設計、架構、重構；lint 規則、型別系統、編譯器、測試），接著是 runtime 和形式驗證，最後是「一點點文字」。上面的七層，是她在 2026-12-08 貼文裡「從我的 AIE 演講整理出來」的清單。

    1. **禁止需要拿捏分寸的東西（第 1 層）。**「凡是需要拿捏分寸才用得好的東西，常常會變成 slop」。Grok Bot 的客戶端框架 Dune 在產品程式裡禁用 React 的 `useEffect`，只准在部分 Dune API 內部使用，所以「這個問題從類別上被消除了，code review 再也不用抓它」。
    2. **用目錄結構傳遞上下文（第 2 層）。** 在 Cursor 時，agent 會把 main thread 的程式 import 進 renderer，造成長任務和卡頓。Grok Bot 把 Electron 的 renderer 和 main 放在兩個頂層目錄，兩者之間的 import「被我們的相依圖分析器和幾條 lint 規則禁止」。
    3. **把 Markdown 當藉口（第 7 層）。** agent 會把文件、註解、規則或 skill「當成寫下自己為什麼不做對的事的理由的地方」，而且「會對你一個小小的修正矯枉過正」。
    4. **禁止註解（第 1 層）。**「我們決定直接禁掉 99% 的註解」，因為註解容易過時，給 agent「一個逃生口，讓它為不做對的事找理由」，而且「註解沒辦法強制」。
    5. **lint 訊息直接指向根因（第 2 層）。** 他們的 lint 規則錯誤訊息「告訴 agent 去修根因」，而不是繞過去。
    6. **review 變少（不在排名裡）。** 把每次修正都變成檢查，做到夠多次之後就沒什麼好 review 的，agent 可以自己合併大部分 PR。「我們的 code review 已經縮成只看驗證產物」：影片、截圖、圖、形式驗證結果。
    7. **token 花在驗證上（第 6 層）。** 她引用 Cindy 的話：「她每天 70% 的 token 花在驗證上」，並說「我大部分的 token 也花在驗證上」。
    8. **自動化放最後。**「先加一條 lint 規則擋住反模式的新用法，再把舊的清掉」。然後「如果你內層的寫 code 迴圈產出 slop，把它自動化只會產出更多 slop」。

## Part 3 · The loops
*第三部分：三個迴圈*

The stack is not set once. Three loops move rules across it: `/correct` starts from mistakes and moves each class up, `/no-prose` starts from the text in layer 7 and deletes or converts it, and the Eval playbook is the test both use before text stays.

!!! note "中譯"

    七層不是設定一次就好。三個迴圈讓規則在層之間移動：`/correct` 從錯誤出發，把每類錯往上層修；`/no-prose` 從第 7 層的文字出發，刪掉或改成檢查；Eval playbook 是兩者決定文字能不能留下時用的測驗。

### Method 1: `/correct`
*方法一：同一個錯不要糾正第二次*

**Source:** [correct/SKILL.md](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/correct/SKILL.md) | [guide 09](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/09-make-it-yours.md#fix-the-environment-with-correct)

"Assume every contributor is an agent that sees only the files it opened, copies the nearest example, and takes the shortest path that compiles. Design the repo so a change that looks right from one file is right for the whole repo."

!!! note "中譯"

    「假設每個貢獻者都是 agent：它只看自己打開的檔案、複製最近的範例、走能編譯過的最短路徑。把 repo 設計成：從一個檔案看起來對的改動，對整個 repo 也是對的。」

1. **Find the mistake classes.** Read recent commits, reverts, review comments, agent instruction files and comments that explain workarounds. "A class counts once it has happened twice."
2. **Fix each class at the highest level that works.**
    1. Architecture: one owner per piece of state, one supported way per task, hide internals so the wrong import fails, one source of truth instead of hand-synced lists, delete old ways and dead code an agent would copy.
    2. Types, so the bad state can't be written. If bad code still compiles, a lint or CI check "whose error names the file, type, or function to use instead". "If the pattern is already common, fail only when a change adds more."
    3. Test the behavior. Fix or delete tests that pass when the behavior breaks, or fail when only internals change.
    4. Docs or agent rules last, only for judgment calls. "Nothing fails when an agent skips them."
3. **Fix and prove.** Most frequent classes first, one commit each. "Prove each new check fails on a real past mistake." Same command locally and in CI. Exceptions go on the offending line "with a reason, an expiry date, and a human's approval."
4. **Keep the rule table.** A table in the agent instruction file pairs each rule with what enforces it. A rule that exists, is not enforced and gets broken again is a repeat: fix it at the highest level that works, in the same change. "Drop a rule once its mistake can't happen."

The reply lists each class with its evidence, the level picked, and why a higher level didn't work.

!!! note "中譯"

    1. **找錯誤類別。** 讀最近的 commit、revert、review 留言、agent 指示檔、解釋 workaround 的註解，把錯誤分組。「一個類別發生兩次才算數。」
    2. **在最高的那一層修。**
        1. 架構：每份 state 一個 owner，每件事一種做法；把內部藏起來，讓錯的 import 直接失敗；手動同步的清單改成單一來源；刪掉 agent 會去複製的舊做法和死碼。
        2. 型別：讓壞的狀態寫不出來。還能編譯過的話，加 lint 或 CI 檢查，「錯誤訊息點名要改用哪個檔案、型別或函式」。「如果壞模式已經很普遍，只在改動讓它變多時才失敗。」
        3. 測試行為：修掉或刪掉「行為壞了還會過」或「只改內部就失敗」的測試。
        4. 文件或 agent 規則最後才用，只給判斷題。「agent 跳過它時，什麼都不會失敗。」
    3. **修並證明。** 最常見的類別先修，一類一個 commit。「每個新檢查都要證明它在一個真實的舊錯誤上會失敗。」本機和 CI 跑同一個指令。例外寫在出問題的那一行，「附理由、到期日和人的核准」。
    4. **規則表。** 在 agent 指示檔放一張表，每條規則配上強制它的東西。規則已經在、沒人強制、又被犯了，就是 repeat：在同一個改動裡修到最高可行的那一層。「錯誤不可能再發生時，刪掉那條規則。」

    回覆要列出每個類別的證據、選了哪一層、為什麼更高的層做不到。

Two older posts describe the same loop. "start with nothing. don’t download any  plugins or skills. no AGENTS.md either. just prompt and observe the failure modes. codify them into skills when they repeat. even better, write lint rules or structure your codebase so certain mistakes are impossible." ([post 14](https://x.com/poteto/status/2065261102888575028)). And "every team needs a gardener", someone noticing "the third isRecord this week, the lint suppressions creeping like ivy": "every weed you pull becomes a rule, so it can't grow back. without that, it's just whatever grew." ([post 15](https://x.com/poteto/status/2090546476464451907)).

!!! note "中譯"

    兩條更早的貼文講的是同一個迴圈。「從零開始。不要下載任何 plugin 或 skill，也不要 AGENTS.md。直接下 prompt，觀察失敗模式。重複出現時再寫成 skill。更好的是寫 lint 規則，或調整 codebase 結構，讓某些錯不可能發生。」（[第 14 條](https://x.com/poteto/status/2065261102888575028)）。還有「每個團隊都需要一個園丁」，有人注意到「這週第三個 isRecord、像常春藤一樣蔓延的 lint 抑制」：「每拔掉一根雜草，就把它變成一條規則，讓它長不回來。沒有這一步，就只是隨便長出來的東西。」（[第 15 條](https://x.com/poteto/status/2090546476464451907)）。


### Method 2: `/no-prose`
*方法二：由上往下清文字*

**Source:** [no-prose/SKILL.md](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/no-prose/SKILL.md) | [guide 09](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/09-make-it-yours.md#prune-agent-facing-prose-with-no-prose)

"`/correct` starts from recurring agent mistakes and encodes fixes. `/no-prose` audits existing docs, rules, and skills top-down and deletes prose that fails blinded ablation."

!!! note "中譯"

    「`/correct` 從反覆出現的 agent 錯誤出發，把修法寫成程式。`/no-prose` 由上往下審現有的文件、規則和 skill，刪掉沒通過盲測消融的文字。」

1. **Inventory and classify.** List every agent-facing file in scope; for multi-file audits record byte sizes before and after. "Classify each individual claim, not just whole files": restates code or types, mechanically enforceable, or irreducible judgment call.
2. **Enforce first and delete dead prose.**
    1. Delete claims that restate code, types, package scripts or rules an existing check already enforces.
    2. Convert enforceable claims into types, lints whose message names the replacement, or tests. Verify each check fails on a real violation, then delete the prose. "Never leave duplicate prose beside the check."
    3. "Keep operational, risk, and policy guardrails until real enforcing code exists and passes verification."
    4. Shrink always-on root files to concise survivors no check can catch; move task-specific judgment into on-demand skills or path-scoped rules.
3. **Blinded ablation on surviving prose**, following the Eval playbook.
    1. One or two real tasks with an objective rubric and automated probe tests.
    2. "Pre-register the prune rule before running any arm", for example drop the larger text set unless its median beats the smaller by at least 2 points with no probe regressions.
    3. Three fresh isolated replicates per condition. A: full instructions and skills. B: domain-only instructions. C: minimal root instructions, zero skills, zero extra docs.
    4. Audit raw transcripts for files actually opened and for leaks across conditions.
    5. Grade blinded diffs and artifacts only: strip branch names, commit SHAs and agent notes first, then score with probe tests plus a judge model from another vendor, swapping order in pairwise comparisons.
4. **Report, prune by the rule, and encode failures.** A scorecard with medians, replicate spreads, probe pass rates and byte sizes before and after; every doc never opened; every leak. "Never rationalize keeping prose that missed the bar." Recurring failures become a test, type or lint, not new prose.

If no prose survives step 2, skip the ablation.

!!! note "中譯"

    1. **盤點分類。** 列出範圍內每個給 agent 看的檔案；審多個檔案時記下前後位元組數。「逐條主張分類，不只是整份檔案分類」：重述程式或型別、可機械化強制、無法化約的判斷題。
    2. **先強制，刪死文字。**
        1. 刪掉重述程式、型別、package script，或既有檢查已經擋住的主張。
        2. 可強制的改成型別、lint（訊息點名替代品）或測試；確認檢查在真的違規上會失敗，再刪文字。「不要讓重複的文字留在檢查旁邊。」
        3. 「營運、風險、政策類的護欄，要等真的強制程式存在並通過驗證才刪。」
        4. always-on 根檔案縮到檢查抓不到的精簡規則；只跟特定任務有關的判斷移到 on-demand 的 skill 或 path-scoped rule。
    3. **剩下的文字跑盲測消融**，照 Eval playbook。
        1. 一到兩個真實任務，有客觀評分和自動探針測試。
        2. 「任何一組開跑前先登記刪除規則」，例如大的文字集合中位數沒贏小的至少 2 分、且探針沒退步，就刪大的。
        3. 每個條件 3 次全新、隔離的重複。A：完整指示和 skill。B：只留領域相關指示。C：最精簡根指示，零 skill、零額外文件。
        4. 讀原始 transcript，看真的打開了哪些檔案、有沒有跨條件偷看。
        5. 只評盲化後的 diff 和產物：先拿掉分支名、commit SHA 和 agent 筆記，再用探針測試加另一家廠商的 judge 模型評分，成對比較時交換順序。
    4. **報告、照規則刪、把失敗變檢查。** 計分表（中位數、重複間差距、探針通過率、前後位元組數）、每個從沒被打開的文件、每個洩漏。「不准替沒過門檻的文字找理由留下。」反覆出現的失敗變成測試、型別或 lint，不是新文字。

    第 2 步之後沒有文字剩下，就不用跑消融。


### Method 3: the Eval playbook
*方法三：怎麼測才不被騙*

**Source:** [eval.md](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/poteto-mode/playbooks/eval.md) | [guide 09](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/09-make-it-yours.md#test-a-skill-change-blind)

"The Eval playbook is built around one failure mode, the observer effect. An agent that knows it's being evaluated behaves differently."

!!! note "中譯"

    「Eval playbook 是圍繞一種失敗模式設計的：觀察者效應。知道自己在被評估的 agent，表現會不一樣。」

**Blinding rules:**

1. None of `eval`, `test`, `judge`, `experiment`, `rubric`, `score`, `compare`, `benchmark`, `candidate`, `arena` in any directory, file or prompt the candidate sees.
2. The prompt looks like an organic user request: the goal, not the meta.
3. "No chain-eliciting cues." Grade chain-following from code shape, not self-report.
4. Sanitized, project-shaped directory names.
5. Candidates are not told other candidates exist.
6. The judge sees outputs by sanitized label only. Pairwise judging swaps A/B order across two passes (order flips count as ties) and checks whether winners are simply longer.

!!! note "中譯"

    **盲化規則：**

    1. candidate 看得到的目錄、檔名、prompt 裡不能出現 `eval`、`test`、`judge`、`experiment`、`rubric`、`score`、`compare`、`benchmark`、`candidate`、`arena`。
    2. prompt 像真的使用者會打的話：講目標，不講「這是測驗」。
    3. 「不要放誘導它自述依據的提示。」從程式的形狀判斷有沒有照規則，不信自我報告。
    4. 目錄名稱洗成一般專案的樣子。
    5. 不告訴 candidate 還有別的 candidate。
    6. judge 只看到匿名標籤。成對比較跑兩輪、交換 A/B 順序（順序一換就翻盤算平手），也檢查贏的是不是只是比較長。

**Steps:**

1. Frame and preregister: variants, tasks, checks, exclusion rule and promote threshold frozen before running; an unmodified control arm; a negative-control task when the edit could over-trigger; an ablation (minimal subset or leave-one-out) for multi-part edits so dead clauses do not ride along; deterministic checks first, a 3 to 6 criterion rubric only for subjective parts.
2. Sanitized environment per candidate.
3. Organic prompts; "Pilot baseline once to rule out ceiling or floor effects before scaling up."
4. Run `k >= 2` trials per cell when variance could flip the verdict, report the spread or `pass^k`, and "call gaps inside noise inconclusive".
5. Grade deterministically first, then one blinded judge from another vendor (skip it when deterministic checks decide).
6. Verify adherence and zero contamination from transcripts. With dropouts, report intention-to-treat before per-protocol.
7. "Read every candidate output yourself" and compare with the judge.

!!! note "中譯"

    **步驟：**

    1. 預先登記：變體、任務、檢查、排除規則、升級門檻在開跑前固定；配一個沒改的對照組；改動可能過度觸發時加一個不該觸發的任務（negative control）；多段改動做 ablation（最小子集或 leave-one-out），別讓沒用的子句搭便車；先寫確定性檢查，主觀部分才寫 3 到 6 條 rubric。
    2. 每個 candidate 一個乾淨的環境。
    3. 自然的 prompt；「正式擴大前先試跑一次 baseline，排除天花板或地板效應。」
    4. 隨機性可能翻盤時，每格至少跑 `k >= 2` 次，報告差距或 `pass^k`；「差距落在雜訊內就叫 inconclusive」。
    5. 先確定性評分，再叫一個別家廠商的盲化 judge（確定性檢查已經決定結果就不用）。
    6. 從 transcript 驗證操弄有效、沒有污染。有人脫落時，先報 intention-to-treat，再報 per-protocol。
    7. 「每個 candidate 的輸出自己讀完」，再跟 judge 的結論比。

## Part 4 · The task flow
*第四部分：一個任務怎麼跑*

Each step leans on the stack: design settles layer 1 (`/architect`), build adds layers 2 and 3 (`/tdd`, `/deslop`), verify runs layers 3, 4 and 6 (the verification skill, formal verification, `/benchmark-checklist`), and the overnight loop only runs when every stage can stop the line.

!!! note "中譯"

    每一步都靠七層：設計決定第 1 層（`/architect`），建置補上第 2、3 層（`/tdd`、`/deslop`），驗證跑第 3、4、6 層（verification skill、形式驗證、`/benchmark-checklist`），過夜迴圈只在每一段都能停線時才跑。

### Route through `/poteto-mode`
*入口：`/poteto-mode`*

![router](/assets/blog/poteto-seven-layers/router.jpg)
*[pstack guide 02](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/02-poteto-mode.md) 插圖*

**Source:** [guide 02](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/02-poteto-mode.md) | [poteto-mode/SKILL.md](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/poteto-mode/SKILL.md)

```mermaid
flowchart TD
    A[Your prompt] --> B[poteto-mode]
    B --> C[Read the Principles section]
    C --> D{Match the task}
    D -->|Read-only question| E[Investigation]
    D -->|Defect| F[Bug fix]
    D -->|New behavior| G[Feature]
    D -->|Structure only| H[Refactoring]
    D -->|Measured slowness| I[Perf issue]
    D -->|Large work or no match| J[figure-it-out]
    E --> K[Verify and report]
    F --> K
    G --> K
    H --> K
    I --> K
    J --> K
```

The 22 playbooks: Investigation, Bug fix, Perf issue, Hillclimb, Runtime forensics, Trace forensics, Feature, Refactoring, Prototype, Visual parity, Authoring a skill, Eval, Babysit, Shipping, Autonomous run, Autopilot-full, Autopilot-stack, Session pickup, Pause safely, Multi-phase plan, Worktree cleanup, Opening a PR.

Large, cross-cutting or unattended work, or a task no playbook fits, routes to `/figure-it-out`.

!!! note "中譯"

    22 個 playbook：Investigation、Bug fix、Perf issue、Hillclimb、Runtime forensics、Trace forensics、Feature、Refactoring、Prototype、Visual parity、Authoring a skill、Eval、Babysit、Shipping、Autonomous run、Autopilot-full、Autopilot-stack、Session pickup、Pause safely、Multi-phase plan、Worktree cleanup、Opening a PR。

    大型、跨很多地方、無人看管、或沒有 playbook 合適的工作，交給 `/figure-it-out`。

### Understand before changing
*先懂再改*

![understanding](/assets/blog/poteto-seven-layers/understanding.jpg)
*[pstack guide 03](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/03-understand.md) 插圖*

**Source:** [guide 03](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/03-understand.md)

"`/how` explains what the code does now. `/why` digs up the reasons it's shaped that way. `/teach` blends both into one explanation. `/recall` rebuilds your own recent context on a topic."

1. `/how` answers with the runtime flow, the key types and the non-obvious parts.
2. `/why` reads the commits and PR discussions, marks its own inferences as inferences, and says what the record does not answer.
3. `/teach` builds up diagram by diagram, and "convince me" turns it into an argument you can test.
4. `/recall` also reads the shared record: issues, prior fixes, errors still firing.
5. Session pickup takes over a branch someone else left mid-flight and treats the prior trail as authoritative.

!!! note "中譯"

    「`/how` 說明程式現在做什麼。`/why` 挖出它長這樣的理由。`/teach` 把兩者合成一份解說。`/recall` 重建你自己對某個主題的近期上下文。」

    1. `/how` 回答 runtime 流程、關鍵型別和不明顯的地方。
    2. `/why` 讀 commit 和 PR 討論，自己的推論標為推論，紀錄沒寫的就說沒寫。
    3. `/teach` 一張圖一張圖往上堆，"convince me" 把說明變成可以檢驗的論證。
    4. `/recall` 也讀共享紀錄：issue、之前的修法、還在發生的錯誤。
    5. Session pickup 接手別人做到一半的分支，把之前的紀錄當權威。

### Design the change
*設計：不要拿第一個設計*

![design](/assets/blog/poteto-seven-layers/design.jpg)
*[pstack guide 04](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/04-design.md) 插圖*

**Source:** [guide 04](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/04-design.md)

```mermaid
flowchart LR
    A[One task] --> B[Configured panel]
    B --> C[Candidate 1]
    B --> D[Candidate 2]
    B --> E[Candidate N]
    C --> F[Cross-judge]
    D --> F
    E --> F
    F --> G[Pick a base]
    G --> H[Graft the best parts]
    H --> I[Verify]
```

| Skill | What it does | 中譯 |
|---|---|---|
| `/architect` | Sketches types, signatures and module boundaries before code; picks the shape where each piece of state has one owner | 寫 code 前先畫型別、簽章、模組邊界，選每份 state 只有一個 owner 的形狀 |
| `/arena` | N agents attempt the same brief; a judge from another vendor scores them; pick a base and graft the best parts of the losers | N 個 agent 做同一題，別家 judge 評分，選底稿再嫁接輸家的好點子 |
| `/swarm` | N workers cover independent slices or race declared arms; each worker reports `PASS`, `ISSUES` or `BLOCKED`, and the parent returns one compact report | N 個 worker 各做一片或賽跑；每個 worker 回報 `PASS`、`ISSUES` 或 `BLOCKED`，主 agent 合成一份精簡報告 |
| `/interrogate` | Adversaries try to break a change; "A finding survives only when rerunning its command shows a failure"; the report also lists what was dropped and why | 對手模型試著打破改動；只有重跑指令能證明的發現才留下；報告也列出丟掉了什麼、為什麼 |
| Prototype playbook | Throwaway variants behind one switcher, compared by screenshots or timings | 幾個可以跑的草稿放在切換器後面，用截圖或時間比較 |
| `/sharpen`, `/reframe` | Make a prompt deeper, not bigger; borrow expert terms from neighboring fields | 讓 prompt 更深而不是更大；借鄰近領域的專家用語 |

"pstack has no planning skill, on purpose." Prototypes settle open questions, shared code gets its README or tutorial first, and the written plan comes last. Don't spend adversaries on an abstract plan: "Adversarial review of a plan with no code behind it invents risks that will never happen."

!!! note "中譯"

    「pstack 故意沒有 planning skill。」先用 prototype 回答開放問題，共用程式先寫 README 或 tutorial，書面計畫最後才寫。不要拿對手模型去打一份沒有程式的抽象計畫，它會發明不會發生的風險。

She has since cooled on adversarial review in general: "maybe a hot take but i now consider adversarial reviews mostly a waste of tokens. far better to use those tokens on empirical combined with formal verification. i have updated pstack to use the interrogate skill less, and eventually i think i may remove it altogether" (2026-11-03, [post 19](https://x.com/poteto/status/2117437607940681849)). `/interrogate` is still in pstack at `aa9d1df`.

!!! note "中譯"

    她後來對對抗式 review 整體都冷下來了：「說個可能不受歡迎的看法：我現在認為對抗式 review 大多是浪費 token。把這些 token 花在實證加形式驗證上好得多。我已經讓 pstack 少用 interrogate skill，之後可能會整個拿掉」（2026-11-03，[第 19 條](https://x.com/poteto/status/2117437607940681849)）。在 `aa9d1df` 這個版本，`/interrogate` 還在 pstack 裡。

### Build and clean
*建置與清理*

**Source:** [guide 05](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/05-build-and-clean.md)

Each build playbook supplies the steps you didn't type: "reproduce before fixing, name the data shape before implementing, pin behavior before restructuring, profile before optimizing."

1. `/tdd` writes a failing test only when a cheap local test path exists; when a test would need broad setup or brittle mocks, it uses the closest real command instead.
2. "`/deslop` cleans slop out of the code, `/unslop` cleans it out of prose, and `/no-comments` hands the comments to a reviewer who didn't write them."
3. `/deslop` ships in the `cursor-team-kit` plugin, not in pstack; without it, ask for the same outcome: "remove narrating comments, unsupported guards, dead compatibility paths, and unrelated edits."
4. A comment that claims a constraint ("do not remove") gets offered as a type, test or lint, and the comment comes out.

!!! note "中譯"

    每個建置 playbook 都補上你沒打的步驟：「修前先重現，實作前先命名資料形狀，重構前先釘住行為，優化前先 profile。」

    1. `/tdd` 只在有便宜的本機測試路徑時才寫失敗測試；需要大量設定或脆弱的 mock 時，改用最接近的真實指令。
    2. 「`/deslop` 清程式裡的 slop，`/unslop` 清文字裡的，`/no-comments` 把註解交給沒寫它的 reviewer。」
    3. `/deslop` 屬於 `cursor-team-kit` plugin，不在 pstack 裡；沒裝的話就直接要求同樣的結果：「刪掉敘事註解、沒根據的防禦、死掉的相容路徑和無關的修改。」
    4. 宣稱限制的註解（「不要刪」）會被改寫成型別、測試或 lint，註解本身拿掉。

### Verify and ship
*驗證與出貨*

![verification](/assets/blog/poteto-seven-layers/verification.jpg)
*[pstack guide 06](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/06-verify-and-ship.md) 插圖*

**Source:** [guide 06](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/06-verify-and-ship.md) | [guide 01](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/01-setup.md)

"'It compiles' is not evidence." Match the check to the change: a CLI change runs the real command, a UI change walks the flow in the running app, a parser or migration replays a saved input, a perf change compares profiles, a storage change reads back the written value.

`/benchmark-checklist` asks seven questions before a number is trusted:

1. What limits the number, and why isn't it double?
2. Did every side run tuned the way production runs?
3. Does the result break a physical limit, like disk bandwidth or core count?
4. Did anything error or return wrong output?
5. Does it reproduce over alternating runs, with a median and a range?
6. Does it matter end to end, on the path a user waits on?
7. Did the work actually happen inside the timed region?

The verdict is one of faster, slower, no measurable difference, or inconclusive.

1. `/create-verification-skill` writes a project `verify-<app>` skill (Launch, Doctor, Drive, Evidence, Cleanup, plus a feature map) and proves it once end to end before handing it over. "Of everything in this guide, the verification skill pays off the most."
2. `/maintain-verification-skill` runs at least daily and ends in `clean`, `changed` or `blocked`.
3. Formal verification skills check one property with TLA+ or Lean 4, for paths tests rarely reach (two retries that overlap, a lock that expires mid-write, out-of-order state changes), and show the property failing on a broken variant first: "a check you've never seen fail proves nothing."
4. PRs go Opening a PR, then Babysit (merge-ready; never rebases, force-pushes or merges), then Shipping (one fresh agent verifies each PR; only the contiguous verified run from the bottom lands).

!!! note "中譯"

    「『能編譯』不是證據。」檢查要配合改動：CLI 跑真的指令，UI 在跑著的 app 裡走流程，parser 或遷移重播存下來的輸入，效能比 profile，儲存讀回寫進去的值。

    `/benchmark-checklist` 在相信一個數字前問七題：

    1. 什麼限制了這個數字？為什麼不是兩倍？
    2. 兩邊都照 production 的方式調好了嗎？
    3. 有沒有超過物理極限，例如磁碟頻寬或核心數？
    4. 有沒有出錯或回錯結果？
    5. 交替多跑幾次能重現嗎？中位數和範圍？
    6. 端到端、在使用者等待的路徑上有差嗎？
    7. 工作真的在計時區間內發生了嗎？

    結論只有四種：變快、變慢、沒有可量測差異、inconclusive。

    1. `/create-verification-skill` 產生專案專用的 `verify-<app>` skill（Launch、Doctor、Drive、Evidence、Cleanup 五段，加 feature map），交付前自己完整跑一次。「這份 guide 裡，verification skill 的回報最高。」
    2. `/maintain-verification-skill` 至少每天跑，結果只有 `clean`、`changed`、`blocked` 三種。
    3. 形式驗證 skill 用 TLA+ 或 Lean 4 檢查一個性質，針對測試很少走到的路徑（兩次重試重疊、lock 在寫到一半時過期、狀態亂序），而且先讓性質在故意弄壞的版本上失敗：「沒看過它失敗的檢查，什麼都證明不了。」
    4. PR 的流程是 Opening a PR，再 Babysit（顧到 merge-ready；從不 rebase、不 force-push、不合併），再 Shipping（每個 PR 由一個新 agent 驗證，只合併從底部開始連續驗證過的那段）。

### Run work while you sleep
*讓它整晚跑*

![overnight](/assets/blog/poteto-seven-layers/overnight.jpg)
*[pstack guide 07](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/07-overnight.md) 插圖*

**Source:** [guide 07](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/07-overnight.md)

"A loop you don't trust just produces unchecked work faster." Make it autonomous only when all four hold: you have done the task once or watched it done; the agent has your tools and signals; every stage proves its work and can stop the line; repeated failures from transcripts are already tools, skills or checks.

```mermaid
flowchart TD
    A[Check the finish condition] --> B[Make the smallest justified change]
    B --> C[Verify against the real artifact]
    C --> D{Progress?}
    D -->|Yes| E[Commit]
    D -->|No| F[Discard]
    E --> G[Log one decision row]
    F --> G
    G --> A
```

The overnight contract has the goal, the finish condition, permissions and an escape hatch. "A duration is not a finish condition." In the morning, `/show-me-your-work` reads the decision log (`decisions.tsv`: time, phase, decision, reason, evidence, result) after a reviewer on a different model family reads the trail, and ends with an Attention section: read that first. `/ketchup` gives a quick status.

!!! note "中譯"

    「不信任的迴圈只會更快產出沒檢查過的東西。」四條都成立才放手：你做過一次或看過；agent 有你會用的工具和訊號；每段都證明自己的工作、不達標能停線；transcript 裡重複的失敗已經變成工具、skill 或檢查。

    過夜契約包含目標、完成條件、權限和逃生口。「一段時間長度不是完成條件。」早上用 `/show-me-your-work` 看決策紀錄（`decisions.tsv`：時間、階段、決策、理由、證據、結果），先叫另一家模型的 reviewer 讀過紀錄，回覆最後有 Attention 一段，先讀那段。只要進度就用 `/ketchup`。

### Make it yours
*變成你自己的*

![recipes](/assets/blog/poteto-seven-layers/recipes.jpg)
*[pstack guide 10](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/10-recipes-and-pitfalls.md) 插圖*

**Source:** [guide 09](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/09-make-it-yours.md) | [guide 10](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/10-recipes-and-pitfalls.md)

`/automate-me` mines your transcripts into your own mode skill. `/reflect` sorts a session's lessons into Accepted, Rejected and Backlog and waits for approval: "One weird session is an anecdote, not a rule." "A skill edit affects every future session, so test it like the experiment it is." "Don't edit a skill mid-task because it's misbehaving. Fix it in its own PR."

!!! note "中譯"

    `/automate-me` 從你的對話紀錄挖出你自己的 mode skill。`/reflect` 把一次 session 的教訓分成 Accepted、Rejected、Backlog，等你核准：「一次奇怪的 session 是軼事，不是規則。」「skill 的改動會影響之後每個 session，所以要當成實驗來測。」「不要因為 skill 表現不好就在任務中途改它，開一個獨立的 PR 修。」

## The 24 principles
*24 條原則*

**Source:** [guide 08](https://github.com/cursor/plugins/blob/aa9d1df/pstack/docs/guide/08-principles.md) | [poteto-mode Principles](https://github.com/cursor/plugins/blob/aa9d1df/pstack/skills/poteto-mode/SKILL.md#principles)

"You don't invoke principles. You use their names to steer." The agent must say which decision a principle changed: "A principle citation with no decision behind it means the agent named the rule without applying it."

!!! note "中譯"

    「原則不是拿來呼叫的，是用名字來駕駛的。」agent 要說出原則改變了哪個決定：「引用原則卻沒有決定，代表只說了名字、沒有套用。」

<table>
<thead><tr><th>Group</th><th>Principle</th><th>When it applies (pstack)</th><th>Part (my mapping)</th><th>中譯</th></tr></thead>
<tbody>
<tr><td class="pb-group" rowspan="10">Core</td><td>Laziness Protocol</td><td>Refactoring, sizing a diff, or tempted to add abstractions</td><td>4 build</td><td>偏向刪除，用最小的改動解決問題</td></tr>
<tr><td>Foundational Thinking</td><td>Before writing logic</td><td>2 · L1</td><td>先選對核心資料結構，後面的程式自然明顯</td></tr>
<tr><td>Redesign from First Principles</td><td>Integrating a new requirement</td><td>2 · L1</td><td>當作它第一天就存在那樣重新設計</td></tr>
<tr><td>Attack the Premise</td><td>Two or more fixes sharing one premise failed the same gate</td><td>4 debug</td><td>把共同前提寫下來直接測，再寫下一個修法</td></tr>
<tr><td>Subtract Before You Add</td><td>Sequencing an addition, refactor or rewrite</td><td>2 · L1</td><td>先移除死碼，再往上蓋</td></tr>
<tr><td>Minimize Reader Load</td><td>Code that's hard to trace</td><td>2 · L1</td><td>數層數和讀者要記的隱藏狀態，砍掉單一呼叫者的包裝</td></tr>
<tr><td>Outcome-Oriented Execution</td><td>Planned rewrites and migrations</td><td>2 · L1</td><td>朝目標架構收斂，不留拋棄式相容狀態</td></tr>
<tr><td>Experience First</td><td>Product, UX or scope tradeoffs</td><td>1</td><td>選使用者體驗，不選實作方便；少而精</td></tr>
<tr><td>Exhaust the Design Space</td><td>No precedent in the codebase</td><td>4 design</td><td>做 2 到 3 個競爭原型並排比較</td></tr>
<tr><td>Build the Lever</td><td>Any non-trivial work</td><td>2 · L6</td><td>寫出做這件事或證明它的工具（codemod、腳本、產生器），讓 reviewer 能重跑</td></tr>
<tr class="pb-group-start"><td class="pb-group" rowspan="6">Architecture</td><td>Model the Domain</td><td>Stateful logic, heavy branching</td><td>2 · L1</td><td>用一個結構（state machine、型別模型、表）取代散落的條件判斷</td></tr>
<tr><td>Boundary Discipline</td><td>Wiring validation, errors, adapters</td><td>2 · L5</td><td>在系統邊界檢查，內部信任型別，商業邏輯保持純函式</td></tr>
<tr><td>Type System Discipline</td><td>Designing types or signatures</td><td>2 · L2</td><td>讓非法狀態無法表示，在邊界 parse 外部資料</td></tr>
<tr><td>Make Operations Idempotent</td><td>Steps that run amid crashes and retries</td><td>2 · L5</td><td>不管跑了一半幾次，都收斂到同一結果</td></tr>
<tr><td>Migrate Callers Then Delete Legacy APIs</td><td>New API while old callers exist</td><td>2 · L1</td><td>同一波遷移完並刪掉舊 API</td></tr>
<tr><td>Separate Before Serializing Shared State</td><td>Concurrent actors may write the same thing</td><td>2 · L1</td><td>先消除共享，再考慮協調</td></tr>
<tr class="pb-group-start"><td class="pb-group" rowspan="5">Verification</td><td>Prove It Works</td><td>Before declaring done</td><td>2 · L6</td><td>驗證真實產物，不是代理指標或「能編譯」</td></tr>
<tr><td>Fix Root Causes</td><td>Debugging</td><td>4 debug</td><td>追到第一個出錯的地方修；guard 只在狀態合法時才算修法</td></tr>
<tr><td>Sequence Work into Verifiable Units</td><td>Multi-step work, stacking commits and PRs</td><td>2 · L6</td><td>拆成每個都結束在檢查的小單位</td></tr>
<tr><td>Test Behavior, Not Implementation</td><td>Writing, changing or keeping a test</td><td>2 · L3</td><td>斷言使用者看得到的行為；行為壞了會失敗，只改內部不會</td></tr>
<tr><td>Explain the Number</td><td>Before you measure or trust a number</td><td>2 · L6</td><td>找出限制它的因素，排除量錯東西</td></tr>
<tr class="pb-group-start"><td class="pb-group" rowspan="2">Delegation</td><td>Guard the Context Window</td><td>Context filling up</td><td>4 delegation</td><td>大量讀取交給 subagent，主對話只留結論</td></tr>
<tr><td>Never Block on the Human</td><td>Tempted to ask about reversible work</td><td>4 delegation</td><td>直接做，把結果拿給人看</td></tr>
<tr class="pb-group-start"><td class="pb-group">Meta</td><td>Encode Lessons in Structure</td><td>Writing the same instruction a second time</td><td>3 <code>/correct</code></td><td>寫成 lint、metadata、runtime 檢查或腳本；「指示本身是症狀」</td></tr>
</tbody>
</table>


The Part column places each principle in the framework (L1 to L6 are the layers of Part 2).

!!! note "中譯"

    Part 欄是我把每條原則放進總架構的位置（L1 到 L6 指第二部分的層）。

## Further reading
*延伸閱讀*

[Agent harness面試準備](../agent-harness-design-frame/) turns this note into interview answers: the five-step frame, evals, a weaker model, guardrails by layer.

!!! note "中譯"

    [Agent harness面試準備](../agent-harness-design-frame/) 把這篇變成面試答法：五步框架、eval、換弱模型、按層設計護欄。

Boris Cherny, who created Claude Code, [treats `CLAUDE.md` as the main correction channel](https://x.com/bcherny/status/2007179840848597422), and [tags Claude on coworkers' PRs to add review lessons to `CLAUDE.md`](https://x.com/bcherny/status/2007179842928947333). poteto fixes the order: architecture, types, lint and tests first, text only when none of them can decide, and the surviving text gets a blinded eval. Both put the verification loop first.

!!! note "中譯"

    Claude Code 的作者 Boris Cherny [把 `CLAUDE.md` 當主要的糾錯管道](https://x.com/bcherny/status/2007179840848597422)，[在同事的 PR 上 tag Claude，把 review 學到的東西加進 `CLAUDE.md`](https://x.com/bcherny/status/2007179842928947333)。poteto 把順序排死：架構、型別、lint、測試都做不到才寫文字，留下的文字也要盲測。兩人都把驗證迴圈放在第一位。


## Check your understanding
*檢查你的理解*

1. Your `CLAUDE.md` says "never import the DB client outside `repo/`". Which `/correct` level would you try first, and what proves the new check works?
2. A rule passed 3/3 in condition A and 3/3 in condition C. What does `/no-prose` tell you to do with it, and why was the prune rule written before the run?
3. An overnight prompt says "work on the parser for 4 hours". What is missing, and how would you rewrite it?
4. Place each in the seven layers: a lint that bans the old API, a `CLAUDE.md` line "prefer small diffs", a TLA+ model of two overlapping retries, and a review comment you have written on five PRs. Which loop moves the last one, and to which layer?

!!! note "中譯"

    1. 你的 `CLAUDE.md` 寫著「不要在 `repo/` 以外 import DB client」。你會先試 `/correct` 的哪一層？什麼能證明新檢查有效？
    2. 一條規則在 A 條件 3/3 通過，在 C 條件也 3/3 通過。`/no-prose` 叫你怎麼處理它？為什麼刪除規則要在開跑前寫好？
    3. 一個過夜 prompt 寫「parser 做 4 小時」。少了什麼？你會怎麼改寫？
    4. 把這些放進七層：一條禁止舊 API 的 lint、`CLAUDE.md` 裡「偏好小 diff」一句、兩次重試重疊的 TLA+ 模型、你在五個 PR 上寫過的同一句 review 留言。最後一個該由哪個迴圈處理、移到哪一層？
