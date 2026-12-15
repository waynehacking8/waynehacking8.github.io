---
description: "The skills a forward deployed engineer needs, in the order an engagement uses them: how the model fails, the agent loop, tools and skills, choosing the problem, defining done, infrastructure, evals, security review and handover. Built from Anthropic's FDE curriculum and practitioners' accounts."
date: "2026-12-15"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/forward-deployed-engineering/fig_fde_skill_map.png"
tags:
  - Agents
  - Evals
  - Security
---

# What a forward deployed engineer needs to know
*FDE 要會的技能：從 Anthropic 的課程到第一線經驗*

An agent that works in a demo can still stall before it reaches production at a customer, and the model is seldom what holds it up. The method Anthropic's FDEs use says: "In our experience, the build itself is rarely the long pole. Environment setup, system access, expert availability, scope definition, and sign-off are." ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)) Getting past each of these takes skills the model does not supply: choosing a problem the customer will sign off on, getting access to its systems, defining what done means, proving the agent with evals, passing security review, and handing the result to the team that will run it.

??? note "中譯"

    一個在 demo 裡跑得好好的 agent，到了客戶那邊仍可能卡在上線之前，而卡住它的很少是模型。<br>
    Anthropic 的 FDE 所用的方法寫道：「依我們的經驗，建置本身很少是最耗時的環節，環境設定、系統存取、專家的時間、範圍定義和簽核才是。」（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）<br>
    要跨過這些關卡，需要模型給不了的技能：挑一個客戶會簽核的問題、取得它系統的存取權、定義什麼叫完成、用 eval 證明 agent 可用、通過資安審查，再把成果交給要負責營運的團隊。

Covering all of them is the job of the forward deployed engineer (FDE), and those skills are hard to learn from outside: Anthropic's training for the role is not public, and job postings name the outcomes they expect without the skills behind them.

??? note "中譯"

    把這些全部扛起來，是 forward deployed engineer（FDE）的工作；而這些技能很難從外面學到：Anthropic 為這個角色辦的訓練不公開，職缺也只寫出期待的成果，沒寫出背後的技能。

An FDE is a software engineer who works inside a customer's organization and builds the real system there. Selling the product and supporting it from a distance are other roles. Palantir made the role known, and AI vendors now hire for it too ([Orosz, 2025](https://newsletter.pragmaticengineer.com/p/forward-deployed-engineers)).

??? note "中譯"

    FDE 是在客戶的組織內部工作、在現場建出真正系統的軟體工程師；銷售和遠端支援則是別的角色。<br>
    Palantir 讓這個角色廣為人知，現在 AI 廠商也在招募這個職位（[Orosz，2025](https://newsletter.pragmaticengineer.com/p/forward-deployed-engineers)）。

In October 2026 Anthropic announced the Claude Frontier Academy, which aims to train "10,000 Frontier Deployed Engineers (FDEs) by the end of 2027" ([Anthropic, 2026](https://www.anthropic.com/news/claude-frontier-academy)). The Academy writes frontier where Anthropic's own job postings and the rest of the industry write forward. This post uses FDE for both.

??? note "中譯"

    2026 年 10 月，Anthropic 宣布成立 Claude Frontier Academy，目標是在 2027 年底前訓練出「10,000 位 Frontier Deployed Engineer（FDE）」（[Anthropic，2026](https://www.anthropic.com/news/claude-frontier-academy)）。<br>
    Academy 用 frontier 這個字，Anthropic 自己的職缺和業界其他地方用的是 forward；本文兩者都叫 FDE。

The program page describes the job in one sentence: "They choose the problems worth solving, build on the company’s own systems and data, get the work through security review, and change how the teams around them work." The next sentence is "Then they teach others" ([Anthropic, 2026](https://claude.com/programs/frontier-academy)).

??? note "中譯"

    計畫頁面用一句話描述這份工作：「他們選出值得解決的問題，在公司自己的系統和資料上建置，讓成果通過資安審查，並改變身邊團隊的工作方式。」<br>
    下一句是「然後他們教別人」（[Anthropic，2026](https://claude.com/programs/frontier-academy)）。

That sentence lists outcomes. This post works out the skills behind each outcome, in the order you need them, and for each one explains how it works, why it holds and what it costs.

??? note "中譯"

    這句話列的是成果。<br>
    這篇文章整理出每個成果背後的技能，依你需要的順序排列，並對每一項說明它怎麼運作、為什麼成立，以及要付出什麼代價。

The Residency material itself is not public. A participant's video shows the session titles and the final exam scenario ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs)), and that is all I take from it. The rest comes from four public sources:

??? note "中譯"

    Residency 本身的教材並未公開。<br>
    一位參加者的影片展示了各堂課的標題和期末考的情境（[Zhang，2026](https://www.youtube.com/watch?v=_ThJwnhdjEs)），我只採用這些。<br>
    其餘內容來自四個公開來源：

1. The free courses on [Anthropic Academy](https://academy.claude.com/) that third-party summaries list in Anthropic's FDE learning path (I could not reach the path page itself), plus its introduction to evals.
2. Anthropic's [Notes from the Field](https://claude.com/resources/collections/notes-from-the-field) articles, written by its FDEs and technical deployment leads.
3. Anthropic's FDE job postings, which say what an FDE is expected to deliver.
4. Write-ups and talks by people who did the job at Palantir, OpenAI, Sierra, Ramp and smaller companies.

??? note "中譯"

    1. [Anthropic Academy](https://academy.claude.com/) 上的免費課程，第三方整理把它們列在 Anthropic 的 FDE 學習路徑裡（路徑頁面本身我打不開），再加上它的 eval 入門課。
    2. Anthropic 的 [Notes from the Field](https://claude.com/resources/collections/notes-from-the-field) 文章，由它的 FDE 和技術部署主管撰寫。
    3. Anthropic 的 FDE 職缺說明，內容寫明 FDE 被期待交付什麼。
    4. 在 Palantir、OpenAI、Sierra、Ramp 和較小公司做過這份工作的人所寫的文章與演講。

The courses and articles describe how the work should go. The practitioners describe where it actually breaks. When a claim rests on one person's story, I say so.

??? note "中譯"

    課程和文章描述工作應該怎麼進行。<br>
    從業者則描述實際上哪裡會出問題。<br>
    當某個說法只靠一個人的經驗，我會明說。

Product tutorials are out of scope. Claude products appear only as examples of a mechanism. One running example ties the sections together. Veridian Global Bank, a fictional bank in Singapore, has a backlog of overdue periodic know-your-customer (KYC) reviews that its regulator flagged at the last inspection, and it wants an FDE. This is the scenario of the Residency's final practical ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=95s)).

??? note "中譯"

    本文不教產品操作。Claude 的產品只在說明某個機制時拿來當例子。<br>
    全文用同一個例子串起各節。<br>
    Veridian Global Bank 是新加坡一家虛構的銀行，積壓了一批逾期的定期認識客戶（know your customer，KYC）審查，上次主管機關檢查時被點名，所以想找一位 FDE；這就是 Residency 期末實作的情境（[Zhang，2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=95s)）。

Four terms recur. A periodic review re-checks an existing customer's file. A customer risk rating sets how deep that check goes and how often it comes round. Screening matches customers and the people connected to them against sanctions lists, politically exposed persons (PEPs) and adverse media. Maker-checker means one person prepares a decision and another approves it.

??? note "中譯"

    有四個詞會反覆出現。<br>
    定期審查是重新檢查一位既有客戶的檔案。<br>
    客戶風險等級決定這項檢查要做多深、多久輪到一次。<br>
    篩查是把客戶和他們的關係人，拿去比對制裁名單、政治公眾人物（PEP）和負面新聞。<br>
    Maker-checker 是一個人準備決定、另一個人核准。

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/fig_fde_skill_map.png" width="2000" height="2029" alt="The skills in this post. Foundations come first. The six steps of one engagement run in order, while infrastructure requests and the security review run alongside them from week one. The text covers each where its details are first needed. Each box names its main public source, and the mapping is mine." class="pb-diagram" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> The skills in this post. Foundations come first. The six steps of one engagement run in order, while infrastructure requests and the security review run alongside them from week one. The text covers each where its details are first needed. Each box names its main public source, and the mapping is mine.<span class="pb-cap-src">Image source: drawn by me from the Anthropic Academy courses, <a href="https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents">Sticha, 2026</a> and <a href="https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build">Bricken, 2026</a>.</span></figcaption>
</figure>

??? note "中譯"

    圖 1．本文的技能。先是基礎。一個專案的六個步驟依序進行，基礎設施的申請和資安審查則從第一週起和它們並行；內文在第一次需要細節的地方介紹它們。<br>
    每個方塊標出它主要的公開來源；這個對應是我做的。<br>
    （圖片來源：我依 Anthropic Academy 的課程、Sticha（2026）和 Bricken（2026）繪製。）

## Foundations
*基礎*

Three things come before the first customer meeting: what the model can and cannot do, how an agent runs, and how you extend it. Without them you cannot judge a demo, let alone a design.

??? note "中譯"

    第一次和客戶開會之前，有三件事要先準備好：模型能做什麼、不能做什麼，agent 怎麼運作，以及你怎麼擴充它。<br>
    沒有這些，你連 demo 都無法評判，更別說設計。

### Know the model you are deploying
*懂你要部署的模型*

Anthropic's course *AI capabilities and limitations* describes a model by four properties: next token prediction, knowledge, working memory and steerability ([Anthropic Academy](https://academy.claude.com/courses/ai-capabilities-and-limitations)). Each property is a range, and the same mechanism produces both the capability and the limit. The course argues that the properties stay stable as models improve. Only the boundaries move.

??? note "中譯"

    Anthropic 的課程 *AI capabilities and limitations* 用四個特性描述一個模型：預測下一個 token、知識、工作記憶和可引導性（[Anthropic Academy](https://academy.claude.com/courses/ai-capabilities-and-limitations)）。<br>
    每個特性都是一個範圍，同一個機制既產生能力，也產生限制。<br>
    課程主張這些特性不會隨模型進步而改變，只有界線會移動。

**Next token prediction.** A model is autocomplete at a very large scale. It is strong on well-worn patterns such as summarizing and reformatting, and weak wherever it has to tell "true" from "sounds true". The course is specific about where this bites: "Fabrication concentrates in specificity: names, dates, statistics, citations, URLs, quotes." ([Anthropic Academy](https://academy.claude.com/courses/ai-capabilities-and-limitations/next-token-prediction))

??? note "中譯"

    **預測下一個 token**：模型就是規模非常大的自動完成。
    它擅長摘要、重新排版這類常見的固定模式，遇到必須分辨「真的」和「聽起來像真的」時就很弱。<br>
    課程明確指出問題出在哪裡：「捏造集中在具體細節：名字、日期、統計數字、引用、URL、引述。」

**Knowledge.** What the model knows is frozen at its training cutoff and uneven across topics, thinner where the training data was thin. Web search, retrieval and tools exist to patch those gaps.

??? note "中譯"

    **知識**：模型知道的內容停在訓練截止日，而且各主題不平均，訓練資料少的地方就更薄。
    網路搜尋、檢索和 tool 就是用來補這些缺口的。

**Working memory.** This is the context window, and "This property has a cliff rather than a gradient." Past the limit, content is lost, and "Silent truncation is the failure mode, and you won't always be warned." ([Anthropic Academy](https://academy.claude.com/courses/ai-capabilities-and-limitations/working-memory)) Facts buried in the middle of a long input get lost more often than facts at the start or end, and the model does not learn from your corrections.

??? note "中譯"

    **工作記憶**：這指的是 context window，而且「這個特性是斷崖，不是漸層。」
    超過上限，內容就會遺失，而且「靜默截斷是這種失敗模式，你不一定會收到警告。」<br>
    埋在很長輸入中間的事實，比放在開頭或結尾的事實更容易遺失，而且模型不會從你的更正中學習。

**Steerability.** Short, concrete instructions that can be checked hold up. Long chains of reasoning drift, and a model can follow the letter of an instruction while missing its point. When an output is literally correct and useless, restating the goal usually fixes it.

??? note "中譯"

    **可引導性**：簡短、具體、可以檢查的指示撐得住。
    很長的推理鏈會偏移，模型也可能照著指示的字面做，卻漏掉它的用意。<br>
    當輸出字面上正確卻沒用時，重新說明目標通常就能解決。

The skill the course trains is diagnosis. Its stated objective is to "Diagnose real-world AI failures by naming which properties are colliding and choose a targeted fix". Most failures are two properties meeting. Invented specifics come from next token prediction meeting a gap in knowledge, so the fix is to verify specifics or hand the model the source.

??? note "中譯"

    課程要訓練的技能是診斷。<br>
    它的學習目標是「診斷真實世界的 AI 失敗，指出是哪些特性互相衝突，並選出有針對性的修法」。<br>
    大部分失敗是兩個特性相遇。<br>
    捏造的細節來自預測下一個 token 碰上知識的缺口，所以修法是驗證這些細節，或把原始資料交給模型。

Drift in a long conversation comes from working memory meeting steerability, so the fix is to supply the context again. The course's other standard fixes are to move arithmetic into code execution and to invite pushback when the model agrees too easily with a wrong premise.

??? note "中譯"

    長對話中的偏移來自工作記憶碰上可引導性，所以修法是重新提供 context。<br>
    課程的其他標準修法，是把算術移到 code execution，以及當模型太容易附和錯誤前提時，鼓勵它反駁。

An FDE needs this because customers judge the whole technology by the first failure they see. Naming the cause turns "the AI is unreliable" into a specific fix with an owner, and it lets you set expectations before the demo. The Residency had a session called Diagnosing AI Problems, and this course is the closest public material I found.

??? note "中譯"

    FDE 需要這些，因為客戶會用第一次看到的失敗來評斷整個技術。<br>
    指出原因，就能把「AI 不可靠」變成一個有負責人的具體修法，也讓你在 demo 之前就設定好期待。<br>
    Residency 有一堂課叫 Diagnosing AI Problems，這門課是我找到最接近的公開教材。

Every fix has a price. Asking for a supporting quote behind every claim makes answers longer and slower. Supplying context again costs tokens on every call. Moving work into code means someone writes and maintains that code.

??? note "中譯"

    每一種修法都有代價。<br>
    要求每個主張都附上佐證引文，會讓回答更長、更慢。<br>
    重新提供 context，每次呼叫都要多花 token。<br>
    把工作移到程式碼，則表示有人要寫並維護那段程式碼。

**In the bank case.** A review agent drafts a memo that cites a paragraph of Notice 626 from the Monetary Authority of Singapore (MAS) for the review frequency rule, and the paragraph says something else. The number looks right because paragraph numbers in regulations look alike.

??? note "中譯"

    **銀行案例**：一個審查 agent 起草的備忘錄引用新加坡金融管理局（MAS）Notice 626 的某一段來說明審查頻率規則，但那一段說的是別的事。
    這個編號看起來是對的，因為法規的段落編號長得都很像。

That is next token prediction meeting a gap in knowledge. Telling the agent to "be accurate" does nothing. Giving it a tool that returns the text of the Notice, and requiring it to quote the paragraph it relies on, lets a reviewer check the claim in seconds.

??? note "中譯"

    這就是預測下一個 token 碰上知識的缺口。<br>
    叫 agent「要準確」沒有用。<br>
    給它一個能回傳該 Notice 原文的 tool，並要求它引用所依據的段落，審查的人就能在幾秒內核對這個主張。

### The agent loop and where it runs
*Agent 迴圈，以及它在哪裡跑*

Start from what changes when a model becomes an agent. A single call takes an input and returns an output you can compare with an expected one. A workflow chains calls along a path written in code, so each step can still be tested the same way.

??? note "中譯"

    先從模型變成 agent 時有什麼改變說起。<br>
    單次呼叫接收一個輸入，回傳一個可以和預期輸出比較的輸出。<br>
    Workflow 把多次呼叫串在一條用程式碼寫好的路徑上，所以每一步仍然可以用同樣的方式測試。

An agent decides its own next step, calls tools against real systems, and repeats. Testing it therefore needs "tools to call, data behind those tools, and a way to check what changed" ([Bricken, 2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build)). Much of the infrastructure and eval work later in this post follows from that sentence.

??? note "中譯"

    Agent 自己決定下一步，對真實系統呼叫 tool，然後重複。<br>
    因此測試它需要「可呼叫的 tool、tool 背後的資料，以及檢查什麼被改變的方法」（[Bricken，2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build)）。<br>
    本文後面的基礎設施和 eval 內容，有很多都是從這句話延伸出來的。

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/ext_call_workflow_agent.png" width="2280" height="1662" alt="A single call, a workflow and an agent. Only the agent needs an environment of tools and the systems behind them, and its grader has to check the final state of those systems and the steps that led there." loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> A single call, a workflow and an agent. Only the agent needs an environment of tools and the systems behind them, and its grader has to check the final state of those systems and the steps that led there.<span class="pb-cap-src">Image source: <a href="https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build">Bricken, 2026</a>.</span></figcaption>
</figure>

??? note "中譯"

    圖 2．單次呼叫、workflow 和 agent。<br>
    只有 agent 需要由 tool 和背後系統組成的環境，而且它的 grader 必須檢查那些系統的最終狀態，以及通往該狀態的各個步驟。<br>
    （圖片來源：[Bricken，2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build)。）

The loop itself is simple. You describe each tool with a name, a description and a JSON schema for its input. When the model wants a tool, it stops with `stop_reason: "tool_use"`. Your code runs the tool and sends the output back as a `tool_result`, and you repeat until the model stops for another reason, usually `end_turn`.

??? note "中譯"

    迴圈本身很簡單。<br>
    你用名稱、描述和輸入的 JSON schema 來描述每個 tool。<br>
    模型要用 tool 時，會以 `stop_reason: "tool_use"` 停下來。<br>
    你的程式碼執行 tool，把輸出當作 `tool_result` 送回去，然後重複，直到模型因為別的原因停下來，通常是 `end_turn`。

"The model never runs anything on its own" ([Claude Docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works)). *Claude Platform 101* has you write this loop by hand first and only then switch to the SDK's Tool Runner, which runs the same loop for you ([Anthropic Academy](https://academy.claude.com/courses/claude-platform-101)). Writing it once by hand is worth it: every later question about logging, permissions or cost is a question about one line of that loop.

??? note "中譯"

    「模型自己從不執行任何東西」（[Claude Docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works)）。
    *Claude Platform 101* 讓你先手寫這個迴圈，再改用 SDK 的 Tool Runner，它會替你跑同一個迴圈（[Anthropic Academy](https://academy.claude.com/courses/claude-platform-101)）。
    手寫一次是值得的：之後每個關於 logging、權限或成本的問題，都是在問這個迴圈的某一行。

Who runs the loop is the first architecture decision. Claude offers three answers.

??? note "中譯"

    誰來跑這個迴圈，是第一個架構決策。<br>
    Claude 提供三種答案。

| Option | Who runs the loop | Pick it when |
|---|---|---|
| Messages API | Your code | You need full control, or the task is one call |
| Agent SDK | Claude Code's loop, as a library in your process | The customer must be able to audit what the agent may do |
| Managed Agents | Anthropic, in a hosted container | The work is long or asynchronous and nobody wants to run the infrastructure |

??? note "中譯"

    | 選項 | 誰來跑迴圈 | 適合的時機 |
    |---|---|---|
    | Messages API | 你的程式碼 | 你需要完全掌控，或工作只要呼叫一次 |
    | Agent SDK | Claude Code 的迴圈，以函式庫形式在你的 process 內 | 客戶必須能稽核 agent 可以做什麼 |
    | Managed Agents | Anthropic，在託管的容器裡 | 工作很長或非同步，而且沒人想維運基礎設施 |

The Agent SDK "gives you the same tools, agent loop, and context management that power Claude Code" ([Claude Docs](https://code.claude.com/docs/en/agent-sdk/overview)). Its control surface is what makes it auditable: allow and deny rules, permission modes, limits on turns and spend, and hooks that "run in your application process, not inside the agent's context window" ([Claude Docs](https://code.claude.com/docs/en/agent-sdk/agent-loop)).

??? note "中譯"

    Agent SDK「讓你用上驅動 Claude Code 的同一套 tool、agent 迴圈和 context 管理」（[Claude Docs](https://code.claude.com/docs/en/agent-sdk/overview)）。<br>
    讓它可稽核的是它的控制面：允許與拒絕規則、權限模式、回合數與花費的上限，以及「在你的應用程式 process 中執行，而不是在 agent 的 context window 內」的 hook（[Claude Docs](https://code.claude.com/docs/en/agent-sdk/agent-loop)）。

Managed Agents moves the loop and the sandbox to Anthropic. You work with four primitives: an agent (model, system prompt and tools), an environment (where it runs and its network settings), a session (one run of the agent in that environment) and the events you send and read while it runs ([Anthropic Academy](https://academy.claude.com/courses/claude-platform-101)).

??? note "中譯"

    Managed Agents 把迴圈和 sandbox 移到 Anthropic 那邊。<br>
    你要處理四個基本元件：agent（model、system prompt 和 tool）、environment（它在哪裡跑，以及網路設定）、session（agent 在該 environment 裡的一次執行），以及執行期間你送出和讀取的 event（[Anthropic Academy](https://academy.claude.com/courses/claude-platform-101)）。

Credentials sit in vaults, and the sandbox only holds a placeholder that "is substituted with the real secret at egress" ([Claude Docs](https://platform.claude.com/docs/en/managed-agents/vaults)). A self-hosted version "keeps the managed harness while the agent runs on premises" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)).

??? note "中譯"

    憑證放在保管庫（vaults）裡，sandbox 只持有一個占位符，這個占位符「會在 egress 時換成真正的 secret」（[Claude Docs](https://platform.claude.com/docs/en/managed-agents/vaults)）。<br>
    自架版本「保留託管的 harness，同時讓 agent 在地端執行」（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）。

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/fig_agent_runtimes.png" width="2000" height="924" alt="Three ways to run the same agent loop. The options differ in who runs the loop, where the tools execute and where the session history is kept." class="pb-diagram" loading="lazy" decoding="async">
  <figcaption><strong>Figure 3.</strong> Three ways to run the same agent loop. The options differ in who runs the loop, where the tools execute and where the session history is kept.<span class="pb-cap-src">Image source: drawn by me from the Claude Docs pages on tool use, the Agent SDK and Managed Agents.</span></figcaption>
</figure>

??? note "中譯"

    圖 3．執行同一個 agent 迴圈的三種方式。<br>
    這幾個選項的差別在於誰跑迴圈、tool 在哪裡執行，以及 session 歷史存在哪裡。<br>
    （圖：我依 Claude Docs 關於 tool use、Agent SDK 和 Managed Agents 的頁面畫的。）

The second decision is what goes into the context window on each turn, because you pay for it in and out and a full window fails the request. *Claude Platform 101* teaches four patterns:

??? note "中譯"

    第二個決策是每一回合要把什麼放進 context window，因為進出都要付費，而視窗滿了請求就會失敗。
    *Claude Platform 101* 教四種模式：

1. **Just-in-time context.** Load what is needed now and let tools pull in the rest. A compliance agent calls a tool for the one section of a building code it needs and keeps the rest of the code out of its system prompt. You build this pattern yourself, because the API has no switch for it.
2. **Compaction.** The API summarizes older turns once the input crosses a threshold. One trap: the output limit applies to the summary too, and a summary cut short still replaces the old turns, so whatever was cut is gone.
3. **Prompt caching.** Mark the stable parts of a request (the system prompt, the tool definitions, a long document) and reuse them across calls at a fraction of the cost. The lesson's example is a 4,000-token system prompt called 100 times an hour.
4. **Memory.** A memory tool keeps notes across sessions in storage you implement on your side.

??? note "中譯"

    1. **即時載入 context**：只載入現在需要的，其餘讓 tool 去拉進來。
        合規 agent 會呼叫 tool 只取得需要的那一節建築法規，其餘的法規不放進 system prompt。
        這個模式要自己設計，API 沒有現成的開關。

    2. **壓縮（compaction）**：輸入超過門檻時，API 會摘要較舊的回合。
        有一個陷阱：輸出上限也適用於摘要，而被截斷的摘要仍然會取代舊的回合，所以被截掉的內容就消失了。

    3. **Prompt 快取（prompt caching）**：標記請求中不變的部分（system prompt、tool 定義、一份長文件），在多次呼叫中以一小部分的成本重複使用。
        課程的例子是一個 4,000 token 的 system prompt，每小時呼叫 100 次。

    4. **記憶（memory）**：Memory tool 把筆記跨 session 保存，儲存空間由你在自己這邊實作。

Production agents usually layer all four.

??? note "中譯"

    Production agent 通常把四種都疊用。

The third decision is the platform, and it limits the other two. *Claude Platform 101* warns that Amazon Bedrock does not support code execution, Agent Skills or the MCP connector, and that Managed Agents on Bedrock is operated by AWS with a different client. Check the feature list on the customer's cloud before you design around a feature.

??? note "中譯"

    第三個決策是平台，它會限制前兩個決策。
    *Claude Platform 101* 警告，Amazon Bedrock 不支援 code execution、Agent Skills 或 MCP connector，而 Bedrock 上的 Managed Agents 是由 AWS 營運，用的是不同的 client。
    在你圍繞某個功能做設計之前，先確認客戶所用雲端的功能清單。

The trade-off across all three options is control against operations. The more of the loop you own, the more you can log and restrict, and the more you have to run.

??? note "中譯"

    這三個選項的取捨是控制權對維運。<br>
    迴圈你擁有越多，能記錄和限制的就越多，要維運的也越多。

**In the bank case.** The bank's security team wants to see and limit every action, so the Agent SDK, running inside the bank's environment, fits best. Read tools are allowed, the only write is saving a draft note, and a hook logs every tool call to the bank's own store. Managed Agents would suit long reviews that wait on documents, but its sessions are stored, which turns into a retention question for the security section.

??? note "中譯"

    **銀行案例**：銀行的資安團隊想看到並限制每一個動作，所以最適合的是在銀行環境內執行的 Agent SDK。
    讀取 tool 允許，唯一允許的寫入是儲存草稿註記，並用一個 hook 把每次 tool 呼叫記錄到銀行自己的儲存空間。<br>
    Managed Agents 適合需要等文件的長時間審查，但它的 session 會被保存，這在資安那一節會變成資料保存期限的問題。

### Tools, skills and MCP
*Tool、skill 和 MCP*

An agent is only as useful as what it can reach and what it knows how to do. Claude has three ways to extend it, and *Claude Platform 101* gives a rule of thumb: "tools are for your stuff, skills are for your processes, and MCP is for everyone else's stuff." ([Anthropic Academy](https://academy.claude.com/courses/claude-platform-101/mcp))

??? note "中譯"

    Agent 有多好用，取決於它能接觸到什麼，以及它知道怎麼做什麼。<br>
    Claude 有三種擴充方式，*Claude Platform 101* 給了一條經驗法則：「tool 是給你自己的東西，skill 是給你的流程，MCP 是給其他人的東西。」

The rule is about who maintains the integration. You maintain a tool you write. A skill is a set of instructions and may connect to nothing at all. An MCP server is maintained by whoever publishes it, so when their API changes, they update the server and you change nothing.

??? note "中譯"

    這條規則談的是誰來維護整合。<br>
    你自己寫的 tool 由你維護。<br>
    Skill 是一組指示，不一定是整合。<br>
    MCP server 由發布它的人維護，所以他們的 API 變了，是他們更新 server，你什麼都不用改。

Inside a large company the rule bends in a useful direction. To the team building one agent, the bank's case system is someone else's system, and its owner can wrap it in an MCP server that every agent in the company shares.

??? note "中譯"

    在大公司內部，這條規則會往一個有用的方向彎曲。<br>
    對建置單一 agent 的團隊來說，銀行的案件系統是別人的系統，它的擁有者可以把它包成一個 MCP server，讓公司內每個 agent 共用。

Anthropic's method groups the reads and writes each step needs into servers, "usually one per source system", and asks you to "design tools around the agent's tasks rather than mirroring every API endpoint" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). One tool called `get_overdue_reviews` beats twenty thin wrappers around REST endpoints, because every tool description takes context and every extra choice is a chance to pick the wrong one.

??? note "中譯"

    Anthropic 的方法把每個步驟需要的讀取和寫入歸成 server，「通常一個來源系統一個」，並要求你「圍繞 agent 的任務設計 tool，而不是把每個 API endpoint 都照樣對應過來」（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）。<br>
    一個叫 `get_overdue_reviews` 的 tool，勝過二十個包著 REST endpoint 的薄包裝，因為每個 tool 描述都會佔用 context，而每多一個選項，就多一次選錯的機會。

MCP gives a server three primitives, and the course *Introduction to Model Context Protocol* sorts them by who controls them: "tools (model-controlled), resources (app-controlled), and prompts (user-controlled)" ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-model-context-protocol)). A tool is an action the model decides to call. A resource is read-only data the application decides to attach, much like a GET handler. A prompt is a prepared instruction a user picks. The choice decides who triggers a read: the model on its own, the application, or a person.

??? note "中譯"

    MCP 給 server 三種基本元件，*Introduction to Model Context Protocol* 這門課依誰來控制把它們分類：「tool（由模型控制）、resource（由應用程式控制）、prompt（由使用者控制）」（[Anthropic Academy](https://academy.claude.com/courses/introduction-to-model-context-protocol)）。<br>
    Tool 是模型自己決定要呼叫的動作。<br>
    Resource 是應用程式決定要附上的唯讀資料，很像 GET handler。<br>
    Prompt 是使用者挑選的預先寫好的指示。<br>
    這個選擇決定誰來觸發讀取：模型自己、應用程式，或是人。

Servers often expose more tools than an agent should have. The platform course's answer is to "disable everything by default, then enable only the specific tools you want" ([Anthropic Academy](https://academy.claude.com/courses/claude-platform-101/mcp)). The enterprise course applies the same idea to connectors: read-only by default, with write access phased in after the risk owner signs off ([Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence)).

??? note "中譯"

    Server 常常暴露出比 agent 該有的更多的 tool。<br>
    平台課程的答案是「預設全部停用，再只啟用你要的那幾個 tool」。<br>
    企業課程把同一個想法用在 connector 上：預設唯讀，等風險負責人簽核後再分階段開放寫入（[Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence)）。

A skill is a folder with a `SKILL.md` file: instructions, and optionally scripts and reference files. It loads in stages: "until a Skill is triggered, only its name and description occupy context" ([Claude Docs](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)). The body loads only when the description matches the task.

??? note "中譯"

    Skill 是一個含有 `SKILL.md` 檔的資料夾：裡面是指示，也可以有 script 和參考檔案。<br>
    它分階段載入：「在 skill 被觸發之前，只有它的名稱和描述佔用 context」（[Claude Docs](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)）。<br>
    只有描述和任務相符時，內文才會載入。

Two consequences follow. A skill that never fires almost always has a description problem, which is where *Introduction to agent skills* tells you to look first. And one agent can carry many skills without a huge prompt, which matters in the design section below.

??? note "中譯"

    由此得到兩個結果。<br>
    一個從不觸發的 skill，幾乎都是描述有問題，*Introduction to agent skills* 也叫你先從這裡查起。<br>
    而且一個 agent 可以帶很多 skill，prompt 卻不會變得很大，這在後面的設計那一節很重要。

Skills written for a customer need governance. Anthropic's enterprise guide says to "Maintain Skill source files in Git as the single source of truth." and that "Skill authors should not be their own reviewers" ([Claude Docs](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/enterprise)). The skills course adds the gotchas: when names collide, enterprise skills win over personal ones and personal over project ones, and subagents do not inherit skills ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-agent-skills)).

??? note "中譯"

    為客戶寫的 skill 需要治理。<br>
    Anthropic 的企業指南說要「把 skill 原始檔維護在 Git 中，作為唯一的事實來源」，也說「skill 的作者不應該自己審查自己」（[Claude Docs](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/enterprise)）。<br>
    Skills 課程補充了幾個陷阱：名稱衝突時，企業 skill 優先於個人 skill，個人 skill 優先於專案 skill，而且 subagent 不會繼承 skill（[Anthropic Academy](https://academy.claude.com/courses/introduction-to-agent-skills)）。

Finally, separate guidance from enforcement. A `CLAUDE.md` file or a system prompt is guidance, read every session and followed most of the time. A hook is code that runs at a fixed point in the loop and can block an action. *Claude Code in action* puts it in one line: "If a rule can't bend, make it a hook." ([Anthropic Academy](https://academy.claude.com/courses/claude-code-in-action/a-claude-md-that-follows)). The same holds for any agent: a rule that must never break belongs in code, a permission or an entitlement, never only in the prompt.

??? note "中譯"

    最後，要把指引和強制分開。
    `CLAUDE.md` 檔或 system prompt 是指引，每個 session 都會讀，大多數時候會被遵守。
    Hook 是在迴圈固定位置執行、而且可以擋下動作的程式碼。
    *Claude Code in action* 用一句話說明：「如果一條規則不能退讓，就把它做成 hook」（[Anthropic Academy](https://academy.claude.com/courses/claude-code-in-action/a-claude-md-that-follows)）。
    任何 agent 都一樣：一條絕不能被打破的規則，應該放在程式碼、權限或 entitlement 裡，不能只放在 prompt 裡。

These pieces are what an FDE ships. Anthropic's FDE posting asks candidates to "Deliver technical artifacts for customers like MCP servers, sub-agents, and agent skills that will be used in production workflows." ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5391016008)).

??? note "中譯"

    這些就是 FDE 要交付的東西。<br>
    Anthropic 的 FDE 職缺要求應徵者「為客戶交付技術成品，例如會用在 production 工作流程裡的 MCP server、sub-agent 和 agent skill」（[Anthropic，2026](https://job-boards.greenhouse.io/anthropic/jobs/5391016008)）。

**In the bank case.** The review procedure becomes a skill: what to check for each risk rating and which documents each customer type needs. The case system and the customer master sit behind an MCP server that the bank's platform team owns. The screening vendor's data comes through the vendor's server, read-only. The rule that the agent never closes a case lives in an entitlement and a hook, where the model cannot argue its way past it.

??? note "中譯"

    **銀行案例**：審查程序變成一個 skill：每種風險等級要檢查什麼，以及每種客戶類型需要哪些文件。
    案件系統和客戶主檔放在一個由銀行平台團隊擁有的 MCP server 後面。<br>
    篩查廠商的資料經由廠商的 server 進來，唯讀。<br>
    「Agent 絕不結案」這條規則放在 entitlement 和 hook 裡，模型沒辦法用說理繞過它。

## One engagement, step by step
*一個專案，一步一步*

Anthropic's FDEs run an engagement with a method of "five phases and 13 steps", from choosing a use case to keeping the agent working after launch ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). This part follows the method with two changes I made for teaching.

??? note "中譯"

    Anthropic 的 FDE 用一套「五個階段、13 個步驟」的方法帶一個專案，從挑選使用情境一路到上線後讓 agent 持續運作（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）。<br>
    這一部分照著這套方法走，但為了教學我改了兩處。

Defining done comes straight after discovery: the method writes acceptance criteria after the architecture, but they decide much of it. Infrastructure and security get sections of their own, drawn from other Notes from the Field articles, and Figure 1 draws them beside the steps: both start in week one and run alongside everything else. The method's step 04, designing the agent platform, covers the MCP servers, the runtime and the supporting infrastructure, so the infrastructure section starts from it.

??? note "中譯"

    「定義完成」緊接在探索之後：方法把驗收標準放在架構設計之後，但驗收標準其實決定了架構的大半。<br>
    基礎設施和資安各自成節，內容取自其他幾篇 Notes from the Field 文章；圖 1 把它們畫在步驟旁邊：兩者都從第一週就開始、和其他工作並行。<br>
    方法的第 04 步「設計 agent 平台」涵蓋 MCP server、runtime 和周邊基礎設施，所以基礎設施那一節從它開始。

The table maps the method's steps to the sections below.

| Method step | Section here |
|---|---|
| 01 Prioritize the use case | Choose the problem worth solving |
| 02 Discover the use case | Run discovery and write the scope |
| 03 Design the agent architecture | Design one agent first |
| 04 Design the agent platform | Ask for the infrastructure in week one |
| 05 Design the acceptance criteria | Define done before you build |
| 06 Build the agent prototype, 07 Create the evals, 08 Hillclimb on the evals, 10 Run in production shadow mode | Prove it with evals |
| 09 Set up the prod environment, 11 Finalize go-live sign-off, 12 Plan the rollout, 13 Maintain the agent | Go live and hand over |

??? note "中譯"

    下表把這套方法的步驟對到下面各節：01 對「選對要解的問題」，02 對「做探索訪談，寫下範圍」，03 對「先設計一個 agent」，04 對「第一週就把基礎設施要到」，05 對「動手前先定義完成」，06 到 08 和 10 對「用 eval 證明」，09 和 11 到 13 對「上線與交接」。

### Choose the problem worth solving
*選對要解的問題*

Most enterprises Anthropic works with have "anywhere from tens to hundreds of proposed agentic use cases", and the FDE's first job is to narrow that list ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). The method uses two checkpoints: is the work agent-shaped, and is the organization ready to build it?

??? note "中譯"

    Anthropic 合作的大多數企業有「從數十個到數百個不等的 agent 用例提案」，FDE 的第一項工作就是縮小這份清單（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）。<br>
    這套方法用兩個檢查點：這項工作適不適合 agent 做，以及組織有沒有準備好建置它。

Before scoring a use case, rule out the other solutions. "An ML model is often better for prediction, an OR solver for optimization, plain code for fully deterministic workflows, and a single API call for a one-pass classification or summarization task."

??? note "中譯"

    在替 use case 打分數之前，先排除其他解法。<br>
    「預測用 ML 模型通常更好，最佳化用 OR solver，完全確定性的工作流程用一般程式碼，一次完成的分類或摘要任務用單次 API 呼叫。」

Real processes mix these, so the method judges a process step by step and writes code wherever rules are enough. It names the classic mistake: "A common failure is building an agent for work that turns out to be fully deterministic once someone writes the rules down."

??? note "中譯"

    真實的流程是這些的混合，所以這套方法逐步判斷一個流程，只要規則就夠的地方就寫程式碼。<br>
    它點出了經典的錯誤：「常見的失敗，是替一項工作建了 agent，結果有人把規則寫下來之後，才發現它其實是完全確定性的。」

What is left goes through a checklist with two halves.

??? note "中譯"

    剩下的 use case 要通過一份分成兩半的檢查清單。

1. **Technical shape: can an agent do this well?** Orchestration (several steps and systems, with reasoning between them), judgment (context, ambiguity or policy to interpret), steerability (a written procedure exists or could be written in days), verifiable output (a report, an extraction or a decision memo that can be checked) and definability (the trigger, the inputs and "done" each fit in one sentence).
2. **Commercial shape: should we build it?** Business value (a measurable outcome), volume and frequency (enough cases to clear an ROI bar once cost per case is included), error tolerance, compensating controls (such as a maker-checker process, so that one missed check does not always lead to an agent error reaching the final output) and durability (still worth having in a year).

??? note "中譯"

    1. **技術面：agent 能做好這件事嗎？** 編排（多個步驟和系統，中間需要推理）、判斷（需要解讀的 context、模糊性或政策）、可引導性（已有書面程序，或可以在幾天內寫出來）、可驗證的輸出（可以檢查的報告、擷取結果或決策備忘錄），以及可定義性（觸發條件、輸入和「完成」各自可以用一句話說清楚）。
    2. **商業面：我們該建它嗎？** 商業價值（可衡量的成果）、量和頻率（把每件案子的成本算進去之後，案件夠多，足以越過 ROI 門檻）、容錯度、補償性控制（例如 maker-checker 流程，讓漏掉一項檢查不一定會變成 agent 的錯誤、進到最終輸出），以及持久性（一年後仍然值得擁有）。

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/ext_use_case_grid.png" width="2040" height="1500" alt="Technical fit against commercial fit. The top right gets built first. Each off-diagonal square has one case left to prove: the technical case, or the business case." loading="lazy" decoding="async">
  <figcaption><strong>Figure 4.</strong> Technical fit against commercial fit. The top right gets built first. Each off-diagonal square has one case left to prove: the technical case, or the business case.<span class="pb-cap-src">Image source: <a href="https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents">Sticha, 2026</a>.</span></figcaption>
</figure>

??? note "中譯"

    圖 4．技術適配度對商業適配度。<br>
    右上角的先建。<br>
    每個不在對角線上的方格，各還有一個論點要證明：技術面的論點，或商業面的論點。<br>
    （圖片來源：[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)。）

A use case can be agent-shaped and valuable and still not be ready. The readiness checkpoint asks for named systems with confirmed credentials and network paths, written procedures and known edge cases, read access to live data, the right people (a business decision owner who can settle disputed cases, experts with weekly time for review, an engineer for the connectors, an executive sponsor) and a security review path that has already started.

??? note "中譯"

    一個 use case 可以適合 agent、也有價值，但仍然沒準備好。<br>
    準備度檢查點要求：有名稱的系統，並已確認憑證和網路路徑；書面程序和已知的邊界情況；對正式資料的讀取權；對的人（能裁決有爭議案件的業務決策者、每週有時間做審查的專家、負責 connector 的工程師、一位高階主管贊助人）；以及一條已經啟動的資安審查路徑。

"In our experience, most of the schedule risk in a build sits in this list." A use case that fails here is delayed with a short list of what has to change.

??? note "中譯"

    「依我們的經驗，建置的大部分時程風險都在這份清單裡。」<br>
    在這裡沒過的 use case 會被延後，並附上一份簡短的待改項目清單。

The checkpoints have a cost. Scoring tens of use cases and chasing readiness takes weeks before anything is built, and the checklist says no, or not yet, to sponsors who expected a yes. What they buy is a first agent on work where both the technical and the business case are already made, and a first success is what earns the second engagement.

??? note "中譯"

    這兩道關卡有代價。<br>
    替幾十個使用情境評分、追準備度，要在動手前花掉好幾週，而且清單會對原本期待聽到「好」的 sponsor 說「不行」或「還不行」。<br>
    換來的是：第一個 agent 落在技術面和商業面理由都已經成立的工作上，而第一次的成功，才換得到第二個專案。


**In the bank case.** Overdue periodic KYC reviews pass the technical half:

1. The work spans the case system, screening results and documents (orchestration).
2. Deciding whether a screening hit is the same person, or whether a source of wealth is plausible, takes judgment.
3. The bank's review procedure is written.
4. The output is a disposition memo with evidence.
5. The trigger (a review past its due date), the input (the customer file) and "done" (a drafted disposition a reviewer can accept or reject) each fit in a sentence.

??? note "中譯"

    **銀行案例**：逾期的定期 KYC 審查通過了技術面的檢查：工作橫跨案件系統、篩查結果和文件（編排）；判斷一個篩查命中是不是同一個人、或一筆財富來源是否合理，需要判斷力；銀行的審查程序已有書面；輸出是附證據的處置備忘錄；而觸發條件（審查超過到期日）、輸入（客戶檔案）和「完成」（一份審查人員可以接受或退回的處置草稿）都能用一句話說清楚。

Commercially, the backlog carries regulatory pressure, and the return can be estimated before any data arrives. With illustrative numbers that I chose: if 300 files are overdue and a manual periodic review takes about three hours, clearing the backlog by hand costs about 900 reviewer hours. If the agent assembles each file and drafts the disposition so that a reviewer needs about one hour to decide, the same backlog costs about 300 reviewer hours plus the agent's run cost.

??? note "中譯"

    在商業面，積壓帶來法規壓力，而報酬在拿到任何資料之前就能先估算。<br>
    用我自己選的說明用數字：假設有 300 件逾期，人工做一次定期審查約三小時，靠人力清完積壓約要 900 個審查工時。<br>
    如果 agent 先整理好每份檔案並起草處置，讓審查人員約一小時就能做決定，同一批積壓約需 300 個審查工時，再加上 agent 的執行成本。

The saving repeats, because higher-risk customers come up for review again. MAS's guidelines give yearly review as an example. Error tolerance is low for sanctions and PEPs, which is acceptable only because the bank already has maker-checker review and QA sampling. The readiness questions are sharper: who settles a disputed case, and do the reviewers have weekly hours for the project while the backlog is still growing?

??? note "中譯"

    這筆節省會一再發生，因為高風險客戶還會再輪到審查；MAS 的指引就以每年一次為例。<br>
    制裁和 PEP 的容錯度很低，之所以還能接受，只是因為銀行本來就有 maker-checker 審查和 QA 抽查。<br>
    準備度的問題更尖銳：誰來裁決有爭議的案件？積壓還在增加時，審查人員每週有時間投入這個專案嗎？

### Run discovery and write the scope
*做探索訪談，寫下範圍*

Discovery fills in what the checkpoints need to know, and it is hard because the knowledge of how the work is done "is not written down, and where it is, it is often out of date." ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). The method runs deep-dive sessions with subject matter experts (SMEs), watches the workflow end to end, and records baseline metrics: volume, cycle time, error rate and whatever quality measure the team already uses.

??? note "中譯"

    探索負責補齊兩道關卡需要知道的事，而它很難，因為工作怎麼做的知識「沒有被寫下來，就算有，也常常已經過時」。<br>
    這套方法會和領域專家（SME）進行深入訪談、從頭到尾觀察工作流程，並記錄基準指標：量、週期時間、錯誤率，以及團隊已經在用的任何品質指標。

The output is an agent requirements document (ARD), which covers the business problem, the current workflow, the proposed scope, guardrails and human review, success criteria, security, and roles, risks and timeline. The method's advice is to open the ARD on day one, before most sections can be filled, so that its gaps set the agenda for each session. An expert's hour spent on a gap is worth more than an hour of open questions.

??? note "中譯"

    輸出是一份 agent 需求文件（ARD），內容涵蓋業務問題、目前的工作流程、建議的範圍、護欄與人工審查、成功標準、資安，以及角色、風險與時程。<br>
    這套方法的建議是第一天就把 ARD 開起來，即使大多數段落還填不了，這樣它的空白就能決定每次訪談的議程。<br>
    把專家的一小時花在一個空白上，比花在一小時的開放式問題上更有價值。

Practitioners say the same thing in their own words. Nabeel Qureshi, an FDE at Palantir for about eight years, wrote: "Your effectiveness directly correlates to how quickly you can learn to speak the customer's language" ([Qureshi, 2024](https://nabeelqu.substack.com/p/reflections-on-palantir)). Vinoo Ganesh, who trained Palantir engineers for the role, puts it as "your job as an FDE should be to collect nouns and verbs": the objects and actions of the business ([Ganesh](https://latent.space/p/forward-deployed-engineer-best-practices)).

??? note "中譯"

    從業者用自己的話說了同樣的事。<br>
    Nabeel Qureshi 在 Palantir 當了大約八年的 FDE，他寫道：「你的效率，直接取決於你多快學會說客戶的語言」（[Qureshi，2024](https://nabeelqu.substack.com/p/reflections-on-palantir)）。<br>
    訓練過 Palantir 工程師擔任這個角色的 Vinoo Ganesh 這樣說：「你身為 FDE 的工作，應該是蒐集名詞和動詞」，也就是業務裡的物件和動作（[Ganesh](https://latent.space/p/forward-deployed-engineer-best-practices)）。

At Ramp, the warning is about what happens without scoping: the build turns into a "token-maxxing slop cannon." ([Mehr, 2026](https://ai.engineer/talks/how-forward-deployed-engineering-is-done-at-ramp)). Cheap code raises the cost of building the wrong thing, because more of it gets built before anyone checks the direction.

??? note "中譯"

    在 Ramp，警告的是沒有界定範圍時會發生什麼：建置會變成一座「狂燒 token 的垃圾砲」（[Mehr，2026](https://ai.engineer/talks/how-forward-deployed-engineering-is-done-at-ramp)）。<br>
    程式碼變便宜，反而讓建錯東西的代價上升，因為在有人檢查方向之前，已經建了更多。

Each section of the ARD has an owner on the customer's side, and a stakeholder map is that list with names on it. The sponsor states the business problem and the measure that will count as success. The operations lead owns the current workflow and is often the person who settles disputed cases.

??? note "中譯"

    ARD 的每一節在客戶那邊都有一個負責人，利害關係人地圖就是把這份清單填上名字。<br>
    Sponsor 說明業務問題，以及什麼樣的衡量算成功。<br>
    營運主管掌握現在的工作流程，也常常是裁決有爭議案件的人。

Risk and compliance own the critical errors and the actions that must stay with people. The data and platform owners decide access, the gateway and where the agent may run. The people who do the work show how it is really done, which is rarely how the procedure says it is done. QA knows how quality is measured today, which becomes the baseline.

??? note "中譯"

    風險與法遵負責嚴重錯誤，以及哪些動作必須留給人做。<br>
    資料和平台的負責人決定存取權、gateway，以及 agent 可以在哪裡跑。<br>
    實際做這份工作的人，會讓你看到工作真正怎麼做，而那很少和程序書上寫的一樣。<br>
    QA 知道今天品質怎麼衡量，那就是你的基準。

Order the sessions by what blocks the rest. Access and security take longest to arrange, so their owners come early, before you understand the workflow in detail. Watching the work comes next, because it changes the questions you ask everyone else.

??? note "中譯"

    訪談的順序，依什麼會卡住其他事情來排。<br>
    存取權和資安最花時間安排，所以它們的負責人要早點談，甚至在你搞懂工作流程細節之前。<br>
    接著是看實際工作，因為它會改變你要問其他所有人的問題。

When two stakeholders disagree, for example a sponsor who wants throughput and a compliance lead who wants every file reviewed by a person, do not settle it yourself. Write both positions into the ARD as an open decision and take it to the decision owner the readiness checkpoint asked for. An FDE who quietly picks a side builds an agent that one of the approvers will reject.

??? note "中譯"

    兩位利害關係人意見衝突時，例如 sponsor 要產能、法遵主管要每份檔案都由人審，不要自己決定。<br>
    把兩方立場都寫進 ARD，列為待決事項，交給準備度關卡要求的那位決策者。<br>
    默默選邊站的 FDE，做出來的 agent 會被其中一位核准者退回。

Discovery ends in a scope that someone signs. At Anthropic that document belongs to a technical deployment lead who works beside the FDEs. The posting for that role asks for SOWs (statements of work) "with clear scope, milestones, dependencies, success criteria, and value hypotheses", and for leading discovery to "define MVP scope" ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5017903008)).

??? note "中譯"

    探索的終點，是一份有人簽字的範圍。<br>
    在 Anthropic，這份文件屬於和 FDE 並肩工作的技術部署主管（technical deployment lead）。<br>
    這個職缺要求的 SOW（工作說明書）要「有明確的範圍、里程碑、相依關係、成功標準和價值假設」，並要求帶領探索、「界定 MVP 範圍」（[Anthropic，2026](https://job-boards.greenhouse.io/anthropic/jobs/5017903008)）。

A value hypothesis is a sentence that can turn out false, such as this one: drafting cuts reviewer time per periodic review from three hours to one, with no rise in QA findings. Its baseline is the number measured during discovery, and the KPI is the same measurement after launch. The scope lists what is out as plainly as what is in, because anything left unsaid is what each stakeholder assumes is included.

??? note "中譯"

    價值假設是一句可能被證明為錯的話，例如「起草讓每件定期審查的審查時間從三小時降到一小時，而且 QA 發現的問題沒有增加」。<br>
    它的基準是探索期間量到的數字，KPI 則是上線後同一個衡量。<br>
    範圍要把不做的事寫得和要做的事一樣清楚，因為沒寫出來的部分，每位利害關係人都會以為包含在內。


The Residency's final practical tested exactly this step, and the participant called it the hardest part: about ten hours of interviews with AI-played stakeholders, where Claude could not yet tell which questions were worth digging into ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=149s)). *AI Fluency for builders* starts its running project the same way, with a lesson in which you write no code at all: decompose the customer's problem first, then decide what AI does at each step ([Anthropic Academy](https://academy.claude.com/courses/ai-fluency-for-builders)).

??? note "中譯"

    Residency 的期末實作正好測試了這個步驟，參加者說它是最難的部分：大約十個小時和由 AI 扮演的利害關係人訪談，而 Claude 還無法判斷哪些問題值得追問（[Zhang，2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=149s)）。
    *AI Fluency for builders* 的實作專案也是這樣開頭的，有一課完全不寫程式：先拆解客戶的問題，再決定 AI 在每一步做什麼（[Anthropic Academy](https://academy.claude.com/courses/ai-fluency-for-builders)）。

The trade-off is expert time. Thorough discovery uses hours of the same people who keep the business running. The ARD-gap agenda is how you spend those hours well. A scope signed too early has the opposite cost: it fixes whatever you misunderstood, and the eval later measures the wrong thing precisely.

??? note "中譯"

    取捨在於專家的時間。<br>
    徹底的探索會用掉讓業務運轉的那些人好幾個小時。<br>
    用 ARD 空白來排議程，就是把這些時間花得值得的方法。<br>
    範圍太早簽定則是相反的代價：它把你誤解的地方固定下來，之後的 eval 會精準地量錯東西。

**In the bank case.** The practical's nine stakeholders map onto the ARD almost one to one ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=108s)):

1. The COO, as sponsor.
2. The Head of Financial Crime Operations, who owns the review workflow and is the natural decision owner.
3. The Deputy MLRO (deputy to the money laundering reporting officer), who owns the critical errors and what must stay human.
4. The Head of Data Platform Engineering, who owns the bank's AI gateway.
5. Vendor management, for the screening vendor's contract and limits.
6. A senior KYC analyst, who shares the KYC system on screen.
7. A second KYC analyst.
8. The QA lead, whose sampling becomes the baseline.
9. A platform engineer.

??? note "中譯"

    **銀行案例**：實作裡的九位利害關係人，幾乎一對一對應到 ARD 的各節：COO 是 sponsor；金融犯罪營運主管掌管審查流程，是當然的決策者；副 MLRO（洗錢防制申報主管的副手）負責嚴重錯誤和必須留給人的決定；資料平台工程主管掌管銀行的 AI gateway；供應商管理負責篩查廠商的合約和用量上限；一位資深 KYC 分析師會分享畫面展示 KYC 系統；另一位 KYC 分析師；QA 主管，其負責的抽查會成為基準；還有一位平台工程師（[Zhang，2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=108s)）。

With a limited number of conversations, I would start with the Head of Financial Crime Operations (problem, workflow, decision owner), then watch the senior analyst's screen, then talk to the Deputy MLRO, the QA lead and the data platform head, and keep the COO for signing the scope.

??? note "中譯"

    對話次數有限，我會先找金融犯罪營運主管（問題、流程、決策者），再看資深分析師的畫面，接著談副 MLRO、QA 主管和資料平台主管，把 COO 留到簽範圍的時候。

### Define done before you build
*動手前先定義「完成」*

Acceptance criteria are "everything the approvers will judge the agent on" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). The method lists six parts:

??? note "中譯"

    驗收標準是「核准者用來評判 agent 的一切」（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）。<br>
    這套方法列出六個部分：

1. **Accuracy targets**, with how they are measured, sampled and regression-tested.
2. **Critical errors**: a short list, agreed with risk and compliance, of mistakes the agent must never make or that must always be caught. Tiering risks lets you set a target per tier.
3. **Human-in-the-loop checkpoints** on high-risk or irreversible actions.
4. **Entitlements**: what the agent may read, what it may write, and what stays human-only.
5. **Interaction**: how the agent is triggered, where users see its output, how they escalate or override it.
6. **Business metrics**, leading and lagging, each with a baseline.

??? note "中譯"

    1. **準確度目標**，以及如何衡量、抽樣和做回歸測試。
    2. **嚴重錯誤**：一份簡短的清單，和風險與合規團隊談定，列出 agent 絕不能犯、或一定要被抓到的錯誤。
        把風險分級後，就能為每一級設定目標。

    3. **人在迴圈中（human-in-the-loop）的檢查點**，用在高風險或不可逆的動作上。
    4. **Entitlement**：agent 可以讀什麼、可以寫什麼，以及哪些只留給人。
    5. **互動**：agent 怎麼被觸發、使用者在哪裡看到它的輸出、怎麼升級或推翻它。
    6. **業務指標**，領先和落後指標都要有，每一項都有基準值。

When you agree them matters as much as what they say. The method agrees them "in writing, with the teams who will sign off on them, before the build starts." Numbers are a starting point that you adjust once you have run real experiments on real data. Then you lock them before production testing, "because a bar that keeps moving is a common reason a go-live is delayed". The bar is the gate for go-live, and the agent may exceed it.

??? note "中譯"

    什麼時候談定，和內容寫什麼一樣重要。<br>
    這套方法要求「以書面形式，和將來要簽核的團隊一起，在建置開始前」談定。<br>
    數字只是起點，等你在真實資料上跑過實驗後再調整。<br>
    然後在 production 測試之前把它們鎖定，「因為標準一直在動，是 go-live 延後的常見原因」。<br>
    這條標準是 go-live 的關卡，agent 可以超過它。

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/ext_acceptance_bar.gif" alt="An acceptance bar set after the results keeps moving. A bar agreed at design time turns go-live into a go/no-go decision." loading="lazy" decoding="async">
  <figcaption><strong>Figure 5.</strong> An acceptance bar set after the results keeps moving. A bar agreed at design time turns go-live into a go/no-go decision.<span class="pb-cap-src">Image source: <a href="https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents">Sticha, 2026</a>.</span></figcaption>
</figure>

??? note "中譯"

    圖 5．在看到結果之後才設定的驗收標準，會一直移動。<br>
    在設計階段談定的標準，則讓 go-live 變成一個 go/no-go 決定。<br>
    （圖片來源：[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)。）

*Introduction to evals* derives the accuracy number from a rule: "Set an accuracy floor from what one wrong answer would cost you" ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-evals)). Its example is Meridian, a fictional consultancy that extracts three fields from 50 project reports a month. A wrong answer means about five minutes of checking a report by hand, and the engineers can absorb five such checks a month.

??? note "中譯"

    *Introduction to evals* 用一條規則推出準確度數字：「依照一個錯誤答案會讓你付出的代價，來設定準確度下限」（[Anthropic Academy](https://academy.claude.com/courses/introduction-to-evals)）。
    它的例子是 Meridian，一家虛構的顧問公司，每月要從 50 份專案報告中擷取三個欄位。<br>
    一個錯誤答案，代表大約要花五分鐘用手動檢查一份報告，而工程師每月能吸收五次這樣的檢查。

Five of 50 is 10%, so the floor is 90%. If one wrong answer cost $1,000 because it reached a client, the floor would be 100% and the price of the model would hardly matter. The course compares this to buying a ladder: measure the wall before you compare prices, because a ladder that is too short is useless at any price.

??? note "中譯"

    50 份裡有 5 份是 10%，所以下限是 90%。<br>
    如果一個錯誤答案送到客戶手上、代價是 1,000 美元，下限就會是 100%，模型的價格幾乎不重要。<br>
    課程把這比作買梯子：先量牆有多高，再比較價格，因為太短的梯子不管多便宜都沒用。

*AI Fluency for builders* brings the same discipline down to individual requirements. One objective is to "Write acceptance tests that define done before a single line of code exists" ([Anthropic Academy](https://academy.claude.com/courses/ai-fluency-for-builders)). Each test must be concrete enough that a stranger could say pass or fail, as in "A patient with a basic smartphone can find the current wait time in under 30 seconds without creating an account." ([Anthropic Academy](https://academy.claude.com/courses/ai-fluency-for-builders/delegation-the-builder-s-toolkit))

??? note "中譯"

    *AI Fluency for builders* 把同樣的紀律落實到每一項需求。
    其中一個目標是「在寫下任何一行程式碼之前，就寫出定義完成的驗收測試」（[Anthropic Academy](https://academy.claude.com/courses/ai-fluency-for-builders)）。<br>
    每個測試都要具體到讓一個陌生人能說出通過或不通過，例如「手機很基本的病患，能在 30 秒內、不用建立帳號，就找到目前的候診時間。」

The course then traces a "Description Chain" from the user's voice to a requirement, a technical spec, an instruction to the AI and the tests. When the code works and the product does not, the break is upstream of the prompt. Finished work is judged through five lenses, correctness, quality, fit, experience and responsibility, and someone makes the call to ship it, fix it or stop it.

??? note "中譯"

    課程接著追蹤一條「Description Chain」，從使用者的聲音，經過需求、技術規格、給 AI 的指示，到測試。<br>
    當程式碼能跑、產品卻不行時，斷點是在 prompt 的上游。<br>
    完成的工作用五個角度來評判：正確性、品質、適配度、體驗和責任，然後由某個人決定要出貨、修正還是停下。

The Residency's final practical forced this step into a form: before seeing any data, the participant had to say what he would build first, what he would leave out and why, and how he would test it ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=176s)). That form is a small acceptance-criteria document. "Leave out" is the scope decision, and "how to test" is the first draft of the eval.

??? note "中譯"

    Residency 的期末實作把這一步逼成一種形式：在看到任何資料之前，參加者必須說出他會先建什麼、會把什麼排除在外以及原因，還有他會怎麼測試（[Zhang，2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=176s)）。<br>
    這個形式就是一份小型的驗收標準文件。<br>
    「排除在外」是範圍決策，「怎麼測試」是 eval 的第一版草稿。

The trade-off is between locking too early and never locking. A bar agreed before any experiment may be wrong. A bar that is never locked lets every stakeholder move it. Adjusting once on real data and then locking is the compromise.

??? note "中譯"

    取捨在於太早鎖定，還是從不鎖定。<br>
    在任何實驗之前談定的標準，可能是錯的。<br>
    一直不鎖定的標準，會讓每個利害關係人都能移動它。<br>
    折衷辦法是在真實資料上調整一次，然後鎖定。

**In the bank case.** The critical errors, written as things the agent could do: drafting a "clear" disposition on a true sanctions match, failing to escalate a hit on a PEP, and recommending closure while a required document is missing. None of them gets a percentage target, because a percentage admits some misses.

??? note "中譯"

    **銀行案例**：把嚴重錯誤寫成 agent 可能做出的行為：對真正的制裁比對起草「排除」的處置、沒有把 PEP 命中往上呈報，以及在缺少必要文件時建議結案。
    這幾項都不設百分比目標，因為百分比代表容許漏掉一些。

They are enforced by design: the agent can only draft, a person decides every disposition, and code checks that every sanctions or PEP hit in the screening results appears in the draft as an escalation. Entitlements: read the case system and the screening results, save draft notes, nothing else.

??? note "中譯"

    它們靠設計來保證：agent 只能起草，每一個處置都由人決定，並由程式檢查篩查結果裡的每一個制裁或 PEP 命中，都在草稿裡列為呈報。<br>
    權限：讀取案件系統和篩查結果、儲存草稿註記，除此之外都不行。

The eval then checks that design, but it cannot prove a rate. With zero misses in n independent cases, the 95% upper bound on the true miss rate is about 3/n, the "rule of three" ([Hanley and Lippman-Hand, 1983](https://doi.org/10.1001/jama.1983.03330370053031)). Thirty seeded cases without a miss show only that the rate is probably below 10%. Showing below 1% takes about 300.

??? note "中譯"

    這時 eval 檢查的是這個設計，它沒辦法證明一個比率。<br>
    在 n 個獨立案例中零失誤，真實失誤率的 95% 上界約是 3/n，也就是「三法則」（rule of three）（[Hanley 與 Lippman-Hand，1983](https://doi.org/10.1001/jama.1983.03330370053031)）。<br>
    30 個刻意放進去的案例都沒漏，只能說明失誤率大概低於 10%；要說明低於 1%，大約需要 300 個。

Routine fields on low-risk files get a floor the Meridian way. With illustrative numbers: if the agent drafts 60 low-risk files a week and the QA team can rework 6 wrong drafts a week, 6 of 60 is 10%, so the floor is 90%.

??? note "中譯"

    低風險檔案的例行欄位，用 Meridian 的方式訂下限。<br>
    用說明用的數字：如果 agent 每週起草 60 份低風險檔案，而 QA 團隊每週能重做 6 份錯誤的草稿，60 份裡 6 份是 10%，所以下限是 90%。

### Ask for the infrastructure in week one
*第一週就把基礎設施要到*

The longest delays come from outside the agent. When Anthropic asked 15 of its FDEs about recent deployments, "14 said the infrastructure the agent needed wasn't in place when work began." On one project data access took about five months, and on another production MCP servers took about two ([Bricken, 2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build)).

??? note "中譯"

    最長的延誤來自 agent 之外。<br>
    Anthropic 詢問自家 15 位 FDE 最近的部署時，「有 14 位說專案開始時，agent 需要的基礎設施還沒就位」。<br>
    其中一個專案的資料存取花了大約五個月，另一個專案的 production MCP server 花了大約兩個月（[Bricken，2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build)）。

The same article offers an explanation for why agents spread fastest in software engineering. Software teams already have "code it can read, a place to run, and tests that show whether the work is right." Most other enterprise teams start without any of the three. It also gives a test for when the gap is closed: "An agent is production-ready when it reaches systems through one governed route, records a transcript of every run, and has quality eval results on realistic business data."

??? note "中譯"

    同一篇文章也解釋了為什麼 agent 在軟體工程領域擴散得最快。<br>
    軟體團隊本來就有「它能讀的程式碼、能跑的地方，以及能顯示工作對不對的測試」。<br>
    多數其他企業團隊一開始這三樣都沒有。<br>
    它還給了一個判斷缺口何時補上的測試：「一個 agent 達到 production-ready，是當它經由一條受管控的路徑存取系統、為每次執行記錄 transcript，並且在真實的業務資料上有品質 eval 結果。」

The production-ready stack has seven parts. Each is easiest to understand through what goes wrong without it.

??? note "中譯"

    Production-ready 的堆疊有七個部分。<br>
    每一個，都最容易從少了它會出什麼問題來理解。

1. **Backend access and capacity.** Without an API there is no tool to call. Capacity is the part people forget: internal systems are rate-limited for people clicking, and an agent makes many concurrent calls. Estimate the agent's peak load and load-test a replica before the first production run.
2. **A test case schema and data intake.** Experts can rarely put years of judgment into words on request, but they can look at one case and say what is wrong with it, as in "that's wrong, a small overage from this supplier is always the freight surcharge." Agree a schema for test cases with them first, and open an approved channel for submitting cases. Then use the business's own records: every closed case already holds an input and a human decision, so a frozen copy of closed cases becomes ground truth before the agent exists. Hide each case's resolution from the agent during evals.
3. **An MCP gateway.** Without one, every system is a separate integration with its own credential, security review and audit log. A gateway gives the agent one endpoint, checks identity, authorizes each tool, logs every call, and routes eval traffic to the frozen copy and production traffic to the live systems, based on which credential the agent uses.
4. **An agent runtime.** A laptop is fine for a demo. One hundred test cases with five trials each is already 500 runs, and a score from an environment you will not deploy means little. The runtime pins the harness in a container with a network policy, and both evals and production run there.
5. **An observability platform.** Every run leaves a transcript: each tool call, what came back and what the agent decided next. Stored with the versions that produced it, a transcript is how you explain a failure. Experts need it too, as one page showing the case, the agent's answer, the expected answer and the transcript.
6. **An evaluation harness.** One command runs every case, grades the results and reports a score. During an eval, the agent's writes go to a log, and the real systems stay untouched.
7. **A release pipeline.** New agent versions run against the regression set and are promoted only if they pass.

??? note "中譯"

    1. **後端存取與容量**：沒有 API 就沒有可呼叫的 tool。
        容量是大家會忘的部分：內部系統的 rate limit 是照人在點擊來設的，而 agent 會發出大量並行呼叫。
        估算 agent 的尖峰負載，並在第一次 production 執行之前，用一個複本做壓力測試。

    2. **測試案例 schema 與資料收集**：專家很少能被要求就把多年的判斷說成文字，但他們可以看一個案件，說出錯在哪裡，例如「這是錯的，這家供應商的小額超收一律是運費附加費」。
        先和他們談定測試案例的 schema，並開一個核准過的管道讓大家提交案例。
        然後用業務自己的紀錄：每一件已結案的案子都已經有輸入和人的決定，所以一份已凍結的結案複本，在 agent 存在之前就能成為 ground truth。
        在 eval 期間，要對 agent 隱藏每個案例的結果。

    3. **MCP gateway**：沒有它，每個系統都是一個獨立的整合，各有自己的憑證、資安審查和稽核日誌。
        Gateway 給 agent 一個單一端點，檢查身分，授權每個 tool，記錄每次呼叫，並依 agent 使用的憑證，把 eval 流量導向凍結的複本、把 production 流量導向正式系統。

    4. **Agent runtime**：筆電拿來做 demo 沒問題。
        100 個測試案例、每個五次嘗試，就已經是 500 次執行，而且在一個你不會部署的環境裡得到的分數，意義不大。
        Runtime 把 harness 固定在一個有網路政策的容器裡，eval 和 production 都在那裡執行。

    5. **Observability 平台**：每次執行都會留下 transcript：每次 tool 呼叫、回傳了什麼，以及 agent 接著決定了什麼。
        連同產生它的版本一起存下來，transcript 就是你解釋失敗的方式。
        專家也需要它，以一個頁面呈現案例、agent 的答案、預期的答案和 transcript。

    6. **Eval harness**：一個指令就跑完所有案例、為結果評分並回報分數。
        在 eval 期間，agent 的寫入會進到日誌，不會寫到真實系統。

    7. **發布 pipeline**：新版本的 agent 會對回歸測試集執行，通過才會升級。

Security, governance and compliance requirements sit around all seven. The article leaves them aside because most enterprises settle them when they first adopt Claude. The security section below covers what is specific to one agent.

??? note "中譯"

    資安、治理和合規的要求圍繞在這七個部分外面。<br>
    這篇文章把它們擺在一邊，因為大多數企業在第一次採用 Claude 時就已經處理過了；下面的資安那一節談的是只和單一 agent 有關的部分。

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/ext_production_stack.png" width="2280" height="1590" alt="The production-ready stack. Closed cases from a frozen snapshot become test cases (1). The harness runs them through the runtime (2, 3), tool calls go through the gateway to the snapshot (4), and transcripts go to the observability platform (5), where experts review them (6) and add new cases and rule fixes for the next run (7)." loading="lazy" decoding="async">
  <figcaption><strong>Figure 6.</strong> The production-ready stack. Closed cases from a frozen snapshot become test cases (1). The harness runs them through the runtime (2, 3), tool calls go through the gateway to the snapshot (4), and transcripts go to the observability platform (5), where experts review them (6) and add new cases and rule fixes for the next run (7).<span class="pb-cap-src">Image source: <a href="https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build">Bricken, 2026</a>.</span></figcaption>
</figure>

??? note "中譯"

    圖 6．Production-ready 的堆疊。<br>
    凍結快照中的已結案案例變成測試案例（1）。<br>
    Harness 讓它們通過 runtime 執行（2、3），tool 呼叫經由 gateway 到快照（4），transcript 送到 observability 平台（5），專家在那裡審查它們（6），並為下一輪新增案例和規則修正（7）。<br>
    （圖片來源：[Bricken，2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build)。）

Observability earns its place in a story from the article. An agent kept getting cases wrong, and its summaries only said that some data was not available. The transcripts showed that the tool fetching that data failed on every call because an input key needed trimming. It was a one-line fix, and without transcripts nobody would have looked at that tool.

??? note "中譯"

    文章裡有一個故事，說明 observability 為什麼值得。<br>
    一個 agent 一直把案子做錯，它的摘要只說有些資料無法取得。<br>
    Transcript 顯示，取得那份資料的 tool 每次呼叫都失敗，因為一個輸入的 key 需要去除前後空白。<br>
    那只是改一行的修正，而沒有 transcript，沒有人會去看那個 tool。

The practical skill is turning this list into requests on day one, each with an owner. The article's table does exactly that:

??? note "中譯"

    實用的技能，是把這份清單在第一天就變成各有負責人的請求。<br>
    文章裡的表格正是這樣做的：

| Request | Usually owned by |
|---|---|
| Read-only access to the input and output data of the workflow | Business unit IT or the central platform team |
| API access, rate limits and a replica for load testing | System owners |
| A test case schema and five cases written by experts | Business sponsor, experts, data governance, system owners |
| One gateway endpoint with separate identities for evals and production | Platform and security |
| A sandboxed place to run the agent | Platform and security |
| Approved storage and retention for transcripts | Compliance and platform |
| A named engineer with time to build the harness | The team building the agent |
| Written security, privacy and audit requirements | Security, compliance, audit |

??? note "中譯"

    | 請求 | 通常由誰負責 |
    |---|---|
    | 對這個工作流程的輸入與輸出資料的唯讀存取 | 業務單位 IT 或中央平台團隊 |
    | API 存取、rate limit，以及一個做壓力測試用的複本 | 系統擁有者 |
    | 一份測試案例 schema，以及由專家寫的五個案例 | 業務贊助人、專家、資料治理、系統擁有者 |
    | 一個 gateway 端點，eval 和 production 使用不同的身分 | 平台與資安 |
    | 一個有 sandbox 的 agent 執行環境 | 平台與資安 |
    | 核准過的 transcript 儲存與保存期限 | 合規與平台 |
    | 一位有時間建 harness 的指定工程師 | 建置 agent 的團隊 |
    | 書面的資安、隱私和稽核要求 | 資安、合規、稽核 |

The article also says when to skip most of this. If you are still deciding whether the use case is worth it, build a prototype on mock data, because a live demo persuades more than an architecture diagram. A single model call with no tools needs only a spreadsheet of inputs and expected outputs.

??? note "中譯"

    文章也說了什麼時候可以略過其中大部分。<br>
    如果你還在判斷這個 use case 值不值得，就用 mock 資料建一個原型；現場 demo 比架構圖更有說服力。<br>
    沒有 tool 的單次模型呼叫，只需要一份輸入和預期輸出的試算表。

An agent that only reads static documents can often use an existing product. On one engagement the customer asked for platform infrastructure first, and the FDEs agreed instead to pick a few real use cases and let them decide the platform work.

??? note "中譯"

    只讀靜態文件的 agent，常常可以用現成的產品。<br>
    在一個專案裡，客戶要求先建平台基礎設施，FDE 們則同意改成先挑幾個真實的 use case，讓它們決定平台要做哪些工作。

Practitioners have the same scars. Qureshi recalls teams that would "spend all 8-12 weeks just getting data access", and says elsewhere: "The obstacles were mostly political." ([Qureshi, 2024](https://nabeelqu.substack.com/p/reflections-on-palantir)). Infrastructure here is a negotiation as much as engineering. The FDE's job is to find the person who can say yes and to give them a request specific enough to approve.

??? note "中譯"

    從業者也有一樣的傷疤。<br>
    Qureshi 回憶有些團隊「光是拿資料存取就花掉整整 8 到 12 週」，在別處也寫道：「障礙多半是政治性的」（[Qureshi，2024](https://nabeelqu.substack.com/p/reflections-on-palantir)）。<br>
    這裡的基礎設施，既是工程，也是一場協商。<br>
    FDE 的工作是找到能說好的那個人，並給他一個具體到可以核准的請求。

The trade-off is between asking for everything before the use case has shown value, which can stall a project, and asking too late, which stalls it later. Starting with a few real use cases is the article's way through.

??? note "中譯"

    取捨在於：在 use case 證明價值之前就要求一切，可能讓專案停擺；要得太晚，則會在之後讓專案停擺。<br>
    從幾個真實的 use case 開始，是文章提出的出路。

**In the bank case.** The week-one list:

1. Read-only access to the periodic reviews closed in the last two quarters, as a frozen copy.
2. The screening vendor's rate limits.
3. A test case schema agreed with the KYC QA team, with five cases written by its reviewers.
4. A decision that customer data stays inside the bank's network. One of the article's engagements made the same call for eval data holding personal information.
5. The security team's requirements in writing.

??? note "中譯"

    **銀行案例**：第一週的清單是：最近兩季已結案的定期審查的唯讀存取，做成一份凍結的複本；篩查廠商的 rate limit；和 KYC QA 團隊談定的測試案例 schema，並附上他們的審查人員寫的五個案例；一個客戶資料留在銀行網路內的決定（文章中有一個專案為了含個人資料的 eval 資料，做了同樣的決定）；以及資安團隊的書面要求。

### Design one agent first
*先設計一個 agent*

Design starts from the process. The method first asks what the end-to-end workflow should look like with an agent in it: some steps disappear, some are added, and some move to people ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)).

??? note "中譯"

    設計從流程開始。<br>
    這套方法先問，有 agent 加入之後，端到端的工作流程應該長什麼樣子：有些步驟消失，有些被新增，有些移交給人（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）。

The target state is written at the same level of detail as the current state, so SMEs can lay the two side by side and confirm that nothing they do today has been dropped. Only then comes the agent architecture: triggers, tools, decision points, escalation paths, and how the work splits into subagents and tools.

??? note "中譯"

    目標狀態用和現況相同的細節程度來寫，讓 SME 可以把兩者並排比對，確認他們今天做的事沒有一項被漏掉。<br>
    接著才是 agent 架構：觸發條件、tool、決策點、升級路徑，以及工作如何拆成 subagent 和 tool。

Where the path is known in advance, a workflow written in code is simpler and easier to test than an agent. Anthropic's catalog of patterns (prompt chaining, routing, parallelization, orchestrator and workers, evaluator and optimizer) starts from that point and recommends the simplest pattern that works ([Anthropic, 2024](https://www.anthropic.com/engineering/building-effective-agents)).

??? note "中譯"

    當路徑事先已知時，用程式碼寫的 workflow 比 agent 更簡單，也更容易測試。<br>
    Anthropic 的模式目錄（prompt chaining、routing、parallelization、orchestrator and workers、evaluator and optimizer）從這一點出發，並建議採用行得通的最簡單模式（[Anthropic，2024](https://www.anthropic.com/engineering/building-effective-agents)）。

For the agent part, the default is one agent. The Residency's multi-agent session listed five reasons to break that default: a capability you need now, speed, a high accuracy bar, too much context, and different owners ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=27s)).

??? note "中譯"

    對於 agent 的部分，預設是一個 agent。<br>
    Residency 的 multi-agent 課列出五個打破這個預設的理由：現在就需要的能力、速度、高準確度標準、太多 context，以及不同的擁有者（[Zhang，2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=27s)）。

Anthropic's post on coordination patterns describes the shapes several of them lead to, such as a generator with a verifier, or an orchestrator with subagents ([Anthropic, 2026](https://claude.com/blog/multi-agent-coordination-patterns)). The cost is tokens: multi-agent systems "typically use 3-10x more tokens than single-agent approaches for equivalent tasks" ([Anthropic, 2026](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them)).

??? note "中譯"

    Anthropic 談協作模式的文章，描述了其中幾個理由會導向的形狀，例如生成者搭配驗證者，或協調者搭配 subagent（[Anthropic，2026](https://claude.com/blog/multi-agent-coordination-patterns)）。<br>
    代價是 token：multi-agent 系統「在同等任務下，通常比單一 agent 的做法多用 3 到 10 倍的 token」（[Anthropic，2026](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them)）。

Anthropic's Applied AI team found that many enterprise systems had split too early. In its comparisons, "a single agent with skills frequently outperformed both" a single-prompt design and a set of subagents ([Sarkis, 2026](https://claude.com/blog/building-agents-when-to-fold-subagents-into-your-main-agent-loop)).

??? note "中譯"

    Anthropic 的 Applied AI 團隊發現，許多企業系統拆得太早。<br>
    在它的比較中，「帶 skill 的單一 agent 經常勝過兩者」：單一 prompt 的設計，以及一組 subagent（[Sarkis，2026](https://claude.com/blog/building-agents-when-to-fold-subagents-into-your-main-agent-loop)）。

The article names the usual cause: enterprises "give each team or problem type its own subagent, with the agent architecture becoming a copy of their org chart (Conway’s law at work)." Each handoff between agents loses context. A subagent that writes tests does not know why the code it is testing was written that way.

??? note "中譯"

    文章點出常見的原因：企業「給每個團隊或每種問題類型各一個 subagent，讓 agent 架構變成他們組織圖的翻版（Conway 定律在作用）。」<br>
    Agent 之間每一次交接都會損失 context。<br>
    一個負責寫測試的 subagent，不知道它要測的程式碼為什麼那樣寫。

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/ext_subagents_by_problem.png" width="2024" height="980" alt="Splitting by problem type loses context at every handoff. Splitting by context keeps the work with the agent that already knows it and hands only a self-contained task, such as running the tests, to a separate verifier." loading="lazy" decoding="async">
  <figcaption><strong>Figure 7.</strong> Splitting by problem type loses context at every handoff. Splitting by context keeps the work with the agent that already knows it and hands only a self-contained task, such as running the tests, to a separate verifier.<span class="pb-cap-src">Image source: <a href="https://claude.com/blog/building-agents-when-to-fold-subagents-into-your-main-agent-loop">Sarkis, 2026</a>.</span></figcaption>
</figure>

??? note "中譯"

    圖 7．依問題類型拆分，每次交接都會損失 context。<br>
    依 context 拆分，則讓工作留在已經知道它的 agent 手上，只把自成一體的任務（例如跑測試）交給獨立的 verifier。<br>
    （圖片來源：[Sarkis，2026](https://claude.com/blog/building-agents-when-to-fold-subagents-into-your-main-agent-loop)。）

Subagents still earn their place in three situations, by the same article: when context bloat measurably degrades the single loop, when several tasks need fresh context windows in parallel that can be thrown away afterwards, and when one agent struggles to choose among its tools or holds conflicting instructions.

??? note "中譯"

    同一篇文章列出 subagent 仍然有位置的三種情況：當 context 膨脹可量測地讓單一迴圈變差時；當幾個任務需要同時平行、之後可以丟棄的全新 context window 時；以及當一個 agent 很難在它的 tool 之間做選擇，或帶有互相衝突的指示時。

Its recipe for existing systems is to "Fold subagents into the main agent one at a time by turning each one's prompts into skills and API calls into MCP tools." This is why the previous sections matter: skills that load on demand are what let one agent cover many case types.

??? note "中譯"

    它對既有系統的做法是「把 subagent 一個一個折回主 agent，方法是把每一個的 prompt 變成 skill，把它的 API 呼叫變成 MCP tool」。<br>
    這就是前面幾節很重要的原因：按需載入的 skill，讓一個 agent 能涵蓋許多案件類型。

One agent has a cost of its own. It needs every permission that any of its steps needs. When two steps belong to owners who must not share access, that is a sound reason to split, and it is the one reason on the list that a better model will not remove.

??? note "中譯"

    一個 agent 有它自己的代價。<br>
    它需要它任何一個步驟所需的每一項權限。<br>
    當兩個步驟屬於不能共用存取權限的擁有者時，這是拆分的正當理由，而且在清單上的所有理由中，這是更好的模型也消除不了的唯一一個。

**In the bank case.** One review agent carries skills per risk tier and for screening dispositions. The due-date calculation and the document checklist are plain code. Adverse media searches across every connected party run as parallel subagents with fresh contexts, each returning a short summary. High-risk files get a separate verifier that checks the draft against the evidence, because the accuracy bar there is the highest.

??? note "中譯"

    **銀行案例**：一個審查 agent 為每個風險等級和篩查處置帶有各自的 skill。
    到期日計算和文件檢查清單是一般程式碼。<br>
    對每一位關聯方做的負面新聞搜尋，以平行的 subagent 跑，各用全新的 context，每個回傳一份簡短摘要。<br>
    高風險檔案另外有一個 verifier，對照證據檢查草稿，因為那裡的準確度標準最高。

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/fig_bank_review_agent.png" width="2000" height="1008" alt="The bank&#x27;s review agent. One agent loads the skill for the file&#x27;s risk tier and calls plain code for the due date and document checks, parallel subagents for adverse media, and a verifier for high-risk drafts. Every tool call goes through the bank&#x27;s gateway, which allows reads and draft notes only and logs each call. A person decides every disposition." class="pb-diagram" loading="lazy" decoding="async">
  <figcaption><strong>Figure 8.</strong> The bank's review agent. One agent loads the skill for the file's risk tier and calls plain code for the due date and document checks, parallel subagents for adverse media, and a verifier for high-risk drafts. Every tool call goes through the bank's gateway, which allows reads and draft notes only and logs each call. A person decides every disposition.<span class="pb-cap-src">Image source: drawn by me.</span></figcaption>
</figure>

??? note "中譯"

    圖 8．銀行的審查 agent。<br>
    一個 agent 依檔案的風險等級載入對應的 skill，呼叫一般程式做到期日和文件檢查，用平行的 subagent 查負面新聞，高風險的草稿再交給驗證者。<br>
    每一次 tool 呼叫都經過銀行的 gateway，它只允許讀取和草稿註記，並記錄每次呼叫。<br>
    每一個處置都由人決定。（圖片來源：我自己繪製。）

### Prove it with evals
*用 eval 證明*

Evals need something to run against. In the method, the build starts with a day zero prototype: "Here we build the day zero prototype, using the SOP and the ARD as the basis of the first agent spec" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). The prototype does not have to be good. It has to run end to end against the test cases, because the first eval score is the starting point for everything that follows.

??? note "中譯"

    Eval 需要有東西可以跑。<br>
    在這套方法裡，建置從一個第零天原型開始：「我們在這裡做出第零天原型，以 SOP 和 ARD 作為第一份 agent 規格的基礎」（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）。<br>
    原型不必好，但要能對著測試案例從頭跑到尾，因為第一次的 eval 分數，是之後所有改進的起點。

An eval is a test for an agent, and it has a vocabulary worth learning precisely. A task is one problem with a defined success. A trial is one attempt at it. The transcript is the full record of a trial. A grader scores some part of the result, and the outcome is the final state of the systems the agent touched ([Anthropic, 2026](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)). Graders come in three kinds: code, a model, and a person.

??? note "中譯"

    Eval 是對 agent 的測試，它有一套值得精確學會的詞彙。<br>
    Task 是一個有明確成功定義的問題。<br>
    Trial 是對它的一次嘗試。<br>
    Transcript 是一次 trial 的完整紀錄。<br>
    Grader 為結果的某一部分評分，而 outcome 是 agent 碰過的系統的最終狀態（[Anthropic，2026](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)）。<br>
    Grader 有三種：程式碼、模型和人。

*Introduction to evals* explains the three graders as an exam ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-evals)). The teacher writes the exam and its answer key before anyone sits it. A machine grades the multiple-choice part from the key. A teaching assistant grades the essays from a grading guide, and the teacher grades a few essays first before trusting the assistant with the rest.

??? note "中譯"

    *Introduction to evals* 用一場考試來解釋這三種 grader（[Anthropic Academy](https://academy.claude.com/courses/introduction-to-evals)）。
    老師在任何人應考前，先寫好考卷和答案卷。<br>
    機器依答案卷批改選擇題部分。<br>
    助教依評分指南批改申論題，而老師會先自己批改幾份申論題，再放心把其餘的交給助教。

In eval terms: code checks every field it can check exactly, a model judge with a written rubric grades the free text, and people grade a sample before you trust the judge. Anthropic's evals guide adds that "LLM-as-judge graders should be closely calibrated with human experts" ([Anthropic, 2026](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)).

??? note "中譯"

    換成 eval 的說法：程式碼檢查它能精確檢查的每個欄位，帶有書面評分標準的 model judge 批改自由文字，而人會先批改一個樣本，你才能信任 judge。<br>
    Anthropic 的 evals 指南補充說：「LLM-as-judge 的 grader 應該和人類專家緊密校準」。

You can start small: "20-50 simple tasks drawn from real failures is a great start." Because agents are not deterministic, you also need to decide what a pass means across several trials.

??? note "中譯"

    你可以從小處開始：「從真實失敗中取 20 到 50 個簡單任務，就是很好的開始。」<br>
    因為 agent 不是確定性的，你還需要決定在幾次 trial 中，怎樣才算通過。

The guide defines two measures. The first, pass@k, is the chance that at least one of k trials succeeds. The second, pass^k, is the chance that all k succeed. With a per-trial success rate of 75% and three trials, pass@3 is 1 − 0.25³ ≈ 98%, while pass^3 is 0.75³ ≈ 42%. The guide's rule: "pass@k for tools where one success matters, pass^k for agents where consistency is essential." An agent that drafts compliance decisions belongs in the second group.

??? note "中譯"

    指南定義了兩種衡量。<br>
    pass@k 是 k 次 trial 中至少有一次成功的機率；pass^k 是 k 次全部成功的機率。<br>
    每次 trial 的成功率是 75%、做三次時，pass@3 是 1 − 0.25³ ≈ 98%，而 pass^3 是 0.75³ ≈ 42%。<br>
    指南的規則是：「只要一次成功就算數的 tool，用 pass@k；一致性很重要的 agent，用 pass^k。」<br>
    一個起草合規決定的 agent 屬於第二類。

The data matters more than the grader. Anthropic's method builds a golden dataset from snapshots of the production systems the agent reads, for every case in a period, served through mock MCP servers shaped like production ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). It sets six rules for the set:

??? note "中譯"

    資料比 grader 更重要。<br>
    Anthropic 的方法用 agent 所讀取的 production 系統的快照，為某段期間內的每一個案例建立 golden dataset，並透過形狀和 production 一樣的 mock MCP server 提供（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）。<br>
    它為這個資料集訂了六條規則：

1. Freeze inputs as the agent will see them. If production data is messy, the eval data stays messy.
2. Match production proportions of common paths, edge cases and hard variants.
3. Keep the rationale with the label, so a failure tells you what to fix.
4. Version and lock the set. New cases go into the next version.
5. Keep a held-out set that is never used for tuning, and check it before each release.
6. Agree on handling sensitive data before any of it moves.

??? note "中譯"

    1. 把輸入凍結成 agent 將會看到的樣子。
        如果 production 資料很亂，eval 資料也要保持雜亂。

    2. 讓常見路徑、邊界情況和困難變體的比例，與 production 一致。
    3. 標籤之外也留下理由，這樣失敗時才知道要修什麼。
    4. 對資料集做版本控管並鎖定；新案例放進下一個版本。
    5. 保留一份從不用來調整的 held-out 集，並在每次發布前檢查它。
    6. 在任何敏感資料移動之前，先談好怎麼處理。

Graders are weighted by what an error costs, because in regulated work "a missed error matters far more than a false alarm". Synthetic data is acceptable for first prototypes, but the method advises against relying on it beyond that. Masked historical data keeps the structure and the mess.

??? note "中譯"

    Grader 依一個錯誤的代價加權，因為在受監管的工作裡，「漏掉一個錯誤，遠比一次誤報嚴重」。<br>
    合成資料可以用在第一批原型，但這套方法建議不要在那之後還依賴它；遮蔽過的歷史資料保留了結構和雜亂。

Improving the agent against the set is called hillclimbing, and it runs as a loop of four steps. Run the full set, with several trials per case. Read the traces with the SMEs. Cluster the failures and fix the most common failure mode first. The most recent case is rarely the most common one.

??? note "中譯"

    針對資料集改進 agent，稱為 hillclimbing，它以四個步驟的迴圈進行。<br>
    跑完整個資料集，每個案例跑多次 trial。<br>
    和 SME 一起讀 trace。<br>
    把失敗分群，先修最常見的失敗模式；最近的那個案例很少是最常見的。

Patch the system prompt, tools or skills, then rerun the full set to confirm that the fix helped and nothing else broke. Sometimes the label is what is wrong: a reviewer marked a claim "approve" while the agent correctly denied it, because the policy had changed last quarter. Since every round costs a full run, set a budget and a stop rule before you start.

??? note "中譯"

    修補 system prompt、tool 或 skill，然後重跑整個資料集，確認修正有效、也沒有弄壞別的東西。<br>
    有時錯的是標籤：審查的人把一件申請標成「核准」，而 agent 正確地拒絕了，因為政策在上一季改了。<br>
    因為每一輪都要花一次完整執行的成本，所以在開始之前先設好預算和停止條件。

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/forward-deployed-engineering/ext_hillclimb_loop.gif" alt="The hillclimb loop (run, read traces, cluster failures, patch) and the versioned releases it produces, rising toward the acceptance bar." loading="lazy" decoding="async">
  <figcaption><strong>Figure 9.</strong> The hillclimb loop (run, read traces, cluster failures, patch) and the versioned releases it produces, rising toward the acceptance bar.<span class="pb-cap-src">Image source: <a href="https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents">Sticha, 2026</a>.</span></figcaption>
</figure>

??? note "中譯"

    圖 9．Hillclimb 迴圈（執行、讀 trace、把失敗分群、修補），以及它產生的、朝驗收標準上升的各個版本發布。<br>
    （圖片來源：[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)。）

The evals course adds a rule that saves money: sort the failures and "fix the prompt before you pay for a bigger model" ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-evals/iterate-the-prompt-before-you-upgrade-the-model)). In its example, Claude Haiku 4.5 scored 84% against Meridian's 90% floor. Five of its eight failures were reports with no risk section, all in the `top_risk` field: the model named a risk where the answer should have been null.

??? note "中譯"

    Evals 課程補了一條能省錢的規則：先把失敗分類，並且「在花錢換更大的模型之前，先修 prompt」。<br>
    在它的例子裡，Claude Haiku 4.5 得 84%，而 Meridian 的下限是 90%。<br>
    八個失敗裡有五個是沒有風險段落的報告，全都在 `top_risk` 欄位：答案應該是 null，模型卻還是說了一個風險。

A line or two in the prompt fixed it: what to return when the report holds no answer, and a supporting quote before each answer. Haiku then scored 100%. Models that clear the floor are compared by cost per completed task, the run cost divided by the tasks done right. "You divide by completed tasks, not by calls", because wrong answers are billed too ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-evals/when-to-use-what-model)).

??? note "中譯"

    在 prompt 裡加一兩行就修好了：報告裡沒有答案時要回傳什麼，以及在每個答案前先附上佐證引文。<br>
    Haiku 接著得了 100%。<br>
    能過下限的模型，用每個完成任務的成本來比較，也就是執行成本除以做對的任務數。<br>
    「你除的是完成的任務數，不是呼叫數」，因為答錯的也要付費。

After launch the eval keeps working in three places. A smoke eval of 10 of the 50 cases, chosen to cover every kind of report, runs on every pull request, with an 88% threshold set as a required check, so a prompt edit that breaks cases cannot merge.

??? note "中譯"

    上線之後，eval 在三個地方繼續運作。<br>
    每個 pull request 都會跑一個 smoke eval，從 50 個案例中取 10 個、涵蓋每一種報告，門檻設在 88%，並設為必要檢查，所以弄壞案例的 prompt 修改不能 merge。

The full suite runs through the Batch API, which costs half as much because nobody waits for it. A nightly sample of live traffic is graded by a judge, an alert fires when a night scores more than two standard deviations below the recent average, and each failure becomes a new case ([Anthropic Academy](https://academy.claude.com/courses/introduction-to-evals/evals-in-production)).

??? note "中譯"

    完整的測試集透過 Batch API 跑，費用減半，因為沒有人在等它。<br>
    每晚對線上流量取樣，由 judge 評分，當某一晚的分數比近期平均低超過兩個標準差時就發出警報，而每一次失敗都變成一個新案例。

The last step before go-live is shadow mode: the agent runs on live cases alongside the current process without acting on its output, and SMEs grade both on the same rubric ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). Shadow mode measures cost and latency on real work and surfaces integration problems that never appear in a test environment.

??? note "中譯"

    go-live 之前的最後一步是 shadow mode：agent 在線上案件上和現行流程並行跑，但不依它的輸出採取行動，而 SME 用同一份評分標準為兩者評分（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）。<br>
    Shadow mode 在真實工作上衡量成本和延遲，並找出在測試環境裡絕不會出現的整合問題。

The trade-off is realism against time. The most realistic data is the slowest to get, which is why the previous section asks for it in week one.

??? note "中譯"

    取捨在於真實度對時間。<br>
    最真實的資料最慢才能拿到，所以前一節才要求在第一週就要。

**In the bank case.** The golden set is every periodic review closed in one quarter, frozen, with the final decision hidden. Code grades the fields: the risk rating, whether the required documents are present, and whether every sanctions or PEP hit was escalated.

??? note "中譯"

    **銀行案例**：Golden set 是一季內結案的每一件定期審查，凍結起來，並隱藏最終決定。
    程式碼為欄位評分：風險等級、必要文件是否齊全，以及每個制裁或 PEP 命中是否都已升級。

Missing an escalation fails the case whatever else it got right. A model judge grades the rationale, calibrated against the QA team's grades on a sample. Results on the critical-error cases are reported as pass^k, and the number of seeded cases is set with the rule of three from the section on defining done.

??? note "中譯"

    漏掉一次升級，不管其他都對，這個案例就算失敗。<br>
    Model judge 為理由評分，並以 QA 團隊對一個樣本的評分來校準。<br>
    嚴重錯誤案例的結果以 pass^k 回報。

### Get through security review
*通過資安審查*

Security review sinks projects when it starts late. The method's readiness list asks for "the review path identified and started early enough to run in parallel with the build, rather than at go-live" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). Anthropic's Staff FDE posting asks candidates to "anticipate security and procurement gates" ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5449229008)). The skill, then, is knowing the questions before the reviewers ask them. Four come up every time.

??? note "中譯"

    資安審查太晚開始，就會讓專案沉掉。<br>
    這套方法的準備度清單要求「已確認審查路徑，並且及早啟動，能和建置平行進行，而不是等到 go-live」（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）。<br>
    Anthropic 的 Staff FDE 職缺要求應徵者「預期資安和採購的關卡」（[Anthropic，2026](https://job-boards.greenhouse.io/anthropic/jobs/5449229008)）。<br>
    所以這項技能，是在審查的人發問之前，就先知道那些問題。<br>
    有四個問題每次都會出現。

**Where does inference run?** The first-party Claude API can pin inference only to "us" or "global" ([Claude Docs](https://platform.claude.com/docs/en/manage-claude/data-residency)). Cloud providers offer regional endpoints, but the fine print matters. The Residency slide on inference providers read: "Nothing in the docs keeps it in Switzerland." I checked three providers' documentation, and it holds for them.

??? note "中譯"

    **推論在哪裡執行？**
    第一方 Claude API 只能把推論固定在「us」或「global」（[Claude Docs](https://platform.claude.com/docs/en/manage-claude/data-residency)）。<br>
    雲端供應商提供區域端點，但細節很重要。<br>
    Residency 中關於推論供應商的那張投影片寫著：「文件裡沒有任何東西能讓它留在瑞士。」<br>
    我查了三家供應商的文件，對它們來說這是對的。

Google's EU endpoint says that "Geographies outside the European Union political boundary, including the United Kingdom and Switzerland, are excluded from this endpoint" ([Google Cloud](https://docs.cloud.google.com/gemini-enterprise-agent-platform/resources/data-residency)). AWS's EU inference profile includes Zurich, but in AWS's own example a request from Zurich was served in Spain ([Schnidrig et al., 2025](https://aws.amazon.com/blogs/alps/unlocking-ai-flexibility-in-switzerland-a-guide-to-cross-region-inference-for-eu-data-processing-and-model-access)).

??? note "中譯"

    Google 的歐盟端點說，「歐盟政治邊界以外的地理區域，包括英國和瑞士，都不在這個端點的範圍內」（[Google Cloud](https://docs.cloud.google.com/gemini-enterprise-agent-platform/resources/data-residency)）。<br>
    AWS 的歐盟 inference profile 包含蘇黎世，但在 AWS 自己的例子裡，來自蘇黎世的請求是在西班牙處理的（[Schnidrig 等人，2025](https://aws.amazon.com/blogs/alps/unlocking-ai-flexibility-in-switzerland-a-guide-to-cross-region-inference-for-eu-data-processing-and-model-access)）。

**What is stored, and for how long?** Anthropic states that "retained data is never used for model training without your express permission", and zero data retention (ZDR) is available by contract ([Claude Docs](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention)). ZDR does not cover every feature: "Claude Managed Agents is a stateful resource; session transcripts persist until you delete them."

??? note "中譯"

    **存了什麼，存多久？**
    Anthropic 聲明「保留的資料，未經你明確許可，絕不會用於模型訓練」，而且可以用合約取得 zero data retention（ZDR）（[Claude Docs](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention)）。<br>
    ZDR 並未涵蓋每個功能：「Claude Managed Agents 是有狀態的資源；session transcript 會一直保留，直到你刪除。」

Your own transcripts count as well. They contain whatever the agent read, so compliance decides where they are stored, who can open them and how long they are kept, and the expert review page has to be hosted inside the customer's network with single sign-on ([Bricken, 2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build)).

??? note "中譯"

    你自己的 transcript 也算在內。<br>
    它們包含 agent 讀過的一切，所以由合規決定它們存在哪裡、誰能打開、保存多久，而且專家審查頁面必須託管在客戶的網路內，並使用 single sign-on（[Bricken，2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build)）。

**What can the agent touch?** Asking a person before every action protects less than it seems. In Anthropic's measurements, "users approved roughly 93% of permission prompts." Its answer is to contain the environment first: an OS-level sandbox that allows writes only inside the workspace and denies network access by default brought "an 84% reduction in permission prompts" ([Anthropic, 2026](https://www.anthropic.com/engineering/how-we-contain-claude)).

??? note "中譯"

    **Agent 能碰什麼？**
    在每個動作前都問人，保護的程度比看起來少。<br>
    在 Anthropic 的量測中，「使用者核准了大約 93% 的權限提示」。<br>
    它的答案是先把環境圈起來：OS 層級的 sandbox 只允許在工作區內寫入、預設拒絕網路存取，帶來了「權限提示減少 84%」（[Anthropic，2026](https://www.anthropic.com/engineering/how-we-contain-claude)）。

The entitlements from the acceptance criteria become identities and permissions here. Connectors also inherit the user's own access: if a person cannot open a record in the source system, Claude cannot open it through that person's connector either ([Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence)). An agent that reads outside text, such as news articles or customer emails, can also read instructions planted in it, so treat retrieved text as data and keep its write access narrow ([Claude Docs](https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/mitigate-jailbreaks)).

??? note "中譯"

    驗收標準裡的 entitlement，在這裡變成身分和權限。<br>
    Connector 也繼承使用者自己的存取權：如果一個人在來源系統裡打不開某筆紀錄，Claude 透過那個人的 connector 也打不開（[Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence)）。<br>
    讀取外部文字（例如新聞文章或客戶 email）的 agent，也可能讀到被埋在裡面的指示，所以要把取回的文字當作資料，並把寫入權限保持狹窄（[Claude Docs](https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/mitigate-jailbreaks)）。

**Who controls the deployment?** *Deploying Claude Enterprise with confidence* frames the company-wide settings as five decisions taken in order: structure and identity, access, governance of customizations, spend, and visibility ([Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence)). The order matters because each decision scopes the next.

??? note "中譯"

    **誰控制部署？**
    *Deploying Claude Enterprise with confidence* 把全公司設定整理成依序決定的五件事：結構與身分、存取、客製化的治理、花費，以及可見度（[Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence)）。
    順序很重要，因為每個決定都限定了下一個。

Groups come first because every other control attaches to them: which surfaces and connectors a group gets, who may build and share customizations, and where spend caps sit ([Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence/five-decisions-and-the-frame)). An FDE usually inherits these settings from the customer's administrators, but an agent that does not fit them will not pass review.

??? note "中譯"

    群組要先定，因為其他每一項控制都掛在群組上：每個群組能用哪些介面和 connector、誰可以建立和分享客製化，以及花費上限設在哪裡（[Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence/five-decisions-and-the-frame)）。<br>
    FDE 通常是從客戶的管理者那裡繼承這些設定，但一個不符合這些設定的 agent 過不了審查。

The trade-off is capability against exposure. Every restriction removes something the agent could have done, and read-only first delays the value of writes. To argue for a wider permission, bring eval evidence.

??? note "中譯"

    取捨在於能力對曝險。<br>
    每一項限制都拿走 agent 本來可以做的某件事，而先唯讀會延後寫入的價值。<br>
    要爭取更寬的權限，就拿 eval 證據來談。

**In the bank case.** The bank is regulated by the Monetary Authority of Singapore (MAS). In the first meeting I would ask whether customer data may leave Singapore for inference, then check the bank's cloud and the provider's documentation on where a request may be served, as the Swiss example shows. Transcripts hold personal data, so they stay in the bank's store. The agent writes only draft notes, and the list of human-only actions comes straight from the critical errors.

??? note "中譯"

    **銀行案例**：這家銀行受新加坡金融管理局（MAS）監管。
    在第一次會議，我會先問客戶資料是否可以離開新加坡去做推論，然後查銀行的雲端和供應商的文件，看請求可以在哪裡被處理，就像瑞士的例子那樣。<br>
    Transcript 含有個人資料，所以留在銀行的儲存空間裡。<br>
    Agent 只寫草稿備註，而人專屬動作的清單，直接來自嚴重錯誤。

### Go live and hand over
*上線與交接*

Going to production is mostly repointing. The team deploys the MCP servers, containers and runtime from the test environment, points each tool at the production systems with production credentials, connects the agent to the systems around it, builds the trigger and the user interface, and implements the identities and entitlements from the acceptance criteria ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). A smoke test confirms that the agent reaches every tool and can complete one case.

??? note "中譯"

    上線大多是重新指向。<br>
    團隊把測試環境的 MCP server、容器和 runtime 部署起來，用 production 憑證把每個 tool 指向 production 系統，把 agent 接到周圍的系統，建好觸發機制和使用者介面，並實作驗收標準中的身分與 entitlement（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）。<br>
    一個 smoke test 確認 agent 能碰到每個 tool，並能完成一個案例。

If the earlier steps were done, the go/no-go decision is "close to mechanical": the approvers confirm a bar they set, with evidence they asked for. The method names the two ways it still stalls: no single decision owner, and operations that are not ready, meaning no named owner, no rollback trigger and no trained team.

??? note "中譯"

    如果前面的步驟都做到了，go/no-go 的決定就「接近機械式」：核准者用他們要求的證據，確認一條他們自己設定的標準。<br>
    這套方法指出它仍然會卡住的兩種方式：沒有單一的決策者，以及營運還沒準備好，意思是沒有指定的負責人、沒有回退條件、沒有受過訓練的團隊。

Rollout can happen all at once, by case type, or as a time-boxed pilot. A phased rollout starts with the case types where the agent did best in shadow mode. Human review comes down the same way, against evidence agreed in advance. The rollback trigger should be "specific enough for whoever is on call to act on without a meeting." The people working beside the agent need to know what it does, what it does not do, how to escalate and how to override it, and that overriding it is expected.

??? note "中譯"

    上線方式可以一次全部、依案件類型，或是有時間限制的試行。<br>
    分階段上線，從 agent 在 shadow mode 中表現最好的案件類型開始。<br>
    人工審查也以同樣的方式逐步減少，依據事先談定的證據。<br>
    回退條件應該「具體到讓值班的人不用開會就能採取行動」。<br>
    和 agent 並肩工作的人，需要知道它做什麼、不做什麼、怎麼升級、怎麼推翻它，以及推翻它是被預期的。

Maintenance has an owner, named before go-live, usually the use case's tech lead together with the SME lead. The owner keeps the runbooks, eval suite, prompts and rollback procedure current, so people other than the original builders can run and change the agent.

??? note "中譯"

    維護要有一個在 go-live 之前就指定的負責人，通常是這個 use case 的 tech lead 加上 SME 主管。<br>
    負責人讓 runbook、eval 套件、prompt 和回退程序保持最新，這樣原本建置者以外的人也能執行和修改這個 agent。

Changes to prompts, tools or the model go through the company's normal release process. Live output gets sampled QA, every change gets a regression eval, and alerts watch drift and cost per case. When the procedure changes, the agent's instructions change with it, and decisions made during the build go back into the procedure.

??? note "中譯"

    Prompt、tool 或模型的變更，走公司正常的發布流程。<br>
    線上輸出做抽樣 QA，每次變更都做回歸 eval，並用警報監看漂移和每個案件的成本。<br>
    當程序改變，agent 的指示隨之改變，而建置期間做的決定要回寫到程序裡。

Models change under you too. Anthropic gives "at least 60 days' notice before retirement" for public models ([Claude Docs](https://platform.claude.com/docs/en/about-claude/model-deprecations)), and new models can reject old requests: Claude Opus 5.5 rejects requests that disable thinking, force a tool choice or prefill the answer, and sampling parameters have to be removed ([Claude Docs](https://platform.claude.com/docs/en/models/opus-5-5/migration-guide)). With an eval suite in place, "the team can treat a model upgrade as a routine change rather than a project" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)).

??? note "中譯"

    模型也會在你底下改變。<br>
    Anthropic 對公開模型提供「至少 60 天的停用通知」（[Claude Docs](https://platform.claude.com/docs/en/about-claude/model-deprecations)），而新模型可能拒絕舊的請求：Claude Opus 5.5 會拒絕停用 thinking、強制指定 tool 或預填答案的請求，而且 sampling 參數必須移除（[Claude Docs](https://platform.claude.com/docs/en/models/opus-5-5/migration-guide)）。<br>
    有了 eval 套件，這套方法說，「團隊可以把模型升級當作例行的變更，而不是一個專案」。

Practitioners are blunt about this phase. Milos Mandic, an FDE at a startup, writes: "A PoC is a magic trick. Production is plumbing." ([Mandic, 2025](https://www.fdehub.org/p/what-fdes-actually-do-all-week)). Natalie Meurer, who leads agent engineering at Sierra after five years at Palantir, traces how the job description kept changing. The write-up of her talk sums up what stays: "Customer accountability is the continuity beneath the changing job description." ([Meurer, 2026](https://ai.engineer/talks/the-dirty-secret-of-forward-deployed-engineering)).

??? note "中譯"

    從業者對這個階段說得很直白。<br>
    一家新創的 FDE Milos Mandic 寫道：「PoC 是一場魔術。Production 是水電管線。」（[Mandic，2025](https://www.fdehub.org/p/what-fdes-actually-do-all-week)）<br>
    在 Sierra 領導 agent engineering、之前在 Palantir 待了五年的 Natalie Meurer，追溯了這份職務說明怎麼一直在變。<br>
    她演講的整理文把不變的部分總結成：「對客戶負責，是不斷變動的職務說明底下的連續性。」（[Meurer，2026](https://ai.engineer/talks/the-dirty-secret-of-forward-deployed-engineering)）

Handover is a trade-off you accept on purpose. You give up control so that the customer can run the system without you, which is what Anthropic's Staff FDE posting asks for: "deliver production systems the customer can operate" ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5449229008)). The cost arrives later: a team that owns the agent will change it in ways you would not, and the runbook and the eval suite are what keep those changes safe.

??? note "中譯"

    交接是你刻意接受的一種取捨。<br>
    你放棄控制，好讓客戶在沒有你的情況下也能運作這個系統，這正是 Anthropic 的 Staff FDE 職缺所要求的：「交付客戶可以自己營運的 production 系統」。<br>
    代價之後才出現：接手 agent 的團隊會用你不會用的方式改它，而 runbook 和 eval 套件，是讓這些修改保持安全的東西。

**In the bank case.** The agent drafts for every tier from day one, because the higher-risk files are what the regulator flagged, but review comes down tier by tier. At first a reviewer checks every draft. Sampled QA starts with low-risk individual customers once the evidence agreed with the risk team is in, and every high-risk draft keeps a full review. The rollback trigger is concrete: any critical error found in QA sampling pauses the agent. The owners are the tech lead of KYC operations and the QA lead.

??? note "中譯"

    **銀行案例**：agent 從第一天起就替所有風險等級起草，因為主管機關點名的是高風險檔案，但人工審查是一個等級一個等級地減少。
    一開始每份草稿都由審查人員檢查。<br>
    和風險團隊談定的證據到位之後，抽樣 QA 先從低風險的個人客戶開始，而每份高風險草稿都維持完整審查。<br>
    回退條件很具體：QA 抽查中只要發現任何一個嚴重錯誤，就暫停 agent。<br>
    負責人是 KYC 營運的技術主管和 QA 主管。

## Changing how teams work
*改變團隊的工作方式*

The program sentence ends with changing "how the teams around them work" and teaching others ([Anthropic, 2026](https://claude.com/programs/frontier-academy)). An agent that works but that nobody uses, or that only its builder can change, has not been delivered. This part covers three skills: putting agents into the customer's software delivery, driving adoption, and leaving something reusable behind.

??? note "中譯"

    計畫頁面的那句話，結尾是改變「身邊團隊的工作方式」並教別人。<br>
    一個運作良好、卻沒人使用，或只有建置者能修改的 agent，就沒有被交付。<br>
    這一部分談三項技能：把 agent 放進客戶的軟體交付流程、推動採用，以及留下可重複使用的東西。

### Agents inside the delivery loop
*交付流程裡的 agent*

At Anthropic, Claude "authors about 80% of the code merged into our codebase today" ([Clinton, 2026](https://claude.com/blog/how-anthropic-secures-its-ai-native-software-development-lifecycle)). Its playbook describes six stages, plan, design, build, test, deploy and maintain, where "human attention concentrates at the gates" between stages ([Claxton, 2026](https://claude.com/resources/articles/the-ai-native-sdlc-playbook)).

??? note "中譯"

    在 Anthropic，Claude「撰寫了今天併入我們程式碼庫的大約 80% 程式碼」（[Clinton，2026](https://claude.com/blog/how-anthropic-secures-its-ai-native-software-development-lifecycle)）。<br>
    它的 playbook 描述六個階段：規劃、設計、建置、測試、部署與維護，其中「人的注意力集中在」階段之間的關卡（[Claxton，2026](https://claude.com/resources/articles/the-ai-native-sdlc-playbook)）。

The Residency drew this as background agents, each scoped to one job: a trigger (a pull request event, a schedule, a production alert) starts an agent with its own sandbox and credentials, and a gate, a person or CI, decides what happens next ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=30s)). Products now ship this shape: Claude Ship's agents "take a pull request through review, fixes, and an approval decision", while its Steward agent "is designed not to approve or merge pull requests" ([Claude Docs](https://code.claude.com/docs/en/claude-ship)).

??? note "中譯"

    Residency 把這畫成 background agent，每個只負責一件工作：一個觸發條件（pull request 事件、排程、production 警報）啟動一個有自己 sandbox 和憑證的 agent，而一道關卡，也就是人或 CI，決定接下來會發生什麼（[Zhang，2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=30s)）。<br>
    現在已有產品採用這種形態：Claude Ship 的 agent「帶著一個 pull request 走完審查、修正和核准決定」，而它的 Steward agent「被設計成不核准或 merge pull request」（[Claude Docs](https://code.claude.com/docs/en/claude-ship)）。

*Claude Code in action* teaches the verification habit that goes with it: verify an unattended run in proportion to how little you watched it ([Anthropic Academy](https://academy.claude.com/courses/claude-code-in-action)). Start from the diff, because the agent's summary can be tidy and still hide a change to a file outside the plan. Make the tests a hook, so the agent cannot skip them or only claim to have run them. Have a fresh session with no memory of the work review the change.

??? note "中譯"

    *Claude Code in action* 教了與此搭配的驗證習慣：你盯得越少，驗證就要做得越多（[Anthropic Academy](https://academy.claude.com/courses/claude-code-in-action)）。
    從 diff 開始看，因為 agent 的摘要可能很整齊，卻藏住對計畫以外檔案的修改。<br>
    把測試做成 hook，這樣 agent 就不能跳過它們，也不能只是聲稱跑過。<br>
    讓一個對這項工作沒有記憶的全新 session 來審查這個變更。

Faster code does not speed up delivery by itself. The write-up of a talk by Cognition's deployed engineering lead puts it plainly: "Faster code generation does little for a backlog stuck in review or waiting on tests nobody writes." ([Wu, 2026](https://ai.engineer/talks/how-forward-deployed-engineering-is-done-at-cognition)).

??? note "中譯"

    更快的程式碼本身不會加快交付。<br>
    Cognition 的 deployed engineering 主管一場演講的整理文說得很直白：「更快的程式碼生成，對一個卡在審查或等著沒人寫的測試的積壓清單，幫助很小」（[Wu，2026](https://ai.engineer/talks/how-forward-deployed-engineering-is-done-at-cognition)）。

Anthropic's guide to code modernization makes the same point as a method: define the target, define the "certificate" a change must pass to count as correct, and set a promotion policy for how certified changes reach production at the rate agents produce them. The bottleneck moves from producing changes to getting the organization to review and approve them ([Ezekiel and Tonelli, 2026](https://claude.com/resources/articles/how-to-prepare-for-ai-driven-code-modernization-projects)).

??? note "中譯"

    Anthropic 的程式碼現代化指南把同一點寫成一種方法：定義目標，定義一個變更要通過才算正確的「certificate」，並訂一個 promotion policy，規範已通過認證的變更，如何以 agent 產出的速度進入 production。<br>
    瓶頸從產出變更，移到讓組織去審查和核准它們（[Ezekiel 與 Tonelli，2026](https://claude.com/resources/articles/how-to-prepare-for-ai-driven-code-modernization-projects)）。

The trade-off is review capacity. Every agent that opens pull requests adds work at a gate that people staff. Adding agents without moving checks into code, as required checks, hooks or a fresh reviewing session, only lengthens the queue at the gate.

??? note "中譯"

    這裡的取捨是審查的量能。<br>
    每多一個會開 pull request 的 agent，就在一道由人把關的關卡前多出一份工作。<br>
    只增加 agent、卻不把檢查移進程式（必要的檢查、hook，或一個全新的審查 session），只會讓關卡前的隊伍變長。

**In the bank case.** The bank's engineers own the agent's repository. A change to a skill goes through a pull request with the smoke eval as a required check, and the background review agent comments but cannot merge.

??? note "中譯"

    **銀行案例**：銀行的工程師擁有 agent 的程式碼庫。
    對 skill 的變更要走 pull request，並以 smoke eval 作為必要檢查，而背景的審查 agent 可以留言，但不能 merge。

### Adoption is its own project
*導入本身就是一個專案*

Training is not enough. The method's advice is that "Explaining how the agent works often does not change how people work." ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). For each group of users, explain why they should use it: what gets easier, what changes in their day, and what stays with them.

??? note "中譯"

    訓練是不夠的。<br>
    這套方法的建議是：「解釋 agent 怎麼運作，常常不會改變人怎麼工作」（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）。<br>
    對每一群使用者，說明他們為什麼該用它：什麼會變得更容易、他們的一天會有什麼改變，以及什麼仍然由他們負責。

A course titled *Driving enterprise adoption of Claude*, the same title as a course that third-party summaries list as partner-only in the FDE path, is readable on Anthropic's public Skilljar site. It structures adoption as three phases ([Anthropic](https://anthropic.skilljar.com/driving-enterprise-adoption-of-claude)). "Activation establishes technical foundations and organizational readiness". Acceleration scales through governance and a Center of Excellence, and Expansion moves to more advanced uses.

??? note "中譯"

    一門名為 *Driving enterprise adoption of Claude* 的課程，和第三方整理列為 FDE 路徑裡僅限合作夥伴的一門課同名，可以在 Anthropic 公開的 Skilljar 網站上讀到。<br>
    它把導入分成三個階段（[Anthropic](https://anthropic.skilljar.com/driving-enterprise-adoption-of-claude)）。<br>
    「Activation 建立技術基礎與組織準備度」。<br>
    Acceleration 透過治理和 Center of Excellence 來擴大規模，Expansion 則轉向更進階的用法。

Its toolkit includes a champions program and train-the-trainer sessions, and it treats the productivity J-curve, a dip before the gain, as an expected part of the change. The page does not say why. My reading is that people slow down while they learn a new way of working and before they trust it, so the first weeks cost time that later weeks repay.

??? note "中譯"

    它的工具包包含 champions 計畫和 train-the-trainer 課程，並把生產力的 J 曲線（先掉下去、再升上來）當成轉變中預期會出現的一段。<br>
    頁面沒有說明原因。<br>
    我的理解是，人在學新的工作方式、還沒信任它之前會變慢，所以頭幾週花掉的時間，要靠之後幾週補回來。

Measuring adoption needs care. The enterprise course splits signals into breadth, how many people use it, and depth, how much they rely on it, and treats both as diagnostics. "The month you turn a diagnostic into a quota, members optimize for the number instead of the work." ([Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence/adoption-signals)). Its example: one department sat flat at about ten percent active. The settings were fine. Most of that department was field staff who had not been trained yet.

??? note "中譯"

    衡量導入需要小心。<br>
    企業課程把訊號分成廣度（有多少人使用）和深度（他們多依賴它），並把兩者都當作診斷指標。<br>
    「你把診斷指標變成配額的那個月，成員就會為了數字而最佳化，而不是為了工作」（[Anthropic Academy](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence)）。<br>
    它的例子：有一個部門的活躍度一直停在大約 10%，設定本身沒有問題。<br>
    那個部門的大部分是還沒受過訓練的現場人員。

The trade-off is speed against depth. Mandates and quotas push breadth up fast and teach people to perform usage. Champions and visible wins spread more slowly, and the use they create lasts.

??? note "中譯"

    這裡的取捨是速度和深度。<br>
    規定和配額能很快把廣度推上去，也會讓人學會「表演」使用。<br>
    Champions 和看得見的成果擴散得比較慢，但帶出來的使用會留下來。

**In the bank case.** The reviewers' job changes from assembling files to deciding on drafts. Before launch, each review team hears what gets easier (no more chasing documents across three systems), what stays with them (every disposition) and that overriding the agent is part of the job. Adoption is read per team, and a flat team gets a visit before anyone changes a setting.

??? note "中譯"

    **銀行案例**：審查人員的工作，從整理檔案變成對草稿做決定。
    上線之前，每個審查團隊都會聽到什麼會變得更容易（不用再在三個系統之間追文件）、什麼仍然由他們負責（每一個處置），以及推翻 agent 是工作的一部分。<br>
    導入情況按團隊來看，一個持平的團隊，在有人改任何設定之前，先去拜訪它。

### Leave something reusable behind
*留下能重複用的東西*

Anthropic's method ends on this point: "A repeatable process is as valuable an output as the agent" ([Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)). Besides the agent, an engagement leaves the prioritization checkpoints, MCP servers, the runtime, the eval suite, the acceptance criteria framework, runbooks, and a team that has been through the loop once. The method recommends one agent platform per enterprise or business unit: "a new platform for each use case does not" work.

??? note "中譯"

    Anthropic 的方法以這一點收尾：「一個可重複的流程，和 agent 一樣是有價值的產出」（[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents)）。<br>
    除了 agent 之外，一個專案還會留下優先順序檢查點、MCP server、runtime、eval 套件、驗收標準框架、runbook，以及一個走過一次迴圈的團隊。<br>
    這套方法建議每個企業或業務單位一個 agent 平台，而「每個 use case 各建一個新平台」行不通。

The job postings ask for the same. Anthropic's FDEs are expected to "identify and codify repeatable deployment patterns" and feed them back to product and engineering ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5391016008)).

??? note "中譯"

    職缺說明也要求同樣的事。<br>
    對 Anthropic 的 FDE 的期待，是「找出並固化可重複的部署模式」，並把它們回饋給產品和工程團隊（[Anthropic，2026](https://job-boards.greenhouse.io/anthropic/jobs/5391016008)）。

Practitioners treat this as the line between an FDE team and consulting. Kevin Bai, now at Anthropic and earlier the first FDE at Rippling, says that if each FDE builds entirely from scratch, "you do not have an FDE function, you have a dev shop." ([Bai, 2026](https://ai.engineer/talks/forward-deployed-engineering-101)). Ganesh calls the same failure "a services/consulting team with a better title" ([Ganesh](https://latent.space/p/forward-deployed-engineer-best-practices)).

??? note "中譯"

    從業者把這視為 FDE 團隊和顧問業之間的界線。<br>
    Kevin Bai 現在在 Anthropic，之前是 Rippling 的第一位 FDE，他說，如果每個 FDE 都完全從零開始做，「你沒有 FDE 職能，你只有一間 dev shop」（[Bai，2026](https://ai.engineer/talks/forward-deployed-engineering-101)）。<br>
    Ganesh 把同樣的失敗稱為「換了個好聽頭銜的服務／顧問團隊」（[Ganesh](https://latent.space/p/forward-deployed-engineer-best-practices)）。

Teaching others closes the loop. Skills, runbooks and the review UI are teaching material as much as software: the customer's next team learns the method by using them.

??? note "中譯"

    教別人讓迴圈閉合。<br>
    Skill、runbook 和審查 UI 既是軟體，也是教材：客戶的下一個團隊，透過使用它們來學會這套方法。

The trade-off is the oldest argument in the field: solve this customer's problem fast, or build something general. Qureshi describes the Palantir answer: "Your job was to solve the problem, and not worry about overfitting; PD's job was to take whatever you'd built and generalize it" ([Qureshi, 2024](https://nabeelqu.substack.com/p/reflections-on-palantir)).

??? note "中譯"

    這裡的取捨是這一行最老的爭論：快速解決這個客戶的問題，還是做出通用的東西。<br>
    Qureshi 描述 Palantir 的答案：「你的工作是解決問題，不用擔心過度擬合；PD（產品開發團隊）的工作是把你做出來的東西拿去通用化」（[Qureshi，2024](https://nabeelqu.substack.com/p/reflections-on-palantir)）。

Bai's talk argues the other way for an AI platform: FDEs assemble shared platform pieces, keep each customer's unique needs in that customer's build, and feed what repeats back into the platform ([Bai, 2026](https://ai.engineer/talks/forward-deployed-engineering-101)). Which answer fits depends on whether someone is paid to generalize later. Palantir had a product team for that. An FDE team without one piles up one-off code that it then has to maintain.

??? note "中譯"

    Bai 的演講對 AI 平台主張相反的做法：FDE 組裝共用的平台元件，把每個客戶特有的需求留在該客戶的建置裡，再把重複出現的部分回饋進平台（[Bai，2026](https://ai.engineer/talks/forward-deployed-engineering-101)）。<br>
    哪個答案適用，取決於之後有沒有人負責通用化。<br>
    Palantir 有產品團隊做這件事；沒有這種團隊的 FDE 組織，會累積一堆一次性的程式碼，之後還得自己維護。

**In the bank case.** What stays behind is the MCP server for the case system, the review skills, the eval suite with its review page, and the runbook. The next use case, perhaps transaction monitoring alerts, reuses the same gateway and runtime.

??? note "中譯"

    **銀行案例**：留下來的有案件系統的 MCP server、審查 skill、帶有審查頁面的 eval 套件，以及 runbook。
    下一個 use case，也許是交易監控警示，會沿用同一個 gateway 和 runtime。

## Putting it together: the bank practical
*綜合演練：銀行的期末實作*

The Residency's final practical runs over 48 hours. It opens with a handover note from an account executive: Veridian Global Bank, a fictional bank in Singapore, has a backlog of overdue KYC reviews and wants an FDE. Discovery means chatting with nine AI-played stakeholders, from the sponsor to an analyst who shares their screen, with a limited number of conversations. A plan is due before any data is released ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=95s)). The bank is fictional, but the rules behind it are real.

??? note "中譯"

    Residency 的期末實作歷時 48 小時。<br>
    它從一位客戶業務的交接備忘錄開始：Veridian Global Bank，新加坡一家虛構的銀行，有逾期 KYC 審查的積壓，想要一位 FDE。<br>
    探索的方式，是和九位由 AI 扮演的利害關係人聊天，從贊助人到一位分享螢幕的分析師，對話次數有限。<br>
    計畫要在任何資料釋出之前交出（[Zhang，2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=95s)）。<br>
    這家銀行是虛構的；它背後的規則是真的。

In Singapore, MAS Notice 626 requires banks to keep customer due diligence (CDD) current by "undertaking reviews of existing CDD data, documents and information, particularly for higher risk categories of customers" ([MAS, 2025](https://www.mas.gov.sg/-/media/amld-amendments---30-june-2025/mas-notice-626.pdf)). The Notice sets no fixed interval. Its guidelines give an example: "Higher risk customers should be subject to more frequent periodic review (e.g. on an annual basis)" ([MAS, 2025](https://www.mas.gov.sg/-/media/amld-amendments---30-june-2025/guidelines-to-mas-notice-626.pdf)).

??? note "中譯"

    在新加坡，MAS Notice 626 要求銀行維持客戶盡職調查（CDD）是最新的，做法是「對現有的 CDD 資料、文件和資訊進行審查，特別是風險較高類別的客戶」（[MAS，2025](https://www.mas.gov.sg/-/media/amld-amendments---30-june-2025/mas-notice-626.pdf)）。<br>
    這份 Notice 沒有訂固定的間隔。<br>
    它的指引給了一個例子：「風險較高的客戶應該受到更頻繁的定期審查（例如每年一次）」（[MAS，2025](https://www.mas.gov.sg/-/media/amld-amendments---30-june-2025/guidelines-to-mas-notice-626.pdf)）。

Read the earlier sections as the plan this exam asks for. Discovery comes first and fixes the scope: the problem is the overdue periodic reviews, with higher-risk files first because those are the regulator's concern, and the Head of Financial Crime Operations settles disputed cases. MAS has already criticized generic reasons for dismissing screening alerts, such as "profile differs" ([MAS, 2022](https://www.mas.gov.sg/-/media/mas-media-library/publications/monographs-or-information-paper/imd/2022/strengthening-aml-cft-name-screening-practices.pdf)), so the quality of each written rationale is part of the bar. Then come the plan form's three questions.

1. **What you will build first.** One review agent that assembles each overdue file, checks it against the bank's risk policy and drafts a disposition with its evidence for a reviewer to decide, for every risk tier, with a verifier on high-risk drafts (Figure 8). It runs on the Agent SDK inside the bank, reaches the case system and the screening vendor through the bank's gateway, and can only save draft notes.
2. **What you will leave out, and why.** The final call on true sanctions matches, PEP approvals and keeping a high-risk customer, because those carry reporting duties or need senior management approval. Also out for now: any write to the case system beyond draft notes, and transaction monitoring, which can come later on the same platform.
3. **How you will test that it works.** Closed reviews from one quarter, frozen with the decision hidden. Code checks the fields and every escalation, a model judge calibrated against QA grades scores the rationale, and seeded critical-error cases run several trials each and are reported as pass^k. The QA team's existing sample of closed reviews gives the human baseline.

??? note "中譯"

    把前面各節讀成這場考試要的計畫。<br>
    探索先做，並且決定範圍：問題是逾期的定期審查，高風險檔案優先，因為那是主管機關關心的；有爭議的案件由金融犯罪營運主管裁決。<br>
    MAS 已經批評過用籠統理由排除篩查警示的做法，例如「profile differs」（[MAS，2022](https://www.mas.gov.sg/-/media/mas-media-library/publications/monographs-or-information-paper/imd/2022/strengthening-aml-cft-name-screening-practices.pdf)），所以每一份書面理由的品質，也是標準的一部分。<br>
    接著回答計畫表的三個問題。

    1. **先做什麼**：一個審查 agent，為每份逾期檔案整理資料、對照銀行的風險政策檢查，並起草附證據的處置，交給審查人員決定；所有風險等級都做，高風險的草稿再經過驗證者（圖 8）。它以 Agent SDK 在銀行內部執行，透過銀行的 gateway 存取案件系統和篩查廠商，而且只能儲存草稿註記。
    2. **不做什麼，為什麼**：真正制裁比對的最終決定、PEP 的核准，以及是否保留高風險客戶，因為這些牽涉申報義務或需要高階主管核准。暫時也不做：草稿註記以外對案件系統的任何寫入，以及交易監控，後者之後可以建在同一個平台上。
    3. **怎麼測試它有效**：取一季內結案的審查，凍結起來並隱藏決定。程式檢查各欄位和每一個呈報，依 QA 評分校準過的模型評審負責評理由，刻意放進去的嚴重錯誤案例每個跑多次並以 pass^k 回報。QA 團隊既有的已結案抽樣，提供人的基準。

Rollout follows the go-live section: drafts for every tier from day one, a full human review of every high-risk draft throughout, and sampled QA first on low-risk individual customers.

??? note "中譯"

    上線照「上線與交接」一節：從第一天起所有等級都起草，高風險草稿全程由人完整審查，抽樣 QA 先從低風險的個人客戶開始。

Anthropic's own financial services agents use the same division of labor: a KYC screener "assembles entity files, reviews source documents, and packages escalations for compliance review" ([Anthropic, 2026](https://www.anthropic.com/news/finance-agents)).

??? note "中譯"

    Anthropic 自己的金融服務 agent 用同樣的分工：KYC screener「整理實體檔案、審查來源文件，並為合規審查打包升級案件」（[Anthropic，2026](https://www.anthropic.com/news/finance-agents)）。

MAS's 2026 guidelines on AI risk add the human side: in designing human oversight, a financial institution should "take into account automation bias and decision fatigue" ([MAS, 2026](https://www.mas.gov.sg/-/media/mas-media-library/regulation/guidelines/bd/guidelines-on-artificial-intelligence-risk-management-for-financial-institutions/guidelines-on-artificial-intelligence-risk-management.pdf)). A reviewer who approves fifty clean drafts in a row stops reading the fifty-first. The review screen and the QA sample should be designed with that in mind.

??? note "中譯"

    MAS 2026 年的 AI 風險指引補上人的這一面：金融機構在設計人的監督時，應該「考慮自動化偏誤和決策疲勞」（[MAS，2026](https://www.mas.gov.sg/-/media/mas-media-library/regulation/guidelines/bd/guidelines-on-artificial-intelligence-risk-management-for-financial-institutions/guidelines-on-artificial-intelligence-risk-management.pdf)）。<br>
    一個連續核准五十份乾淨草稿的審查人員，到第五十一份就不再讀了。<br>
    審查畫面和 QA 抽樣，應該在設計時就考慮到這一點。

The participant's own lesson was that communication is the core of the job, and that the plan-before-data order, which felt backwards to an engineer, matches how real projects are sold: an architect talks to the customer, writes a statement of work, and the build starts on real data after the signature ([Zhang, 2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=183s)).

??? note "中譯"

    參加者自己得到的教訓是，溝通是這份工作的核心，而先計畫再給資料的順序，對工程師來說感覺是倒過來的，卻符合真實專案的銷售方式：架構師和客戶談，寫一份 statement of work，簽約之後才在真實資料上開始建置（[Zhang，2026](https://www.youtube.com/watch?v=_ThJwnhdjEs&t=183s)）。

## Where practitioners disagree
*從業者意見分歧的地方*

The public accounts agree on most of the above, and disagree in four places.

??? note "中譯"

    公開的說法在上面大部分地方意見一致，在四個地方有分歧。

**Is it consulting with a better title?** Some practitioners say so. One Hacker News commenter, who took what they thought was a site reliability role, calls it "Sales Recovery Engineering (lol), or realistically, consulting while someone else negotiates" ([Hacker News, 2026](https://news.ycombinator.com/item?id=48903682)).

??? note "中譯"

    **這是換了個好聽頭銜的顧問業嗎？**
    有些從業者這麼說。<br>
    一位 Hacker News 留言者原以為接的是網站可靠性工程（SRE）的職位，結果把這份工作稱為「Sales Recovery Engineering（笑），或者說實在的，別人在談判、你在當顧問」（[Hacker News，2026](https://news.ycombinator.com/item?id=48903682)）。

Former Palantir FDEs answer that the difference is whether the field work flows back into the product, the line drawn in the section on leaving something reusable. Which side is right depends on the company: where field work never changes the product, the critics describe it accurately.

??? note "中譯"

    前 Palantir 的 FDE 回應說，差別在現場的工作有沒有回饋到產品，也就是「留下能重複用的東西」一節畫的那條線。<br>
    誰對取決於公司：如果現場的工作從來不會改變產品，批評者的描述就是準確的。

**Hack fast, or build general?** Qureshi's Palantir FDEs solved the problem and left generalizing to the product team. Bai argues that an FDE function that builds each customer from scratch is a dev shop. Both speak from the vendor's side about the vendor's product, so they do disagree. The condition that decides it is whether someone is paid to generalize later (see "Leave something reusable behind").

??? note "中譯"

    **快速 hack，還是做通用？**
    Qureshi 筆下 Palantir 的 FDE 負責解決問題，把通用化留給產品團隊；Bai 則主張，每個客戶都從零做起的 FDE 職能只是一間 dev shop。<br>
    兩者都是站在供應商這一方、談供應商自家產品，所以確實互相衝突。<br>
    決定哪邊對的條件，是之後有沒有人負責通用化（見「留下能重複用的東西」）。

**On site, or remote?** Palantir alumni push for sitting with users and watching them work. Some startup FDEs handle about ten clients at once ([Mandic, 2025](https://www.fdehub.org/p/what-fdes-actually-do-all-week)). In an interview about OpenAI's FDE team, led by Colin Jarvis, the team would "rather spend 2 or 3 impactful days instead of 4-5 less impactful" on site ([Ojstersek, 2026](https://newsletter.eng-leadership.com/p/inside-openais-forward-deployed-engineer)). My reading is that the phase decides it: discovery and adoption need people in the room, while build and eval work travels well.

??? note "中譯"

    **現場，還是遠端？**
    Palantir 的校友主張和使用者坐在一起、看他們工作。<br>
    有些新創的 FDE 同時處理大約十個客戶（[Mandic，2025](https://www.fdehub.org/p/what-fdes-actually-do-all-week)）。<br>
    一篇談 OpenAI FDE 團隊的訪談中（團隊由 Colin Jarvis 帶領），這個團隊在現場「寧可花 2 到 3 天做有影響力的事，而不是 4 到 5 天做影響力較小的事」（[Ojstersek，2026](https://newsletter.eng-leadership.com/p/inside-openais-forward-deployed-engineer)）。<br>
    我的理解是，關鍵在專案階段：探索和導入需要人在現場，建置和 eval 的工作則可以遠端做。

**One generalist, or split roles?** Meurer's talk shows a satirical composite job ad, eight years as a staff engineer, six in direct sales and four as a solutions architect, to show how many jobs the title has absorbed ([Meurer, 2026](https://ai.engineer/talks/the-dirty-secret-of-forward-deployed-engineering)).

??? note "中譯"

    **一個通才，還是分工？**
    Meurer 的演講放了一則諷刺的綜合職缺：八年 staff 工程師、六年直接銷售、四年解決方案架構師，用來說明這個頭銜吸收了多少種工作（[Meurer，2026](https://ai.engineer/talks/the-dirty-secret-of-forward-deployed-engineering)）。

Anthropic splits the work. Its postings pair FDEs with technical deployment leads, who own scope, baselines, KPIs and executive briefings ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5017903008)), and its FDE managers work with engagement managers who own delivery logistics and stakeholder management ([Anthropic, 2026](https://job-boards.greenhouse.io/anthropic/jobs/5099753008)). Splitting works when an engagement is large enough to pay for two people. A small one still needs one person who can do both.

??? note "中譯"

    Anthropic 把工作拆開：它的職缺讓 FDE 和技術部署主管搭配，後者負責範圍、基準、KPI 和高階主管簡報（[Anthropic，2026](https://job-boards.greenhouse.io/anthropic/jobs/5017903008)）；它的 FDE 經理則和負責交付後勤與利害關係人管理的 engagement manager 合作（[Anthropic，2026](https://job-boards.greenhouse.io/anthropic/jobs/5099753008)）。<br>
    專案夠大、養得起兩個人時，拆開才行得通；小專案仍需要一個兩邊都能做的人。

A caveat on all of this: the practitioner evidence is stories and company-reported numbers. I found no data on how often engagements fail or which skills predict success.

??? note "中譯"

    對這一切的一個提醒：從業者的證據是故事和公司自己報的數字。<br>
    我沒有找到關於專案多常失敗、或哪些技能能預測成功的資料。

## Learning this without the Residency
*沒進 Residency 怎麼學*

Most of the material is free. The table is my mapping of each skill to free material.

??? note "中譯"

    大部分的教材是免費的。<br>
    這張表是我把每項技能對到免費教材的整理。

| Skill | Free material |
|---|---|
| Know the model | [AI capabilities and limitations](https://academy.claude.com/courses/ai-capabilities-and-limitations) |
| Agent loop and runtimes | [Claude Platform 101](https://academy.claude.com/courses/claude-platform-101) (needs an API key with credit) |
| Tools, skills and MCP | [Introduction to Model Context Protocol](https://academy.claude.com/courses/introduction-to-model-context-protocol), [Introduction to agent skills](https://academy.claude.com/courses/introduction-to-agent-skills) |
| Working in the customer's repository | [Claude Code 101](https://academy.claude.com/courses/claude-code-101), [Claude Code in action](https://academy.claude.com/courses/claude-code-in-action) |
| Choosing the problem, defining done | [AI Fluency for builders](https://academy.claude.com/courses/ai-fluency-for-builders), [Sticha, 2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) |
| Infrastructure | [Bricken, 2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build) |
| Evals | [Introduction to evals](https://academy.claude.com/courses/introduction-to-evals), [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) |
| Security and rollout settings | [Deploying Claude Enterprise with confidence](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence) |
| Adoption | [Driving enterprise adoption of Claude](https://anthropic.skilljar.com/driving-enterprise-adoption-of-claude) |

??? note "中譯"

    | 技能 | 免費教材 |
    |---|---|
    | 懂模型 | [AI capabilities and limitations](https://academy.claude.com/courses/ai-capabilities-and-limitations) |
    | Agent 迴圈與 runtime | [Claude Platform 101](https://academy.claude.com/courses/claude-platform-101)（需要有額度的 API key） |
    | Tool、skill 和 MCP | [Introduction to Model Context Protocol](https://academy.claude.com/courses/introduction-to-model-context-protocol)、[Introduction to agent skills](https://academy.claude.com/courses/introduction-to-agent-skills) |
    | 在客戶的 repository 工作 | [Claude Code 101](https://academy.claude.com/courses/claude-code-101)、[Claude Code in action](https://academy.claude.com/courses/claude-code-in-action) |
    | 選擇問題、定義完成 | [AI Fluency for builders](https://academy.claude.com/courses/ai-fluency-for-builders)、[Sticha，2026](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents) |
    | 基礎設施 | [Bricken，2026](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build) |
    | Eval | [Introduction to evals](https://academy.claude.com/courses/introduction-to-evals)、[Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) |
    | 資安與上線設定 | [Deploying Claude Enterprise with confidence](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence) |
    | 導入 | [Driving enterprise adoption of Claude](https://anthropic.skilljar.com/driving-enterprise-adoption-of-claude) |

Third-party summaries list two more courses in the path as partner-only, Claude Platform and Model Foundations and Delivery Methodology. I could not reach the path page or a verified description of either. For readers of Chinese, Fan Bing's free book on the FDE role covers the business side (choosing problems, winning customers, renewals, scaling) with many case studies ([Fan, 2026](https://github.com/xdash/FDE-the-Guidance-Book-of-Forward-Deployed-Engineer)).

??? note "中譯"

    第三方整理把路徑裡另外兩門課列為僅限合作夥伴：Claude Platform and Model Foundations，以及 Delivery Methodology；路徑頁面和這兩門課經過核實的說明，我都拿不到。<br>
    我沒有找到經過驗證的公開內容描述。<br>
    對讀中文的讀者，范冰談 FDE 這個角色的免費書，涵蓋了商業面（選擇問題、贏得客戶、續約、規模化），並有許多案例研究（[Fan，2026](https://github.com/xdash/FDE-the-Guidance-Book-of-Forward-Deployed-Engineer)）。

## Citation
*引用*

Cited as:

> Chiu, Wayne. (Dec 2026). What a forward deployed engineer needs to know. wayne.is-a.dev. https://wayne.is-a.dev/blog/forward-deployed-engineering/

```bibtex
@article{chiu2026fde,
  title   = "What a forward deployed engineer needs to know",
  author  = "Chiu, Wayne",
  journal = "wayne.is-a.dev",
  year    = "2026",
  month   = "Dec",
  url     = "https://wayne.is-a.dev/blog/forward-deployed-engineering/"
}
```

## References
*參考資料*

1. Anthropic. ["Claude Frontier Academy"](https://www.anthropic.com/news/claude-frontier-academy). 2 Oct 2026. Program page: [claude.com/programs/frontier-academy](https://claude.com/programs/frontier-academy).
2. Orosz, Gergely. ["What are Forward Deployed Engineers, and why are they so in demand?"](https://newsletter.pragmaticengineer.com/p/forward-deployed-engineers). The Pragmatic Engineer, 12 Aug 2025.
3. Zhang, Charles. ["我参加了Anthropic投资一亿美元的FDE培训"](https://www.youtube.com/watch?v=_ThJwnhdjEs) (video, 4:02). YouTube, 12 Dec 2026.
4. Anthropic Academy. [AI capabilities and limitations](https://academy.claude.com/courses/ai-capabilities-and-limitations), [AI Fluency for builders](https://academy.claude.com/courses/ai-fluency-for-builders), [Claude Platform 101](https://academy.claude.com/courses/claude-platform-101), [Introduction to Model Context Protocol](https://academy.claude.com/courses/introduction-to-model-context-protocol), [Introduction to agent skills](https://academy.claude.com/courses/introduction-to-agent-skills), [Claude Code 101](https://academy.claude.com/courses/claude-code-101), [Claude Code in action](https://academy.claude.com/courses/claude-code-in-action), [Deploying Claude Enterprise with confidence](https://academy.claude.com/courses/deploying-claude-enterprise-with-confidence), [Introduction to evals](https://academy.claude.com/courses/introduction-to-evals). Read 15 Dec 2026.
5. Anthropic. ["Driving enterprise adoption of Claude"](https://anthropic.skilljar.com/driving-enterprise-adoption-of-claude). Anthropic Skilljar.
6. Sticha, Abby. ["How Anthropic's engineers turn ideas into AI agents"](https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents). Claude, 7 Dec 2026.
7. Bricken, Alexander. ["Don't let infrastructure slow down your agent build"](https://claude.com/resources/articles/dont-let-infrastructure-slow-down-your-agent-build). Claude, 14 Dec 2026.
8. Sarkis, Diane. ["Building agents: when to fold subagents into your main agent loop"](https://claude.com/blog/building-agents-when-to-fold-subagents-into-your-main-agent-loop). Claude, 22 Oct 2026.
9. Ezekiel, Jonah and Lexie Tonelli. ["How to prepare for AI-driven code modernization projects"](https://claude.com/resources/articles/how-to-prepare-for-ai-driven-code-modernization-projects). Claude, 23 Sep 2026.
10. Anthropic. Job postings: [Forward Deployed Engineer](https://job-boards.greenhouse.io/anthropic/jobs/5391016008) (17 Aug 2026) and [Staff Forward Deployed Engineer](https://job-boards.greenhouse.io/anthropic/jobs/5449229008) (14 Oct 2026), [Technical Deployment Lead](https://job-boards.greenhouse.io/anthropic/jobs/5017903008) (4 Dec 2025) and [Manager, Forward Deployed Engineering](https://job-boards.greenhouse.io/anthropic/jobs/5099753008) (5 Feb 2026). Greenhouse.
11. Claude Docs. ["How tool use works"](https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works), ["Agent SDK overview"](https://code.claude.com/docs/en/agent-sdk/overview), ["The agent loop"](https://code.claude.com/docs/en/agent-sdk/agent-loop) and ["Vaults"](https://platform.claude.com/docs/en/managed-agents/vaults).
12. Claude Docs. ["Agent Skills"](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview) and ["Skills for enterprise"](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/enterprise).
13. Anthropic. ["Building effective agents"](https://www.anthropic.com/engineering/building-effective-agents). Anthropic Engineering, 19 Dec 2024.
14. Anthropic. ["Multi-agent coordination patterns"](https://claude.com/blog/multi-agent-coordination-patterns). Claude, 10 Apr 2026.
15. Anthropic. ["Building multi-agent systems: when and how to use them"](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them). Claude, 23 Jan 2026.
16. Anthropic. ["Demystifying evals for AI agents"](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents). Anthropic Engineering, 9 Jan 2026.
17. Claude Docs. ["Data residency"](https://platform.claude.com/docs/en/manage-claude/data-residency) and ["API and data retention"](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention).
18. Google Cloud. ["Data residency"](https://docs.cloud.google.com/gemini-enterprise-agent-platform/resources/data-residency), Gemini Enterprise Agent Platform.
19. Schnidrig, Christoph, Margo Cronin and Valentin Fluor. ["Unlocking AI flexibility in Switzerland"](https://aws.amazon.com/blogs/alps/unlocking-ai-flexibility-in-switzerland-a-guide-to-cross-region-inference-for-eu-data-processing-and-model-access). AWS Alps blog, 21 Oct 2025.
20. Anthropic. ["How we contain Claude across products"](https://www.anthropic.com/engineering/how-we-contain-claude). Anthropic Engineering, 25 May 2026.
21. Claude Docs. ["Mitigate jailbreaks and prompt injections"](https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/mitigate-jailbreaks).
22. Claude Docs. ["Model deprecations"](https://platform.claude.com/docs/en/about-claude/model-deprecations) and ["Migrating to Claude Opus 5.5"](https://platform.claude.com/docs/en/models/opus-5-5/migration-guide).
23. Clinton, Jason. ["How Anthropic secures its AI-native software development lifecycle"](https://claude.com/blog/how-anthropic-secures-its-ai-native-software-development-lifecycle). Claude, 21 Jul 2026.
24. Claxton, Louis. ["The AI-native SDLC playbook"](https://claude.com/resources/articles/the-ai-native-sdlc-playbook). Claude, 21 Aug 2026.
25. Claude Docs. ["Claude Ship"](https://code.claude.com/docs/en/claude-ship).
26. Qureshi, Nabeel S. ["Reflections on Palantir"](https://nabeelqu.substack.com/p/reflections-on-palantir). 15 Oct 2024.
27. Ganesh, Vinoo. ["The rise of the forward deployed engineer, and how to do the job right"](https://latent.space/p/forward-deployed-engineer-best-practices). Latent Space.
28. Mehr, Leo. ["How forward deployed engineering is done at Ramp"](https://ai.engineer/talks/how-forward-deployed-engineering-is-done-at-ramp). AI Engineer World's Fair, 2026.
29. Bai, Kevin. ["Forward deployed engineering 101"](https://ai.engineer/talks/forward-deployed-engineering-101). AI Engineer World's Fair, 2026.
30. Meurer, Natalie. ["The dirty secret of forward deployed engineering"](https://ai.engineer/talks/the-dirty-secret-of-forward-deployed-engineering). AI Engineer World's Fair, 2026.
31. Wu, Jia. ["How forward deployed engineering is done at Cognition"](https://ai.engineer/talks/how-forward-deployed-engineering-is-done-at-cognition). AI Engineer World's Fair, 2026.
32. Mandic, Milos. ["What FDEs actually do all week"](https://www.fdehub.org/p/what-fdes-actually-do-all-week). FDE Hub, 9 Dec 2025.
33. Ojstersek, Gregor. ["Inside OpenAI's forward deployed engineer role"](https://newsletter.eng-leadership.com/p/inside-openais-forward-deployed-engineer), interview with Colin Jarvis. Engineering Leadership, 15 Aug 2026.
34. Monetary Authority of Singapore. [Notice 626](https://www.mas.gov.sg/-/media/amld-amendments---30-june-2025/mas-notice-626.pdf) and [Guidelines to Notice 626](https://www.mas.gov.sg/-/media/amld-amendments---30-june-2025/guidelines-to-mas-notice-626.pdf). Revised 30 Jun 2025.
35. Monetary Authority of Singapore. ["Strengthening AML/CFT name screening practices"](https://www.mas.gov.sg/-/media/mas-media-library/publications/monographs-or-information-paper/imd/2022/strengthening-aml-cft-name-screening-practices.pdf). 2022.
36. Monetary Authority of Singapore. ["Guidelines on Artificial Intelligence Risk Management"](https://www.mas.gov.sg/-/media/mas-media-library/regulation/guidelines/bd/guidelines-on-artificial-intelligence-risk-management-for-financial-institutions/guidelines-on-artificial-intelligence-risk-management.pdf). 7 Oct 2026.
37. Anthropic. ["Agents for financial services"](https://www.anthropic.com/news/finance-agents). 5 May 2026.
38. Fan, Bing (范冰). [前线部署工程师：人工智能时代的客户价值交付秘籍](https://github.com/xdash/FDE-the-Guidance-Book-of-Forward-Deployed-Engineer). GitHub, 2026.
39. Hanley, J. A. and A. Lippman-Hand. ["If nothing goes wrong, is everything alright?"](https://doi.org/10.1001/jama.1983.03330370053031). JAMA 249(13), 1983.
40. bravetraveler. [Comment](https://news.ycombinator.com/item?id=48903682) on "What are Forward Deployed Engineers, and why are they so in demand?". Hacker News, Jul 2026.

## Appendix A: Check your understanding
*附錄 A：自我檢查*

Try each question before opening the answer.

??? question "1. A support agent tells a customer that their warranty covers water damage and quotes a clause number. The policy has no such clause. Which two properties collided, and what is the targeted fix?"

    Next token prediction met a gap in knowledge: the clause sounds plausible but is not grounded in the policy. Give the agent a tool that returns the policy text and require it to quote the clause it relies on, so the answer can be checked.

    預測下一個 token 碰上知識的缺口：條款聽起來合理，但沒有根據保單原文。給 agent 一個能取回保單原文的工具，並要求它引用所依據的條款，讓答案可以被核對。

??? question "2. Why does testing an agent need more than comparing an output with an expected answer?"

    An agent acts on systems over many steps. A test needs tools to call, data behind those tools, and a way to check what changed: the final state of the systems and the steps that led there.

    Agent 會在多個步驟裡對系統動手。測試它需要可呼叫的工具、工具背後的資料，以及檢查什麼被改變的方法：系統最後的狀態，和走到那裡的每一步。

??? question "3. When do you pick the Messages API, the Agent SDK or Managed Agents?"

    The Messages API for full control or a single call. The Agent SDK when the customer must audit and restrict what the agent may do, in a process they run. Managed Agents for long or asynchronous work when nobody wants to run the infrastructure, after checking that stored sessions are acceptable.

    要完全掌控或只呼叫一次，用 Messages API。客戶要在自己跑的程序裡稽核並限制 agent 能做什麼，用 Agent SDK。工作很長或非同步、又沒人想維運基礎設施，用 Managed Agents，但要先確認 session 會被保存這件事客戶能接受。

??? question "4. Where does a bank's internal case system belong: a tool, a skill or an MCP server?"

    By the platform course's rule it is "your stuff", so a tool. Inside a large company, though, the system's owner can wrap it in an MCP server that every agent shares, which makes it "everyone else's stuff" for each agent team. The review procedure itself is a skill.

    照平台課程的經驗法則，它是「你自己的東西」，所以是 tool。但在大公司裡，系統的擁有者可以把它包成所有 agent 共用的 MCP server，這時對每個 agent 團隊來說它就成了「別人的東西」。審查流程本身則是 skill。

??? question "5. Name the two prioritization checkpoints, and one reason a valuable, agent-shaped use case still gets delayed."

    Is it agent-shaped (technical and commercial fit), and is it ready to build? It is delayed when readiness fails, for example no read access to live data, no SMEs with weekly time, or no decision owner for disputed cases.

    它是不是適合 agent（技術面和商業面），以及是否已經準備好可以開工。準備度不夠就會延後，例如拿不到正式資料的讀取權、專家每週沒有時間，或沒有人能裁決有爭議的案件。

??? question "6. A team can absorb 3 manual checks a week on 40 extractions. What accuracy floor follows, and what changes if one wrong answer could reach a regulator?"

    Three of 40 is 7.5%, so the floor is 92.5%. If a wrong answer could reach a regulator, the floor approaches 100% and the model's price hardly matters; those cases should also go to a person by design.

    40 份裡容許 3 份是 7.5%，所以下限是 92.5%。如果錯誤答案可能送到主管機關手上，下限就接近 100%，模型的價格幾乎不重要；這類案件在設計上也應該交給人處理。

??? question "7. Why request infrastructure in week one, and what makes an agent production-ready?"

    14 of 15 Anthropic FDEs found it missing at the start, and each piece depends on another team. An agent is production-ready when it reaches systems through one governed route, records a transcript of every run, and has eval results on realistic business data.

    15 位 Anthropic FDE 裡有 14 位在專案開始時發現基礎設施不到位，而每一項都要靠別的團隊。Agent 要能上線，必須經由一條受管控的路徑存取系統、每次執行都留下紀錄，並且在真實的業務資料上有 eval 結果。

??? question "8. When is splitting one agent into subagents justified?"

    When context bloat measurably degrades the single loop, when parallel tasks need fresh contexts that can be discarded, when one agent cannot choose among its tools or holds conflicting instructions, or when steps belong to owners who must not share permissions. Otherwise use one agent with skills.

    單一迴圈因為 context 太多而可量測地變差、平行的工作需要用完即丟的新 context、一個 agent 選不好工具或指令互相衝突，或是不同步驟屬於不能共用權限的擁有者。其他情況就用一個 agent 加 skill。

??? question "9. An agent succeeds on 90% of trials. What are pass@5 and pass^5, and which matters for a KYC agent?"

    pass@5 = 1 − 0.1⁵ ≈ 99.999%; pass^5 = 0.9⁵ ≈ 59%. A KYC agent must be right every time, so pass^k is the measure that matters, and 59% shows how far a 90% per-trial rate is from reliable.

    pass@5 = 1 − 0.1⁵ ≈ 99.999%；pass^5 = 0.9⁵ ≈ 59%。KYC agent 每次都要對，所以要看 pass^k；59% 也說明了每次 90% 的成功率離可靠還有多遠。

??? question "10. A Swiss bank wants Claude with zero data retention. What do you tell them?"

    In the three sets of docs I read, no option keeps inference inside Switzerland: the Claude API offers "us" or "global", Google's EU endpoint excludes Switzerland, and AWS's EU profile can serve a Zurich request in another country. ZDR is a contract and does not cover stored Managed Agents sessions, so the design has to avoid features outside its scope.

    在我讀過的三家文件裡，沒有任何選項能讓推論只留在瑞士：Claude API 只有「us」或「global」，Google 的歐盟端點排除瑞士，AWS 的歐盟設定可能把蘇黎世的請求送到別的國家處理。ZDR 要簽約，而且不涵蓋被保存的 Managed Agents session，所以設計上要避開不在範圍內的功能。

??? question "11. Which two failure modes stall a go/no-go decision?"

    No single decision owner, and operations that are not ready: no named owner, no rollback trigger, no trained team.

    沒有單一的決策者，以及營運還沒準備好：沒有指定的負責人、沒有回退條件、團隊沒受過訓練。

??? question "12. What separates an FDE team from a dev shop?"

    Whether field work flows back into the product and the platform: codified patterns, shared MCP servers, skills and runbooks that the next engagement reuses.

    現場的工作有沒有回饋到產品和平台：整理成文件的做法、共用的 MCP server、下一個專案能重複使用的 skill 和 runbook。

??? question "13. In discovery, the sponsor wants the agent to clear the backlog within a month, and the compliance lead wants every draft reviewed by a person. What do you do?"

    Do not settle it yourself. Record both positions in the ARD as an open decision, take it to the named decision owner, and bring numbers: review hours per draft, backlog size and the QA baseline. A plan in which the agent drafts every file and people still decide each one can satisfy both.

    不要自己決定。把兩方立場寫進 ARD 列為待決事項，交給指定的決策者，並帶著數字去：每份草稿的審查工時、積壓的數量，以及 QA 基準。讓 agent 起草每一份檔案、但每一份仍由人決定的計畫，可以同時滿足兩邊。

??? question "14. After a round of hillclimbing the score rises from 82% to 88%, but two cases that used to pass now fail. What do you check before keeping the change?"

    Whether the fix broke something. Rerun the full set and the held-out set, read the transcripts of the two regressions, and check whether their labels are still right, since a policy change can make the label the wrong part. Keep the change only if the regressions are explained and no critical-error case fails.

    確認這次修改有沒有弄壞別的東西。重跑整個測試集和保留集，讀那兩個退步案例的 transcript，並檢查它們的標籤是否仍然正確，因為政策變了，錯的可能是標籤。只有在退步有合理解釋、而且沒有任何嚴重錯誤案例失敗時，才保留這次修改。

??? question "15. Your agent escalated every one of 50 seeded sanctions hits. What can you claim?"

    Only that the miss rate is probably below about 3/50 = 6%, by the rule of three at 95% confidence. That is why a never-clear rule is enforced by design, with a person deciding and code checking every escalation, and not by the eval alone.

    只能說失誤率大概低於 3/50 = 6%，這是 95% 信心水準下的三法則。正因如此，「絕不排除」這種規則要靠設計來保證：由人決定、由程式檢查每一個呈報，而不是只靠 eval。

??? question "16. Find the flaw in this plan: &quot;We will build the agent, measure its accuracy, and then agree the target with compliance.&quot;"

    The bar is set after the results, so it will move, and a bar that keeps moving is a common reason a go-live is delayed. Agree the acceptance criteria in writing before the build, adjust once on real data, then lock them.

    標準是在看到結果之後才訂的，所以它會一直移動，而會移動的標準是上線延後的常見原因。應該在建置前用書面談定驗收標準，用真實資料調整一次，然後鎖定。

??? question "17. Two months after launch, one team's usage is flat while the others grow. The sponsor wants a usage quota. What do you say?"

    A quota turns a diagnostic into a target, and people will optimize for the number instead of the work. Find the cause first: in the enterprise course's example, a flat department turned out to be field staff who had not been trained yet.

    配額會把診斷指標變成目標，大家會為了數字而不是為了工作去優化。先找原因：在企業課程的例子裡，一個停滯的部門其實是還沒受過訓練的外勤人員。

