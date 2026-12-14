---
description: "My notes on Lauren Tan's (poteto) take on software factories, from her 2026-12-11 stream and her posts: fix the loop before you automate it, why prose and review cost the most, and where engineers move next."
date: "2026-12-14"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/poteto-software-factory/dont-automate-a-bad-loop.png"
tags:
  - Agents
  - Architecture
  - Evals
---

# poteto on software factories: fix the loop before you automate it
*poteto 談軟體工廠：先修好迴圈，再自動化*

**Sources:** [her stream with Matt Palmer, 2026-12-11](https://www.youtube.com/watch?v=7_kbBlaCQ9k) (also [on X](https://x.com/mattyp/status/2131403649116979420)) | [her X posts, 2026-12-09 to 2026-12-14](https://x.com/poteto) | [her posts on "software factory", 2026-11-06 to 2026-12-08](https://x.com/poteto)

??? note "中譯"

    **來源**：[她和 Matt Palmer 的直播，2026-12-11](https://www.youtube.com/watch?v=7_kbBlaCQ9k)（[X 上也有](https://x.com/mattyp/status/2131403649116979420)）｜[她的 X 貼文，2026-12-09 到 2026-12-14](https://x.com/poteto)｜[她談「軟體工廠」的貼文，2026-11-06 到 2026-12-08](https://x.com/poteto)

Lauren Tan posts as poteto on X. Her team builds the Grok Bot app and its client framework, Dune, and she wrote pstack, the plugin in the sister note. Matt Palmer hosted the stream. It has no captions, so every stream quote here comes from my Whisper transcript: I kept only words that two Whisper models heard the same way, dropped fillers and repeated words, and corrected misheard names in [square brackets]. Who is speaking is told apart by voice pitch. Each quote links to the place in the video where it starts, so you can listen.

??? note "中譯"

    Lauren Tan 在 X 上的帳號是 poteto。她的團隊做 Grok Bot 這個 app 和它的客戶端框架 Dune，pstack（姊妹篇講的 plugin）也是她寫的。直播主持人是 Matt Palmer。直播沒有字幕，所以這篇裡直播的引句都出自我用 Whisper 轉的逐字稿：只留兩個 Whisper 模型聽到一樣的字，拿掉口頭禪和重複的字，聽錯的名字在方括號裡更正。講話的人用聲音的音高分辨。每句引言都連到影片裡那句話開始的地方，可以自己聽。

??? info "閱讀說明"

    寫法和姊妹篇 [poteto 方法論：pstack 與給 agent 看的文字](../poteto-seven-layers/) 一樣：英文段落在上，`中譯` callout 在下，標題下方的斜體是中文標題。

    1. 引號裡的英文是原話，只做第 2 點列的改動；沒有引號的英文是我的摘要。
    2. 直播沒有字幕，引句出自兩個不同的 Whisper 模型（large-v3-turbo、medium.en）的逐字稿，只引用兩個模型聽到一樣的字。口頭禪（uh、um、you know）和重複的字拿掉，其他省略用 ... 表示。Whisper 聽錯的名字在方括號裡更正，例如 [Grok Bot]；大小寫照逐字稿。講話的人用聲音的音高分辨：她大約 135 到 176 Hz，主持人 Matt Palmer 大約 105 到 120 Hz，先在確定是誰講話的片段上驗證過；Matt 說的話會標出他的名字。
    3. 時間連結指向 YouTube 上這場直播裡那句話開始的地方；逐字稿一段約 3 到 8 秒，所以可能早幾秒。
    4. 姊妹篇講七層、三個迴圈和 pstack；這篇講她怎麼看「軟體工廠」。原本在姊妹篇的「軟體工廠之爭」一節，2026-12-14 整節搬到這篇的附錄。
    5. 標著「my reading」的段落是我的解讀，不是她的話。
    6. 直播裡 DevEx、Ira Glass 和 Q&A 這幾段幾乎沒談工廠；這篇只從 Ira Glass（64:23）和 Q&A（88:27）各引一句。

## At a glance
*一頁看懂*

1. "Software factory" is a vague name for an automation: a trigger that starts an agent loop. She objects to the term, not the idea.
2. Don't automate a bad loop. In a low trust loop the agent writes slop and a human checks it; after the pyramid the agent writes good code and checks its own work. Add the trigger only then.
3. The bottom of her pyramid costs the most: prose is paid in tokens on every conversation and in evals on every new model, and human review is paid in salary.
4. Her team has agents fuzz the real build before each release; property-based tests cover what clicking around cannot.
5. Wanting a factory before a product is the "buyhard" trap. Build the product, get feedback, and automate the loop you already run by hand.
6. Anyone with taste can now build a product, so an engineer's leverage moves to frameworks, libraries and languages that make good software the default.

??? note "中譯"

    1. 「軟體工廠」是自動化的模糊說法：一個觸發器，啟動一個 agent 迴圈。她反對的是這個詞，不是這個概念。
    2. 不要把壞的迴圈自動化。低信任的迴圈裡，agent 寫爛程式，人來檢查；照金字塔做完以後，agent 寫好程式，也自己檢查。到這一步才加觸發器。
    3. 她的金字塔越往下越貴：prose 每次對話都要付 token，每換一個新模型都要重跑 eval；人工 review 付的是薪水。
    4. 她的團隊每次發版前讓 agent 對正式 build 做 fuzz；點不到的情況用 property-based test 補。
    5. 還沒有產品就想要工廠，是「buyhard」陷阱。先做產品、拿回饋，再把你已經手動在跑的迴圈自動化。
    6. 現在有品味的人都能做產品，所以工程師的槓桿移到框架、函式庫和程式語言，讓好軟體成為預設。

How to read this: the main text runs from here to Check your understanding, about 10 minutes. The 中譯 boxes are optional. The appendix keeps the X debate from November and December that led up to the stream. The stream's chapters on DevEx, Ira Glass and the Q&A barely touch factories; the post takes one quote each from Ira Glass (64:23) and the Q&A (88:27) and nothing from DevEx.

??? note "中譯"

    怎麼讀：正文從這裡到 Check your understanding，大約 10 分鐘。中譯框可以跳過。附錄是 11、12 月 X 上的那場爭論，也就是這場直播的前情。直播裡 DevEx、Ira Glass 和 Q&A 幾段幾乎沒談工廠；這篇只從 Ira Glass（64:23）和 Q&A（88:27）各引一句，DevEx 沒有用到。

## The question
*問題*

Vendors sell "software factories", and her posts called the term empty. What is the thing underneath, and when is it worth building?

??? note "中譯"

    廠商在賣「軟體工廠」，她的貼文說這個詞是空的。那底下到底是什麼東西？什麼時候值得做？

## A factory is a trigger in a loop
*工廠就是迴圈加一個觸發器*

**Source:** stream, 18:53 to 32:24 and 48:02

She opened by softening her earlier post: she did call it a weasel word, and "in hindsight that was a bit too harsh of a term" ([0:37](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=37s)), but she meant that "the word software factory i think is very ambiguous" ([0:46](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=46s)). Her position in one line: "it's not that I'm against the concept, I'm against the term" ([23:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1413s)). Her name for the thing: "I prefer to just call it what for what it is which is an automation" ([26:58](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1618s)), for example a routine that starts a cloud agent on every email, Slack message or schedule.

??? note "中譯"

    她一開場就把之前的貼文說軟了：她確實叫它空話，「事後看來那個詞有點太重了」（[0:37](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=37s)），但她的意思是「軟體工廠這個詞我覺得非常模糊」（[0:46](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=46s)）。她的立場一句話：「我不是反對這個概念，我是反對這個詞」（[23:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1413s)）。她給這東西的名字：「我寧可照它本來的樣子叫，它就是一個自動化」（[26:58](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1618s)），例如每收到一封信、一則 Slack 訊息或到了排定時間，就啟動一個 cloud agent 的 routine。

![dont-automate-a-bad-loop](/assets/blog/poteto-software-factory/dont-automate-a-bad-loop.png)
*她在直播上用的圖（21:48）：低信任，agent 寫爛程式、人來檢查，大部分人卡在這裡 → 高信任，照金字塔做完後 agent 寫好程式、自己檢查 → 「工廠」，在高信任的迴圈上加自動觸發，信任讓規模變得可能。底下一行：自動化之前先改善你的迴圈*

The slide has three loops:

1. **Low trust.** The agent writes slop code and a human verifies it. The slide labels it "most people get stuck here" ([22:06](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1326s)). Automate this loop and "all you've done is you've created a new problem for yourself, but you now have to review like a thousand pull requests that are all crap" ([23:03](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1383s)).
2. **High trust.** After the pyramid (next section), the agent writes good code and verifies its own work, "whether it's formally or at runtime" ([26:02](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1562s)).
3. **"Factory."** The same loop with an automated trigger on top. "you don't want to just automate a loop that produces slop" ([26:19](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1579s)). Her analogy is a T-shirt factory: you fix the shirts "before you even think about throughput, you think about quality" ([26:43](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1603s)).

??? note "中譯"

    這張投影片有三個迴圈：

    1. **低信任。** agent 寫爛程式，人來檢查。投影片上標著「大部分人卡在這裡」（[22:06](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1326s)）。把這個迴圈自動化，「你只是給自己製造了一個新問題，現在你得 review 大概一千個全是垃圾的 PR」（[23:03](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1383s)）。
    2. **高信任。** 照金字塔（下一節）做完以後，agent 寫好程式，也自己驗證，「不管是形式驗證還是執行時驗證」（[26:02](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1562s)）。
    3. **「工廠」。** 同一個迴圈，上面加一個自動觸發。「你不會想把一個產出垃圾的迴圈自動化」（[26:19](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1579s)）。她用 T 恤工廠比喻：先把衣服做好，「在考慮產量之前，你先考慮品質」（[26:43](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1603s)）。

How do you know the loop is good enough to automate? "If you are in a position where you can actually like one shot things" ([29:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1768s)), every project is low touch and the agent can merge its own pull request, "then that's a signal to you, right, that okay, my loop is actually really high quality" ([29:45](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1785s)), and "only at that point should you start to bring in like these triggers" ([29:54](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1794s)).

Her summary for people joining late: a factory is "really just an automated trigger" "that kicks off some kind of loop", and "if you don't have a good loop you should fix that right before you start automating it" ([48:05](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2885s)).

??? note "中譯"

    怎麼知道迴圈夠好、可以自動化了？「如果你已經可以一次就做對」（[29:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1768s)），每個專案都不太需要插手，agent 也可以自己 merge 它的 PR，「那就是一個訊號，告訴你：好，我的迴圈品質真的很高」（[29:45](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1785s)），「只有到那個時候，你才應該開始加這些觸發器」（[29:54](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1794s)）。

    她給晚進來的觀眾的總結：工廠「其實就只是一個自動觸發」，「啟動某種迴圈」，以及「如果你的迴圈不好，在開始自動化之前就該先修好」（[48:05](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2885s)）。

My reading: in the pstack note's terms, the high trust loop is Parts 2 to 4 (the seven layers, the loops that move rules up, and the task flow), and the trigger is only the last step, [run work while you sleep](../poteto-seven-layers/#run-work-while-you-sleep).

??? note "中譯"

    我的解讀：用 pstack 那篇的話說，高信任的迴圈就是第二到第四部分（七層、把規則往上搬的迴圈、任務流程），觸發器只是最後一步，[睡覺時讓工作繼續跑](../poteto-seven-layers/#run-work-while-you-sleep)。

## Why the bottom of the pyramid costs the most
*為什麼金字塔越往下越貴*

**Source:** stream, 39:25 to 47:40

![poteto-pyramid-v2](/assets/blog/poteto-software-factory/poteto-pyramid-v2.png)
*「poteto 金字塔 v2」（直播 39:47）：標題「我怎麼更信任我的 agent？」，由上到下是 codebase、靜態分析、驗證（形式、執行時）、prose（規則、skill、AGENTS.md）、人工 review，左邊的箭頭是成本，越往下越貴。紅色箭頭是直播時畫的*

The slices are the ones from her November thread (shown in the [appendix](#appendix-the-debate-on-x-november-and-december)). What is new is the title, "how do i trust my agents more?", a cost arrow down the left side, and "(formal, runtime)" under verification where the November slide had "(formal, empirical)". She said an older version "was missing one slice, which was verification" ([25:54](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1554s)). She spent most of the next eight minutes on why the bottom two slices are expensive, which "nobody tells you" ([40:00](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2400s)):

1. **Prose costs tokens on every conversation.** The harness injects `AGENTS.md` and every skill description into each new conversation, so "you start your conversation and you're like, why am I already at like 10% context window use?" ([40:57](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2457s)), "and not just for you, but everyone working in your code base is just wasting tokens" ([41:15](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2475s)).
2. **Prose costs evals on every model.** To know whether a skill helps you run evals, for example an LLM as a judge with a rubric, and "every time a new model comes out you should actually do the evals again" ([44:47](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2687s)).
3. **Review costs salary.** Divide an engineer's annual salary by the working hours in a year, and an hour of careful review on one pull request costs that much ([45:19](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2719s)): "chances are that's way higher than a bunch of tokens" ([45:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2733s)).

??? note "中譯"

    這幾層和她 11 月討論串裡的那張一樣（見[附錄](#appendix-the-debate-on-x-november-and-december)）。新的是標題「我怎麼更信任我的 agent？」、左邊一支成本箭頭，以及驗證那層的括號從 11 月的「(formal, empirical)」改成「(formal, runtime)」。她說更早的一版「少了一層，就是驗證」（[25:54](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1554s)）。接下來快八分鐘，她都在講為什麼最下面兩層很貴，這是「沒人告訴你的」（[40:00](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2400s)）：

    1. **prose 每次對話都要付 token。** harness 會把 `AGENTS.md` 和每個 skill 的描述塞進每一個新對話，所以「你一開對話就想：為什麼我已經用掉大概 10% 的 context window？」（[40:57](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2457s)），「而且不只是你，每個在你 codebase 裡工作的人都在浪費 token」（[41:15](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2475s)）。
    2. **prose 每換一個模型都要付 eval。** 想知道一個 skill 有沒有幫助就要跑 eval，例如照評分標準用 LLM 當裁判，而且「每出一個新模型，你其實都應該重跑一次 eval」（[44:47](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2687s)）。
    3. **review 付的是薪水。** 把工程師年薪除以一年的工時，仔細 review 一個 PR 花一小時，成本就是那麼多（[45:19](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2719s)）：「很可能比一堆 token 貴得多」（[45:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2733s)）。

How the slices map to the seven layers of the sister note (my mapping, see [its Part 2](../poteto-seven-layers/#part-2-the-stack)): codebase is layer 1; static analysis covers layers 2, 3 and 6, since the slide lists tests and CI under it; verification is layers 4 and 5; prose is layer 7; human review sits outside the stack.

??? note "中譯"

    這幾層怎麼對到姊妹篇的七層（我的對應，見[那篇的第二部分](../poteto-seven-layers/#part-2-the-stack)）：codebase 是第 1 層；靜態分析涵蓋第 2、3、6 層，因為投影片把測試和 CI 列在它底下；驗證是第 4、5 層；prose 是第 7 層；人工 review 在七層之外。

Why she drew it this way: "the reason I drew the pyramid again like this way is because I want you to save money" ([41:20](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2480s)). People push back that her advice assumes unlimited tokens, which her team has ("someone actually called me a token princess", [45:57](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2757s)), and her answer is to teach people to move checks "into determinism", which "doesn't cost tokens" ([46:23](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2783s)).

A deterministic check also binds everyone: "even if another co-worker were to ... like open a PR to my repo, I don't have to worry that they're not using the right skill", because "the CI will catch it" ([46:39](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2799s)). The same move works outside code. When an agent keeps redoing one job, such as a slide deck in a set template, a script or generator does it the same way every time and saves the tool calls ([42:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2548s)).

??? note "中譯"

    她為什麼這樣畫：「我重畫這個金字塔，原因是我想幫你省錢」（[41:20](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2480s)）。常有人反駁說她的建議前提是 token 用不完，而她的團隊確實如此（「還真有人叫我 token 公主」，[45:57](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2757s)）；她的回應是教大家把檢查搬「進確定性的機制」，那「不花 token」（[46:23](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2783s)）。

    確定性的檢查也約束到每一個人：「就算有同事對我的 repo 開 PR，我也不用擔心他們沒用對 skill，CI 會抓到」（[46:39](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2799s)）。同樣的做法也適用於程式以外：agent 一直重做同一件事，例如照固定範本做投影片，就寫一個腳本或產生器，每次做法都一樣，也省掉那些工具呼叫（[42:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2548s)）。

## Verification at scale
*大規模驗證*

**Source:** stream, 32:24 to 39:25

Her team's release check is an agent fuzzer: "before we do a client release for [Grok Bot]" ([33:13](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1993s)), the bot spawns a project, "which is an orchestrator of agents", that boots the production build on its own virtual machine and clicks through the new features looking for crashes, "and only when it passes those fuzz tests do we actually roll the build out" ([33:45](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2025s)).

An agent uses the app like a person, so it cannot try every edge case. Property-based tests cover that gap: they assert that any input gives a sensible output and run thousands or millions of inputs ([36:01](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2161s)). For UIs she points to Bombadil from Antithesis, a test runner (not an agent) that clicks, types and tries every keyboard shortcut at random ([37:07](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2227s)). Matt Palmer's line on it: "given enough tokens, all bugs are shallow" ([38:10](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2290s)), his twist on the open source saying that with enough eyes on the code all bugs are shallow. They looked up its source on stream: Eric S. Raymond ([38:53](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2333s)).

??? note "中譯"

    她團隊的發版檢查是一個 agent fuzzer：「每次 [Grok Bot] 客戶端發版前」（[33:13](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1993s)），bot 會啟動一個專案，「也就是一個調度多個 agent 的 orchestrator」，在它自己的虛擬機上開正式版的 build，把新功能一個個點過、找會不會當掉，「只有通過這些 fuzz 測試，我們才真的推出這個 build」（[33:45](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2025s)）。

    agent 像人一樣用 app，所以沒辦法試遍所有邊界情況。property-based test 補這個缺口：它斷言任何輸入都得到合理的輸出，然後跑上千、上百萬個輸入（[36:01](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2161s)）。UI 方面她推薦 Antithesis 的 Bombadil，一個測試執行器（不是 agent），隨機點擊、打字、試遍每個快捷鍵（[37:07](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2227s)）。主持人 Matt Palmer 的一句話：「只要 token 夠多，所有 bug 都很淺」（[38:10](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2290s)），改寫自開源圈的老說法：看程式的眼睛夠多，所有 bug 都很淺。他們在直播上查了出處，是 Eric S. Raymond（[38:53](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=2333s)）。

## Buyhards: a factory before a product
*Buyhard：還沒有產品就先蓋工廠*

**Source:** stream, 64:20 to 80:00

Her picture of the trap is the friend who takes up tennis and shows up with a five thousand dollar racket ([66:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=3988s)): they "geek out on the equipment", "they geek out on the factory" ([66:45](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4005s)), and "the people who want factories are the same" ([67:03](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4023s)). Someone in the chat named the type: buyhards ([68:20](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4100s)). Her order of work, as I put it together (steps 1 to 3 are from 74:56 to 79:41; step 4 is from earlier in the stream):

1. **Product first.** "if you're still trying to build your product, right, I would say don't even think about the factory at all. The factory is a distraction." ([77:35](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4655s)) And: "mute the word factory, right? If you're building your product, just mute that word." ([79:38](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4778s))
2. **You are the factory, by hand.** Ask users for feedback, take it to your agent, ship the fix: "in a way you can think of yourself, I'm the factory" ([78:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4713s)), and "you have a product factory right now" ([78:57](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4737s)). It is Paul Graham's "do things that don't scale" applied to agents ([74:56](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4496s)).
3. **Automate when velocity is the bottleneck.** Once you have some traction and find yourself "bottlenecked by velocity", start on the automation ([79:17](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4757s)).
4. **Grow it from its mistakes.** "you observe the mistakes that your factory is making your agents are making and you learn from that", and "the more mistakes you encounter, the better of a factory you can build" ([64:23](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=3863s)).

??? note "中譯"

    她對這個陷阱的比喻，是剛開始打網球就帶著五千美元球拍出現的朋友（[66:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=3988s)）：他們「迷的是裝備」，「迷的是工廠」（[66:45](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4005s)），而「想要工廠的人也是一樣」（[67:03](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4023s)）。聊天室有人給這種人取了名字：buyhards（[68:20](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4100s)）。她的先後順序，是我整理的（第 1 到 3 點出自 74:56 到 79:41；第 4 點出自直播較早的段落）：

    1. **先做產品。**「如果你還在做你的產品，我會說，根本不要去想工廠。工廠是讓你分心的東西。」（[77:35](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4655s)）還有：「把『工廠』這個詞靜音。如果你在做產品，就把那個詞靜音。」（[79:38](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4778s)）
    2. **你就是那座手動的工廠。** 跟使用者要回饋，拿去給 agent，把修正出貨：「某種程度上你可以把自己想成：我就是工廠」（[78:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4713s)），以及「你現在就有一座產品工廠」（[78:57](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4737s)）。這就是把 Paul Graham 的「做無法規模化的事」用在 agent 上（[74:56](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4496s)）。
    3. **速度變成瓶頸時再自動化。** 等到有一點起色、發現自己「被速度卡住」，再開始做自動化（[79:17](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4757s)）。
    4. **從它犯的錯把它養大。**「你觀察你的工廠、你的 agent 犯的錯，從中學習」，而且「你遇到的錯越多，你能蓋出的工廠就越好」（[64:23](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=3863s)）。

## Where the engineer moves
*工程師往哪裡移*

**Source:** stream, 2:54 to 18:50 and 88:20 | posts [2026-12-10](https://x.com/poteto/status/2130810986537885779), [2026-12-13](https://x.com/poteto/status/2131814953074192871)

![poteto-engineer-roles_2026-12-10](/assets/blog/poteto-software-factory/poteto-engineer-roles_2026-12-10.jpg)
*她 [2026-12-10 貼文](https://x.com/poteto/status/2130810986537885779)的圖：由上到下是語言設計者、函式庫維護者、框架作者，下面虛線框的產品工程師和有品味的消費者正在合併（「人人都能做東西，所以這兩者在合併」）；右邊寫著「軟體工程師要往上移，才有更多槓桿和影響力」*

Why this is in a post about factories (my reading): the checks in a high trust loop live in frameworks, libraries and languages, and that is where she says engineers are moving.

She tied the stream back to this picture, which came to her while watching the streamer xQc build a Roblox game with agents ([3:34](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=214s)): he could make a decent game because Roblox's own language, libraries and engine handle the hard parts. So for an engineer, "the amount of impact you can have really moves towards sort of this framework, library, and language layers where essentially you are now building a platform for other people" ([5:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=341s)).

Her team's example is Dune, the Grok Bot framework: it "encodes a lot of our engineering taste" into the framework ([7:46](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=466s)), so a designer or PM "can just go off with high confidence and just build a production quality feature end-to-end" ([8:05](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=485s)).

??? note "中譯"

    為什麼這段放在談工廠的文章裡（我的解讀）：高信任迴圈裡的檢查住在框架、函式庫和語言裡，而她說工程師正往那裡移動。

    她在直播裡把這張圖講了一遍。她是看實況主 xQc 用 agent 做 Roblox 遊戲時想到的（[3:34](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=214s)）：他做得出像樣的遊戲，是因為 Roblox 自己的語言、函式庫和引擎把難的部分處理掉了。所以對工程師來說，「你能產生的影響力，其實是往框架、函式庫、語言這幾層移動，基本上你是在幫別人蓋平台」（[5:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=341s)）。

    她團隊的例子是 Grok Bot 的框架 Dune：它「把我們很多工程品味寫進框架裡」（[7:46](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=466s)），所以設計師或 PM「可以很有信心地自己做出一個可以上線品質的完整功能」（[8:05](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=485s)）。

The same picture explains her new programming language. The post says "the language you choose is a form of agent harness" ([2026-12-10](https://x.com/poteto/status/2130810986537885779)), and on stream: "the language sort of shapes what the agent is able to do" ([88:34](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=5314s)), for example "in Rust, ... the language forces the agent to write memory safe code" ([88:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=5321s)).

Two months earlier she had named a trend "skill compression": what used to be "gatekept and prohibitive to experts becomes accessible to a new audience of creators" ([2026-10-10](https://x.com/poteto/status/2108697834581340358)). On 2026-12-13 she quoted that post with "we are seeing this happen in real time" ([2026-12-13](https://x.com/poteto/status/2131814953074192871)). I read the merging at the bottom of the picture as the same trend (my reading).

What the new builders bring is taste: "taste is becoming more and more of a differentiator", and "I would even want to say like your mastery of vocabulary" ([14:09](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=849s)), built by making mistakes: "if you want to learn anything you should build it a thousand times" ([17:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1053s)).

??? note "中譯"

    同一張圖也說明了她為什麼在做新的程式語言。貼文說「你選的語言就是一種 agent harness」（[2026-12-10](https://x.com/poteto/status/2130810986537885779)），直播上則是：「語言在某種程度上決定了 agent 能做什麼」（[88:34](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=5314s)），例如「在 Rust 裡，語言逼 agent 寫出記憶體安全的程式」（[88:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=5321s)）。

    兩個月前，她給一個趨勢取了名字，叫「技能壓縮」：以前「被專家把關、門檻高到擋人的東西，變成一群新創作者也能用」（[2026-10-10](https://x.com/poteto/status/2108697834581340358)）。2026-12-13 她轉引這篇，說「我們正在即時看到這件事發生」（[2026-12-13](https://x.com/poteto/status/2131814953074192871)）。我把圖底下的合併讀成同一個趨勢（我的解讀）。

    新一批創作者帶來的是品味：「品味越來越成為區別」，而且「我甚至想說，還有你對詞彙的掌握」（[14:09](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=849s)），而品味靠犯錯累積：「想學會任何東西，你就該把它做一千次」（[17:33](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1053s)）。

My reading: a framework or a language is layer 1 of the [seven layers](../poteto-seven-layers/#part-2-the-stack) (codebase shape) pushed as far as it goes. Dune banning `useEffect` ([from her talk](../poteto-seven-layers/#each-layer-with-her-examples)) and Rust forcing memory safety are the same move: make the wrong code impossible to write, for agents and people alike.

??? note "中譯"

    我的解讀：框架或程式語言，就是[七層](../poteto-seven-layers/#part-2-the-stack)裡的第 1 層（codebase 形狀）推到極致。Dune 禁用 `useEffect`（[出自她的演講](../poteto-seven-layers/#each-layer-with-her-examples)）、Rust 強制記憶體安全，是同一招：讓錯的程式根本寫不出來，對 agent 和對人都一樣。

## When a factory is worth building
*什麼時候值得做工廠*

Two conditions come out of the stream (my summary; she gave them at different points):

1. **The loop is good.** The agent one shots the work and can merge its own pull request ([29:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1768s)).
2. **The product needs it.** You get "bug reports from actual users" and you are "inundated with feedback" ([75:30](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4530s)), and velocity is your bottleneck ([79:27](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4767s)). Without that, "what is the factory for?" ([75:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4541s))

Matt Palmer's example of a good first one: feedback comes in by email or webhook, an agent builds the fix and opens a pull request, a "really, really great factory use case" ([76:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4601s)). Whether to buy one: her answer is in [the appendix](#appendix-the-debate-on-x-november-and-december), build it from code you own.

??? note "中譯"

    直播裡可以整理出兩個條件（這是我的整理；她是在不同段落講的）：

    1. **迴圈夠好。** agent 一次就把事情做對，也能自己 merge 它的 PR（[29:28](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=1768s)）。
    2. **產品需要它。** 你開始收到「真實使用者的 bug 回報」，而且「被回饋淹沒」（[75:30](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4530s)），速度變成瓶頸（[79:27](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4767s)）。沒有這些的話，「工廠是要做什麼的？」（[75:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4541s)）

    Matt Palmer 舉的好例子：回饋從 email 或 webhook 進來，agent 做出修正並開 PR，「非常、非常好的工廠用法」（[76:41](https://www.youtube.com/watch?v=7_kbBlaCQ9k&t=4601s)）。要不要用買的：她的答案在[附錄](#appendix-the-debate-on-x-november-and-december)，用你自己擁有的程式碼來做。

## Check your understanding
*檢查你的理解*

1. Your team wants a nightly job that sends every new crash report to an agent. What do you check before you turn it on, and what signal says the loop is ready?
2. Two skills each add a few hundred tokens to every conversation. How do you decide whether to keep them, and when do you have to decide again?
3. A startup with no users asks you to design its software factory. What do you tell them to do first?
4. Why does she call a programming language a form of agent harness, and which of the seven layers does that put it in?

??? note "中譯"

    1. 你的團隊想做一個每晚跑的工作，把每份新的 crash 報告丟給 agent。開之前你要檢查什麼？什麼訊號代表迴圈準備好了？
    2. 兩個 skill 各在每次對話加幾百個 token。你怎麼決定要不要留？什麼時候要重新決定？
    3. 一個還沒有使用者的新創請你設計它的軟體工廠。你會叫他們先做什麼？
    4. 她為什麼說程式語言是一種 agent harness？這讓它落在七層的哪一層？

## Further reading
*延伸閱讀*

[poteto's method: pstack and agent-facing text](../poteto-seven-layers/) covers what goes inside the high trust loop: the seven layers, the loops that move rules up, the task flow, and her technique list for each layer.

??? note "中譯"

    [poteto 方法論：pstack 與給 agent 看的文字](../poteto-seven-layers/) 講高信任迴圈裡面裝什麼：七層、把規則往上搬的迴圈、任務流程，以及她每一層的技巧清單。

## Appendix: the debate on X, November and December
*附錄：11、12 月 X 上的爭論*

This appendix was the section "The software factory debate" in [poteto's method: pstack and agent-facing text](../poteto-seven-layers/) until 2026-12-14, moved here unchanged apart from links and three references that only made sense in that note (the talk, post 24, her stack).

??? note "中譯"

    這個附錄在 2026-12-14 以前是 [poteto 方法論那篇](../poteto-seven-layers/) 的「軟體工廠之爭」一節，整節搬過來，只改了連結，以及三處只在那篇說得通的指涉（演講、第 24 條、她的七層）。

**Source:** [her posts on "software factory", 2026-11-06 to 2026-12-08](https://x.com/poteto) | [her 2026-12-06 post](https://x.com/poteto/status/2129382835240710394)

![eno-reyes-factory-diagram](/assets/blog/poteto-software-factory/eno-reyes-factory-diagram.jpg)
*賣工廠那一方的圖：Eno Reyes（Factory 公司）在 2026-11-07 的[討論串](https://x.com/poteto/status/2118904450106654888)裡貼的流程，訊號 → 分派 → Droid 建置 → 驗證 → 出貨與觀察，上面有人訂規則和自主等級 L1 到 L4*

![poteto-inverse-pyramid](/assets/blog/poteto-software-factory/poteto-inverse-pyramid.png)
*poteto 的倒金字塔：codebase、靜態分析、驗證、文字，最後才是人工 review（同一串討論）*

In November and December 2026 a debate ran on X over "software factories": systems, often sold by vendors, that turn signals into shipped code with agents. Her position, in her words:

1. **The term is empty.** An earlier post: "hot take: you don't need a software factory, and i don't love the term. it's just marketing" and "all you need is good software engineering and investing your tokens in the right places. the more deterministic the better (and token efficient)" ([2026-11-06](https://x.com/poteto/status/2118613050462728659)). A month later it is "a term that has been so semantically diffused to become a meaningless weasel word." ([2026-12-08](https://x.com/poteto/status/2130046873268334977)) Also: "it is the web 2.0 of the agentic era" ([2026-12-07](https://x.com/poteto/status/2129695258489590050)), and "so is vim a software factory?" ([2026-12-08](https://x.com/poteto/status/2130072941622677553))
2. **Talk about techniques instead.** "most of these techniques push agent judgment into determinism, leading to more predictable results, and much more token efficiency as your codebase governs itself. and it doesn't lock you into any vendor's proprietary products, since it's code you own yourself." Her list of those techniques, sorted into the seven layers, is in [the appendix of the pstack note](../poteto-seven-layers/#her-technique-list-layer-by-layer). She closes the post with: *the best "factories" are the ones you build and design yourself with your own code!* ([2026-12-08](https://x.com/poteto/status/2130046873268334977))
3. **Centralized factories carry old habits.** "centralized factories are for teams that want to bring their pre-agent bureaucracy into their agentic era". And "the floor is rising, but so is the ceiling" ([2026-12-07](https://x.com/poteto/status/2129698467220197418)). Her shortest version, 2026-12-06: "centralized software factories are planned economies" and "bet on individual excellence instead" ([2026-12-06](https://x.com/poteto/status/2129382835240710394)).
4. **Culture decides as much as tools.** "for example the idea that every engineer gets a strict $100 a month token budget, not giving them the best tools or severely restricting what those tools can do (IT jail) will only result in a failed AI transformation." And "true AI transformation imo is as much about this culture change as it is with adopting the technology" ([2026-12-08](https://x.com/poteto/status/2130176937515450725)).
5. **Receipts.** "the grok bot team (not just me) merged 11k PRs last month, and we release a new stable version of the client at least once a day." It is "not a dark factory with no humans involved, or a centralized one where the process is very structured." ([2026-11-07](https://x.com/poteto/status/2118904450106654888)) The description of her AIE talk, All Code Is Slop (Except Mine), gives "11,000 pull requests in one month, with a revert rate around 0.5%." ([talk description](https://www.youtube.com/watch?v=O_zcc6Xl12g))
6. **Old tools, new time.** "fundamentally these are tools we’ve had but never had the time to explore and deploy, until now!" ([2026-11-07](https://x.com/poteto/status/2118904450106654888))

??? note "中譯"

    2026 年 11、12 月，X 上在吵「軟體工廠」：用 agent 把各種訊號（工單、警報、使用者回報）自動變成上線程式的系統，常常是廠商在賣。她的立場，用她的話：

    1. **這個詞是空的。** 她較早的一篇：「說個可能不受歡迎的看法：你不需要軟體工廠，我也不喜歡這個詞，它只是行銷」，以及「你需要的只是好的軟體工程，把 token 花在對的地方。越確定性越好（也越省 token）」（[2026-11-06](https://x.com/poteto/status/2118613050462728659)）。一個月後，它是「語意被稀釋到變成毫無意義的空話的詞」（[2026-12-08](https://x.com/poteto/status/2130046873268334977)）。還有：「它是 agent 時代的 web 2.0」（[2026-12-07](https://x.com/poteto/status/2129695258489590050)），以及「那 vim 也算軟體工廠嗎？」（[2026-12-08](https://x.com/poteto/status/2130072941622677553)）
    2. **改談具體技巧。**「這些技巧大多把 agent 的判斷推向確定性，結果更可預測，而且 codebase 自己管自己，token 效率高很多。它也不會把你綁在任何廠商的專有產品上，因為那是你自己擁有的程式碼。」她把這些技巧分到七層的清單，在[pstack 那篇的附錄](../poteto-seven-layers/#her-technique-list-layer-by-layer)。她的結尾：*最好的「工廠」，是你用自己的程式碼親手打造和設計的那一個！*（[2026-12-08](https://x.com/poteto/status/2130046873268334977)）
    3. **集中式工廠帶著舊習慣。**「集中式工廠是給想把 agent 之前的官僚流程帶進 agent 時代的團隊用的」。還有「底線在上升，天花板也在上升」（[2026-12-07](https://x.com/poteto/status/2129698467220197418)）。她最短的版本，2026-12-06：「集中式軟體工廠是計畫經濟」，以及「改押注在個人的卓越上」（[2026-12-06](https://x.com/poteto/status/2129382835240710394)）。
    4. **文化跟工具一樣關鍵。**「例如每個工程師每月嚴格只有 100 美元 token 預算、不給最好的工具，或嚴重限制工具能做的事（IT 監獄），只會讓 AI 轉型失敗。」還有「我認為真正的 AI 轉型，文化改變和採用技術一樣重要」（[2026-12-08](https://x.com/poteto/status/2130176937515450725)）。
    5. **拿出證據。**「Grok Bot 團隊（不只我）上個月合併了 1.1 萬個 PR，客戶端每天至少出一個穩定版。」它「不是沒有人參與的黑暗工廠，也不是流程高度結構化的集中式工廠」（[2026-11-07](https://x.com/poteto/status/2118904450106654888)）。她在 AIE 的演講 All Code Is Slop (Except Mine)，介紹寫著「一個月 11,000 個 PR，revert 率約 0.5%」（[演講介紹](https://www.youtube.com/watch?v=O_zcc6Xl12g)）。
    6. **舊工具，現在終於有時間用。**「這些其實是我們一直都有、但從來沒時間研究和部署的工具，直到現在！」（[2026-11-07](https://x.com/poteto/status/2118904450106654888)）

How the two pictures line up (my reading, not hers): the vendor diagram is a pipeline, the order in which work moves. Her [seven layers](../poteto-seven-layers/#part-2-the-stack) say where the checks inside that pipeline should live, and that most of them should be code you own rather than a product you buy. The "Validate" column in the vendor picture is her layers 2 to 6 ([mapped to the pyramid above](#why-the-bottom-of-the-pyramid-costs-the-most)).

??? note "中譯"

    兩張圖怎麼對起來（我的解讀，不是她的話）：廠商的圖是一條流水線，講工作依什麼順序移動。她的[七層](../poteto-seven-layers/#part-2-the-stack)講的是流水線裡的檢查該放在哪，而且大部分應該是你自己擁有的程式碼，不是買來的產品。廠商圖裡的「Validate」那一欄，就是她的第 2 到 6 層（[和上面金字塔的對應](#why-the-bottom-of-the-pyramid-costs-the-most)）。

In an interview, this debate becomes a question of its own: see [build or buy a software factory](../agent-harness-design-frame/#follow-up-build-or-buy-a-software-factory).

??? note "中譯"

    面試時這場爭論本身就可能是一題：見 [自己做還是買軟體工廠](../agent-harness-design-frame/#follow-up-build-or-buy-a-software-factory)。
