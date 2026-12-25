---
description: "DeepSeek keeps about 100 PiB of KV cache in 3FS. The whole path of a request, the other ways to store a KV cache, how 3FS finds, protects and returns a block, and why today's engine connectors use another path."
date: "2026-12-25"
language: "en"
image: "https://wayne.is-a.dev/assets/blog/deepseek-3fs/cover-3fs.png"
hero: fragments
tags:
  - Serving
  - Distributed
  - KV Cache
---

# How DeepSeek 3FS Serves a Cached Prompt

A chatbot or an agent sends its whole history again with every turn. The model has already read most of it. While reading, it computed a set of numbers for every token (a word or a piece of one), and the answer is built from them. This is the **KV cache**. It is large, and slow to compute. A service that kept them can load them and compute only the new part. A service that threw them away pays for the whole history again.

DeepSeek keeps them for days, for all its users, on 300 storage servers that run its own file system, 3FS. This post starts with the whole service and the other ways to build such a store. It then follows one prompt through 3FS. The end matters if you want to use 3FS yourself, because the open programs that run language models, such as vLLM, do not yet use it the way DeepSeek does.

The main source is the [3FS paper](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=1) of December 2026, with the code released beside it. The performance figures are DeepSeek's own, and I found no independent reproduction. I read the paper and parts of the code, and I have not run a cluster.

## The whole path

DeepSeek splits the work of a request over [separate groups of machines](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L43). Some read the prompt (prefill), some write the answer (decode), and some only store. A request passes through them in this order:

1. An **entry server** cuts the prompt into blocks of 128 tokens. It [looks up which of them are stored](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L191), from the first block on. This run of stored blocks is the cached **prefix** of the prompt.
2. A **load balancer** gives the request to a prefill server that has time for it. It does not look for the server that saw the conversation before, because [any server can load any prefix](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L139).
3. The **prefill server** loads the cached blocks from the **store**, 3FS, over the network.
4. It computes the rest of the prompt and writes the new blocks to the store.
5. A **decode server** takes over the finished cache and writes the answer. Its new blocks [go to the store as well](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L195), for the next turn.

<!-- scene: request -->

3FS is the store and the way to and from it. It does not decide which request runs where. Other parts of DeepSeek's system do that, and they are [not fully open](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L21).

One consequence shapes everything below. The servers with GPUs keep no lasting copy of these blocks, so they can be added, removed or restarted without losing any. In return, every long prompt depends on the store and on the network in between.

## Where else a KV cache can live

GPU memory is the fastest place and fills first. Every larger design adds a place behind it. They differ mainly in whose machines hold the blocks.

| Approach | Where the blocks are | Example |
|---|---|---|
| Use what the GPU servers already have | Their spare memory and SSDs, joined into one pool | [Mooncake](https://arxiv.org/abs/2407.00079), built for Kimi |
| Use fast drives in the GPU servers | SSDs inside each GPU server, with memory only as a buffer | [UMBP](https://vllm.ai/blog/2026-11-23-skip-the-dram-tier), from AMD's MoRI library, tested with vLLM |
| Buy a tier made for it | Extra boxes of flash that several GPU servers share, run by special network processors | [NVIDIA CMX](https://developer.nvidia.com/blog/introducing-nvidia-bluefield-4-powered-inference-context-memory-storage-platform-for-the-next-frontier-of-ai/) |
| Run separate storage servers | A cluster of its own, reached over the network | 3FS |

[LMCache](https://github.com/LMCache/LMCache) sits across this table. It is a layer between an engine and a store, and it can use several kinds of store.

The first two approaches need no new machines. Their capacity belongs to the GPU servers, so it changes with them. A separate cluster costs extra servers and a network. In return, its capacity stays the same when the GPU fleet grows or shrinks. DeepSeek [names that as a reason](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=3), beside the low price of SSD space.

3FS also differs in its origin. It is a general file system, and DeepSeek uses it for [training data, checkpoints and the KV cache](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=2). All three move large amounts of data and can wait a few milliseconds. The design therefore gives up low latency for bandwidth, and says so in its [list of non-goals](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=3).

## Why keep it for days

Most of the cache is needed again soon. DeepSeek measured the [time between two uses of a block](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=3), for blocks that were used again. DeepSeek serves several models, named V4 and V4.1, and Flash is the smaller size:

| Traffic | Half return within | 99% return within | 99.9% return within |
|---|---|---|---|
| V4-Flash, API | 8 seconds | 26 minutes | 14 hours |
| V4-Flash, chat | 66 seconds | 22 hours | 55 hours |

An hour of storage would catch nearly all API reuse. The chat traffic is different. People come back the next day, and one reuse in a hundred happens after 22 hours or more.

That is a small share, but a miss is expensive. For the newer V4.1, an input token found in the store (a hit) costs [2% of one that has to be computed (a miss)](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=2). Take 100 input tokens. With 95 of them cached, the bill equals 6.9 uncached tokens, and 5 of those come from the misses. With 99 cached, it equals 3.0. That is the [57% saving](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=2) in the paper. When hits are this cheap, the misses are most of the bill.

Longer storage buys only a part of the step from 95% to 99%. By DeepSeek's estimate, going from 7 days to 3 for chat blocks [loses 0.5 to 1 point](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L187) of hit rate, so the four extra days are worth no more than that. Whether days pay for you depends on your own users, and a trace of your own traffic will show it.

The paper sets no time limit for a block. When a server is full, the blocks that were unused for the longest time go first. Over one week, no block was dropped before it had been [idle for 2.7 days (API) or 7.7 days (chat)](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=11).

## One prompt, in numbers

The rest of the post follows a prefix of 100,000 tokens that V4-Flash has seen before. That is long but ordinary. One V4-Flash API request in ten reuses [165,000 tokens or more](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=2).

| Quantity | Value | Source |
|---|---|---|
| Blocks of 128 tokens | 781 | 100,000 / 128, full blocks only |
| Size of one block | about 440 KiB | [paper](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=10) |
| Data to load | 336 MiB | 781 × 440 KiB |
| Pieces of one block (explained below) | 10 of data, 2 spare | [paper](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=10) |
| Storage servers | 300, with 20 SSDs each | [paper](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=10) |

V4 also stores [one more block of about 5.6 MiB](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=10) for the latest tokens. It is loaded once for a prompt and adds less than 2%, so I leave it out.

## Finding a block without asking anyone

If every read first had to ask a central directory, that directory would limit the whole store. 3FS has none for the KV cache. The program on the GPU server that reads and writes the cache, the **client**, computes the address.

Each block has a key that contains a hash of the prompt from its beginning up to that block. The same beginning always gives the same key. Every client also holds a table of server groups. A group is called a **chain**. What is stored on a chain as a whole is copied to each of its servers. The client [hashes the key to one chain in the table](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/src/client/kvcache/KvCacheChainMapping.h) and so knows which servers to ask. Each server keeps [an index of its own blocks](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=10).

A read then takes two steps. The client first asks that chain for a small record that says how the block is stored. A small block lies there as a whole. A large block is cut into pieces, and each piece lies on another chain, which the next section explains. The client works out which chains those are and [reads the pieces in parallel](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/src/client/kvcache/KvCacheRead.cc#L766).

The cost is a fixed layout. A busy block cannot move to a quieter server, because nothing would record the move. When servers fail, the table changes and gets a new version. A server refuses requests that carry an old version, and the client fetches the new table.

## Losing a server without losing the prefix

A lost block costs only computation, so storing it once looks sensible. But a prompt is long, and one gap spoils everything after it. A prefix is usable only up to its first missing block, because each block depends on all blocks before it.

Suppose each of the 781 blocks sat whole on one random server, and one of the 300 servers went down. On average, only the first 277 blocks would still be usable. A loss of 0.3% of the data would cost this prompt about 65% of its cache. This is my arithmetic. The paper gives [the same reason](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=10) without a number.

**Erasure coding** prevents this for less space than a second copy. A block is cut into 10 pieces, and 2 spare pieces are computed from them. The 12 pieces go to 12 servers, and any 10 rebuild the block. Two servers may fail.

The spare pieces also help on a normal day. DeepSeek [asks 11 servers and uses the first 10 answers](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L113), so one slow server does not hold up the block. In the released client this extra read [is off by default](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/src/client/kvcache/KvCacheClient.h#L1167).

### Small blocks waste the saving

A newer model, V4.1-Flash, compresses its cache to about 112 KiB for a block. The storage engine never uses [less than 32 KiB](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/src/storage/chunk_engine/src/types/constants.rs) for one piece of cache. Below that size, cutting a block into more pieces costs space:

| 112 KiB block | Size of one piece | Space it takes | All pieces | Against the block |
|---|---|---|---|---|
| 4 pieces + 2 spare | 28 KiB | 32 KiB | 192 KiB | 1.7 times |
| 10 pieces + 2 spare | 11 KiB | 32 KiB | 384 KiB | 3.4 times |

A maintainer [confirmed the rounding](https://github.com/deepseek-ai/3FS/issues/507#issuecomment-7898857581) for the first row. The second row is my arithmetic with the same floor. The paper wastes much less, because it uses [4 + 2 for V4.1-Flash](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=10). DeepSeek's deployment notes for the same model [say 10 + 2](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L111). I could not resolve the conflict. For your own model, work out the size of a piece before you choose.

### Who does the work of the dead server

When a server is down, others must answer for it. The table of chains decides how many. The idea is easiest to see in a simpler case, where 3FS keeps three full copies of each block and no spare pieces.

If servers stand in fixed groups of three, a dead server leaves its whole load to two partners. Each then carries 1.5 times its normal load. The paper shows a better table for seven servers, in which every pair of servers meets exactly once. Each letter is a server, and each group of three holds the same blocks:

`ABC  EAD  FGA  BDF  GEB  DCG  CFE`

If A fails, the six others each take one sixth of its reads and rise to 1.17 times their normal load. (The loads are my arithmetic, for copies that share reads evenly.)

<!-- scene: spread -->

Mathematicians call this a balanced incomplete block design (their blocks are the groups). 3FS uses it for pieces as well as for copies. The price is that when several servers fail at once, more combinations of them can destroy data. The authors of [Copysets](https://www.usenix.org/system/files/conference/atc13/atc13-cidon.pdf) prefer few partners for that reason. A cache can be recomputed, so the even spread is the better trade here.

Repair is slow on purpose. Servers [do not rebuild lost cache pieces](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=11) by themselves. A client that meets a gap rebuilds the block and sometimes writes the piece back. Popular blocks heal because they are read, and the others stay incomplete until they are dropped.

## Bringing it back through one card

Now hundreds of servers can answer at once, and all of them send to the one network card of the prefill server that asked. Together they can overflow the switch port in front of it. Network engineers call this **incast**. No sender can see it coming, so in 3FS the receiver decides. A storage server [asks the client before it sends](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=12), and the client allows 32 transfers at a time. In the released code this control [is off by default](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/src/common/net/Client.h#L40). DeepSeek's [example for a KV cache](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/deploy/demo/kvcache/kvcache.toml#L6) turns it on with the limit of 32, so check your own configuration.

The permission costs one more round trip for each transfer. Reading the record before the pieces costs another round trip, and requests also wait to be sent in batches.

How much of the load time is just sending data? On a 400 Gbps card, sending the data of the example takes 7.7 ms, with 11 pieces for each block. The median request is shorter than this example, so it needs less time. From the paper's [context lengths](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=2) and block sizes I get 0.7 to 6 ms for it, depending on the model and the traffic.

The measured median for loading a request's cache is [14.7 ms](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=11). The time beyond sending goes to reading from the SSDs, waiting, and sharing the card with other loads. The paper does not split it. DeepSeek described that card as a bottleneck in [earlier work](https://arxiv.org/abs/2602.21548).

For this use it hardly matters. The alternative is to compute tens of thousands of tokens again, which takes far longer than 15 ms. For a program that reads 4 KiB at a time, one read after another, it would matter a great deal.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/deepseek-3fs/kvcache-day.png" alt="Two charts over one day of DeepSeek's KV cache pool: read and write bandwidth in TiB per second above, and the median and 99th percentile latency of reads and writes below" width="1050" height="810" loading="lazy" decoding="async">
  <figcaption><strong>Figure 1.</strong> One day of the KV cache store. Above, reads far exceed writes. Below, the slowest 1% of reads (P99) take several times as long as the median (P50) all day.<span class="pb-cap-src">Source: <a href="https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/images/kvcache_bw_latency.png">DeepSeek-AI, 3FS</a>, MIT licence.</span></figcaption>
</figure>

The day in Figure 1 averaged [6.3 TiB/s of reads and 530 GiB/s of writes](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=11). The store holds about 100 PiB, and filling that at this write rate takes 2.3 days. This is a quick estimate of how long a full store keeps new data. It lands near the 2.7 days seen for the API. Chat blocks lived three times as long, so the estimate misses something there. The paper does not explain the difference.

You can use the same division for your own store. Capacity divided by daily writes gives the days of cache you can expect.

## The path you would run

The design above addresses blocks by key. The release contains [a client library for it](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/src/client/kvcache/lib/KvCacheLib.h#L21). On December 25 I found no code in vLLM, SGLang or LMCache that calls this library. All three have a 3FS connector, and all three use the older way in: 3FS as a file system.

| Connector | How it stores blocks | Open problem |
|---|---|---|
| vLLM | Its blocks (it calls them pages) in a large file, listed by a separate Python server | [Pages are never freed](https://github.com/vllm-project/vllm/issues/62389), so saving stops once the space is used up |
| SGLang | Pages in one file for each process, listed in memory or by a separate server | [A read can return the page of another key](https://github.com/sgl-project/sglang/issues/60935) |
| LMCache | [One file for each entry](https://github.com/LMCache/LMCache/blob/04f6f001c16428108db2de019562a505cfa61904/csrc/storage_backends/hf3fs/connector.cpp#L565) | I found none, but its [automatic tests](https://github.com/LMCache/LMCache/pull/6231) use only a stand-in for 3FS |

Both faults sit in the connectors. All three connectors also lay the data out in another way than DeepSeek's client does. A list of pages on one server is a central directory again, which DeepSeek's design had removed. One file for each entry means that every write also changes the file system's own records, and fast changes there are [a non-goal of 3FS](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=3).

So I would not expect DeepSeek's figures from an engine with today's connector. A test of that setup measures the connector as much as the store. The closest thing to a bridge is an [open pull request in Mooncake](https://github.com/kvcache-ai/Mooncake/pull/6740) that adds the key client.

Three checks before you trust such a store:

1. **The path.** A mount point in the configuration means files. The key client appears in the code as `KvCacheLib`.
2. **Making room.** Fill it past its capacity and see whether new blocks are still saved. In the released 3FS, removing old blocks [is switched off by default](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/src/gc_worker/service/GcWorkerConfig.h#L248), so you have to turn it on.
3. **A missing block.** Delete a stored block and confirm that the engine computes it again.

## When a store of your own fits

| Your situation | What I would try first |
|---|---|
| A few GPU servers | Their own SSDs, or a pool made of the servers you have |
| Many GPU servers whose number changes, long chats, a network with RDMA, which lets one machine write into another's memory directly | A separate store like 3FS |
| A shared disk for many small files | Something else. Creating files is slow in 3FS: [69,000 per second](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=9) for the whole cluster in DeepSeek's test, against 970,000 opens for reading |

In my view the storage servers are the easier half of this, and that is the half DeepSeek published. The software that decides what to load and where to run is the other half, and there every team still has to choose or write its own.

## Exercises

1. Six servers hold three copies of everything in two fixed groups, ABC and DEF. Server A fails. How much load does each survivor carry, and how much would it carry with an even spread?
2. Repeat the example for V4.1-Flash: 112 KiB for each block, 4 + 2 pieces, one piece more than needed. How much data arrives, in how many reads, and how long does a 400 Gbps card need?
3. A store has 2 PiB of space for data. The service writes 10 GiB/s. How many days of cache can you expect?
4. A team wants to run `npm install` for thousands of sandboxes directly on 3FS. Which two limits will they meet?

??? note "Answers"

    1. B and C carry 1.5 times their normal load, and the others stay at 1. An even spread gives 1.2 to each of the five.
    2. The client asks for 5 pieces of 28 KiB for each of 781 blocks. That is 3,905 reads and about 107 MiB, which needs about 2.2 ms.
    3. About 2.4 days: 2 PiB is 2,097,152 GiB, and a day of writes is 864,000 GiB.
    4. The rate at which files can be created, and the latency of small reads and writes that cannot be batched.

## Citation

> Chiu, Wayne. (Dec 2026). How DeepSeek 3FS Serves a Cached Prompt. wayne.is-a.dev. https://wayne.is-a.dev/blog/deepseek-3fs/

## References

1. DeepSeek-AI. [Fire-Flyer File System](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf), system paper in the 3FS repository, December 2026.
2. DeepSeek-AI. [3FS](https://github.com/deepseek-ai/3FS), source code and README, branch `vnext`.
3. DeepSeek-AI. [DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1), December 2026.
4. Ruoyu Qin et al. [Mooncake](https://arxiv.org/abs/2407.00079), 2024.
5. AMD and Embedded LLM. [Skip the DRAM Tier](https://vllm.ai/blog/2026-11-23-skip-the-dram-tier). vLLM blog, November 2026.
6. NVIDIA. [CMX Context Memory Storage Platform](https://developer.nvidia.com/blog/introducing-nvidia-bluefield-4-powered-inference-context-memory-storage-platform-for-the-next-frontier-of-ai/), March 2026.
7. Asaf Cidon et al. [Copysets](https://www.usenix.org/system/files/conference/atc13/atc13-cidon.pdf). USENIX ATC 2013.
8. gaocegege. [How DeepSeek 3FS is designed and implemented](https://gaocegege.com/Blog/genai/deepseek-3fs), in Chinese, December 22, 2026. This walk through the code was the occasion for this post.
9. Best Partners TV. [DeepSeek's open storage system 3FS](https://youtu.be/z96B6WoEELo), video in Chinese, December 24, 2026.
