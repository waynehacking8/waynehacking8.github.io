---
description: "How DeepSeek's 3FS serves the KV cache of a long prompt from 300 storage servers: where a block lives, who answers when a server dies, what erasure coding costs, and which workloads do not fit."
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

The beginning of a long prompt usually returns soon. In DeepSeek's measurements, half of all reused blocks came back [within 8 to 66 seconds](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=3), depending on the model and the traffic. A few came back a day later. By then the GPU that computed them is busy with something else. If its KV cache is still stored somewhere, the server can load it and skip most of the work. A cache that every server can read raises the chance of that. It also creates a new risk. Hundreds of machines now depend on the same drives. One busy drive, one dead server or one flooded network card can hold many of them up.

This post follows one cached prompt through 3FS, the distributed file system in which DeepSeek keeps its KV cache. One idea explains most of the design. A shared cache is fast only while no single part is asked for more than its share. 3FS applies this to finding a block, reading it, surviving a failure and receiving the data. It pays with latency, and that price decides which workloads fit.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/deepseek-3fs/fig_system.svg" alt="A request goes from the load balancer to a prefill server, and the finished cache goes on to a decode server, which writes the answer. A store of 300 storage servers stands beside the prefill server. Cached blocks come back from it and new blocks are written to it. A band over the store and these two lines marks 3FS, the part this post covers.">
  <figcaption><strong>Figure 1.</strong> The way of a request through the service. 3FS is the store and the way to and from it.<span class="pb-cap-src">Drawn by Wayne.</span></figcaption>
</figure>

The main source is the [3FS system paper](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf), which DeepSeek published in December 2026 with a new version of the code. Its performance figures are DeepSeek's own, and I found no independent reproduction. I have read the paper and parts of the code, and I have not run a cluster. The occasion for this post was a [walk through the 3FS code](https://gaocegege.com/Blog/genai/deepseek-3fs) on gaocegege's blog. For the reasons to keep KV on SSD at all, see [the post on agents and the KV cache](agentic-kv-cache-on-ssd.md).

## One prompt to follow

The example is a prefix of 100,000 tokens, sent to the model DeepSeek-V4-Flash for the second time. The length is my choice. The block size, the coding and the hardware come from the [paper](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf).

| Quantity | Value | How |
|---|---|---|
| Tokens in one block | 128 | paper |
| Size of one block, all layers | about 440 KiB | paper |
| Blocks in the prefix | 781 | 100,000 / 128, full blocks only |
| Data to load | 336 MiB | 781 × 440 KiB |
| Pieces of one block | 10 of data and 2 spare ones, called parity | paper |
| Size of one piece | 44 KiB | 440 / 10 |
| Storage servers | 300, each with 20 SSDs and two 400 Gbps network cards | paper |
| Time to receive it on one 400 Gbps card | 7.7 ms | 369 MiB at full line rate: the client asks for 11 pieces of each block, and 10 hold the data |

V4 also keeps a second kind of state for its most recent tokens. The example leaves it out. The last line is a lower bound: no storage design can deliver this prefix through that card faster.

## Why the cache left the machine

Each inference server could keep its cache on its own drives. That copy helps only if the next request reaches the same server. The router would then have to choose between the server that holds the cache and the server that is free. The cache would also shrink whenever the fleet does.

DeepSeek argues for one large pool with the last few percent of the hit rate. A cached input token of the newer model V4.1 costs [2% of an uncached one](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=2). Take 100 input tokens. With 95 of them cached, the bill equals 6.9 uncached tokens, and 5 of those come from the misses. With 99 cached, it equals 3.0. That is [about 57% less](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=3) for the same input. The answer is billed as well, so the whole bill falls by less.

Some of those last hits need long storage. For the chatbot, 1% of block reuses come [more than 12 hours](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf#page=3) after the previous use. Keeping blocks for days catches them, but they are only a part of the step from 95% to 99%.

The pool holds about 100 PiB on 300 servers. When a server is full, it evicts the blocks that were used least recently. No timer deletes them. Over the measured week, blocks stayed for [at least 2.7 days](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/README.md) for the API and 7.7 days for the chatbot after their last use.

## The client computes the address

The first part that could be asked for too much is a directory. If every read had to ask one service where the data is, that service would set the speed of the whole pool.

3FS removes the question. A file is cut into chunks. Each chunk belongs to a **chain**, an ordered list of servers that hold its copies or pieces. All chains are computed in advance and stored in a table, and every client keeps a copy of that table. A file carries a random seed. From the seed and the table, a client can [compute the location of every chunk](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf) by itself.

A block of KV cache is also a chunk, but it belongs to no file, so it has no seed. Its key takes that role. The key contains a hash of the prompt from its beginning up to this block, so the same prefix always gives the same key. The client [hashes the key](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/src/client/kvcache/KvCacheChainMapping.h) to a position in the table and reaches the right chain. Each storage server keeps an index of its own blocks. No central service takes part in the read.

In the code, the read of a coded block has two steps. The client first asks that chain for a small record, which says how the block is stored. It then [reads the pieces in parallel](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/src/client/kvcache/KvCacheRead.cc) from their servers. The next two sections follow these steps: the record is kept as whole copies, and the block is kept as pieces.

A computed address can be out of date after a failure. Each chain therefore has a version number, and it rises with every change of its members. A server rejects a request with an old version. The client fetches the new table and tries again.

The price is a fixed layout. A single hot chunk cannot simply move to a quieter server, because no directory would record the move.

## The copies share the reads

The record from the last section is small, and so is the space that copies of it take. Ordinary files use copies too, for small writes that change only part of a chunk. In a plain replication chain, a write enters at the first server and the last one answers every read. That makes consistency simple, but the other copies answer no reads.

3FS uses a variant called [CRAQ](https://www.usenix.org/legacy/event/usenix09/tech/full_papers/terrace/terrace.pdf), chain replication with apportioned queries. Any copy may answer. With two copies, twice the bandwidth is available for the same chunk.

The difficult case is a read that meets an unfinished write. A write passes down the chain, and every server keeps the new version beside the old one until the last server has it. A server that holds both does not know which one counts. In the original design it asks the last server. The 3FS paper says that it [asks the client to retry](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf) after a short wait instead. The last server is spared the questions, and the reader waits longer.

A cached block is written once and then only read, so it seldom meets this case. Files that are overwritten during reads meet it often.

## The survivors share a failure

DeepSeek loses an SSD [every two weeks to a month](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf). While a server is down, its reads must go somewhere else, and the layout of the chains decides where.

Take three copies of every chunk. The simple layout puts servers into fixed groups of three. If one server fails, only its two partners hold the same data. Each of them now carries 1.5 times its normal load, while the others notice nothing. A pool is as slow as its busiest server, so one failure costs a third of the speed for that data.

The paper shows a better table for seven servers. Every server appears in three chains, and every pair of servers meets in exactly one chain:

`ABC  EAD  FGA  BDF  GEB  DCG  CFE`

If A fails, three chains are affected, and they contain each of the six other servers once. Every survivor takes one sixth of A's reads and rises to 1.17 times its normal load. (The load figures are my arithmetic. They assume that the copies share reads evenly.)

<!-- scene: spread -->

Mathematicians call such a table a balanced incomplete block design. It works for the pieces of erasure coding as well as for copies.

The even spread has a cost that the 3FS paper does not discuss. When many servers fail at the same moment, more combinations of them hold all copies of some chunk. The authors of [Copysets](https://www.usenix.org/system/files/conference/atc13/atc13-cidon.pdf) therefore recommend few distinct groups. Few partners make such a loss rarer, and many partners make a single failure cheaper. For a cache that can be recomputed, the second is the natural choice.

## Parity pays for the hit rate

A lost block costs only computation. It would seem natural to store the cache once, without any protection. The length of a prompt argues against that.

Suppose each of the 781 blocks were stored once, on a server chosen at random. The chance that at least one block sits on a given server is about 93%. A single server that goes down would then cut into almost every prefix of this length. A prefix is usable only up to its first missing block, so the hit rate would fall far more than 1/300.

That is my arithmetic. The paper gives [the same reason](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf) without a number.

Two whole copies solve this, and they halve the space. **Erasure coding** needs less. A block is cut into 10 pieces of data, and 2 pieces of parity are computed from them. The 12 pieces go to 12 servers. Any 10 of them are enough to rebuild the block, so two servers may fail.

| Protection | Servers that may fail | Space for data in the pool |
|---|---|---|
| 10 data + 2 parity | 2 | 136 PiB |
| 4 data + 2 parity | 2 | 109 PiB |
| 2 copies | 1 | 82 PiB |
| 3 copies | 2 | 55 PiB |

The last column is my arithmetic from the raw size of the 300 servers, 164 PiB. DeepSeek reports about 100 PiB of cache. If that number leaves the parity out, two copies would not have fitted.

The slowest of 10 servers would now decide how long a block takes. In DeepSeek's deployment, the client therefore asks for one piece more than it needs. DeepInfer is DeepSeek's inference engine. According to its [notes on deployment](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0/doc/inference_deployment_qa.md), a read goes to 11 servers and any 10 answers are enough. One slow server no longer matters.

If more of them fail to answer, the client asks the rest. In the released code the extra read is an option, and its default is off.

For the example prefix this means 781 × 11 = 8,591 small reads, besides the 781 records. That is about 29 for each server and between one and two for each SSD. No drive has much to do for this prefix. The next limit is the network card that receives it.

Small pieces are the price. An SSD spends almost as much effort on a tiny read as on a larger one. DeepSeek therefore wants pieces of [at least 32 KiB](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf). The blocks of V4.1-Flash are only 112 KiB, and ten pieces would be 11 KiB each. That model uses 4 + 2 instead, which takes 25% more space than 10 + 2. Even then a piece is 28 KiB, a little under the stated minimum.

Repair is lazy. After a failure, the pool does not rush to rebuild every missing piece. A client that finds a piece missing computes the block from the others, and it sometimes writes the piece back. Popular blocks heal because they are read. Unpopular ones can stay incomplete until they are evicted.

## The receiver sets the pace

At this point 300 servers can all answer at the same moment, and all of them send to one network card. Each sender sees a free line. The receiver sees a flood, its switch port drops or stalls traffic, and everyone slows down. Network engineers call this incast.

No sender can see the problem, so 3FS lets the receiver decide. Before a storage server sends data, it [asks the client for permission](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf). According to the paper, the client lets 32 transfers run at a time.

This adds a round trip to each transfer. It also changes how a client should ask. Many reads for the same server can share one request, and that request takes one of the 32 places. If each read is its own request, each takes a place, and less data is on its way at any moment.

## The price is latency

The paper lists what 3FS [does not optimize](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf): the latency of a single read or write, and the speed of metadata updates. Every section above added a little latency. Clients collect requests into batches. A reader may have to retry. A coded block needs a look at its record before the data. A transfer waits for permission.

On a client with a 200 Gbps card, the paper reports these medians over one day:

| Measure | Value |
|---|---|
| Read of 4 KiB | about 350 µs |
| Read of 2 MiB | about 1 ms |
| Throughput of one client | about 23 GiB/s |

The large read moves 512 times as much data in about 3 times the time.

The way into the system matters as well. Ordinary programs reach 3FS through FUSE, the Linux interface for file systems that run outside the kernel. It stops at [about 400,000 operations per second](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf). With 4 KiB reads that is about 1.6 GB/s, a small part of what the card can carry. 3FS therefore offers a second path for data, in which the program and the client share memory and FUSE only opens the files. The KV cache client is a library and also avoids FUSE.

Changes to files are the slowest part, because each one is a transaction in a database, FoundationDB. The paper measured 970,000 opens for reading per second, but only 69,000 new files and 46,500 deletions per second.

## One day in production

The dedicated pool served all of DeepSeek's production models on the day shown in Figure 2. It delivered [6.3 TiB/s on average and 10.8 TiB/s at the peak](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/README.md). Writes averaged 530 GiB/s, so the pool read about 12 times as much as it wrote.

<figure class="pb-article-hero pb-article-contain">
  <img src="/assets/blog/deepseek-3fs/kvcache-day.png" alt="Two charts over one day of DeepSeek's KV cache pool: read and write bandwidth in TiB per second above, and the median and 99th percentile latency of reads and writes below" width="1050" height="810" loading="lazy" decoding="async">
  <figcaption><strong>Figure 2.</strong> One day of the KV cache pool. Above, reads far exceed writes. Below, the gap between the median (P50) and the slowest 1% (P99) of reads stays wide all day.<span class="pb-cap-src">Source: <a href="https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/images/kvcache_bw_latency.png">DeepSeek-AI, 3FS</a>, MIT licence.</span></figcaption>
</figure>

The median time to load the whole cache of one request was 14.7 ms. The example prefix needs at least 7.7 ms, so the two are of the same order. More cannot be said, because the requests of that day had many different lengths. In the figure, the slowest 1% take at least 65 to 125 ms, depending on the hour. That range is my reading of the chart. The text gives no number.

Per server, the average is 21.5 GiB/s and the peak 36.9 GiB/s. Two 400 Gbps cards carry about 93 GiB/s. These are averages over all servers, and the busiest one may have carried more.

## Open points

1. **Piece size.** The paper says that both layouts give pieces above 32 KiB, and 112 KiB in 4 pieces gives 28 KiB. A [video about the paper](https://youtu.be/z96B6WoEELo?t=914) notices the same gap. I found no explanation.
2. **Copies that disagree.** An [open report](https://github.com/deepseek-ai/3FS/issues/532) describes a chain whose copies keep different versions after a server is killed during a write. Reads then return old or new data. The reporter saw no loss of acknowledged data. The test used overwritten files on four servers inside one virtual machine, and no maintainer had answered by December 25.
3. **Comparison.** I found no neutral benchmark against other systems on equal hardware.

## Where 3FS fits

| Question about your workload | 3FS fits | Look elsewhere |
|---|---|---|
| How large is one read | Hundreds of KiB, or many reads in a batch | A few KiB, one after another |
| How often does data change | Written once, read many times | Overwritten in small parts |
| How many machines share it | Many, and they come and go | A few, with room on their own drives |
| How many files | Few and large | Many small ones, created and deleted |
| What is the network | RDMA: the network card writes into remote memory without the CPU | Ordinary Ethernet without RDMA |

DeepSeek draws the same line in its own systems. The authors of its [sandbox platform](https://arxiv.org/html/2609.22978) write that 3FS "sustains high throughput for large sequential reads and writes but performs poorly on small random I/O". They read shared images from 3FS and keep the writable part on local disks.

The same test works on any shared cache. Find each part that every request passes through, and ask who carries its load when it is busy and when it is gone. In my view, the capacity of the drives is the easier half of the design.

## Exercises

1. Six servers, three copies, two fixed groups: ABC and DEF. Server A fails. How much load does each survivor carry, and how does that compare with an even spread over all five?
2. A chain has servers A, B and C. Version 3 is valid everywhere. Version 4 has reached all three, C has declared it valid, and the news has not yet reached A and B. What does a reader get from each server under the original CRAQ, and what under the rule in the 3FS paper?
3. Repeat the running example for V4.1-Flash, with 112 KiB per block of 128 tokens and 4 + 2 pieces. The client again asks for one piece more than it needs. How much data is it, how many reads does the client send, and what is the shortest time on a 400 Gbps card?
4. A team wants to run `npm install`, which writes many small files, for thousands of sandboxes directly on 3FS. Name two limits that they will meet.

??? note "Answers"

    1. B and C carry 1.5 times their normal load, and D, E and F stay at 1. An even spread would give 1.2 to each of the five.
    2. Under the original CRAQ, A and B ask C and return version 4, and C returns version 4. Under the rule in the paper, A and B ask the reader to retry, and C returns version 4.
    3. The blocks hold 781 × 112 KiB, about 85 MiB. The client asks for 5 pieces of each block, which makes 3,905 reads and about 107 MiB on the wire. The shortest time is about 2.2 ms.
    4. The rate of file creation, because each new file is a transaction, and the latency of small reads and writes that cannot be batched.

## Citation

> Chiu, Wayne. (Dec 2026). How DeepSeek 3FS Serves a Cached Prompt. wayne.is-a.dev. https://wayne.is-a.dev/blog/deepseek-3fs/

## References

1. DeepSeek-AI. [Fire-Flyer File System](https://github.com/deepseek-ai/3FS/blob/721c286b1c0ae99b7d2540bf40e2f954514ea707/docs/3fs_paper.pdf), system paper in the 3FS repository, December 2026.
2. DeepSeek-AI. [3FS](https://github.com/deepseek-ai/3FS), source code and README, branch `vnext`.
3. DeepSeek-AI. [Notes on deploying DeepInfer](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0/doc/inference_deployment_qa.md), December 2026.
4. Jeff Terrace and Michael J. Freedman. [Object Storage on CRAQ](https://www.usenix.org/legacy/event/usenix09/tech/full_papers/terrace/terrace.pdf). USENIX ATC 2009.
5. Asaf Cidon et al. [Copysets: Reducing the Frequency of Data Loss in Cloud Storage](https://www.usenix.org/system/files/conference/atc13/atc13-cidon.pdf). USENIX ATC 2013.
6. DeepSeek-AI. [DSec](https://arxiv.org/abs/2609.22978), the sandbox platform. arXiv, 2026.
7. gaocegege. [How DeepSeek 3FS is designed and implemented](https://gaocegege.com/Blog/genai/deepseek-3fs), in Chinese, December 22, 2026.
8. Best Partners TV. [DeepSeek's open storage system 3FS](https://youtu.be/z96B6WoEELo), video in Chinese, December 24, 2026.
