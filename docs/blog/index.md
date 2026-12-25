---
peak: northeast
peak_from: northeast
---

# Blog

Most posts follow one request on its way down. An engineer gives an agent a task, the agent calls a model, and servers run that model on GPUs.

1. **The engineer.** [Running many agents](one-engineer-many-agents.md), [an agent that manages them](manager-agent-attention.md), [software factories](poteto-software-factory.md), [the engineer at the customer](forward-deployed-engineering.md).
2. **The harness**, the program around the model. [Three agent runtimes](agent-harness-boundaries.md), [seven layers of rules](poteto-seven-layers.md), [a frame for design questions](agent-harness-design-frame.md).
3. **Serving**, which answers the model calls. Cache: [agents and SSDs](agentic-kv-cache-on-ssd.md), [3FS](deepseek-3fs.md), [MFlashKV](mflashkv-ssd-sparse-kv.md). Engines: [which ones people talk about](inference-engines-talked-about.md), [what they teach](inference-engine-lessons.md), [TensorRT-LLM and vLLM](notes-trtllm-triton-serving.md). Images: [TEPD](tepd-disaggregation.md).
4. **The model.** [Kimi K3](kimi-k3-architecture.md), [Inkling](inkling-975b-architecture.md).
5. **The GPU.** [CUDA](pp-intro.md), [a slow kernel made fast](learn-cuda-matmul.md), [matrix multiplication](notes-cuda-tensor-core-gemm.md), [NVLink](nccl-nvlink-bandwidth.md), [a kernel bug in vLLM](vllm-b12x-fc2-input-scale.md).

Beside this path: [grounded answers](rag-groundedness-guardrail.md), [federated learning](notes-federated-learning-dp.md), [meta-RL](meta-rl.md), [penetration tests](pentest-intro.md).

<div class="pb-filters" aria-label="Filter blog posts by tag">
<button type="button" data-tag="Architecture">Architecture</button>
<button type="button" data-tag="Agents">Agents</button>
<button type="button" data-tag="Serving">Serving</button>
<button type="button" data-tag="CUDA">CUDA</button>
<button type="button" data-tag="Distributed">Distributed</button>
<button type="button" data-tag="RAG">RAG</button>
<button type="button" data-tag="Privacy">Privacy</button>
<button type="button" data-tag="ML">ML</button>
<button type="button" data-tag="Security">Security</button>
</div>

<div class="pb-posts">
<a class="pb-post-card" href="manager-agent-attention/" data-tags="Agents,Architecture">
<span class="pb-post-image"><img src="/assets/blog/manager-agent-attention/cover-minimax.jpg" alt="MiniMax's picture of Bunny: many lines of work run into one manager, and a single line leads on to the person" width="1800" height="713" loading="eager" decoding="async"><span class="pb-image-credit">MiniMax</span></span>
<span class="pb-post-body">
<span class="pb-post-title">What a Manager Agent Saves, and Who Checks the Work</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-green">Agents</span><span class="pb-tag pb-tag-purple">Architecture</span></span>
<span class="pb-post-excerpt">One agent that runs the others spares a person reading and switching. It also takes over the first check, and how often it misses a fault is not published.</span>
<span class="pb-post-date">2026-12-26</span>
</span>
</a>
<a class="pb-post-card" href="learn-cuda-matmul/" data-tags="CUDA">
<span class="pb-post-image pb-image-contain"><img src="/assets/blog/learn-cuda-matmul/cover-pipeline.png" alt="NVIDIA's figure of a pipelined kernel: loads into shared memory, loads into registers and the math all overlap in time" width="1800" height="626" loading="eager" decoding="async"><span class="pb-image-credit">NVIDIA</span></span>
<span class="pb-post-body">
<span class="pb-post-title">Learn CUDA: Why a Correct Kernel Runs at 8% of the Library</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-green">CUDA</span></span>
<span class="pb-post-excerpt">A direct matrix multiplication gives the right answer and mostly waits for memory. Four pictures to try show each kind of waiting, and what removes it.</span>
<span class="pb-post-date">2026-12-25</span>
</span>
</a>
<a class="pb-post-card" href="tepd-disaggregation/" data-tags="Serving,Architecture,Multimodal">
<span class="pb-post-image"><img src="/assets/blog/tepd-disaggregation/cover-cloudflare.png" alt="Cloudflare's diagram of TEPD: the load balancer asks the tokenizer and the cache index, then sends work to the vision encoder, prefill and decode" width="2160" height="1215" loading="eager" decoding="async"><span class="pb-image-credit">Cloudflare</span></span>
<span class="pb-post-body">
<span class="pb-post-title">TEPD: When to Split a Multimodal Request</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-blue">Serving</span><span class="pb-tag pb-tag-purple">Architecture</span><span class="pb-tag pb-tag-blue">Multimodal</span></span>
<span class="pb-post-excerpt">Reading the prompt before any GPU works tells the server which images it can skip. What is left decides whether encoders deserve GPUs of their own.</span>
<span class="pb-post-date">2026-12-25</span>
</span>
</a>
<a class="pb-post-card" href="deepseek-3fs/" data-tags="Serving,Distributed">
<span class="pb-post-image"><img src="/assets/blog/deepseek-3fs/cover-3fs.png" style="object-position: 50% 77%" alt="The architecture figure of DeepSeek's 3FS: clients, metadata service, storage servers and the chain table" width="2100" height="1686" loading="eager" decoding="async"><span class="pb-image-credit">DeepSeek-AI</span></span>
<span class="pb-post-body">
<span class="pb-post-title">How DeepSeek 3FS Serves a Cached Prompt</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-blue">Serving</span><span class="pb-tag pb-tag-red">Distributed</span></span>
<span class="pb-post-excerpt">DeepSeek keeps the KV cache of all its users for days on 300 storage servers. The whole path of a request, the other ways to build such a store, and one long prompt followed through 3FS.</span>
<span class="pb-post-date">2026-12-25</span>
</span>
</a>
<a class="pb-post-card" href="one-engineer-many-agents/" data-tags="Agents,Architecture">
<span class="pb-post-image"><img src="/assets/blog/one-engineer-many-agents/cover-claude-dev.png" alt="Anthropic's diagram: instead of reading every changed line, an engineer asks Claude to explain one part of the code" width="2000" height="1125" loading="eager" decoding="async"><span class="pb-image-credit">Anthropic</span></span>
<span class="pb-post-body">
<span class="pb-post-title">How Many Agents One Engineer Can Run</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-green">Agents</span><span class="pb-tag pb-tag-purple">Architecture</span></span>
<span class="pb-post-excerpt">Past a certain number, another coding agent only waits for the same person. A small queueing model shows where that limit lies, and what each of Boris Cherny's twelve Claude Code habits does to it.</span>
<span class="pb-post-date">2026-12-25</span>
</span>
</a>
<a class="pb-post-card" href="vllm-b12x-fc2-input-scale/" data-tags="Serving,CUDA">
<span class="pb-post-image"><img src="/assets/blog/vllm-b12x/cover-vllm.png" alt="The vLLM logo" width="2400" height="1260" loading="eager" decoding="async"><span class="pb-image-credit">vLLM</span></span>
<span class="pb-post-body">
<span class="pb-post-title">How a Warmup Check Broke NVFP4 Inference in vLLM</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-blue">Serving</span><span class="pb-tag pb-tag-green">CUDA</span></span>
<span class="pb-post-excerpt">The server started normally and then got 0 of 200 math questions right. A startup check had overwritten one number in every layer.</span>
<span class="pb-post-date">2026-12-24</span>
</span>
</a>
<a class="pb-post-card" href="agentic-kv-cache-on-ssd/" data-tags="Serving,Architecture">
<span class="pb-post-image"><img src="/assets/blog/agentic-kv/cover-vllm.png" alt="vLLM's chart: KV hit rate and throughput with GPU memory only, a DRAM pool and an NVMe pool" width="2400" height="1260" loading="eager" decoding="async"><span class="pb-image-credit">vLLM</span></span>
<span class="pb-post-body">
<span class="pb-post-title">Why agents put the KV cache on SSD, and what every layer must change</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-blue">Serving</span><span class="pb-tag pb-tag-purple">Architecture</span></span>
<span class="pb-post-excerpt">A textbook walk from first principles: hit rate, retention, the price of an hour of KV on DRAM and on SSD, and what the API, router, engine, store, model, data path and hardware each change.</span>
<span class="pb-post-date">2026-12-15</span>
</span>
</a>
<a class="pb-post-card" href="forward-deployed-engineering/" data-tags="Agents,Evals,Security">
<span class="pb-post-image"><img src="/assets/blog/forward-deployed-engineering/cover-anthropic.png" alt="Anthropic's illustration for its article on how its engineers turn ideas into AI agents" width="1200" height="630" loading="eager" decoding="async"><span class="pb-image-credit">Anthropic</span></span>
<span class="pb-post-body">
<span class="pb-post-title">FDE: A textbook for the forward deployed engineer</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-green">Agents</span><span class="pb-tag pb-tag-purple">Evals</span><span class="pb-tag pb-tag-red">Security</span></span>
<span class="pb-post-excerpt">Seven chapters on the five phases of Anthropic's FDE method, worked through one receipt-audit case: tools and permissions, choosing the problem, design, evals, go-live, operation and handover.</span>
<span class="pb-post-date">2026-12-15</span>
</span>
</a>
<a class="pb-post-card" href="inference-engines-talked-about/" data-tags="Serving">
<span class="pb-post-image"><img src="/assets/blog/inference-engines-talked-about/cover-video.jpg" alt="Video cover listing Ninfer, Basalt-Ada, Seppia, Halocline, Strata and Xolotl around the Qwen logo" width="900" height="579" loading="eager" decoding="async"><span class="pb-image-credit">云八云, YouTube</span></span>
<span class="pb-post-body">
<span class="pb-post-title">The inference engines people are talking about (December 2026)</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-blue">Serving</span></span>
<span class="pb-post-excerpt">Strata, ds4, llm.asm, Basalt and the rest of this year's local engines: what each is, who builds it, and who it is for.</span>
<span class="pb-post-date">2026-12-14</span>
</span>
</a>
<a class="pb-post-card" href="inference-engine-lessons/" data-tags="Serving,Architecture">
<span class="pb-post-image pb-image-contain"><img src="/assets/blog/inference-engine-lessons/cover-llamacpp.png" alt="llama.cpp logo" width="1200" height="630" loading="eager" decoding="async"><span class="pb-image-credit">llama.cpp</span></span>
<span class="pb-post-body">
<span class="pb-post-title">Seven lessons from today's inference engines</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-blue">Serving</span><span class="pb-tag pb-tag-purple">Architecture</span></span>
<span class="pb-post-excerpt">What 23 projects, from llama.cpp, vLLM and SGLang to one-person engines, teach about where MoE experts and the KV cache should live.</span>
<span class="pb-post-date">2026-12-14</span>
</span>
</a>
<a class="pb-post-card" href="poteto-software-factory/" data-tags="Agents,Architecture">
<span class="pb-post-image pb-image-contain"><img src="/assets/blog/poteto-software-factory/dont-automate-a-bad-loop.png" width="1280" height="720" alt="poteto's slide: don't automate a bad loop, from low trust to high trust to a factory with an automated trigger" loading="eager" decoding="async"><span class="pb-image-credit">Lauren Tan</span></span>
<span class="pb-post-body">
<span class="pb-post-title">poteto on software factories: fix the loop before you automate it</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-green">Agents</span><span class="pb-tag pb-tag-purple">Architecture</span></span>
<span class="pb-post-excerpt">From her 2026-12-11 stream and posts: a factory is a trigger on a good loop, why prose and review sit at the expensive bottom of her pyramid, and why engineers move toward frameworks and languages.</span>
<span class="pb-post-date">2026-12-14</span>
</span>
</a>
<a class="pb-post-card" href="agent-harness-design-frame/" data-tags="Agents,Security">
<span class="pb-post-image"><img src="/assets/blog/agent-harness-design-frame/cover-cs329z.png" alt="CS329Z slide: the harness can make a big difference, Terminal-Bench 2 cost and success rate by harness" width="1200" height="675" loading="eager" fetchpriority="high" decoding="async"><span class="pb-image-credit">Stanford CS329Z</span></span>
<span class="pb-post-body">
<span class="pb-post-title">Agent harness interview prep</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-green">Agents</span><span class="pb-tag pb-tag-red">Security</span></span>
<span class="pb-post-excerpt">An answer frame, what a harness is made of, evals and tool use, a new and weaker model, guardrails, and whether to build or buy a software factory.</span>
<span class="pb-post-date">2026-12-08</span>
</span>
</a>
<a class="pb-post-card" href="poteto-seven-layers/" data-tags="Agents,Architecture">
<span class="pb-post-image"><img src="/assets/blog/poteto-seven-layers/cover-talk.jpg" alt="Cover of Lauren Tan's AI Engineer talk" width="1280" height="720" loading="eager" decoding="async"><span class="pb-image-credit">AI Engineer</span></span>
<span class="pb-post-body">
<span class="pb-post-title">poteto's method: pstack and agent-facing text</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-green">Agents</span><span class="pb-tag pb-tag-purple">Architecture</span></span>
<span class="pb-post-excerpt">Lauren Tan's pstack in four parts: what you bring, the seven layer stack, the loops that move rules, and the task flow, with a glossary.</span>
<span class="pb-post-date">2026-12-08</span>
</span>
</a>
<a class="pb-post-card" href="mflashkv-ssd-sparse-kv/" data-tags="Serving,Architecture">
<span class="pb-post-image pb-image-contain"><img src="/assets/blog/mflashkv/cover-minimax.png" alt="MiniMax logo" width="630" height="630" loading="eager" decoding="async"><span class="pb-image-credit">MiniMax</span></span>
<span class="pb-post-body">
<span class="pb-post-title">MFlashKV: two-layer lookahead and KV on remote SSDs</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-blue">Serving</span><span class="pb-tag pb-tag-purple">Architecture</span></span>
<span class="pb-post-excerpt">How MiniMax serves sparse attention KV from a remote SSD pool at close to all-HBM speed, one problem at a time: KV size, read latency, two-layer lookahead, a compressed index, page-sized blocks, caching and GPU-driven NVMe reads.</span>
<span class="pb-post-date">2026-12-08</span>
</span>
</a>
<a class="pb-post-card" href="agent-harness-boundaries/" data-tags="Architecture,Agents,Security">
<span class="pb-post-image"><img src="/assets/blog/agent-runtime/cover-hermes.jpg" alt="Hermes Agent launch art" width="1200" height="630" loading="lazy" fetchpriority="low" decoding="async"><span class="pb-image-credit">Nous Research</span></span>
<span class="pb-post-body">
<span class="pb-post-title">Prime, Hermes, OpenClaw: Architecture Choices in Three Agent Runtimes</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-purple">Architecture</span><span class="pb-tag pb-tag-green">Agents</span><span class="pb-tag pb-tag-red">Security</span></span>
<span class="pb-post-excerpt">From persistent Python to a personal agent service to a Gateway control plane: how three runtimes take over the model's work.</span>
<span class="pb-post-date">2026-09-15</span>
</span>
</a>
<a class="pb-post-card" href="inkling-975b-architecture/" data-tags="Architecture">
<span class="pb-post-image"><img src="/assets/blog/inkling-cover.png" alt="Inkling launch artwork" width="1200" height="630" loading="eager" fetchpriority="high" decoding="async"><span class="pb-image-credit">Thinking Machines</span></span>
<span class="pb-post-body">
<span class="pb-post-title">Inkling 975B: How It Reads a Million Tokens</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-purple">Architecture</span><span class="pb-tag pb-tag-green">MoE</span><span class="pb-tag pb-tag-blue">Multimodal</span></span>
<span class="pb-post-excerpt">Five of every six attention layers look back only 512 tokens, and one looks at everything. What that saves, and what still has to fit in memory.</span>
<span class="pb-post-date">2026-07-20</span>
</span>
</a>
<a class="pb-post-card" href="kimi-k3-architecture/" data-tags="Architecture">
<span class="pb-post-image"><img src="/assets/blog/kimi-k3-cover.webp" alt="Kimi K3 launch artwork" loading="lazy" fetchpriority="low" decoding="async"><span class="pb-image-credit">Moonshot AI</span></span>
<span class="pb-post-body">
<span class="pb-post-title">How Kimi K3 reads a million tokens</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-purple">Architecture</span><span class="pb-tag pb-tag-blue">Linear Attention</span><span class="pb-tag pb-tag-green">Agents</span></span>
<span class="pb-post-excerpt">The whole 93-layer stack, what other labs do about long context, and why a memory of fixed size makes a cached prompt harder to reuse.</span>
<span class="pb-post-date">2026-07-20</span>
</span>
</a>
<a class="pb-post-card" href="notes-trtllm-triton-serving/" data-tags="Serving">
<span class="pb-post-image"><img src="/assets/blog/trtllm-triton.webp" alt="NVIDIA TensorRT-LLM and Triton deployment architecture" loading="lazy" fetchpriority="low" decoding="async"><span class="pb-image-credit">NVIDIA</span></span>
<span class="pb-post-body">
<span class="pb-post-title">TensorRT-LLM and vLLM on H100: Which One Is Faster, and When</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-green">Serving</span><span class="pb-tag pb-tag-purple">NVIDIA stack</span></span>
<span class="pb-post-excerpt">Two engines given the same work on the same GPUs. TensorRT-LLM leads at light load with an 8-bit model, and vLLM leads nearly everywhere else.</span>
<span class="pb-post-date">2026-05-31</span>
</span>
</a>
<a class="pb-post-card" href="nccl-nvlink-bandwidth/" data-tags="Distributed">
<span class="pb-post-image"><img src="/assets/blog/nccl-cube.webp" alt="NVIDIA NCCL artwork" loading="lazy" fetchpriority="low" decoding="async"><span class="pb-image-credit">NVIDIA</span></span>
<span class="pb-post-body">
<span class="pb-post-title">Why a Faster Link Barely Speeds Up a Model Split over GPUs</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-blue">GPU</span><span class="pb-tag pb-tag-red">Distributed</span></span>
<span class="pb-post-excerpt">The GPUs stop 160 times per token to add up their results. On four H100s, starting each stop takes far longer than sending the data.</span>
<span class="pb-post-date">2026-05-31</span>
</span>
</a>
<a class="pb-post-card" href="rag-groundedness-guardrail/" data-tags="RAG,Security">
<span class="pb-post-image pb-image-contain"><img src="/assets/blog/rag-architecture.svg" alt="Microsoft single-tenant RAG architecture" loading="lazy" fetchpriority="low" decoding="async"><span class="pb-image-credit">Microsoft Learn</span></span>
<span class="pb-post-body">
<span class="pb-post-title">The 0% RAG result failed the harder test</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-purple">LLM</span><span class="pb-tag pb-tag-green">RAG</span></span>
<span class="pb-post-excerpt">A prompt stopped every made-up answer in a small test and let half of them through in a harder one. What checking the answers afterwards adds.</span>
<span class="pb-post-date">2026-05-31</span>
</span>
</a>
<a class="pb-post-card" href="notes-federated-learning-dp/" data-tags="Privacy,ML,Security">
<span class="pb-post-image pb-image-contain"><img src="/assets/blog/federated-dp.webp" alt="Google Research figure on federated learning with differential privacy" loading="lazy" fetchpriority="low" decoding="async"><span class="pb-image-credit">Google Research</span></span>
<span class="pb-post-body">
<span class="pb-post-title">Federated Learning: What Goes Wrong and What Each Repair Protects</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-red">Privacy</span><span class="pb-tag pb-tag-blue">FL</span></span>
<span class="pb-post-excerpt">One loop between a server and many clients, the three things that go wrong in it, and what a small lab measured about each repair.</span>
<span class="pb-post-date">2026-05-31</span>
</span>
</a>
<a class="pb-post-card" href="notes-cuda-tensor-core-gemm/" data-tags="CUDA">
<span class="pb-post-image pb-image-contain"><img src="/assets/blog/cuda/cover-cutlass.png" alt="NVIDIA drawing of a warp tile cut from a thread block tile" loading="lazy" fetchpriority="low" decoding="async"><span class="pb-image-credit">NVIDIA</span></span>
<span class="pb-post-body">
<span class="pb-post-title">From Naive GEMM to WMMA: Where Each CUDA Kernel Stalls</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-green">CUDA</span><span class="pb-tag pb-tag-blue">Kernels</span></span>
<span class="pb-post-excerpt">From naive GEMM to shared-memory tiling and WMMA: how data moves in each kernel, where it stalls, and how to compare it with cuBLAS.</span>
<span class="pb-post-date">2026-05-31</span>
</span>
</a>
<a class="pb-post-card" href="meta-rl/" data-tags="ML">
<span class="pb-post-image"><img src="/assets/blog/meta-rl.webp" alt="DeepMind meta-reinforcement learning artwork" loading="lazy" fetchpriority="low" decoding="async"><span class="pb-image-credit">Google DeepMind</span></span>
<span class="pb-post-body">
<span class="pb-post-title">Meta-RL: Training an Agent to Adapt in a Few Tries</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-purple">ML</span><span class="pb-tag pb-tag-red">RL</span></span>
<span class="pb-post-excerpt">Three places where an agent can keep what it learns about a new task, and how to test that it really adapts.</span>
<span class="pb-post-date">2025-01-11</span>
</span>
</a>
<a class="pb-post-card" href="pp-intro/" data-tags="CUDA">
<span class="pb-post-image"><img src="/assets/blog/cuda-platform.webp" alt="NVIDIA CUDA accelerated computing artwork" loading="lazy" fetchpriority="low" decoding="async"><span class="pb-image-credit">NVIDIA</span></span>
<span class="pb-post-body">
<span class="pb-post-title">Intro to CUDA Programming</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-green">CUDA</span><span class="pb-tag pb-tag-blue">Parallel</span></span>
<span class="pb-post-excerpt">Using the execution model, memory hierarchy and synchronization to find where a CUDA kernel is actually bound.</span>
<span class="pb-post-date">2025-01-11</span>
</span>
</a>
<a class="pb-post-card" href="pentest-intro/" data-tags="Security">
<span class="pb-post-image"><img src="/assets/blog/kali-2026-2.webp" alt="Kali Linux 2026.2 desktop artwork" loading="lazy" fetchpriority="low" decoding="async"><span class="pb-image-credit">Kali Linux</span></span>
<span class="pb-post-body">
<span class="pb-post-title">What a Penetration Test Adds to a Scanner</span>
<span class="pb-post-tags"><span class="pb-tag pb-tag-red">Security</span></span>
<span class="pb-post-excerpt">One security hole followed from written permission to the retest, which has to try more than the one request that was blocked.</span>
<span class="pb-post-date">2025-01-10</span>
</span>
</a>
</div>

Artwork and diagrams are credited to their original publishers: [Thinking Machines](https://thinkingmachines.ai/news/introducing-inkling/), [Moonshot AI](https://platform.kimi.ai/), [NVIDIA Developer](https://developer.nvidia.com/blog/), [Microsoft Learn](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/secure-multitenant-rag), [Google Research](https://research.google/blog/federated-learning-with-formal-differential-privacy-guarantees/), [Google DeepMind](https://deepmind.google/blog/prefrontal-cortex-as-a-meta-reinforcement-learning-system/), and [Kali Linux](https://www.kali.org/blog/kali-linux-2026-2-release/).
{ .pb-image-sources }
