#!/bin/sh
# Regenerate the blog posts that are copies of Wayne's vault notes (tools/vault_to_post.py).
# The --drop-*, --replace and --url arguments keep private material in the vault: local paths,
# wstack, his own experiment write-ups and links to raw/ copies (Wayne, 2026-12-10). The posts are
# English only (Wayne, 2026-12-15): vault_to_post.py drops the 中譯, and the --replace lines that
# name 中譯 or Chinese words reword the English sentences that pointed at them.
# Usage: tools/refresh_vault_posts.sh "/path/to/Obsidian Vault"
set -eu
# tools/paper.py at the end needs Pillow in the python3 on PATH.
VAULT=${1:?usage: tools/refresh_vault_posts.sh VAULT}
DIR="$VAULT/4_課程/開發工具與工作流"
PS=raw/articles/pstack_2026-12-08
GH=https://github.com/cursor/plugins/blob/aa9d1df/pstack
cd "$(dirname "$0")/.."

python3 tools/vault_to_post.py "$DIR/poteto方法論_pstack與名詞解釋.md" poteto-seven-layers \
  --vault "$VAULT" --date 2026-12-08 \
  --description "My study notes on Lauren Tan's (poteto) pstack: the seven layers a rule for a coding agent can live in, the loops that move rules between them, and the task flow." \
  --image "/assets/blog/poteto-seven-layers/cover-talk.jpg" \
  --tag Agents --tag Architecture --tag Evals \
  --link "Agent harness面試準備=agent-harness-design-frame" \
  --link "poteto軟體工廠_先修迴圈再自動化=poteto-software-factory" \
  --url "$PS/guide/=$GH/docs/guide/" \
  --url "$PS/skills/=$GH/skills/" \
  --url "$PS/aie-talk-transcript_2026-12-10=https://www.youtube.com/watch?v=O_zcc6Xl12g" \
  --url "$PS/poteto-x-posts_2026-12-08=https://x.com/poteto" \
  --url "$PS/poteto-x-posts_2026-12-10=https://x.com/poteto" \
  --drop-section "Connection to practice" \
  --drop-block "kxians-poteto-screenshot.jpg" \
  --drop-block "Sources in this vault:" \
  --drop-block "[[Takuya-Inspired Terminal and Agentic Coding Workflow]] covers" \
  --replace "local copy [[$PS/guide/README|pstack guide]]=>[[$PS/guide/README|pstack guide]]" \
  --replace "[[Claude Code作者工作流_Boris Cherny]]: Boris=>Boris Cherny, who created Claude Code," \
  --replace " ([[$PS/poteto-x-posts_2026-12-08|table]])=>" \
  --replace 'Each 中譯 box and each list marked "click to open" is optional.=>Each list marked "click to open" is optional.' \
  --replace "[[Agent harness面試準備]] turns=>[[Agent harness面試準備|Agent harness interview prep]] turns" \
  --replace "(the grouping and explanations are mine). X's automatic translation of several is wrong, for example \"information scent\" is not 資訊香氣 and \"liveness\" is not 活力:=>(the grouping is mine):"

python3 tools/vault_to_post.py "$DIR/Agent harness面試準備.md" agent-harness-design-frame \
  --vault "$VAULT" --date 2026-12-08 \
  --description "$(sed -n 's/^description: "\(.*\)"$/\1/p' docs/blog/agent-harness-design-frame.md)" \
  --image "/assets/blog/agent-harness-design-frame/cover-cs329z.png" \
  --tag Agents --tag Evals --tag Security \
  --link "poteto方法論_pstack與名詞解釋=poteto-seven-layers" \
  --link "poteto軟體工廠_先修迴圈再自動化=poteto-software-factory" \
  --drop-section "Your own evidence" \
  --drop-block "threads-q2-q3.png"

SF=raw/articles/poteto-software-factory_2026-12-14
python3 tools/vault_to_post.py "$DIR/poteto軟體工廠_先修迴圈再自動化.md" poteto-software-factory \
  --vault "$VAULT" --date 2026-12-14 \
  --description "My notes on Lauren Tan's (poteto) take on software factories, from her 2026-12-11 stream and her posts: fix the loop before you automate it, why prose and review cost the most, and where engineers move next." \
  --image "/assets/blog/poteto-software-factory/dont-automate-a-bad-loop.png" \
  --tag Agents --tag Architecture --tag Evals \
  --link "poteto方法論_pstack與名詞解釋=poteto-seven-layers" \
  --link "Agent harness面試準備=agent-harness-design-frame" \
  --replace " ([[$SF/stream-quote-check_2026-12-14|the check]])=>" \
  --replace "The 中譯 boxes are optional. =>" \
  --url "$SF/poteto-x-posts_2026-12-14=https://x.com/poteto" \
  --url "$PS/software-factory/poteto-x-software-factory_2026-12-08=https://x.com/poteto"

python3 tools/vault_to_post.py "$VAULT/1_研究/LLM推論專題/推理引擎的七個設計啟發.md" inference-engine-lessons \
  --vault "$VAULT" --date 2026-12-14 \
  --description "What 23 inference projects, from llama.cpp, vLLM and SGLang to one-person engines, teach about where MoE experts and the KV cache should live: seven design lessons read from their own docs, with few numbers." \
  --image "/assets/blog/inference-engine-lessons/cover-llamacpp.png" \
  --tag Serving --tag Architecture

python3 tools/vault_to_post.py "$VAULT/1_研究/LLM推論專題/最近大家在討論的推理引擎.md" inference-engines-talked-about \
  --vault "$VAULT" --date 2026-12-14 \
  --description "The local inference engines people discussed in 2026, from 云八云's video and the most starred new projects: what each one is, who builds it, why it drew attention and who it is for." \
  --image "/assets/blog/inference-engines-talked-about/cover-video.jpg" \
  --link "推理引擎的七個設計啟發=inference-engine-lessons" \
  --tag Serving

python3 tools/vault_to_post.py "$DIR/FDE要會的技能_Anthropic課程與實戰.md" forward-deployed-engineering \
  --vault "$VAULT" --date 2026-12-15 \
  --description "The skills a forward deployed engineer needs, in the order an engagement uses them: how the model fails, the agent loop, tools and skills, choosing the problem, defining done, infrastructure, evals, security review and handover. Built from Anthropic's FDE curriculum and practitioners' accounts." \
  --image "/assets/blog/forward-deployed-engineering/cover-anthropic.png" \
  --tag Agents --tag Evals --tag Security \
  --drop-section "Appendix B: Frames from the video" \
  --drop-section "Appendix C: KYC terms from the final practical" \
  --drop-section "Appendix D: A note for field application engineers" \
  --replace '["我参加了Anthropic投资一亿美元的FDE培训"](https://www.youtube.com/watch?v=_ThJwnhdjEs) (video, 4:02)=>["I took part in the FDE training Anthropic is investing $100 million in"](https://www.youtube.com/watch?v=_ThJwnhdjEs) (video in Chinese, 4:02, title translated by me)' \
  --replace 'Fan, Bing (范冰). [前线部署工程师：人工智能时代的客户价值交付秘籍](https://github.com/xdash/FDE-the-Guidance-Book-of-Forward-Deployed-Engineer). GitHub, 2026.=>Fan, Bing. [Forward Deployed Engineer: The Playbook for Delivering Customer Value in the AI Era](https://github.com/xdash/FDE-the-Guidance-Book-of-Forward-Deployed-Engineer) (in Chinese, title translated by me). GitHub, 2026.'

# The vault copies keep their white background; tint them like every other blog image.
python3 tools/paper.py
