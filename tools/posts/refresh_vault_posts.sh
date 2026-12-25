#!/bin/sh
# Regenerate the blog posts that are copies of Wayne's vault notes (tools/posts/vault_to_post.py).
# The --drop-*, --replace and --url arguments keep private material in the vault: local paths,
# wstack, his own experiment write-ups and links to raw/ copies (Wayne, 2026-12-10). The posts are
# English only (Wayne, 2026-12-15): vault_to_post.py drops the 中譯, and the --replace lines that
# name 中譯 or Chinese words reword the English sentences that pointed at them.
# Usage: tools/posts/refresh_vault_posts.sh
# The vault and each note are found by name (vault.py), so notes can move between folders.
set -eu
# tools/figs/paper.py at the end needs Pillow in the python3 on PATH.
FIND="$HOME/wstack/machines/mac/tools/vault.py"
[ -f "$FIND" ] || { echo "refresh_vault_posts.sh: $FIND is missing; it finds the vault and its notes by name" >&2; exit 1; }
VAULT=$(python3 "$FIND")
PS=raw/articles/pstack_2026-12-08
GH=https://github.com/cursor/plugins/blob/aa9d1df/pstack
cd "$(dirname "$0")/../.."

NOTE=$(python3 "$FIND" "poteto方法論_pstack與名詞解釋.md")
python3 tools/posts/vault_to_post.py "$NOTE" poteto-seven-layers \
  --vault "$VAULT" --date 2026-12-08 --updated 2026-12-25 \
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
  --hero coupon \
  --replace "and the post numbers refer to [[#Appendix: her posts|the list in the appendix]].=>and the post numbers refer to [[#Appendix: her posts|the list in the appendix]].

In the picture below you can send the same mistake into each layer, or drag the note onto a layer to make it a check.

<!-- scene: layers -->" \
  --drop-block "fig_poteto_framework" \
  --drop-block "kxians-poteto-screenshot.jpg" \
  --drop-block "Sources in this vault:" \
  --drop-block "[[Takuya-Inspired Terminal and Agentic Coding Workflow]] covers" \
  --replace "local copy [[pstack_2026-12-08/guide/README|=>[[pstack_2026-12-08/guide/README|" \
  --replace "[[Claude Code作者工作流_Boris Cherny]]: Boris=>Boris Cherny, who created Claude Code," \
  --replace " ([[poteto-x-posts_2026-12-08|table]])=>" \
  --replace 'Each 中譯 box and each list marked "click to open" is optional.=>Each list marked "click to open" is optional.' \
  --replace "[[Agent harness面試準備]] turns=>[[Agent harness面試準備|Agent harness interview prep]] turns" \
  --replace "(the grouping and explanations are mine). X's automatic translation of several is wrong, for example \"information scent\" is not 資訊香氣 and \"liveness\" is not 活力:=>(the grouping is mine):" \
  --diagram "fig_poteto_router=Your prompt goes to poteto-mode, which reads the Principles section and matches the task to a playbook: Investigation, Bug fix, Feature, Refactoring, Perf issue or figure-it-out. Each ends with verify and report." \
  --diagram "fig_poteto_arena=One task goes to a configured panel of candidates. A cross-judge compares them, a base is picked, the best parts are grafted onto it and the result is verified." \
  --diagram "fig_poteto_overnight=A loop: check the finish condition, make the smallest justified change, verify against the real artifact, commit on progress or discard without it, log one decision row, and start again."

NOTE=$(python3 "$FIND" "Agent harness面試準備.md")
python3 tools/posts/vault_to_post.py "$NOTE" agent-harness-design-frame \
  --vault "$VAULT" --date 2026-12-08 --updated 2026-12-25 \
  --description "$(sed -n 's/^description: "\(.*\)"$/\1/p' docs/blog/agent-harness-design-frame.md)" \
  --image "/assets/blog/agent-harness-design-frame/cover-cs329z.png" \
  --tag Agents --tag Evals --tag Security \
  --link "poteto方法論_pstack與名詞解釋=poteto-seven-layers" \
  --link "poteto軟體工廠_先修迴圈再自動化=poteto-software-factory" \
  --drop-section "Your own evidence" \
  --drop-block "threads-q2-q3.png" \
  --replace "It also keeps an answer from drifting.=>It also keeps an answer from drifting.

In the picture below you can lose the reply yourself, and then choose what should stop the second booking.

<!-- scene: frame -->" \
  --hero booked
# The site names the course wiki's pages without linking to them (post_copy.py).
perl -pi -e 's{\[([^\]]+)\]\(https://github\.com/bohr109/[^)]*\)}{$1}g' docs/blog/agent-harness-design-frame.md

SF=raw/articles/poteto-software-factory_2026-12-14
NOTE=$(python3 "$FIND" "poteto軟體工廠_先修迴圈再自動化.md")
python3 tools/posts/vault_to_post.py "$NOTE" poteto-software-factory \
  --vault "$VAULT" --date 2026-12-14 --updated 2026-12-25 \
  --description "My notes on Lauren Tan's (poteto) take on software factories, from her stream of 9 December 2026 and her posts: fix the loop before you automate it, why prose and review cost the most, and where engineers move next." \
  --image "/assets/blog/poteto-software-factory/dont-automate-a-bad-loop.png" \
  --tag Agents --tag Architecture --tag Evals \
  --hero printshop \
  --replace "The trigger is only the last step, [[poteto方法論_pstack與名詞解釋#Run work while you sleep|run work while you sleep]].=>The trigger is only the last step, [[poteto方法論_pstack與名詞解釋#Run work while you sleep|run work while you sleep]].

In the picture below you set how often the trigger fires and who checks, and watch what waits for you.

<!-- scene: factory -->" \
  --link "poteto方法論_pstack與名詞解釋=poteto-seven-layers" \
  --link "Agent harness面試準備=agent-harness-design-frame" \
  --replace " ([[stream-quote-check_2026-12-14|the check]])=>" \
  --replace "The 中譯 boxes are optional. =>" \
  --url "$SF/poteto-x-posts_2026-12-14=https://x.com/poteto" \
  --url "$PS/software-factory/poteto-x-software-factory_2026-12-08=https://x.com/poteto"

NOTE=$(python3 "$FIND" "推理引擎的七個設計啟發.md")
python3 tools/posts/vault_to_post.py "$NOTE" inference-engine-lessons \
  --vault "$VAULT" --date 2026-12-14 --updated 2026-12-25 \
  --description "What 23 inference projects, from llama.cpp, vLLM and SGLang to one-person engines, teach about where MoE experts and the KV cache should live: seven design lessons read from their own docs, with few numbers." \
  --image "/assets/blog/inference-engine-lessons/cover-llamacpp.png" \
  --hero experts \
  --drop-block "fig_engine_memory_map" \
  --tag Serving --tag Architecture

NOTE=$(python3 "$FIND" "最近大家在討論的推理引擎.md")
python3 tools/posts/vault_to_post.py "$NOTE" inference-engines-talked-about \
  --vault "$VAULT" --date 2026-12-14 --updated 2026-12-25 \
  --description "The local inference engines people discussed in 2026, from 云八云's video and the most starred new projects: what each one is, who builds it, why it drew attention and who it is for." \
  --image "/assets/blog/inference-engines-talked-about/cover-video.jpg" \
  --link "推理引擎的七個設計啟發=inference-engine-lessons" \
  --hero engines \
  --tag Serving

# The vault copies keep their white background; tint them like every other blog image.
python3 tools/figs/paper.py
