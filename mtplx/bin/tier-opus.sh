#!/bin/zsh
# tier-opus.sh <port> — the "opus" tier: Qwen4-35B-A3B (MoE: 35B weights, 3B active per token) for the hardest
# problems, thinking on, no vision. Started and stopped by llama-swap (~/.llama-swap/config.yaml, built from
# tiers.conf; ready check /ready). Swap the model: change MODEL below. (The "fable" tier is cloud only: tiers.conf
# gives it `local = no`.) Alternates: tier-opus-qwen38.sh (dense Qwen3.8-27B on Splash, the previous example),
# tier-opus-qwen36.sh (Qwen3.6-35B-A3B on mtplx), tier-opus-tensorfold.sh (Qwen3.8-27B on TensorFold).
#
# Runtime: Splash (github.com/incoai/splash, `brew install incoai/tap/splash`, 1.7.6 or later for Qwen4). Model: the
# Q4_K_M GGUF of Qwen4-35B-A3B (36 GB on disk; about 11.5 GB of it is the per-layer-embedding (PLE) n-gram table,
# which stays on disk and is read row by row, --ple-memory is its RAM row cache). Draft: the RadixArk DFlash2 model
# for Qwen4-35B-A3B (speculative decoding). On the reference Mac an abliterated Mix-33G build of the same model
# scored 23/24 on litellm/bench.py at a median 247 tok/s, with a 29 s cold load.
# Splash notes (same as the other Splash tiers):
#  - reasoning_effort is read per request (it reaches the chat template as enable_thinking + reasoning_effort).
#  - reasoning_content in assistant history is read back (tiers.conf reasoning_content = yes).
#  - no server-side sampling defaults: the admission hook sends temperature 0.6 and max_tokens 32768 when a
#    request sets none. top_p 0.95 / top_k 20 are Splash's own defaults.
#  - /health is 200 as soon as the server answers, /ready only once the engine is up: llama-swap checks /ready.
#
# tiers.conf for this tier: vision = no, chat_only = yes, reasoning_content = yes, reasoning_effort = yes.
# Get the model and draft before the first request (llama-swap's health check would time out on a download):
#   uvx --from huggingface_hub hf download lmstudio-community/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-Q4_K_M.gguf
#   uvx --from huggingface_hub hf download RadixArk/Qwen4-35B-A3B-Dflash2
# Pin both with --revision / --draft-revision <commit> once cached: no Hub lookups, no surprise model change.
PORT=${1:?usage: tier-opus.sh <port> [extra splash serve flags]}; shift
EXTRA=("$@")         # benchmarking / one-off overrides; llama-swap passes none
TIER=${TIER:-opus}  # llama-swap sets TIER from tiers.conf
MODEL="lmstudio-community/Qwen4-35B-A3B-GGUF:Q4_K_M"   # Hugging Face repo and GGUF variant; Splash reads the Hugging Face cache
DRAFT="RadixArk/Qwen4-35B-A3B-Dflash2"
SPLASH=${SPLASH:-/opt/homebrew/bin/splash}
LOG="$HOME/.splash/$TIER.log"

mkdir -p "$HOME/.splash"
[[ -f $LOG ]] && (( $(stat -f %z "$LOG") > 50000000 )) && mv -f "$LOG" "$LOG.1"
zmodload zsh/datetime
exec > >(
  exec 3>>"$LOG"
  while IFS= read -r line; do
    print -r -- "$line"                          # llama-swap still gets every line (/logs/stream/upstream)
    [[ $line == *'GET /v1/mtplx/snapshot'* ]] && continue   # Wanda's per-second poll, a 404 Error line each
    strftime -s ts '%F %T' $EPOCHSECONDS
    print -r -u3 -- "$ts $line"
  done
) 2>&1

exec "$SPLASH" serve \
  --model "$MODEL" \
  --draft-model "$DRAFT" `# DFlash2 speculative decoding for Qwen4-35B-A3B` \
  --ple-memory 2G `# RAM row cache for the on-disk PLE n-gram table` \
  --language-only `# text only here (no mmproj loaded); images reroute to the vision tier in ultron_admit` \
  --host 127.0.0.1 --port "$PORT" --no-webui `# loopback only, behind llama-swap` \
  --served-model-name "$TIER" `# the id llama-swap forwards` \
  --default-reasoning-effort medium `# medium adds no system text, so system-block snapshots match` \
  --thinking-token-budget 16384 `# cap on thinking; a request's thinking_token_budget overrides it` \
  --thinking-end-text $'I have thought about this long enough; the answer follows.\n</think>' `# turns the model toward its answer when the budget runs out (<=64 tokens)` \
  --idle-release off `# llama-swap owns the lifecycle (ttl 600); Splash would unwire the weights after 10 min itself` \
  --max-memory 34G `# Metal budget for weights + KV; lower it on a smaller Mac, since sonnet and haiku share the box` \
  --max-cache-disk 48G --persistent-cache `# prompts survive llama-swap unloads and restarts (~/Library/Caches/Splash)` \
  "${EXTRA[@]}"
