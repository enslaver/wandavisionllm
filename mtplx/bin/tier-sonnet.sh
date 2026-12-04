#!/bin/zsh
# tier-sonnet.sh <port> — the "sonnet" tier: fast tool-calling coder, Qwen3.6-35B-A3B (MoE, 3B active per token) on
# Splash. Text only here (--language-only): tiers.conf says vision = no and an image aimed at sonnet is answered by
# the [routing] vision tier. Started and stopped by llama-swap (ttl 600 s, check_endpoint /ready). Swap the model:
# change MODEL below. Alternates: tier-sonnet-swift.sh (Swift 1.5 Qwen3.8-27B on Splash, the previous example),
# tier-sonnet-mtplx.sh (Qwen3.5-9B on mtplx, sees images; its header says how to switch).
#
# Model: unsloth's UD-Q3_K_S GGUF (15.4 GB) with the incoai DFlash2 draft. On the reference Mac a 15.4 GB IQ3_M build
# of the same model ran beside opus and haiku: ~15 GB footprint, 20 s cold load, 73,713-token context at
# --max-memory 18G (the cap bounds the KV), 23/24 on litellm/bench.py at a median 191 tok/s.
# Differences from an mtplx tier: Splash reads reasoning_effort itself (tiers.conf reasoning_effort = yes; no
# mtplx_effort.py wrapper, no loop guard, no session bank), reasoning_content rides in the history
# (reasoning_content = yes), and the admission hook sends temperature 0.6 and max_tokens 32768 when a request sets none.
# Get the model and draft before the first request (llama-swap's health check would time out on a download):
#   uvx --from huggingface_hub hf download unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-Q3_K_S.gguf
#   uvx --from huggingface_hub hf download incoai/Qwen3.6-35B-A3B-DFlash2
# Pin both with --revision / --draft-revision <commit> once cached: no Hub lookups, no surprise model change.
PORT=${1:?usage: tier-sonnet.sh <port> [extra splash serve flags]}; shift
EXTRA=("$@")           # benchmarking / one-off overrides; llama-swap passes none
TIER=${TIER:-sonnet}   # llama-swap sets TIER from tiers.conf
MODEL="unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q3_K_S"   # Hugging Face repo and GGUF variant; Splash reads the Hugging Face cache
DRAFT="incoai/Qwen3.6-35B-A3B-DFlash2"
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
  --draft-model "$DRAFT" `# DFlash2 speculative decoding for Qwen3.6-35B-A3B` \
  --language-only `# the vision tier answers images` \
  --host 127.0.0.1 --port "$PORT" --no-webui `# loopback only, behind llama-swap` \
  --served-model-name "$TIER" `# the id llama-swap forwards` \
  --default-reasoning-effort medium \
  --thinking-token-budget 16384 `# cap on thinking, as opus; a request's thinking_token_budget overrides it` \
  --thinking-end-text $'I have thought about this long enough; the answer follows.\n</think>' `# turns the model toward its answer when the budget runs out (<=64 tokens)` \
  --idle-release off `# llama-swap owns the lifecycle (ttl 600)` \
  --max-memory 18G `# Metal budget: ~15 GB weights + KV (about 73K context); opus (<=34G) and haiku share the box` \
  "${EXTRA[@]}"
