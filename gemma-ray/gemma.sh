#!/usr/bin/env bash
set -euo pipefail

LLAMA_SERVER="${LLAMA_SERVER:-/home/adwait/llama.cpp/build/bin/llama-server}"
MODEL="${MODEL:-/home/adwait/models/gemma4-12B/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf}"
# Ray sets CUDA_VISIBLE_DEVICES per replica. Do not overwrite it.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-${GEMMA_GPU:-2}}"
HOST="${GEMMA_HOST:-127.0.0.1}"
PORT="${GEMMA_PORT:-8890}"

[[ -x "$LLAMA_SERVER" ]] || { echo "Not executable: $LLAMA_SERVER" >&2; exit 1; }
# Avoid simultaneous downloads or silently switching weights when scaling.
[[ -r "$MODEL" ]] || { echo "Model missing or unreadable: $MODEL" >&2; exit 1; }
[[ -n "$CUDA_VISIBLE_DEVICES" ]] || { echo 'No GPU assigned' >&2; exit 1; }

exec "$LLAMA_SERVER" \
    --model "$MODEL" \
    --alias gemma \
    --host "$HOST" \
    --port "$PORT" \
    --n-gpu-layers 99 \
    --ctx-size 65536 \
    --parallel 1 \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --flash-attn on \
    --batch-size 1024 \
    --ubatch-size 512 \
    --jinja \
    --no-mmproj
