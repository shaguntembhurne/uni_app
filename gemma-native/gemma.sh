#!/usr/bin/env bash
set -euo pipefail

LLAMA_SERVER="${LLAMA_SERVER:-/home/adwait/llama.cpp/build/bin/llama-server}"
MODEL="${MODEL:-/home/adwait/models/gemma4-12B/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf}"
export CUDA_VISIBLE_DEVICES="${GEMMA_GPU:-2}"

if [[ ! -x "$LLAMA_SERVER" ]]; then
    echo "llama-server is not executable: $LLAMA_SERVER" >&2
    exit 1
fi

if [[ -r "$MODEL" ]]; then
    MODEL_ARGS=(--model "$MODEL")
else
    MODEL_ARGS=(--hf-repo unsloth/gemma-4-12B-it-qat-GGUF:UD-Q4_K_XL --hf-file gemma-4-12B-it-qat-UD-Q4_K_XL.gguf)
fi

exec "$LLAMA_SERVER" \
    "${MODEL_ARGS[@]}" \
    --alias gemma \
    --host 0.0.0.0 \
    --port 8890 \
    --n-gpu-layers 99 \
    --ctx-size 12288 \
    --parallel 1 \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --flash-attn on \
    --batch-size 1024 \
    --ubatch-size 512 \
    --jinja \
    --no-mmproj
