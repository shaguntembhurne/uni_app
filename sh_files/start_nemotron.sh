#!/usr/bin/env bash
set -Eeuo pipefail

# GPU configuration
export CUDA_VISIBLE_DEVICES=0

# llama.cpp executable
LLAMA_SERVER="/home/adwait/llama.cpp/build/bin/llama-server"

# Model configuration
MODEL="mradermacher/Nemotron-3.5-Content-Safety-GGUF:Q4_K_M"
PORT=8891
CTX_SIZE=4096

if [[ ! -x "$LLAMA_SERVER" ]]; then
    echo "[ERROR] Cannot access $LLAMA_SERVER"
    exit 1
fi

echo "Starting Nemotron 3.5 Content Safety..."
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Port: $PORT"
echo "Context: $CTX_SIZE"

exec "$LLAMA_SERVER" \
    -hf "$MODEL" \
    --alias nemotron-3.5-content-safety \
    --no-mmproj \
    --n-gpu-layers 99 \
    --ctx-size "$CTX_SIZE" \
    --parallel 1 \
    --flash-attn auto \
    --jinja \
    --host 127.0.0.1 \
    --port "$PORT"