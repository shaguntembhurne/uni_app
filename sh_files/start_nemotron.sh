#!/usr/bin/env bash
set -Eeuo pipefail

export CUDA_VISIBLE_DEVICES=0

LLAMA_SERVER="/home/adwait/llama.cpp/build/bin/llama-server"

MODEL_DIR="$HOME/models/nemotron35"
MODEL_NAME="Nemotron-3.5-Content-Safety.Q4_K_M.gguf"
MODEL_PATH="$MODEL_DIR/$MODEL_NAME"

MODEL_URL="https://huggingface.co/mradermacher/Nemotron-3.5-Content-Safety-GGUF/resolve/main/$MODEL_NAME"

PORT=8891
CTX_SIZE=4096

mkdir -p "$MODEL_DIR"

# Download model if not already available
if [[ ! -s "$MODEL_PATH" ]]; then
    echo "Downloading Nemotron 3.5 Content Safety..."

    curl -fL --retry 3 -C - \
        "$MODEL_URL" \
        -o "$MODEL_PATH.part"

    mv "$MODEL_PATH.part" "$MODEL_PATH"

    echo "Model downloaded successfully."
else
    echo "Model already downloaded."
fi

# Start inference server
echo "========================================"
echo "Starting Nemotron 3.5 Content Safety"
echo "GPU:     $CUDA_VISIBLE_DEVICES"
echo "Port:    $PORT"
echo "Context: $CTX_SIZE"
echo "Model:   $MODEL_PATH"
echo "========================================"

exec "$LLAMA_SERVER" \
    --model "$MODEL_PATH" \
    --alias nemotron-3.5-content-safety \
    --no-mmproj \
    --n-gpu-layers 99 \
    --ctx-size "$CTX_SIZE" \
    --parallel 1 \
    --flash-attn auto \
    --jinja \
    --host 127.0.0.1 \
    --port "$PORT"