#!/usr/bin/env bash
set -Eeuo pipefail

OLLAMA_BIN="$HOME/ollama-new/bin/ollama"

# Server configuration
export OLLAMA_MODELS="$HOME/models/ollama"
export OLLAMA_HOST="127.0.0.1:8891"
export CUDA_VISIBLE_DEVICES=0

# Performance optimization
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_CONTEXT_LENGTH=4096
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1

MODEL="hf.co/klnstpr/Nemotron-Content-Safety-Reasoning-4B-Q4_K_M-GGUF:Q4_K_M"

# Start Ollama
"$OLLAMA_BIN" serve &
OLLAMA_PID=$!

# Cleanup
trap 'kill "$OLLAMA_PID" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Wait for server
until curl -fsS \
    "http://127.0.0.1:8891/api/tags" >/dev/null; do

    kill -0 "$OLLAMA_PID" 2>/dev/null || exit 1
    sleep 1

done

echo "Ollama server ready. Preloading Nemotron..."

# Preload model into GPU memory
curl -fsS http://127.0.0.1:8891/api/generate \
    -H "Content-Type: application/json" \
    -d "{
        \"model\": \"$MODEL\",
        \"keep_alive\": -1,
        \"stream\": false
    }" > /dev/null

echo "===================================="
echo "Nemotron is ready"
echo "GPU:     0"
echo "Port:    8891"
echo "Context: 4096"
echo "API:     http://127.0.0.1:8891"
echo "===================================="

wait "$OLLAMA_PID"