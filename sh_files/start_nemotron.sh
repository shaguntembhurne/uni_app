
#!/usr/bin/env bash
set -Eeuo pipefail

# Locate Ollama
OLLAMA_BIN="${OLLAMA_BIN:-$(command -v ollama || true)}"

if [[ -z "$OLLAMA_BIN" || ! -x "$OLLAMA_BIN" ]]; then
    echo "[ERROR] Ollama executable not found."
    exit 1
fi

# Server configuration
export OLLAMA_MODELS="$HOME/models/ollama"
export OLLAMA_HOST="127.0.0.1:8891"
export CUDA_VISIBLE_DEVICES=0

# Performance configuration
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_CONTEXT_LENGTH=4096
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1

MODEL="hf.co/mradermacher/Nemotron-3.5-Content-Safety-GGUF:Q4_K_M"

mkdir -p "$OLLAMA_MODELS"

# Check if port is already occupied
if curl -fsS http://127.0.0.1:8891/api/version >/dev/null 2>&1; then
    echo "[ERROR] Ollama is already running on port 8891."
    exit 1
fi

# Start Ollama server
echo "[INFO] Starting Ollama on port 8891..."

"$OLLAMA_BIN" serve &
OLLAMA_PID=$!

# Cleanup
trap 'kill "$OLLAMA_PID" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Wait for server
until curl -fsS http://127.0.0.1:8891/api/tags >/dev/null 2>&1; do
    kill -0 "$OLLAMA_PID" 2>/dev/null || exit 1
    sleep 1
done

echo "[OK] Ollama server started."

# Download model
echo "[INFO] Downloading Nemotron 3.5 Content Safety..."

"$OLLAMA_BIN" pull "$MODEL"

echo "[OK] Model downloaded."

# Preload model into GPU memory
echo "[INFO] Loading model into GPU memory..."

curl -fsS http://127.0.0.1:8891/api/generate \
    -H "Content-Type: application/json" \
    -d "{
        \"model\": \"$MODEL\",
        \"keep_alive\": -1,
        \"stream\": false
    }"

echo
echo "========================================"
echo "Nemotron 3.5 Content Safety READY"
echo "========================================"
echo "Model:   Nemotron 3.5 Content Safety 4B"
echo "Quant:   Q4_K_M"
echo "GPU:     0"
echo "Port:    8891"
echo "Context: 4096"
echo "API:     http://127.0.0.1:8891/v1"
echo "========================================"

wait "$OLLAMA_PID"
