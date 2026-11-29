
#!/usr/bin/env bash
set -Eeuo pipefail

OLLAMA_BIN="$HOME/ollama-new/bin/ollama"

export OLLAMA_MODELS="$HOME/models/ollama"
export OLLAMA_HOST="127.0.0.1:8891"
export CUDA_VISIBLE_DEVICES=0

MODEL="hf.co/klnstpr/Nemotron-Content-Safety-Reasoning-4B-Q4_K_M-GGUF:Q4_K_M"

# Start Ollama server in the background
"$OLLAMA_BIN" serve &
OLLAMA_PID=$!

# Stop the server if this script exits
trap 'kill "$OLLAMA_PID" 2>/dev/null || true' EXIT INT TERM

# Wait until the API is ready
until curl -fsS "http://127.0.0.1:8891/api/tags" >/dev/null; do
    sleep 1
done

echo "Ollama server is ready. Loading Nemotron..."

# Load and run the downloaded model
"$OLLAMA_BIN" run "$MODEL"
