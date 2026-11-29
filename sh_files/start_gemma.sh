#!/usr/bin/env bash
set -Eeuo pipefail

# Start Gemma 4 12B QAT Q4_K_XL on the third Tesla T4 (physical GPU index 2).
# Text-only configuration: the mmproj file is intentionally not loaded.

GPU_INDEX=2
PORT=8890
HOST=127.0.0.1
CTX_SIZE=40960
MODEL="/home/adwait/models/gemma4-12B/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"

# Override this when the llama.cpp binary is installed somewhere else:
#   LLAMA_SERVER_BIN=/path/to/llama-server ./start_gemma4_12b_gpu2.sh
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-}"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

[[ -r "$MODEL" ]] || fail "Cannot read model file: $MODEL"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  fail "nvidia-smi was not found. Run this on Tyrone where the NVIDIA driver is available."
fi

nvidia-smi -i "$GPU_INDEX" >/dev/null 2>&1 || fail "GPU index $GPU_INDEX is not available. Check nvidia-smi."

# Find a llama.cpp server binary. Prefer Adwait's local build, then the known
# /app location, then one available on PATH.
if [[ -z "$LLAMA_SERVER_BIN" ]]; then
  for candidate in \
    "/home/adwait/llama.cpp/build/bin/llama-server" \
    "/app/llama-server"; do
    if [[ -x "$candidate" ]]; then
      LLAMA_SERVER_BIN="$candidate"
      break
    fi
  done
fi

if [[ -z "$LLAMA_SERVER_BIN" ]]; then
  LLAMA_SERVER_BIN="$(command -v llama-server || true)"
fi

[[ -n "$LLAMA_SERVER_BIN" && -x "$LLAMA_SERVER_BIN" ]] || fail "Could not find an executable llama-server. Set LLAMA_SERVER_BIN to its full path. Gemma 4 requires a recent llama.cpp build with Gemma 4 support."

if command -v ss >/dev/null 2>&1 && ss -lnt 2>/dev/null | grep -Eq "[.:]${PORT}[[:space:]]"; then
  fail "Port $PORT is already in use. Stop the existing process or change PORT in this script."
fi

MODEL_GB="$(du -h "$MODEL" | awk '{print $1}')"
echo "============================================================"
echo "Starting Gemma 4 12B QAT Q4_K_XL"
echo "Model:       $MODEL ($MODEL_GB)"
echo "Physical GPU: $GPU_INDEX (third Tesla T4)"
echo "Context:     $CTX_SIZE tokens"
echo "KV cache:    q8_0 / q8_0"
echo "Server:      $HOST:$PORT"
echo "Binary:      $LLAMA_SERVER_BIN"
echo "============================================================"
echo "API endpoint: http://$HOST:$PORT/v1"
echo "Health check: curl http://$HOST:$PORT/health"
echo "Stop server:  Ctrl+C"
echo

# CUDA_VISIBLE_DEVICES masks the physical GPU 2 so llama.cpp sees only that GPU.
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"

exec "$LLAMA_SERVER_BIN" \
  --model "$MODEL" \
  --alias "gemma-4-12b" \
  --no-mmproj \
  --n-gpu-layers 99 \
  --ctx-size "$CTX_SIZE" \
  --parallel 1 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --flash-attn auto \
  --batch-size 512 \
  --ubatch-size 128 \
  --jinja \
  --host "$HOST" \
  --port "$PORT"
