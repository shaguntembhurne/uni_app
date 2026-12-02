#!/usr/bin/env bash
set -e

ROOT="$HOME/uni_app"
STATE="$HOME/.local/share/uni-app"

mkdir -p "$STATE/mlflow" "$HOME/.local/share/uni-app/open-webui-data" "$HOME/.venvs"

launch() {
    local name="$1"
    local directory="$2"
    local port="$3"
    local cmd="$4"

    if tmux has-session -t "=$name" 2>/dev/null; then
        echo "$name already exists. Skipping."
        return
    fi

    if [ -n "$(ss -H -ltn "sport = :$port" 2>/dev/null)" ]; then
        echo "Port $port occupied. Skipping $name."
        return
    fi

    tmux new-session -d -s "$name" -c "$directory" \
        bash -c 'bash -c "$1"; echo "Service exited with code $?"; exec bash' _ "$cmd"

    echo "Started session: $name"
}

# GEMMA — GPU 2
launch gemma "$ROOT/sh_files" 8890 '
    bash <(sed "s/^GPU_INDEX=.*/GPU_INDEX=2/" start_gemma.sh)
'

# NEMOTRON — GPU 2
launch nemotron "$ROOT/sh_files" 8891 '
    bash <(sed "s/^export CUDA_VISIBLE_DEVICES=.*/export CUDA_VISIBLE_DEVICES=2/" start_nemotron.sh)
'

# OPEN WEBUI BACKEND — 8080
launch owui_backend "$ROOT/open-webui/backend" 8080 '
    set -e
    export CUDA_VISIBLE_DEVICES=""
    VENV="$HOME/.venvs/uni-open-webui"

    if [ ! -d "$VENV" ]; then
        uv venv --python 3.12 "$VENV"
    fi

    source "$VENV/bin/activate"

    if ! python -c "import uvicorn" >/dev/null 2>&1; then
        uv pip install -r requirements.txt
    fi

    KEY="$HOME/.local/share/uni-app/webui-secret"
    if [ ! -s "$KEY" ]; then
        mkdir -p "$(dirname "$KEY")"
        (umask 077; openssl rand -hex 32 > "$KEY")
    fi

    export DATA_DIR="$HOME/.local/share/uni-app/open-webui-data"
    mkdir -p "$DATA_DIR"
    export DATABASE_URL="sqlite:///$DATA_DIR/webui.db"
    export WEBUI_SECRET_KEY="$(cat "$KEY")"
    export PORT=8080

    bash dev.sh
'

# OPEN WEBUI FRONTEND — 5173
launch owui_frontend "$ROOT/open-webui" 5173 '
    set -e

    if [ ! -f .env ] && [ -f .env.example ]; then
        cp .env.example .env
    fi

    if [ ! -f node_modules/pyodide/package.json ]; then
        ONNXRUNTIME_NODE_INSTALL_CUDA=skip npm ci --force --include=dev
    fi

    export WEBUI_BACKEND_URL=http://127.0.0.1:8080

    npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
'

# MLFLOW — 5000
launch mlflow "$STATE/mlflow" 5000 '
    export CUDA_VISIBLE_DEVICES=""

    uv tool run --from mlflow==3.7.0 --with "sqlalchemy>=2.0,<2.1" mlflow server \
        --host 127.0.0.1 \
        --port 5000 \
        --backend-store-uri sqlite:///mlflow.db \
        --serve-artifacts \
        --artifacts-destination ./artifacts
'

# MCP — 8000
launch mcp "$ROOT/mcp_data_gov_in" 8000 '
    set -e
    export CUDA_VISIBLE_DEVICES=""
    export MCP_TRANSPORT=streamable-http
    export FASTMCP_HOST=127.0.0.1
    export FASTMCP_PORT=8000
    export FASTMCP_STREAMABLE_HTTP_PATH=/mcp

    uv sync
    uv run mcp_server.py
'

echo "start_all.sh is ready."
echo "Run it with: bash ~/uni_app/start_all.sh"