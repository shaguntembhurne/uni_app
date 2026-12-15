#!/usr/bin/env bash
set -e

cd "$HOME/uni_app/gemma-ray"
source .venv/bin/activate

# Start Ray with Tesla T4 GPUs 2 and 0
CUDA_VISIBLE_DEVICES=2,0 ray start --head \
    --port=26379 \
    --num-gpus=2 \
    --num-cpus=10 \
    --dashboard-host=127.0.0.1 \
    --dashboard-port=28265 \
    --temp-dir="$HOME/.ray-gemma" \
    --disable-usage-stats

# Connect to Ray
export RAY_ADDRESS=172.21.1.240:26379

# Deploy Gemma
serve run --working-dir . serve.yaml

chmod +x start.sh
./start.sh

Monitor deployment
serve status --address http://127.0.0.1:28265


Monitor GPUs
watch -n 1 nvidia-smi


Verify API
curl http://127.0.0.1:8890/v1/models


Stop deployment
serve shutdown --address http://127.0.0.1:28265
ray stop