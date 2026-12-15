#!/usr/bin/env bash
set -euo pipefail

cd /opt/gemma

ray start --head \
    --port=26379 \
    --num-gpus=2 \
    --num-cpus=10 \
    --dashboard-host=127.0.0.1 \
    --dashboard-port=28265 \
    --disable-usage-stats

export RAY_ADDRESS=auto

exec serve run --working-dir . serve.yaml
