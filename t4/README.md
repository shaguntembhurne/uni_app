# Simple T4 deployment — one Ray node

Two containers: `t4-gemma` (Ray Serve + vLLM, two GPUs) and `t4-nemotron` (unchanged llama.cpp safety server, a separate GPU). No external Ray workers, no custom scaling script. Ray allocates one whole GPU per Gemma replica and maintains 1–2 replicas. The model is not split across GPUs.

## Replace the old folder

On Tyrone, **before replacing the old Compose files**, from `~/uni_app` stop the old Gemma services and remove the old worker containers only:

```bash
cd ~/uni_app
COMPOSE_PROFILES=t4 podman compose stop t4-gemma t4-gemma-worker-1 t4-gemma-worker-2
COMPOSE_PROFILES=t4 podman compose rm -f t4-gemma-worker-1 t4-gemma-worker-2
```

If a worker was never created, a missing-container message is harmless. Do not use `down -v` or `--remove-orphans` against the shared project. Do not stop other people's processes. Inspect `git status --short` and preserve any local changes before pulling the replacement `t4/` folder. Keep the root Compose include `- t4/docker-compose.yaml` and other includes unchanged. Do not enable the old `gpu` profile at the same time.

## GPU assignments (root .env)

Example only (verify actual GPU ownership and availability first):

```dotenv
COMPOSE_PROFILES=t4
T4_GEMMA_GPU_1=nvidia.com/gpu=2
T4_GEMMA_GPU_2=nvidia.com/gpu=1
T4_NEMOTRON_GPU=nvidia.com/gpu=0
```

**Both Gemma GPUs must be free for Gemma and distinct from Nemotron's GPU.** The last observed GPU 1 was already running llama-server and GPU 0 and 3 were occupied. Do not apply this example until the assignments are confirmed safe. If Nemotron owns GPU 1, keep it there until a separate permitted GPU is available; two-GPU Gemma plus Nemotron requires three usable GPUs. Ray does not schedule by free VRAM or guarantee a particular physical GPU remains warm. At 90% utilization the earlier startup log required 13.11 GiB free on each T4. Verify with `nvidia-smi` after stopping the old Gemma services. If only one GPU is available, do not run the two-GPU config: remove the second `devices` entry in Compose and set `max_replicas: 1` in `serve.yaml` until capacity becomes available. Ray detects the visible GPUs automatically. Never register or attach another user's GPU without permission.

## Build and start

```bash
cd ~/uni_app
export PATH="$HOME/local-nft/bin:$PATH"
COMPOSE_PROFILES=t4 podman compose config --quiet
COMPOSE_PROFILES=t4 podman compose build t4-gemma
COMPOSE_PROFILES=t4 podman compose up -d --force-recreate --no-build t4-gemma
COMPOSE_PROFILES=t4 podman compose logs -f --tail=50 t4-gemma
```

Start `t4-nemotron` separately only if it is not already running and its selected GPU is available. Its original config, API and volumes are unchanged. No MCP, Langfuse or Open WebUI changes are needed if they use the existing aliases/ports. Gemma is `gemma:8890` on the Compose network, `127.0.0.1:8890` from Tyrone by default.

## Verify readiness and generate

From another terminal:

```bash
cd ~/uni_app
podman compose exec t4-gemma nvidia-smi
podman compose exec t4-gemma ray status
podman compose exec t4-gemma serve status
```

Expect one Ray node, two logical GPUs, and `LLMServer:gemma` HEALTHY with `RUNNING: 1` (assuming two usable GPUs). The OpenAI ingress alone being healthy is not sufficient. Once the model is healthy:

```bash
curl -sS --fail-with-body --max-time 120 -w '\nHTTP %{http_code} | %{time_total}s\n' \
  http://127.0.0.1:8890/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma","messages":[{"role":"user","content":"Explain gravity in one sentence."}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

## Autoscaling test (only with both GPUs available)

Monitor `watch -n 2 'podman compose exec -T t4-gemma serve status'` and `watch -n 1 nvidia-smi` in separate terminals. In a third terminal run a concurrent load test against the ready model:

```bash
for i in $(seq 1 8); do
  curl -sS --max-time 300 http://127.0.0.1:8890/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"gemma","messages":[{"role":"user","content":"Write a detailed explanation of the history of computing with many examples."}],"max_tokens":768,"chat_template_kwargs":{"enable_thinking":false}}' \
    > "/tmp/gemma-load-$i.json" &
done
wait
```

Expect one replica normally, a second requested when sustained ongoing requests exceed the target, and one after sustained low load. Brief requests may finish before scaling triggers. New replicas still need model initialization; scaling delay is not readiness time. The GPU retained after downscaling is not guaranteed.

## Configuration

- `docker-compose.yaml`: devices, ports, cache volumes, one local Ray runtime and the existing Nemotron service.
- `serve.yaml`: model, 8,192 total sequence tokens, 90% VRAM, max 4 sequences, autoscaling target 2 ongoing requests/replica, max 4 ongoing per replica, scale up delay 10 s, scale down delay 300 s. These are initial tuning choices, not measured throughput targets.
- `Dockerfile`: same pinned Ray 2.60.0/vLLM 0.29.0 image and chat template as before.
- `patch_t4.py`: unchanged experimental Turing attention workaround.

The prior logs showed that 0.75 utilization provided only 0.53 GiB KV cache and failed the 12K context check. A 0.90 budget on a free T4 gives more headroom, while 8K context and four sequences lower memory pressure. `enforce_eager: true` skips torch.compile and CUDA graphs for faster cold starts; warm inference throughput may be lower. Once working, benchmark `enforce_eager: false` with the persistent vLLM cache if higher sustained throughput is important. It is not a promise of faster token generation. The patch, memory budget and two-replica behavior need runtime validation on Tyrone.

`serve.yaml` is now bind-mounted; edit it and restart `podman compose restart t4-gemma` to apply changes (interrupts inference, resets Ray). No rebuild needed for tuning. Rebuild only after changing Dockerfile or patch, then recreate Gemma. GPU assignment changes need container recreation, not rebuilding. Cache volumes persist across container recreation; do not delete them.

Official documentation: https://docs.ray.io/en/latest/serve/autoscaling-guide.html ; https://docs.ray.io/en/latest/serve/llm/user-guides/configuration.html ; https://docs.vllm.ai/en/latest/configuration/conserving_memory/ ; https://docs.vllm.ai/en/latest/design/debug_vllm_compile/ .
