# Gemma comparison (Tyrone)

Extract both folders into `~/uni_app`. Run commands below from `~/uni_app`. Do not add these folders to the root Compose include. These are standalone test configurations, and both use the same project, service, port and cache. Only run one at a time. They do not create, stop, or change Nemotron or other existing services. The test project has its own network; test via the host API, not the existing Open WebUI container alias.

Model: `unsloth/gemma-4-12B-it-qat-GGUF:UD-Q4_K_XL`; exact file `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf`. Both use the official llama.cpp CUDA image `server-cuda12-b12282`, GPU layers 99, 8192 context by default, parallel 1, threads 4, q8_0 K/V cache, flash attention auto, batch 512, ubatch 128, native Jinja template and text-only inference. No speculative draft model. The earlier 40960 context is optional: set `GEMMA_CONTEXT=40960` in `.env` only if memory permits. Both use the same settings for a fair comparison. Download occurs once to the shared volume `gemma-comparison-gguf-cache`; do not use `down -v`.

## Existing root .env

```dotenv
T4_GEMMA_GPU_1=nvidia.com/gpu=2
T4_GEMMA_GPU_2=nvidia.com/gpu=0
GEMMA_CONTEXT=8192
```

Choose actually available GPUs; don't use Nemotron's GPU. Native uses the first only; Ray uses both, one GPU per replica. Existing HF_TOKEN may be reused. Both expose alias `gemma` on `127.0.0.1:8890` by default; keep GEMMA_PORT and GEMMA_BIND_ADDRESS at these values for the tests below.

## Stop previous Gemma service only

```bash
podman compose stop t4-gemma
```

If another Gemma process is still using port 8890, identify it before starting; do not stop unrelated processes.

## Native test first

```bash
podman compose --env-file .env -p gemma-test -f gemma-native/docker-compose.yaml config --quiet
podman compose --env-file .env -p gemma-test -f gemma-native/docker-compose.yaml up -d
podman compose --env-file .env -p gemma-test -f gemma-native/docker-compose.yaml logs -f gemma
```

Wait until the model is loaded (initial download can take time). Then in another shell:

```bash
curl -fsS http://127.0.0.1:8890/health
curl -fsS http://127.0.0.1:8890/v1/models | jq
 time curl -sS --max-time 300 http://127.0.0.1:8890/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma","messages":[{"role":"user","content":"Explain Python in two sentences."}],"max_tokens":128,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' | jq
```

Run the request twice for warm performance. Compare llama-server's prompt and generation tokens/s in the logs, or the returned `timings` if present. `watch -n 1 nvidia-smi` confirms actual GPU activity.

## Switch to Ray

```bash
podman compose --env-file .env -p gemma-test -f gemma-native/docker-compose.yaml down
podman compose --env-file .env -p gemma-test -f gemma-ray/docker-compose.yaml config --quiet
podman compose --env-file .env -p gemma-test -f gemma-ray/docker-compose.yaml up -d --build
podman compose --env-file .env -p gemma-test -f gemma-ray/docker-compose.yaml logs -f gemma
```

Ray uses a small subprocess/HTTP adapter (required because there is no built-in llama.cpp deployment integration), one warm replica, maximum two replicas, target one ongoing request, upscale delay 10s, downscale delay 300s. No llama.cpp or Ray source modifications. Both GPUs must be available; Ray chooses the warm replica's GPU. Use the same curl test above after Ray reports healthy. First call may include warmup overhead; repeat it. To inspect replicas:

```bash
podman compose --env-file .env -p gemma-test -f gemma-ray/docker-compose.yaml exec gemma serve status
podman compose --env-file .env -p gemma-test -f gemma-ray/docker-compose.yaml exec gemma ray status
```

For an autoscaling test after single request works, launch 8 requests concurrently; keep monitoring replica states and GPU usage. Scale-out takes model load time; delay alone does not guarantee a second replica is ready.

```bash
for i in $(seq 1 8); do
  curl -sS --max-time 600 http://127.0.0.1:8890/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"gemma","messages":[{"role":"user","content":"Write a detailed explanation of the Python programming language."}],"max_tokens":512,"chat_template_kwargs":{"enable_thinking":false}}' > /tmp/gemma-load-$i.json &
done
wait
```

## Switch back / stop

```bash
podman compose --env-file .env -p gemma-test -f gemma-ray/docker-compose.yaml down
podman compose --env-file .env -p gemma-test -f gemma-native/docker-compose.yaml up -d
```

Do not run both simultaneously. No changes to the main Compose or its includes are required. To restore the old root deployment, stop the test project first, then start the old `t4-gemma` service. No runtime GPU tests were performed during artifact creation.
