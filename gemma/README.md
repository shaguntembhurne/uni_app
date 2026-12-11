# Gemma autoscaling deployment

Gemma is already included by the root `docker-compose.yaml`. Set `GEMMA_MIG_1`–`GEMMA_MIG_4` in the root `.env` to four distinct CDI device names. Nemotron also uses CDI, configured separately with `NEMOTRON_DEVICE`. Keep `.env` out of Git.

## Configuration

- Ray 2.60.0 + vLLM 0.29.0; the base image uses CUDA 12.9 by default. Check driver/image compatibility before building. This custom image has not been built here.
- Google Gemma 4 12B IT QAT W4A16 compressed tensors, not the existing GGUF file. One independent model per MIG partition, TP=PP=1.
- Four Ray worker containers stay running with one reserved MIG each; only one model replica is active initially. Ray Serve scales replicas (not containers) from 1 to 4. The head has no GPU.
- Context 32768, 8 max batched sequences per replica, target 4 ongoing requests, 10s upscale delay and 300s downscale delay are starting values, not benchmarks. Edit `gemma/serve.yaml` and rebuild/recreate the head to change them. Lower context or concurrency if KV cache does not fit.
- MTP is included as a commented optional block, disabled for the first deployment. Enable it after validating the base model and re-test memory, tool calls and streaming. Enable thinking via `chat_template_kwargs` in the request. No HAProxy required.
- Weights persist in `gemma-cache`, shared by all five Gemma containers on this single host. `docker compose down -v` deletes this cache and other project volumes.
- The inference port is bound to localhost on the host, and the service name is reachable by Open WebUI inside the shared default Compose network. Ray admin ports are not published. Do not expose raw inference to untrusted users (it bypasses the application guardrails).
- `security_opt: label=disable` is the NVIDIA-documented Podman CDI option for SELinux; review with your server administrator. Use only approved CDI device assignments, never `all`.

## On macOS (configuration only; no GPU inference)

```sh
docker compose --env-file .env.example config --quiet
```

## On the NVIDIA server

```sh
nvidia-smi -L
nvidia-ctk cdi list
podman compose version
```

Set four distinct Gemma worker CDI names and a valid Nemotron CDI device in the root `.env`; avoid assigning the same physical/MIG resource to multiple services. The example Gemma placeholders do not select real devices. Rootless Podman permissions, NVIDIA CDI, Compose include/profiles/anchors/depends_on support and GPU driver compatibility must be checked on the server. Use `docker compose` instead of `podman compose` if the server uses Docker with CDI enabled.

```sh
docker compose --profile gpu config
docker compose --profile gpu up -d --build gemma gemma-worker-1 gemma-worker-2 gemma-worker-3 gemma-worker-4
docker compose --profile gpu logs -f gemma
```

Use `podman compose` in place of `docker compose` only after verifying Podman Compose CDI support on the target server. To start the full stack after the Gemma-only test:

```sh
docker compose --profile gpu up -d --build
```

The `pull_policy: build`/`never` combination is intended for modern Compose. If the provider does not implement those policies, build/tag `uni-gemma-ray:2.60.0-vllm0.29.0` explicitly first and use a provider that supports the remaining Compose features. A successful `config` is not runtime validation.

## Verify GPU isolation and Ray readiness

Run separately for every worker (replace the suffix with 1, 2, 3, 4):

```sh
podman compose exec gemma-worker-1 nvidia-smi -L
podman compose exec gemma-worker-1 python3 -c 'import torch; print(torch.cuda.device_count()); print(torch.cuda.get_device_properties(0))'
podman compose exec gemma ray status
podman compose exec gemma serve status
```

`torch.cuda.device_count()` must be exactly 1 in each worker; inspect the CDI assignments to verify they are distinct. Ray should show four logical GPUs when all workers have joined. `serve status` should eventually show the application running and one healthy Gemma model replica. The gateway has other non-model actors, so do not count every Serve actor as a model instance.

If all are healthy, test the OpenAI endpoint:

```sh
curl -f http://127.0.0.1:8890/v1/models
curl -f http://127.0.0.1:8890/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma","messages":[{"role":"user","content":"Explain what a dataset is in one sentence."}],"chat_template_kwargs":{"enable_thinking":true},"max_tokens":256}'
```

Verify tool calling (streaming and non-streaming) and test parallel requests with realistic prompt lengths before enabling MTP. Observe Serve status during sustained load; short requests may finish before the scaling window. Scaling is delayed by model initialization, and a long cold start can cause queueing. After sustained low load, model replicas should return toward one.

## Open WebUI endpoints (inside containers)

- Gemma: `http://gemma:8890/v1`, model `gemma`
- Nemotron: `http://nemotron:8891/v1`, model `nemotron`
- MCP: `http://mcp:8000/mcp`
- Langfuse: `http://langfuse-web:3000` (assuming standard internal port)

Set these in your functions and model connections instead of 127.0.0.1. Do not change public host mappings in Langfuse or Open WebUI unless needed. Verify the existing Open WebUI data volume and requirements metadata for guardrails and observability.

## Documentation

- https://docs.ray.io/en/latest/serve/llm/troubleshooting.html (version pair)
- https://docs.ray.io/en/latest/serve/llm/user-guides/configuration.html
- https://docs.ray.io/en/latest/serve/autoscaling-guide.html
- https://gemma.ai/deployment/vllm/
- https://recipes.vllm.ai/Google/gemma-4-12B-it
- https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html

## Validation limits

YAML was parsed locally. No Docker/Podman build, Ray runtime, actual model download or GPU inference test was executed for this bundle. In particular, Gemma's compressed-tensor checkpoint, the optional QAT MTP assistant pairing, driver version, actual per-slice VRAM, Ray worker resource placement, and Podman Compose compatibility are server-side tests, not proven here. The earlier Nemotron version was retained and its custom safety/topic policy behavior must be verified after switching from llama.cpp.
