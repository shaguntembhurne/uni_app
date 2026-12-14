# Gemma: Ray Serve + official llama.cpp (Tesla T4)

One Gemma container, one local Ray node, no vLLM and no kernel patches. Nemotron remains the unchanged standalone llama.cpp service from the native T4 folder. Ray schedules one GPU per replica and makes all replica-count decisions. `app.py` is the necessary integration glue: start the official binary, forward HTTP/SSE, stop the binary when a replica is removed. It is not an upstream Ray llama.cpp integration. The Dockerfile only adds Python and Ray to the published llama.cpp image.

## Start on Tyrone

Before replacing the old t4 folder, from `~/uni_app` run `podman compose stop t4-gemma`. If any old Gemma worker containers still exist, stop those specific containers too. Leave Nemotron and the rest of the stack running.

Replace the t4 folder with this one, commit/push/pull as usual. Keep the existing root Compose include `- t4/docker-compose.yaml` and merge the values from `.env.example` into the root `.env`. Do not overwrite other services or secrets. Default: Gemma GPU 2, Nemotron GPU 1. Confirm GPU 2 is free and authorized with `nvidia-smi`.

```bash
cd ~/uni_app
podman compose config --quiet
podman compose build t4-gemma
podman compose up -d --no-build --force-recreate t4-gemma
podman compose logs -f --tail=80 t4-gemma
```

Build once; no vLLM build or CUDA compilation is performed by this Dockerfile. The first model startup may download Google's GGUF weights into the existing Gemma GGUF cache. `Ctrl+C` exits logs only. Check `serve status` for `RUNNING` and `HEALTHY` before inference. The `health` route goes through a ready Ray replica.

```bash
podman compose exec t4-gemma ray status
podman compose exec t4-gemma serve status
curl -fsS --max-time 10 http://127.0.0.1:8890/health
curl -fsS --max-time 10 http://127.0.0.1:8890/v1/models
curl -sS --max-time 120 http://127.0.0.1:8890/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma","messages":[{"role":"user","content":"Explain gravity in one sentence."}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

Streaming: add `"stream":true` to the JSON and use `curl -N`. Open WebUI can continue using `http://gemma:8890/v1` within the Compose network and `http://nemotron:8891/v1` for guardrails. Existing Nemotron config is unchanged; do not restart it unnecessarily.

## Enable 1 -> 2 replica autoscaling when another GPU is free

Default one GPU means max replicas = 1. Do not give Ray a GPU shared with Nemotron or another process. To enable the optional second GPU, replace only the T4 entry in the root Compose `include:` list with the documented Compose long syntax:

```yaml
  - path:
      - t4/docker-compose.yaml
      - t4/two-gpu.yaml
```

Keep all other includes. Set `T4_GEMMA_GPU_2` in root `.env` to a distinct, authorized, free physical GPU (not GPU 1 while Nemotron uses it). Then run:

```bash
podman compose config --quiet
podman compose config --format json | jq '.services["t4-gemma"] | {devices, replicas: .environment.T4_GEMMA_REPLICAS}'
```

Verify two distinct device entries and `replicas: "2"` before starting. If your Compose provider does not merge the CDI device list as expected, do not start; add the second device line directly to `t4/docker-compose.yaml` and set `T4_GEMMA_REPLICAS: "2"` there instead of using the override. Then recreate only Gemma:

```bash
podman compose up -d --force-recreate --no-build t4-gemma
podman compose exec t4-gemma ray status
podman compose exec t4-gemma serve status
```

Ray starts with one replica and targets one ongoing request per replica (two can be admitted, with one native inference slot). Sustained demand can start the second replica; the configured upscale delay is 10 seconds and downscale delay is 300 seconds. These are decision delays, not model loading times. Either GPU may get the first replica or survive downscaling. The GPU pool is fixed at container startup; Ray does not monitor free VRAM or acquire GPUs from other workloads. Test with sustained concurrent requests only after one replica is healthy, and watch `serve status` plus `nvidia-smi`. Verify GPU memory is released after downscaling. Each replica has its own 8192-token context and one llama.cpp slot; tune later based on measurements.

## Files / limits

- `Dockerfile`: installs Ray Serve on top of the unchanged official CUDA 12 llama.cpp image.
- `docker-compose.yaml`: GPU assignment, networking, model cache and startup.
- `serve.yaml`: Ray's native HTTP config.
- `app.py`: integration only; native Ray decorator contains autoscaling settings. Editing the mounted app/config requires a Gemma restart, not a build. GPU changes require recreation.
- `two-gpu.yaml`: optional device/count override. No extra worker containers.

This is a test deployment, not a GPU-validated production release. Python and YAML syntax can be tested locally; actual model readiness, tool calls, streaming, performance and scale-up/down require Tyrone. Ray's native worker process-group cleanup is enabled as a fallback for crashed replicas; normal teardown uses the adapter's process termination. Host port stays loopback; internal network is trusted. No custom auth is provided. The pinned upstream llama.cpp release is the one used for your working Nemotron; the Gemma GGUF still needs a runtime test. No guarantee of latency or exact GPU order.

## Official references

- https://docs.ray.io/en/latest/serve/autoscaling-guide.html
- https://docs.ray.io/en/latest/serve/resource-allocation.html
- https://docs.ray.io/en/latest/serve/http-guide.html
- https://docs.ray.io/en/latest/core/user-spawn-processes.html
- https://docs.ray.io/en/latest/serve/api/cli.html
- https://github.com/ggml-org/llama.cpp/blob/b12282/.devops/cuda.Dockerfile
- https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf
- https://docs.docker.com/reference/compose-file/include/
- https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html
