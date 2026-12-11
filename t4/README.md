# Tyrone / Tesla T4 testing profile

This folder is additive. The existing `gpu` (H100) profile is unchanged.
Gemma uses Ray Serve and vLLM 0.29.0 with an experimental Turing attention workaround, FP16, 12,288 context and 1–2 replicas. Nemotron uses llama.cpp and the Q4_K_M GGUF checkpoint (not Ray). GPU 0 is Nemotron; GPUs 1 and 2 are Gemma workers. GPU 3 is not assigned.

## Mac: integrate

Extract the `t4/` folder into the repository root. Add one entry to the root Compose file's existing `include:` list:

```yaml
  - t4/docker-compose.yaml
```

Do not replace existing includes. In the root `.env.example`, optionally document these defaults:

```dotenv
# Enable t4 instead of gpu on Tyrone.
# COMPOSE_PROFILES=t4
T4_NEMOTRON_GPU=nvidia.com/gpu=0
T4_GEMMA_GPU_1=nvidia.com/gpu=1
T4_GEMMA_GPU_2=nvidia.com/gpu=2
```

Run `COMPOSE_PROFILES=t4 docker compose config --quiet` and validate the old profile with `COMPOSE_PROFILES=gpu docker compose config --quiet`. Commit the folder and root Compose change; do not commit `.env`.

## Tyrone: build and run

Before switching branches/pulling, inspect `git status --short` and preserve local changes. The Langfuse Redis and ClickHouse port edits are separate; do not overwrite them. Ensure you have permission to use the selected GPUs and that they are free (`nvidia-smi`).

From `~/uni_app` after pulling the new files:

```sh
export PATH="$HOME/local-nft/bin:$PATH"
# Stop only the previous model containers if they exist; leave base services running.
podman stop uni_app-gemma-worker-1-1 uni_app-gemma-worker-2-1 uni_app-gemma-1 nemotron
# Build the T4 image once.
COMPOSE_PROFILES=t4 podman compose --progress plain build t4-gemma
# Start only the new model services.
COMPOSE_PROFILES=t4 podman compose up -d --no-build t4-gemma t4-gemma-worker-1 t4-gemma-worker-2 t4-nemotron
```

The stop command can report missing containers if a previous deployment was not created. Verify the old GPU services are stopped before starting the new ones. Never run both GPU profiles together (same API ports and network aliases). For Tyrone's normal full startup, set `COMPOSE_PROFILES=t4` in root `.env` and run `podman compose up -d` after building the image. The Ray workers wait for the head themselves instead of relying on Podman's broken automatic health checks. The head's health check is diagnostic only. The base stack may still need its own manual health checks.

The T4 caches are separate persistent volumes; the first start may download weights again. Supply `HF_TOKEN` in the root `.env` if needed for model access; do not commit it. Nemotron image is pinned to a published CUDA 12 build; override `T4_LLAMA_IMAGE` if required. `T4_NEMOTRON_REPO` can select a different GGUF repo/quantization.

## Logs and smoke tests

```sh
COMPOSE_PROFILES=t4 podman compose logs -f --tail=100 t4-gemma t4-gemma-worker-1 t4-gemma-worker-2 t4-nemotron
```

Ctrl+C exits logs, not containers.

```sh
COMPOSE_PROFILES=t4 podman compose exec t4-gemma ray status
COMPOSE_PROFILES=t4 podman compose exec t4-gemma serve status
curl -fsS --max-time 10 http://127.0.0.1:8890/v1/models
curl -fsS --max-time 10 http://127.0.0.1:8891/v1/models
curl -fsS --max-time 120 http://127.0.0.1:8890/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"gemma","messages":[{"role":"user","content":"Explain gravity in one sentence."}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
curl -fsS --max-time 120 http://127.0.0.1:8891/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"nemotron","messages":[{"role":"user","content":"Hello"}],"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}'
```

Inside the shared Compose network the aliases are `gemma:8890` and `nemotron:8891`. If existing functions use host.docker.internal or hardcoded IPs, verify reachability from Open WebUI and use the service aliases if needed. The host ports default to loopback, not public exposure.

Before Promptfoo, verify that custom topic policy is actually inserted by the GGUF chat template:

```sh
curl -fsS http://127.0.0.1:8891/apply-template -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Write a Python function."}],"chat_template_kwargs":{"enable_thinking":false,"custom_policy":"POLICY_TEST_123: Programming requests are unsafe."}}' | jq -r '.prompt // .'
```

Check that the marker appears in the rendered policy position, then test allowed and blocked requests through Open WebUI. If the policy is not inserted, use the previously validated Nemotron chat template explicitly; do not treat red-team results as valid yet. The T4 quantized safety model may differ from the production model.

## Limitations

This is an experimental deployment, not a GPU-tested release. The patch targets the vLLM 0.29.0 source layout, fails on unexpected layout, and reduces prefill/decode tile sizes and pipeline stages for large heads. The exact Gemma 12B checkpoint, 12K KV-cache budget, and autoscaling still need runtime verification. The original vLLM image's known NCCL metadata conflict is left untouched, as in the successful Tyrone build. YAML and Python syntax can be checked without GPU hardware, but cannot prove inference works.

References:
- https://github.com/vllm-project/vllm/issues/57712
- https://github.com/vllm-project/vllm/issues/38918
- https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/v1/attention/ops/triton_unified_attention.py
- https://huggingface.co/mradermacher/Nemotron-3.5-Content-Safety-GGUF
- https://github.com/ggml-org/llama.cpp/blob/master/docs/docker.md
