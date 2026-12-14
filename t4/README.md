# T4: native inference only

Two official container images, no builds, Ray, Python patches, custom chat templates, startup scripts or worker containers. The default is a clean vLLM baseline; the optional llama.cpp configuration is a separate replacement, not another service to start alongside vLLM.

**Known blocker:** stock vLLM has a reported Turing shared-memory kernel failure for this exact Gemma 4 12B checkpoint. Upstream PR #39018 is still open when checked on 2026-12-14. vLLM generally supports T4 but this is model-specific. The v0.29.0-cu129 image is pinned to the previous base version for a controlled test, not asserted to contain an upstream fix. Eager mode removes graph/compile startup overhead but does not fix this kernel limitation. If you see `OutOfResources: shared memory`, use the optional official llama.cpp configuration instead of editing library code. No GPU runtime test was performed on Tyrone.

## Install into the existing repo

On Tyrone, before pulling the replacement folder, from `~/uni_app`:

```sh
podman compose stop t4-gemma
podman compose ps -a
```

If old `t4-gemma-worker-1` or `t4-gemma-worker-2` containers still exist, stop/remove only those old worker containers using their exact names from `podman ps -a` (or the old Compose service definitions if still present). Do not stop other users' processes, run `down -v`, or prune volumes. Leave Nemotron, MCP, Langfuse and Open WebUI alone. Inspect `git status --short` before pulling. On your Mac replace the old `t4/` folder with this one (not merge), commit and push; pull on Tyrone after preserving local edits. Root Compose keeps `include: - t4/docker-compose.yaml` and all other includes. Do not include the optional llama YAML at the same time.

Update only these values in your existing root `.env`:

```dotenv
COMPOSE_PROFILES=t4
T4_GEMMA_GPU_1=nvidia.com/gpu=2
T4_NEMOTRON_GPU=nvidia.com/gpu=1
```

Remove the obsolete `T4_GEMMA_GPU_2` (ignored by this config). Preserve all other app configuration and secrets. Make sure GPU 2 is free and authorized for your use; 90% vLLM requested 13.11 GiB of free VRAM in the previous logs. Do not enable `gpu` and `t4` together. GPU 1 is for Nemotron only. GPU 0/3 are not assigned here.

## Start the native vLLM test

```sh
cd ~/uni_app
export PATH="$HOME/local-nft/bin:$PATH"
nvidia-smi
podman compose config --quiet
podman compose pull t4-gemma
podman compose up -d --force-recreate t4-gemma
podman compose logs -f --tail=80 t4-gemma
```

No `build` command. No Ray. Existing Hugging Face cache volume is reused if the Compose project name is unchanged. Gemma uses the official image's entrypoint and its bundled upstream tool chat template. FP16 for T4, 8192 context, 90% VRAM, at most four sequences per scheduling iteration, text-only, eager execution for the first test. All are documented vLLM arguments; no attention backend override. Eager mode may reduce warm throughput; remove that flag only if you want to benchmark native graph/compile mode after a successful test. Gemma is not configured to restart automatically during this baseline test so a fatal kernel error does not loop.

Nemotron is unchanged except its default GPU is now 1. If it is already running on GPU 1, do not restart it. Otherwise, after confirming GPU availability:

```sh
podman compose up -d t4-nemotron
```

## Verify actual generation (not merely startup)

```sh
curl -fsS http://127.0.0.1:8890/health
curl -fsS http://127.0.0.1:8890/v1/models
curl -sS --fail-with-body --max-time 180 -w '\nHTTP %{http_code} | %{time_total}s\n' \
  http://127.0.0.1:8890/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma","messages":[{"role":"user","content":"Explain gravity in one sentence."}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

A health response alone does not prove that the first attention kernel can execute. Check for an actual generated response. For GPU use: `watch -n 1 nvidia-smi`. Check throughput in vLLM logs or benchmark with its built-in `vllm bench serve` CLI. Verify tool calls and Nemotron custom-policy rendering with your existing tests before reconnecting normal application traffic. The OpenAI-compatible aliases remain `gemma:8890` and `nemotron:8891` inside the Compose network. Host ports default to 127.0.0.1. Native vLLM supports concurrent requests via batching; this configuration does not add GPU replicas automatically.

## If stock vLLM fails on the T4 attention kernel

Do not patch anything. Use Google's official Gemma 4 12B QAT Q4_0 GGUF with the official llama.cpp CUDA 12 image. This is a different serialization/quantization from the compressed-tensors checkpoint, not the identical file. It may download weights into a separate persistent cache. The alternate Compose file keeps Nemotron and both API names/ports intact. Switch from the repo root:

```sh
podman compose stop t4-gemma
cp t4/docker-compose.yaml t4/docker-compose.vllm.yaml
cp t4/docker-compose.llama.yaml t4/docker-compose.yaml
podman compose config --quiet
podman compose pull t4-gemma
podman compose up -d --force-recreate t4-gemma
podman compose logs -f --tail=80 t4-gemma
```

Run the same generation test. llama.cpp uses its native GGUF chat template via `--jinja`; test MCP tool calls separately because parsing and response details differ by engine. The fallback defaults to one parallel slot for the full 8192 context; do not assume 8192 tokens per slot if you increase `--parallel` without changing total context. No automatic GPU replica scaling in this version either. To revert, stop Gemma, copy `t4/docker-compose.vllm.yaml` back to `t4/docker-compose.yaml` and recreate Gemma. Keep only one active Gemma backend per port and GPU.

## Sources

- Official vLLM container: https://docs.vllm.ai/en/stable/deployment/docker/
- Pinned engine arguments: https://docs.vllm.ai/en/v0.29.0/configuration/engine_args/
- Official Gemma 4 serving recipe: https://docs.vllm.ai/projects/recipes/en/stable/Google/Gemma4.html
- Known Turing limitation and exact checkpoint report: https://github.com/vllm-project/vllm/pull/39018 and https://github.com/vllm-project/vllm/issues/57712
- Official NVIDIA CDI for Podman: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html
- Official Compose devices: https://docs.docker.com/reference/compose-file/services/#devices
- Official llama.cpp containers: https://github.com/ggml-org/llama.cpp/blob/master/docs/docker.md
- Official llama.cpp server flags: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Google compressed-tensors weights: https://huggingface.co/google/gemma-4-12B-it-qat-w4a16-ct
- Google GGUF weights: https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf
