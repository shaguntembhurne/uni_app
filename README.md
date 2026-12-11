# uni_app

A local and server-hosted AI app: Open WebUI connects to model APIs and the data.gov.in MCP server; Langfuse provides tracing and storage.

## Architecture

```text
Browser
  └─ Open WebUI :8080 ──┬── Gemma :8890/v1 (GPU profile)
                        ├── Nemotron :8891/v1 (GPU profile)
                        ├── MCP :8000/mcp
                        └── Langfuse :3000
                                └─ Postgres / ClickHouse / Redis / MinIO
```

Services use the shared Compose network. Configure the model and MCP connections in Open WebUI to use the service-name URLs above, not `localhost`.

## Repository map

| Path | Purpose |
|---|---|
| `docker-compose.yaml` | Main stack and included Compose projects |
| `gemma/` | vLLM image, Ray Serve config, four MIG workers and scaling |
| `nemotron/` | vLLM service and CDI GPU assignment |
| `open-webui/` | Open WebUI source and Compose service |
| `langfuse/` | Langfuse upstream Git submodule and Compose stack |
| `mcp_data_gov_in/` | MCP server source and Docker build |
| `open_web_fucntions/` | Existing Open WebUI functions; unchanged |

Open WebUI and MCP are currently tracked as ordinary files in this repository. Langfuse is a submodule; clone with `--recurse-submodules`, or restore it with `git submodule update --init --recursive`.

## Services and endpoints

| Service | Host address / port | Internal URL or note |
|---|---|---|
| Open WebUI | `http://localhost:8080` | Container port `8080` |
| Gemma | `http://127.0.0.1:8890/v1` | `http://gemma:8890/v1`; GPU profile |
| Nemotron | `http://127.0.0.1:8891/v1` | `http://nemotron:8891/v1`; GPU profile |
| MCP | `http://localhost:8000/mcp` | `http://mcp:8000/mcp` |
| Langfuse | `http://localhost:3000` | `http://langfuse-web:3000` |
| MinIO | `http://localhost:9090` | S3 API; console at `http://127.0.0.1:9091` |
| Langfuse AI gateway | Port `3031` | Optional; requires gateway keys to serve requests |
| Ollama | Not published | Internal port `11434`; Open WebUI default |

Langfuse also publishes its worker on loopback `3030` and its database/cache ports on loopback (`5432`, `8123`, `9000`, `6379`). The Open WebUI default port in its included Compose file is `3000`, which conflicts with Langfuse. Set `OPEN_WEBUI_PORT=8080` as shown below.

## Environment

Copy `.env.example` to `.env` if needed; otherwise merge its settings into the existing file without overwriting local secrets. Replace the secret placeholders and set GPU device names for the server. Keep `.env` private and untracked.

| Variable(s) | Use |
|---|---|
| `OPEN_WEBUI_PORT` | Open WebUI host port; use `8080` to avoid Langfuse |
| `HF_TOKEN` | Optional Hugging Face token if model access requires it |
| `NEMOTRON_DEVICE`, `NEMOTRON_CONTEXT`, `NEMOTRON_GPU_MEMORY`, `NEMOTRON_BIND_ADDRESS`, `NEMOTRON_PORT` | Nemotron CDI device, context, memory fraction and host binding |
| `GEMMA_MIG_1`–`GEMMA_MIG_4` | Four distinct NVIDIA CDI device names, one per worker |
| `GEMMA_VLLM_IMAGE`, `GEMMA_HEAD_CPUS`, `GEMMA_WORKER_CPUS`, `GEMMA_SHM_SIZE`, `GEMMA_BIND_ADDRESS`, `GEMMA_PORT` | Gemma image and service settings |
| `NEXTAUTH_URL`, `SALT`, `ENCRYPTION_KEY`, `NEXTAUTH_SECRET`, `POSTGRES_PASSWORD`, `DATABASE_URL`, `CLICKHOUSE_PASSWORD`, `REDIS_AUTH`, `MINIO_ROOT_PASSWORD` | Langfuse URL, secrets and database connection; keep MinIO S3 secret values in sync with its root password |
| `LANGFUSE_LLM_CONNECTION_WHITELISTED_HOST` | Host allowed for Langfuse model connections; template uses `host.docker.internal` |

Generate Langfuse secrets before deployment (for example, `openssl rand -hex 32` for `ENCRYPTION_KEY` and `SALT`). Keep the `DATABASE_URL` password equal to `POSTGRES_PASSWORD`.

## Start, stop and monitor

Validate without pulling images or starting services:

```sh
docker compose --env-file .env.example config --quiet
docker compose --profile gpu --env-file .env.example config --quiet
```

On macOS, use the default profile for non-GPU services; GPU inference cannot run through this stack on macOS:

```sh
docker compose up -d mcp open-webui
```

On a Linux NVIDIA host with CDI configured, start the full stack:

```sh
docker compose --profile gpu up -d --build
docker compose --profile gpu ps
docker compose --profile gpu logs -f gemma
docker compose --profile gpu logs -f nemotron
docker compose --profile gpu down
```

`down` preserves named model and application volumes. Do not use `down -v` unless you intend to delete cached weights and service data.

## Gemma scaling and GPU allocation

- Four worker containers each receive one distinct MIG CDI device. Each model replica uses one GPU (`tensor_parallel_size: 1`); the Ray head has no GPU.
- Ray Serve keeps **1–4 model replicas** active (`min=1`, `initial=1`, `max=4`). It scales model replicas, not worker containers.
- The four workers and head stay running while the GPU profile is enabled. Weights are cached in the persistent `gemma-cache` volume shared by Gemma containers. Nemotron has its own persistent `nemotron-cache` volume.
- Nemotron receives the CDI device in `NEMOTRON_DEVICE`; reserve a device separate from the four Gemma assignments where hardware capacity requires it.
- The configured Gemma and Nemotron model IDs, precision, context, memory fraction and concurrency still need validation on the target GPUs. Do not treat the configured values as benchmarks.

## Smoke and load checks

Check model APIs after startup:

```sh
curl -fsS http://127.0.0.1:8890/v1/models
curl -fsS http://127.0.0.1:8891/v1/models
```

Send a small Gemma request:

```sh
curl -fsS http://127.0.0.1:8890/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma","messages":[{"role":"user","content":"Reply with one sentence."}],"max_tokens":64}'
```

Basic concurrent load to observe Ray Serve autoscaling (run on the NVIDIA host; direct model calls bypass application guardrails):

```sh
seq 1 8 | xargs -P 8 -I {} curl -fsS http://127.0.0.1:8890/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma","messages":[{"role":"user","content":"Summarize why datasets need metadata."}],"max_tokens":128}' \
  -o /dev/null
docker compose --profile gpu exec gemma serve status
```

Short requests may finish before a replica starts; use sustained representative traffic to assess scale-up and scale-down behavior.

## Deployment notes and server checks

- `.env.example` is a template, not runtime credentials. Change all Langfuse secrets and retain the generated `.env` only on the host.
- `docker compose config` checks Compose rendering only. It does not validate CDI device names, NVIDIA driver compatibility, model access, image builds or inference.
- Before enabling GPU services, verify `nvidia-smi -L`, `nvidia-ctk cdi list`, Compose support for CDI devices, and that all five device assignments are valid and distinct as intended. Podman is not installed in the current development environment; validate its Compose/CDI support on the target server.
- Validate the installed Ray/vLLM image pair, Gemma checkpoint and chat template, per-MIG memory fit, Ray replica placement, Nemotron model access, and Open WebUI guardrail/function connections on the server.
- The Gemma and Nemotron host APIs bind to loopback. Keep them private: direct model endpoints bypass the guarded Open WebUI request path.
- For remote Langfuse access, set `NEXTAUTH_URL` (and the gateway public URL if enabled) to the real origin and configure TLS; the template is for local access.
- Langfuse and MCP expose host ports; apply host firewall rules before making the server reachable beyond a trusted network.
- Open WebUI model settings and existing data live in its named volume. Back up persistent volumes before replacing or migrating deployments.
