# University Project — MCP-Based AI Application

## 1. Project Overview

A domain-restricted AI application developed as a university project, exclusively for interacting with the data.gov.in MCP server.

NeMo Guardrails uses NVIDIA Nemotron for content safety and topic control. Approved queries are forwarded to Gemma for inference and MCP tool execution.

## 2. Architecture

```text
User / Promptfoo
       |
       v
Open WebUI (8080) --------> Pipelines (9099)
       |                           |
       v                           v
NeMo Guardrails              MLflow (5000)
       |
       +--> Nemotron (8891)
       |    Content Safety
       |    Topic Control
       |
       v
Gemma (8890)
       |
       v
data.gov.in MCP Server
       |
       v
Final Response
```

- **MLflow:** Observability, evaluation, prompt management and experiment tracking.
- **Promptfoo:** Red teaming, security testing and regression testing.

## 3. Services & Configuration

| Service | Port | GPU | Runtime |
|---|---|---|---|
| Open WebUI | 8080 | CPU | Python / Node.js |
| Gemma | 8890 | GPU 2 | llama.cpp |
| Nemotron | 8891 | GPU 0 | Ollama |
| MLflow | 5000 | CPU | Python |
| MCP Server | 8000* | CPU | FastMCP |
| Pipelines | 9099* | CPU | Python |
| Promptfoo UI | 15500* | CPU | Node.js |

*Default/planned ports; verify actual configuration.*

**Server:** Tyrone

**Repository:** https://github.com/shaguntembhurne/uni_app

### Model Details

| Model | Configuration |
|---|---|
| Gemma | Gemma 4 12B QAT Q4_K_XL |
| Nemotron | Content Safety Reasoning 4B Q4_K_M |
| Gemma context | 40960 tokens |
| Nemotron context | 4096 tokens |
| Nemotron keep-alive | Unlimited |
| Nemotron Flash Attention | Enabled |

### Model Storage

```text
Gemma:    /home/adwait/models/gemma4-12B/
Nemotron: $HOME/models/ollama/
```

Model weights are mounted into containers, not included in Docker images.

## 4. Project Structure

```text
owui/
├── README.md
├── docker-compose.yml
├── open-webui/
│   ├── Dockerfile
│   ├── backend/
│   └── src/
└── sh_files/
    ├── Dockerfile.gemma
    ├── Dockerfile.nemotron
    ├── Dockerfile.mlflow
    ├── start_gemma.sh
    └── start_nemotron.sh
```

The shell scripts are retained for non-Docker model deployment.

## 5. Quick Start — Docker Compose

Requires Docker, Docker Compose and NVIDIA Container Toolkit.

Stop existing conflicting services before launching.

```bash
cd ~/owui

docker compose config
docker compose up -d --build
```

Starts Gemma, Nemotron, Open WebUI and MLflow using their respective Dockerfiles.

```bash
docker compose ps                        # Status
docker compose logs -f                   # All logs
docker compose logs -f gemma             # Individual logs
docker compose stop                      # Stop all
docker compose start                     # Start all
docker compose down                      # Remove containers
docker compose restart nemotron          # Restart service
docker compose up -d --build nemotron    # Rebuild service
```

MCP, Pipelines and Promptfoo are managed separately until added to Compose.

## 6. Manual Docker Deployment

Use these commands if running services individually instead of Docker Compose. Do not use both deployment methods simultaneously.

### Gemma — 8890 | GPU 2

```bash
cd ~/owui/sh_files

docker build -f Dockerfile.gemma -t gemma-server .

docker run -d \
  --name gemma \
  --restart unless-stopped \
  --gpus '"device=2"' \
  -p 127.0.0.1:8890:8890 \
  -v /home/adwait/models/gemma4-12B:/models:ro \
  gemma-server
```

### Nemotron — 8891 | GPU 0

```bash
cd ~/owui/sh_files

docker build -f Dockerfile.nemotron -t nemotron-server .

docker run -d \
  --name nemotron \
  --restart unless-stopped \
  --gpus '"device=0"' \
  -p 127.0.0.1:8891:8891 \
  -v "$HOME/models/ollama:/models" \
  nemotron-server
```

### Open WebUI — 8080

```bash
cd ~/owui/open-webui

docker build -t uni-open-webui .

docker run -d \
  --name open-webui \
  --restart unless-stopped \
  --network host \
  -v open-webui-data:/app/backend/data \
  uni-open-webui
```

### MLflow — 5000

```bash
cd ~/owui/sh_files

docker build -f Dockerfile.mlflow -t mlflow-server .

docker run -d \
  --name mlflow \
  --restart unless-stopped \
  -p 127.0.0.1:5000:5000 \
  -v mlflow-data:/mlflow \
  mlflow-server
```

## 7. Nemotron Preloading

Run after Nemotron starts or restarts to avoid cold-start latency.

```bash
curl -fsS http://127.0.0.1:8891/api/generate \
  -H "Content-Type: application/json" \
  -d '{"model":"hf.co/klnstpr/Nemotron-Content-Safety-Reasoning-4B-Q4_K_M-GGUF:Q4_K_M","keep_alive":-1,"stream":false}'
```

## 8. Endpoints & Health Checks

### Endpoints

| Service | URL |
|---|---|
| Open WebUI | http://127.0.0.1:8080 |
| Gemma API | http://127.0.0.1:8890/v1 |
| Nemotron API | http://127.0.0.1:8891/v1 |
| MLflow Tracking URI | http://127.0.0.1:5000 |

### Health Checks

```bash
curl http://127.0.0.1:8890/health
curl http://127.0.0.1:8891/api/tags
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:5000/health
```

## 9. MCP Server — data.gov.in

Provides intelligent access to Indian government datasets.

- Semantic search using all-MiniLM-L6-v2 and FAISS.
- Multi-query dataset discovery.
- Dataset inspection, retrieval and filtering.
- Automatic pagination up to 100,000 records.
- Multi-dataset analysis.

**Workflow:** Search → Inspect → Download/Filter → Analyze.

**Note:** Semantic search depends on a precomputed metadata registry. New datasets missing from the registry can still be accessed using their resource IDs.

Uses the existing Dockerfile inside mcp_data_gov_in/.

Configuration: Set DATA_GOV_API_KEY in mcp_data_gov_in/.env.

Build and launch:

cd ~/owui

docker compose up -d --build mcp
docker compose logs -f mcp

Endpoint: http://127.0.0.1:8000/mcp

Service management:

docker compose start mcp
docker compose stop mcp
docker compose restart mcp


## 10. LLMOps & Security Testing

| Tool | Purpose |
|---|---|
| MLflow | Observability, evaluation, prompt management, experiment tracking |
| Open WebUI Pipelines | Connect Open WebUI to MLflow |
| Promptfoo | Red teaming, jailbreak testing, guardrail evaluation |
| NeMo Guardrails | Content safety and topic-control enforcement |

Promptfoo must target the guarded Open WebUI application, not Gemma directly.

Detailed guardrail traces, MCP tool traces and Promptfoo result logging require additional instrumentation.

## 11. Development & Deployment Workflow

**MacBook — Development:**

```bash
cd ~/owui

git add -A
git commit -m "Describe changes"
git push origin main
```

**Tyrone — Deployment:**

```bash
cd ~/owui

git pull origin main
docker compose up -d --build
```

Rebuild only a modified service:

```bash
docker compose up -d --build nemotron
```

Open WebUI Functions created in the Admin Panel are stored in its database, not automatically tracked by Git.

## 12. Docker Command Reference

```bash
docker images                    # List images
docker ps                        # Running containers
docker ps -a                     # All containers
docker logs -f <name>             # Live logs
docker logs --tail 50 <name>      # Recent logs
docker start <name>               # Start
docker stop <name>                # Stop
docker restart <name>             # Restart
docker rm <name>                  # Remove stopped container
docker stats                     # Resource monitoring
nvidia-smi                       # GPU status
watch -n 1 nvidia-smi             # Live GPU monitoring
ss -lntp                         # Occupied ports
```

**Ctrl+C exits live logs without stopping containers.**

## 13. Configuration & Troubleshooting

| Issue | Solution |
|---|---|
| Port occupied | Change host port and update API connection |
| Change GPU | Change GPU device ID and recreate container |
| Dockerfile modified | Rebuild image and recreate container |
| Model slow after restart | Preload Nemotron |
| Cannot access localhost models | Verify Open WebUI host networking |
| Missing Open WebUI Functions | Restore existing database/data volume |
| Container not running | Check `docker ps -a` and logs |

### Persistent Storage

- `open-webui-data`: Open WebUI accounts, chats, Functions and settings.
- `mlflow-data`: MLflow database, experiments and artifacts.
- Model directories: Existing model weights.

When migrating from standalone Docker to Compose, reuse existing volumes to preserve data. Compose may otherwise create project-prefixed volumes.

Never delete data volumes unless intentionally resetting the application. Back up existing Open WebUI data before migration.

### Reminders

- Build images once; start/stop containers afterwards.
- No tmux required for Docker containers.
- Keep API keys and credentials out of Git.
- Do not terminate other users' processes on Tyrone.

## Non-Docker Deployment (tmux)

**Current deployment method:** Docker access is restricted on Tyrone. All services run independently through tmux using `start_all.sh`.

### Services & Ports

| Service | Port | GPU | tmux Session |
|---|---|---|---|
| Gemma | 8890 | 2 | gemma |
| Nemotron | 8891 | 2 | nemotron |
| Open WebUI Backend | 8080 | CPU | owui_backend |
| Open WebUI Frontend | 5173 | CPU | owui_frontend |
| MLflow | 5000 | CPU | mlflow |
| MCP | 8000 | CPU | mcp |

### Launch All Services

```bash
cd ~/uni_app
bash start_all.sh
```

### Management

```bash
tmux ls                         # List sessions
tmux attach -t gemma             # View logs
tmux kill-session -t gemma       # Stop specific service
nvidia-smi                      # GPU usage
ss -lntp                        # Active ports
```

Detach from tmux: `Ctrl+B`, then `D`.

### Endpoints

- Open WebUI: `http://127.0.0.1:5173`
- Backend: `http://127.0.0.1:8080`
- Gemma: `http://127.0.0.1:8890/v1`
- Nemotron: `http://127.0.0.1:8891/v1`
- MLflow: `http://127.0.0.1:5000`
- MCP: `http://127.0.0.1:8000/mcp`

### Persistent Storage

- Open WebUI: `~/.local/share/uni-app/open-webui-data/`
- MLflow: `~/.local/share/uni-app/mlflow/`
- MCP assets: `~/uni_app/mcp_data_gov_in/data/`

### Deployment Differences

| Configuration | tmux | Docker |
|---|---|---|
| Launch | `bash start_all.sh` | `docker compose up -d --build` |
| Open WebUI access | Port 5173 | Port 8080 |
| Frontend and backend | Separate processes | Single container |
| Logs | `tmux attach -t <name>` | `docker compose logs -f` |

**Do not run both deployment methods simultaneously because their ports will conflict.**
