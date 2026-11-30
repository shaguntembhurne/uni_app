# University Project — MCP-Based AI Application

## Description

A domain-restricted AI application developed as a university project, designed exclusively for interacting with the data.gov.in MCP server.

NVIDIA Nemotron handles content safety and topic control, ensuring that only MCP-related queries are forwarded to Gemma.

## Model Deployment

| Model | Port | Purpose |
|---|---|---|
| Gemma | `8890` | Main LLM |
| NVIDIA Nemotron | `8891` | Content safety and topic control |

## MCP Server — data.gov.in

Provides intelligent access to Indian government datasets through:

- Semantic search using all-MiniLM-L6-v2 and FAISS.
- Multi-query dataset discovery.
- Dataset inspection, retrieval and filtering.
- Automatic pagination up to 100,000 records.
- Multi-dataset analysis.

**Note:** Semantic search depends on a precomputed metadata registry. Newly published datasets that are not reflected in the registry can still be accessed directly using their resource IDs.

## Docker Setup

### Gemma — Port 8890 | GPU 2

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

docker logs -f gemma
```

### Nemotron — Port 8891 | GPU 0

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

docker logs -f nemotron
```

**Preload model:**

```bash
curl -fsS http://127.0.0.1:8891/api/generate \
  -H "Content-Type: application/json" \
  -d '{"model":"hf.co/klnstpr/Nemotron-Content-Safety-Reasoning-4B-Q4_K_M-GGUF:Q4_K_M","keep_alive":-1,"stream":false}'
```

### Open WebUI — Port 8080

```bash
cd ~/owui/open-webui

docker build -t uni-open-webui .

docker run -d \
  --name open-webui \
  --restart unless-stopped \
  --network host \
  -v open-webui-data:/app/backend/data \
  uni-open-webui

docker logs -f open-webui
```

### Common Commands

```bash
docker images                    # Built images
docker ps                        # Running containers
docker ps -a                     # All containers
docker logs -f <name>             # Live logs
docker start <name>               # Start
docker stop <name>                # Stop
docker restart <name>             # Restart
docker rm <name>                  # Remove stopped container
docker stats                     # Resource usage
watch -n 1 nvidia-smi             # GPU monitoring
```

### Start / Stop All

```bash
docker start gemma nemotron open-webui
docker stop gemma nemotron open-webui
```

### Health Checks

```bash
curl http://127.0.0.1:8890/health
curl http://127.0.0.1:8891/api/tags
curl http://127.0.0.1:8080/health
```

### Notes

- Build and run once; use start/stop afterwards.
- Ctrl+C exits logs without stopping containers.
- Change `device=0` to select another GPU when recreating a container.
- Stop existing services before launching Docker.
- Mount existing Open WebUI data if retaining previous Functions and settings; otherwise the new volume starts fresh.
- Preload Nemotron after restarting.
- Rebuild and recreate containers after code or Dockerfile changes.
