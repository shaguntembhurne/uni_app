FROM ghcr.io/ggml-org/llama.cpp:server-cuda

ARG GEMMA_RAY_VERSION

USER root

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    python3 \
    python3-venv \
    python3-pip \
    curl && \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv

ENV PATH="/opt/venv/bin:${PATH}"

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    "ray[serve,default]==${GEMMA_RAY_VERSION}" \
    httpx

WORKDIR /opt/gemma

COPY app.py gemma.sh serve.yaml start.sh ./

RUN chmod +x gemma.sh start.sh

ENV LLAMA_SERVER=/app/llama-server
ENV PYTHONPATH=/opt/gemma
ENV RAY_USAGE_STATS_ENABLED=0

EXPOSE 8890

HEALTHCHECK --interval=30s --timeout=10s \
    --start-period=180s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8890/health || exit 1

ENTRYPOINT ["/bin/bash", "/opt/gemma/start.sh"]