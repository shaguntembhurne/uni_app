ARG LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda12-b12282
FROM ${LLAMA_IMAGE}

# Keep the upstream llama-server executable and CUDA libraries unchanged.
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/ray-venv \
    && /opt/ray-venv/bin/pip install --no-cache-dir 'ray[serve]==2.60.0' 'httpx==0.28.1'
ENV PATH=/opt/ray-venv/bin:$PATH
ENV PYTHONPATH=/opt/ray-llama
WORKDIR /opt/ray-llama
HEALTHCHECK NONE
ENTRYPOINT []
