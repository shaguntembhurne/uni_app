ARG VLLM_IMAGE=vllm/vllm-openai:v0.29.0-cu129
FROM ${VLLM_IMAGE}

# Preserve the CUDA/PyTorch/NCCL stack shipped with the base image.
RUN uv pip install --system "ray[llm]==2.60.0" "vllm==0.29.0" \
    && python3 -c 'import importlib.metadata as m; from packaging.version import Version; assert Version(m.version("ray")).public == "2.60.0"; assert Version(m.version("vllm")).public == "0.29.0"'

WORKDIR /opt/gemma
RUN cp /vllm-workspace/examples/tool_chat_template_gemma4.jinja /opt/gemma/chat_template.jinja
COPY patch_t4.py serve.yaml ./
RUN python3 patch_t4.py
ENTRYPOINT []
