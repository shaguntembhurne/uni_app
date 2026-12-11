ARG VLLM_IMAGE=vllm/vllm-openai:v0.29.0-cu129
FROM ${VLLM_IMAGE}

# Keep the CUDA/PyTorch stack supplied by the vLLM image.
RUN uv pip install --system "ray[llm]==2.60.0" "vllm==0.29.0" \
    && uv pip check \
    && python3 -c 'import importlib.metadata as m; assert m.version("ray") == "2.60.0"; assert m.version("vllm") == "0.29.0"'

WORKDIR /opt/gemma
RUN cp /vllm-workspace/examples/tool_chat_template_gemma4.jinja /opt/gemma/chat_template.jinja
COPY serve.yaml /opt/gemma/serve.yaml

# Replace vLLM's default entrypoint; Compose chooses head or worker commands.
ENTRYPOINT []
