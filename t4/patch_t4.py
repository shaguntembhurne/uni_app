"""Turing-only workaround for the vLLM 0.29.0 Triton attention kernel.
References: vllm-project/vllm#57712 and #38918.
Fail at build time if the expected source layout has changed.
"""
from importlib.util import find_spec
from pathlib import Path

path = Path(find_spec("vllm").origin).parent / "v1/attention/ops/triton_unified_attention.py"
source = path.read_text()
marker = "    if tuned_large_head:\n        TILE_SIZE_PREFILL = 128\n"
patch = """
    # T4_COMPAT: constrain both attention paths to the Turing smem budget.
    if head_size >= 512 and q.element_size() == 2:
        TILE_SIZE_PREFILL = min(TILE_SIZE_PREFILL, 16)
        TILE_SIZE_DECODE = min(TILE_SIZE_DECODE, 16)
        launch_num_stages = 1
"""
if "# T4_COMPAT:" not in source:
    if source.count(marker) != 1:
        raise RuntimeError(f"Unexpected vLLM attention source layout: {path}")
    source = source.replace(marker, marker + patch, 1)
    compile(source, str(path), "exec")
    path.write_text(source)
print(f"T4 attention workaround installed: {path}")
