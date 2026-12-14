"""Ray Serve adapter for the unchanged official llama-server executable."""
import os
import socket
import subprocess
import time

import httpx
from ray import serve
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse


@serve.deployment(
    ray_actor_options={"num_gpus": 1, "num_cpus": 4},
    max_ongoing_requests=2,
    autoscaling_config={
        "min_replicas": 1,
        "initial_replicas": 1,
        "max_replicas": int(os.getenv("T4_GEMMA_REPLICAS", "1")),
        "target_ongoing_requests": 1,
        "upscale_delay_s": 10,
        "downscale_delay_s": 300,
    },
    graceful_shutdown_timeout_s=30,
)
class Gemma:
    def __init__(self):
        # Ray supplies CUDA_VISIBLE_DEVICES; the child inherits it unchanged.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        print("Starting llama-server on Ray GPU:", os.getenv("CUDA_VISIBLE_DEVICES"), flush=True)
        self.proc = subprocess.Popen([
            "/app/llama-server", "--host", "127.0.0.1", "--port", str(port),
            "--hf-repo", "google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0",
            "--hf-file", "gemma-4-12b-it-qat-q4_0.gguf",
            "--alias", "gemma", "--ctx-size", os.getenv("GEMMA_CONTEXT", "8192"),
            "--parallel", "1", "--threads", "4", "--n-gpu-layers", "99",
            "--jinja", "--no-mmproj",
        ], cwd="/app")
        try:
            with httpx.Client(timeout=2, trust_env=False) as client:
                deadline = time.monotonic() + 900
                while time.monotonic() < deadline:
                    self.check_health()
                    try:
                        if client.get(self.url + "/health").status_code == 200:
                            return
                    except httpx.RequestError:
                        pass
                    time.sleep(1)
            raise RuntimeError("llama-server did not become ready within 900 seconds")
        except BaseException:
            self.__del__()
            raise

    def check_health(self):
        if self.proc.poll() is not None:
            raise RuntimeError(f"llama-server exited: {self.proc.returncode}")

    async def __call__(self, request: Request):
        # Forward inference requests, including native SSE, without changing prompts.
        path = request.url.path
        if path not in {"/health", "/v1/models", "/v1/chat/completions", "/v1/completions",
                        "/tokenize", "/detokenize", "/apply-template"}:
            return Response(status_code=404)
        client = httpx.AsyncClient(timeout=httpx.Timeout(300, connect=5), trust_env=False)
        try:
            req = client.build_request(
                request.method, self.url + path,
                params=request.query_params.multi_items(), content=await request.body(),
                headers={"content-type": request.headers.get("content-type", "application/json")},
            )
            upstream = await client.send(req, stream=True)
        except BaseException:
            await client.aclose()
            raise
        headers = {"content-type": upstream.headers.get("content-type", "application/json")}
        if "text/event-stream" not in headers["content-type"]:
            try:
                return Response(await upstream.aread(), status_code=upstream.status_code, headers=headers)
            finally:
                await upstream.aclose()
                await client.aclose()

        async def stream():
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await upstream.aclose()
                await client.aclose()

        return StreamingResponse(stream(), status_code=upstream.status_code, headers=headers)

    def __del__(self):
        # Graceful downscaling releases the model's GPU memory.
        proc = getattr(self, "proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


app = Gemma.bind()
