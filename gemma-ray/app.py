"""One native llama-server per Ray Serve replica (Linux, one GPU each)."""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
from ray import serve
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

# Set Linux parent-death signal in the child, not in preexec_fn (unsafe with
# threaded Ray workers). exec preserves the signal across bash/llama-server.
_CHILD = """
import ctypes, os, signal, sys
parent = int(sys.argv[1])
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), 'prctl failed')
if os.getppid() != parent:
    sys.exit(1)
os.execv('/bin/bash', ['/bin/bash', sys.argv[2]])
"""

_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
        "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length"}
_ALLOWED = {"/health", "/v1/models", "/v1/chat/completions", "/v1/completions"}


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def headers_without_hop(headers):
    connection = headers.get("connection", "")
    blocked = _HOP | {part.strip().lower() for part in connection.split(",")}
    return {k: v for k, v in headers.items() if k.lower() not in blocked}


@serve.deployment(name="GemmaReplica")
class GemmaReplica:
    def __init__(self):
        self.proc = None
        self.client = None
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not gpu or len(gpu.split(",")) != 1:
            raise RuntimeError(f"Expected exactly one Ray-assigned GPU; got {gpu!r}")
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        env = os.environ.copy()
        env.update(GEMMA_HOST="127.0.0.1", GEMMA_PORT=str(self.port))
        script = Path(__file__).resolve().with_name("gemma.sh")
        print(f"Starting llama-server on GPU {gpu}, internal port {self.port}", flush=True)
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-c", _CHILD, str(os.getpid()), str(script)],
                env=env,
            )
            deadline = time.monotonic() + 120
            with httpx.Client(timeout=2, trust_env=False) as probe:
                while time.monotonic() < deadline:
                    if self.proc.poll() is not None:
                        raise RuntimeError(f"llama-server exited: {self.proc.returncode}")
                    try:
                        response = probe.get(self.base + "/health")
                        if response.status_code == 200 and response.json().get("status") == "ok":
                            break
                    except (httpx.HTTPError, ValueError):
                        pass
                    time.sleep(0.25)
                else:
                    raise TimeoutError("llama-server not ready after 120 seconds")
            self.client = httpx.AsyncClient(
                base_url=self.base,
                timeout=httpx.Timeout(600.0, connect=5.0),
                trust_env=False,
            )
            print(f"llama-server READY: GPU {gpu}, port {self.port}", flush=True)
        except BaseException:
            self.stop_child()
            raise

    def stop_child(self):
        proc = getattr(self, "proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    async def check_health(self):
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("llama-server stopped")

    async def __call__(self, request: Request):
        path = request.url.path
        if path not in _ALLOWED:
            return JSONResponse({"error": "Endpoint not supported"}, status_code=404)
        if request.method not in {"GET", "POST"}:
            return JSONResponse({"error": "Method not supported"}, status_code=405)
        headers = headers_without_hop(request.headers)
        headers["accept-encoding"] = "identity"
        upstream = self.client.build_request(
            request.method, path, params=request.query_params.multi_items(),
            headers=headers, content=await request.body(),
        )
        try:
            result = await self.client.send(upstream, stream=True)
        except httpx.TimeoutException:
            return JSONResponse({"error": "llama-server timed out"}, status_code=504)
        except httpx.HTTPError:
            return JSONResponse({"error": "llama-server unavailable"}, status_code=502)
        out_headers = headers_without_hop(result.headers)
        # Preserve SSE chunking, status codes and content type, including tool calls.
        if "text/event-stream" in result.headers.get("content-type", "").lower():
            async def chunks():
                try:
                    async for chunk in result.aiter_raw():
                        yield chunk
                finally:
                    await result.aclose()
            return StreamingResponse(chunks(), status_code=result.status_code,
                                     headers=out_headers,
                                     background=BackgroundTask(result.aclose))
        try:
            body = await result.aread()
            # httpx decodes content encodings when reading non-streaming responses.
            out_headers.pop("content-encoding", None)
            return Response(body, status_code=result.status_code, headers=out_headers)
        finally:
            await result.aclose()

    async def __del__(self):
        try:
            if getattr(self, "client", None) is not None:
                await self.client.aclose()
        finally:
            self.stop_child()


app = GemmaReplica.bind()
