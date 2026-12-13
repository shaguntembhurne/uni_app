# Rootless Kubernetes test — Tyrone

A small, isolated test project for Linux + rootless Podman. It validates the Kubernetes foundation before replacing Ray Serve. It does **not** deploy vLLM, Gemma, Nemotron, Open WebUI, MCP or Langfuse yet. Existing application containers and models are left alone.

## Run

Copy this folder into your Git repository, push it, then pull on Tyrone. From the folder:

```bash
bash run.sh
```

The script checks rootless Podman/cgroup v2/delegation, downloads Kind v0.33.0 and kubectl v1.37.0 into `.state/bin` with SHA-256 verification, creates a single-node cluster, tests Deployment/Service/DNS/HTTP and manual replica scaling, then queries GPU 0 from an ordinary Podman container and checks GPU visibility/resources in the Kind node. The API server is bound to localhost on a dynamically selected port; the kubeconfig is isolated in `.state/`.

No sudo, host config changes, shell profile changes, model downloads or compute workload on any GPU. Kind itself runs privileged *rootless* node containers, as required for nested containers; this is not a production security boundary. It consumes host CPU, disk and RAM and pulls container images. Run on a host where you are permitted to run a test cluster.

Expected successful core output:

```text
PASS: Kubernetes CPU deployment, networking and manual scaling.
PASS: Podman sees exactly GPU 0 (...)
NOT VERIFIED: nvidia-smi unavailable or failed inside node.
```

`NOT VERIFIED` for the node is normal for a plain Kind cluster. It is not proof that Kubernetes can allocate a GPU.

## Inspect or clean up

```bash
bash run.sh status
bash run.sh kubectl get pods -A
bash run.sh cleanup
```

Cleanup deletes only `uni-ai-rootless-cpu-test`; it never runs `podman stop -a`, prunes images or touches existing Ray/vLLM containers. Failed Kind creation retains its node for inspection. If a partial cluster is left, inspect and explicitly clean up before retrying. The isolated kubeconfig, logs and downloaded binaries must not be committed (`.state/` is ignored).

## Optional experimental GPU node test

Only after the basic cluster is working:

```bash
bash run.sh cleanup
bash run.sh gpu-node
```

This creates a **different** cluster, `uni-ai-rootless-gpu-test`. A project-local Podman shim adds a single CDI device (GPU 0's UUID) only when Kind creates that exact node. It relies on the Podman command layout in Kind v0.33.0 and is not an officially supported GPU-on-Kind setup. It does not change the system's Podman executable or configuration. The Kind node is privileged within the rootless user's permissions, so it is **not** guaranteed to restrict device visibility to GPU 0. The probe checks this and refuses to claim success if other GPUs are visible. It only queries GPU metadata, not CUDA compute; no model runs and no action is taken against GPU 3 or its existing process.

```bash
bash run.sh gpu-status
bash run.sh gpu-cleanup
```

A node seeing GPU 0 is only the first step. NVIDIA's normal device-plugin/runtime integration for Kubernetes is not configured by this project. NVIDIA's documented nvkind setup is Docker-based and requires host runtime configuration. Do not install GPU Operator or modify the shared host without permission. If the node probe passes, the next step is to evaluate a compatible NVIDIA device plugin and inner containerd CDI configuration. The manifest `manifests/gpu-test.yaml` is ready for the eventual test:

```bash
# Only after a working plugin/runtime has been separately configured in this test cluster:
bash run.sh gpu-test
```

This command refuses to run unless the node sees only GPU 0 and advertises exactly one `nvidia.com/gpu`. It then requests one GPU and checks the returned UUID. It is not a CUDA performance test, autoscaling test or production deployment. The normal `test` and experimental `gpu-node` commands do not install a plugin or submit the GPU workload.

## References

- Kind rootless setup: https://kind.sigs.k8s.io/docs/user/rootless/
- Kind v0.33.0 and node image: https://github.com/kubernetes-sigs/kind/releases/tag/v0.33.0
- Kind Podman provider source (shim assumption): https://github.com/kubernetes-sigs/kind/blob/v0.33.0/pkg/cluster/internal/providers/podman/provision.go
- NVIDIA CDI: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html
- NVIDIA nvkind: https://github.com/NVIDIA/nvkind
- NVIDIA device plugin: https://github.com/NVIDIA/k8s-device-plugin

## Validation

Shell syntax and YAML parsing were checked during packaging. The scripts have not been executed against Tyrone; host networking, disk limits, image registry access and rootless GPU integration may still require troubleshooting.
