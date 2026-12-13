#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
ROOT=$PWD
STATE=$ROOT/.state
BIN=$STATE/bin
KIND_VERSION=v0.33.0
KUBECTL_VERSION=v1.37.0
mkdir -p "$BIN"
export PATH="$BIN:$PATH"
export KIND_EXPERIMENTAL_PROVIDER=podman
export CONTAINERS_CONF_OVERRIDE="$ROOT/podman.conf"
# Do not accidentally operate on the user's normal kubeconfig.
MODE=cpu
ACTION=${1:-test}
if [[ $ACTION == gpu-node || $ACTION == gpu-test || $ACTION == gpu-status || $ACTION == gpu-cleanup ]]; then MODE=gpu; fi
CLUSTER=uni-ai-rootless-${MODE}-test
NODE=$CLUSTER-control-plane
export KUBECONFIG="$STATE/$CLUSTER.kubeconfig"
CONTEXT=kind-$CLUSTER
KIND=$BIN/kind
KUBECTL=$BIN/kubectl
GPU_INDEX=0
HOST_IMAGE=docker.io/library/ubuntu:22.04
say() { printf '\n== %s ==\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
k() { "$KUBECTL" --kubeconfig "$KUBECONFIG" --context "$CONTEXT" "$@"; }
need() { command -v "$1" >/dev/null || die "Missing command: $1"; }
check_host() {
  [[ $(uname -s) == Linux ]] || die 'Run on the Linux server, not macOS.'
  [[ $(id -u) != 0 ]] || die 'Run as your normal user, not root.'
  need podman; need systemctl; need systemd-run
  [[ $(podman info --format '{{.Host.Security.Rootless}}') == true ]] || die 'Podman is not rootless.'
  [[ $(podman info --format '{{.Host.CgroupsVersion}}') == v2 ]] || die 'cgroups v2 required.'
  systemctl show "user@$(id -u).service" -p Delegate
  systemd-run --user --scope -p Delegate=yes true
  podman --version
  df -h "$STATE"
}
fetch() {
  local name=$1 url=$2 checksum_url=$3 tmp expected
  tmp=$(mktemp -d "$STATE/download.XXXXXX")
  curl -fL --retry 3 --connect-timeout 20 "$url" -o "$tmp/$name"
  curl -fL --retry 3 --connect-timeout 20 "$checksum_url" -o "$tmp/checksum"
  expected=$(awk 'NR==1 {print $1}' "$tmp/checksum")
  [[ $expected =~ ^[a-fA-F0-9]{64}$ ]] || die "Invalid checksum for $name"
  printf '%s  %s\n' "$expected" "$tmp/$name" | sha256sum -c -
  install -m 0755 "$tmp/$name" "$BIN/$name"
  rm -rf -- "$tmp"
}
install_tools() {
  local arch kind_url kubectl_url
  need curl; need sha256sum; need install
  case $(uname -m) in x86_64) arch=amd64;; aarch64|arm64) arch=arm64;; *) die 'Unsupported CPU architecture';; esac
  kind_url="https://github.com/kubernetes-sigs/kind/releases/download/$KIND_VERSION/kind-linux-$arch"
  kubectl_url="https://dl.k8s.io/release/$KUBECTL_VERSION/bin/linux/$arch/kubectl"
  if [[ ! -x $KIND ]]; then fetch kind "$kind_url" "$kind_url.sha256sum"; fi
  if [[ ! -x $KUBECTL ]]; then fetch kubectl "$kubectl_url" "$kubectl_url.sha256"; fi
  "$KIND" version
  "$KUBECTL" version --client
}
cluster_exists() { "$KIND" get clusters | grep -Fxq "$CLUSTER"; }
check_gpu_host() {
  need nvidia-smi
  GPU_UUID=$(nvidia-smi -i "$GPU_INDEX" --query-gpu=uuid --format=csv,noheader | tr -d '\r[:space:]')
  [[ $GPU_UUID =~ ^GPU-[a-fA-F0-9-]+$ ]] || die 'Cannot determine GPU 0 UUID.'
  export GPU_UUID
  say "GPU 0 host/CDI probe ($GPU_UUID; read-only query)"
  nvidia-smi -i "$GPU_INDEX"
  local visible
  visible=$(podman run --rm --device "nvidia.com/gpu=$GPU_INDEX" --security-opt=label=disable "$HOST_IMAGE" nvidia-smi --query-gpu=uuid --format=csv,noheader | tr -d '\r')
  [[ $visible == "$GPU_UUID" ]] || die "Unexpected GPU visibility in Podman: $visible"
  printf 'PASS: Podman sees exactly GPU 0 (%s)\n' "$GPU_UUID"
}
create_cluster() {
  say "Create isolated cluster: $CLUSTER"
  if cluster_exists; then
    [[ -s $KUBECONFIG ]] || die "Existing cluster without our kubeconfig; inspect or explicitly clean up first."
    printf 'Reusing existing test cluster.\n'
  else
    local create_path=$PATH
    if [[ $MODE == gpu ]]; then
      export REAL_PODMAN=$(command -v podman)
      export GPU_NODE=$NODE
      chmod +x "$ROOT/experimental/podman"
      create_path="$ROOT/experimental:$PATH"
    fi
    systemd-run --user --scope -p Delegate=yes \
      env PATH="$create_path" KIND_EXPERIMENTAL_PROVIDER=podman \
      CONTAINERS_CONF_OVERRIDE="$CONTAINERS_CONF_OVERRIDE" \
      "$KIND" create cluster --name "$CLUSTER" --config "$ROOT/kind.yaml" \
      --kubeconfig "$KUBECONFIG" --wait 5m --retain
  fi
  k wait --for=condition=Ready node --all --timeout=180s
  k get nodes -o wide
  k get pods -A
}
smoke() {
  say 'Test Kubernetes Deployment, Service, DNS and HTTP'
  k apply -f "$ROOT/manifests/smoke.yaml"
  k -n uni-ai-smoke rollout status deployment/web --timeout=180s
  k -n uni-ai-smoke delete job network-test --ignore-not-found --wait=true --timeout=60s
  k apply -f "$ROOT/manifests/client.yaml"
  k -n uni-ai-smoke wait --for=condition=complete job/network-test --timeout=150s
  k -n uni-ai-smoke logs job/network-test
  say 'Test scaling from 1 to 2 replicas and back'
  k -n uni-ai-smoke scale deployment/web --replicas=2
  k -n uni-ai-smoke rollout status deployment/web --timeout=180s
  k -n uni-ai-smoke get pods -o wide
  k -n uni-ai-smoke scale deployment/web --replicas=1
  k -n uni-ai-smoke rollout status deployment/web --timeout=180s
  printf 'PASS: Kubernetes CPU deployment, networking and manual scaling.\n'
}
node_gpu_probe() {
  say 'Check GPU visibility inside the Kind node (not a Kubernetes pod)'
  local visible
  if visible=$(podman exec "$NODE" nvidia-smi --query-gpu=uuid --format=csv,noheader); then
    printf '%s\n' "$visible"
    if [[ $visible == "$GPU_UUID" ]]; then
      printf 'PASS: node sees exactly GPU 0. Kubernetes scheduling remains unverified.\n'
    else
      printf 'NOT VERIFIED: node visibility differs from GPU 0 alone; do not deploy GPU workloads.\n'
    fi
  else
    printf 'NOT VERIFIED: nvidia-smi unavailable or failed inside node.\n'
  fi
  say 'GPU resources advertised by Kubernetes'
  k get nodes -o 'custom-columns=NODE:.metadata.name,GPU_CAPACITY:.status.capacity.nvidia\.com/gpu,GPU_ALLOCATABLE:.status.allocatable.nvidia\.com/gpu'
  printf 'No GPU device plugin is installed by this project.\n'
}
status() {
  say "Status: $CLUSTER"
  podman ps -a --filter "name=$NODE"
  if [[ -x $KUBECTL && -s $KUBECONFIG ]]; then
    k get nodes -o wide || true
    k get pods -A -o wide || true
    k get events -A --sort-by=.lastTimestamp || true
  fi
}
cleanup() {
  [[ -x $KIND ]] || die 'Kind is not installed in this folder.'
  say "Delete only $CLUSTER"
  "$KIND" delete cluster --name "$CLUSTER" --kubeconfig "$KUBECONFIG"
  rm -f -- "$KUBECONFIG"
}
gpu_schedule_test() {
  check_gpu_host
  [[ -s $KUBECONFIG ]] || die 'Run gpu-node first.'
  local visible alloc result
  visible=$(podman exec "$NODE" nvidia-smi --query-gpu=uuid --format=csv,noheader)
  [[ $visible == "$GPU_UUID" ]] || die 'Node does not expose exactly GPU 0.'
  alloc=$(k get node "$NODE" -o 'jsonpath={.status.allocatable.nvidia\.com/gpu}')
  [[ $alloc == 1 ]] || die "Expected exactly one advertised GPU, got ${alloc:-none}; a working device plugin/runtime is required."
  k -n uni-ai-smoke delete pod gpu-scheduling-test --ignore-not-found --wait=true --timeout=60s
  k apply -f "$ROOT/manifests/gpu-test.yaml"
  k -n uni-ai-smoke wait --for=jsonpath='{.status.phase}'=Succeeded pod/gpu-scheduling-test --timeout=150s
  result=$(k -n uni-ai-smoke logs gpu-scheduling-test | tr -d '\r')
  [[ $result == "$GPU_UUID" ]] || die "Unexpected pod GPU UUID(s): $result"
  printf 'PASS: scheduler allocated GPU 0 and nvidia-smi ran inside the pod. CUDA compute and vLLM not tested.\n'
}
case "$ACTION" in
  test|gpu-node)
    trap 'rc=$?; trap - ERR; printf "\nTest failed (exit %s). Cluster retained for inspection.\n" "$rc" >&2; status; exit "$rc"' ERR
    say 'Host preflight'; check_host
    say 'Install local binaries'; install_tools
    if [[ $MODE == gpu ]]; then check_gpu_host; fi
    create_cluster; smoke
    if [[ $MODE == cpu ]]; then check_gpu_host; fi
    node_gpu_probe
    printf '\nDone. Use bash run.sh %s to inspect, or bash run.sh %s to delete.\n' "$([[ $MODE == gpu ]] && echo gpu-status || echo status)" "$([[ $MODE == gpu ]] && echo gpu-cleanup || echo cleanup)"
    ;;
  status|gpu-status) status;;
  cleanup|gpu-cleanup) cleanup;;
  gpu-test) gpu_schedule_test;;
  kubectl) shift; k "$@";;
  *) die 'Usage: bash run.sh [test|status|cleanup|gpu-node|gpu-status|gpu-cleanup|gpu-test|kubectl ...]';;
esac
