#!/usr/bin/env bash
# Start self-hosted Roboflow Inference inside WSL2 on 127.0.0.1:9001, with RF-DETR on the GPU. Setup: docs/SETUP.md
# --owned (used by the app): run only until stdin closes, so the server can never outlive the app that started it.
# Override from the environment: INFERENCE_VENV, MODEL_CACHE_DIR, EDGE_DIR (server working directory), PORT.
#
# The loader ranks ONNX packages above torch packages. With a CPU-only onnxruntime that would put RF-DETR on the CPU,
# so the onnx and trt backends are disabled and the torch package runs on CUDA.
set -euo pipefail
INFERENCE_VENV="${INFERENCE_VENV:-${HOME}/onecam-inference}"
EDGE_DIR="${EDGE_DIR:-${HOME}/onecam-edge}"
APP_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "${EDGE_DIR}/inference/landing/out/static" "${EDGE_DIR}/inference/landing/out/_next/static"
cd "${EDGE_DIR}"
export MODEL_CACHE_DIR="${MODEL_CACHE_DIR:-${HOME}/onecam-model-cache}"
export USE_INFERENCE_MODELS="${USE_INFERENCE_MODELS:-True}"
# Nothing derived from camera pictures leaves this machine: no metrics pingback, no active-learning uploads.
export METRICS_ENABLED=False ACTIVE_LEARNING_ENABLED=False
export DEFAULT_DEVICE="${DEFAULT_DEVICE:-cuda}"
export DISABLED_INFERENCE_MODELS_BACKENDS="${DISABLED_INFERENCE_MODELS_BACKENDS:-onnx,trt}"

# A crash inside the CUDA driver (SIGSEGV 139, SIGABRT 134, SIGBUS 135) restarts the server; a normal stop
# (Ctrl+C, SIGTERM, SIGKILL, closed stdin) ends it. The app reconnects on its own.
child=0; watcher=0
finish() {  # TERM, and KILL if the server has not ended after 8 s
  trap '' TERM INT
  if [ "$child" != 0 ]; then
    kill -TERM "$child" 2>/dev/null || true
    for _ in {1..80}; do kill -0 "$child" 2>/dev/null || break; sleep 0.1; done
    kill -KILL "$child" 2>/dev/null || true
  fi
  exit 0
}
trap finish TERM INT
if [ "${1:-}" = "--owned" ]; then
  exec 3<&0 </dev/null
  ( trap - TERM INT; read -r <&3 || true; kill -TERM $$ ) &
  watcher=$!
  exec 3<&-
  trap '[ "$watcher" = 0 ] || kill "$watcher" 2>/dev/null || true' EXIT
fi
while true; do
  "${INFERENCE_VENV}/bin/uvicorn" serve_app:app --app-dir "${APP_DIR}" \
     --host 127.0.0.1 --port "${PORT:-9001}" --log-level warning &
  child=$!; code=0; wait "$child" || code=$?
  case "$code" in 134|135|139) echo "server crashed (exit $code); restarting" >&2; sleep 2 ;; *) exit "$code" ;; esac
done
