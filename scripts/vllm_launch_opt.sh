#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="${1:-disk}"           # disk (safe on CentOS 7 + driver 550.78)
MAX_LEN="${MAX_LEN:-32768}"
MAX_SEQS="${MAX_SEQS:-128}"
GPU_UTIL="${GPU_UTIL:-0.95}"
BATCHED="${BATCHED:-4096}"
MTP="${MTP:-3}"
ATOMIC_ADD="${ATOMIC_ADD:-1}"
MODEL_DIR="${MODEL_DIR:-/root/models/Qwen4-35B-A3B-AWQ-4bit}"
COMPAT_DIR="${COMPAT_DIR:-/opt/cuda-compat-13-0}"
SKIP_COMPAT="${SKIP_COMPAT:-0}"
OFFLINE="${OFFLINE:-0}"
EXTRA="${EXTRA:-}"
NAME="vllm-qwen4-${MODE}"

if [ "$MODE" = "disk" ]; then
  ENGRAM='{"disk_offload":true}'
elif [ "$MODE" = "gpu" ]; then
  ENGRAM='{"cpu_offload":false}'
else
  echo "Usage: $0 [disk|gpu]" >&2
  exit 1
fi

PATCH_FILE="${COMPAT_DIR}/ngram_embedding_pread.py"
if [ ! -f "$PATCH_FILE" ]; then
  PATCH_FILE="${REPO_ROOT}/patches/ngram_embedding_pread.py"
fi
if [ ! -f "$PATCH_FILE" ]; then
  echo "Missing ngram_embedding_pread.py; run ./scripts/setup_env.sh first." >&2
  exit 1
fi

COMPAT_ARGS=()
if [ "$SKIP_COMPAT" != "1" ]; then
  if [ ! -f "${COMPAT_DIR}/libcuda.so.1" ]; then
    echo "Missing ${COMPAT_DIR}/libcuda.so.1; run ./scripts/setup_env.sh first (or set SKIP_COMPAT=1 on driver >= 570)." >&2
    exit 1
  fi
  COMPAT_ARGS=(-v "${COMPAT_DIR}:/opt/compat130:ro" -e "LD_LIBRARY_PATH=/opt/compat130:/usr/local/nvidia/lib64:/usr/local/cuda/lib64")
fi

SPEC_ARGS=()
if [ "$MTP" -gt 0 ]; then
  SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP},\"index_share_for_mtp_iteration\":true}")
fi

OFFLINE_ARGS=()
if [ "$OFFLINE" = "1" ]; then
  OFFLINE_ARGS=(-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1)
fi

BATCH_ARGS=()
if [ -n "$BATCHED" ]; then
  BATCH_ARGS=(--max-num-batched-tokens "$BATCHED")
fi

docker rm -f vllm-qwen4-gpu vllm-qwen4-disk vllm-qwen4-card0 vllm-qwen4-card1 2>/dev/null || true

# Note:
# - Never add --ulimit memlock=-1:-1 or cpu_offload=false on CentOS 7 kernel 3.10 + nvidia 550.78
#   (triggers kernel NULL dereference in nv_alloc_system_pages -> __free_pages).
# - vllm/vllm-openai:qwen4 uses native Qwen4 chat encoding and rejects Jinja --chat-template.
# shellcheck disable=SC2086
docker run -d --name "$NAME" \
  --gpus all --ipc=host \
  -p 8000:8000 \
  -e NVIDIA_DISABLE_REQUIRE=1 \
  -e VLLM_MARLIN_USE_ATOMIC_ADD="$ATOMIC_ADD" \
  "${OFFLINE_ARGS[@]+"${OFFLINE_ARGS[@]}"}" \
  "${COMPAT_ARGS[@]+"${COMPAT_ARGS[@]}"}" \
  -v "${PATCH_FILE}:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ngram_embedding.py:ro" \
  --mount "type=bind,source=${MODEL_DIR},target=/models/qwen4-awq,readonly" \
  vllm/vllm-openai:qwen4 /models/qwen4-awq \
  --trust-remote-code \
  --served-model-name qwen4-35b-a3b-awq \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_SEQS" \
  "${BATCH_ARGS[@]+"${BATCH_ARGS[@]}"}" \
  --enable-prefix-caching \
  --reasoning-parser qwen4 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --engram-config "$ENGRAM" \
  "${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"}" \
  $EXTRA \
  --host 0.0.0.0 --port 8000

echo "Started $NAME (MODE=$MODE MAX_LEN=$MAX_LEN MAX_SEQS=$MAX_SEQS GPU_UTIL=$GPU_UTIL BATCHED=$BATCHED MTP=$MTP ATOMIC_ADD=$ATOMIC_ADD)"
