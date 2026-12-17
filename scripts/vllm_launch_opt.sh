#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-disk}"           # disk (safe on CentOS 7 + driver 550.78)
MAX_LEN="${MAX_LEN:-32768}"
MAX_SEQS="${MAX_SEQS:-128}"
GPU_UTIL="${GPU_UTIL:-0.95}"
BATCHED="${BATCHED:-4096}"
MTP="${MTP:-3}"
ATOMIC_ADD="${ATOMIC_ADD:-1}"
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

SPEC_ARGS=()
if [ "$MTP" -gt 0 ]; then
  SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP},\"index_share_for_mtp_iteration\":true}")
fi

BATCH_ARGS=()
if [ -n "$BATCHED" ]; then
  BATCH_ARGS=(--max-num-batched-tokens "$BATCHED")
fi

PATCH_ARGS=()
if [ -f /opt/cuda-compat-13-0/ngram_embedding_pread.py ]; then
  PATCH_ARGS=(-v /opt/cuda-compat-13-0/ngram_embedding_pread.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ngram_embedding.py:ro)
fi

docker rm -f vllm-qwen4-gpu vllm-qwen4-disk 2>/dev/null || true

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
  -v /opt/cuda-compat-13-0:/opt/compat130:ro \
  "${PATCH_ARGS[@]+"${PATCH_ARGS[@]}"}" \
  -e LD_LIBRARY_PATH=/opt/compat130:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
  --mount type=bind,source=/root/models/Qwen4-35B-A3B-AWQ-4bit,target=/models/qwen4-awq,readonly \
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

echo "Started $NAME (MODE=$MODE MAX_LEN=$MAX_LEN MAX_SEQS=$MAX_SEQS GPU_UTIL=$GPU_UTIL BATCHED=$BATCHED MTP=$MTP ATOMIC_ADD=$ATOMIC_ADD EXTRA=$EXTRA)"
