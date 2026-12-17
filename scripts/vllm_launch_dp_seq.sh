#!/usr/bin/env bash
# Sequential DP=2 launcher (Card 0 on :8001, then Card 1 on :8002)
# Prevents simultaneous 2x 24.5GB loading from exceeding 31 GiB RAM and triggering nvidia 550.78 nv_alloc_system_pages panic.
set -euo pipefail

MAX_LEN="${MAX_LEN:-262144}"
MAX_SEQS="${MAX_SEQS:-48}"
GPU_UTIL="${GPU_UTIL:-0.95}"
BATCHED="${BATCHED:-4096}"
MTP="${MTP:-1}"
ATOMIC_ADD="${ATOMIC_ADD:-1}"
MODEL_DIR="${MODEL_DIR:-/root/models/Qwen4-35B-A3B-AWQ-4bit}"

start_card() {
  local idx="$1" port="$2" name="vllm-qwen4-card${1}"
  docker rm -f "$name" 2>/dev/null || true
  docker run -d --name "$name" \
    --gpus "\"device=${idx}\"" --ipc=host \
    -p "${port}:8000" \
    -e NVIDIA_DISABLE_REQUIRE=1 \
    -e VLLM_MARLIN_USE_ATOMIC_ADD="$ATOMIC_ADD" \
    -v /opt/cuda-compat-13-0:/opt/compat130:ro \
    -v /opt/cuda-compat-13-0/ngram_embedding_pread.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ngram_embedding.py:ro \
    -e LD_LIBRARY_PATH=/opt/compat130:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
    --mount "type=bind,source=${MODEL_DIR},target=/models/qwen4-awq,readonly" \
    vllm/vllm-openai:qwen4 /models/qwen4-awq \
    --trust-remote-code \
    --served-model-name qwen4-35b-a3b-awq \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len "$MAX_LEN" \
    --max-num-seqs "$MAX_SEQS" \
    --max-num-batched-tokens "$BATCHED" \
    --enable-prefix-caching \
    --reasoning-parser qwen4 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --engram-config '{"disk_offload":true}' \
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP},\"index_share_for_mtp_iteration\":true}" \
    --host 0.0.0.0 --port 8000

  echo "Waiting for $name (:${port})..."
  for i in $(seq 1 90); do
    if ! docker ps --format '{{.Names}}' | grep -qx "$name"; then
      echo "$name exited unexpectedly:" >&2
      docker logs --tail 40 "$name" 2>&1 || true
      return 1
    fi
    if [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${port}/health" || echo 000)" = "200" ]; then
      echo "$name ready on :${port} (~$((i*5))s)"
      return 0
    fi
    sleep 5
  done
  echo "$name timeout" >&2
  return 1
}

docker rm -f vllm-qwen4-gpu vllm-qwen4-disk vllm-qwen4-dp1 vllm-qwen4-dp2 2>/dev/null || true
start_card 0 8001
start_card 1 8002
echo "Both DP instances ready: http://127.0.0.1:8001 and http://127.0.0.1:8002"
