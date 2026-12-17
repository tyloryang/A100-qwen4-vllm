#!/usr/bin/env bash
# One-shot environment bootstrap for reproducing vllm/vllm-openai:qwen4 on
# CentOS 7 / older NVIDIA host drivers (e.g., 550.78) + Docker 20.10 seccomp.
# No C++/CUDA compilation is required (image already ships sm_80 Marlin kernels).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE="vllm/vllm-openai:qwen4"
MIRROR_IMAGE="swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:qwen4"
COMPAT_DEB_URL="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-compat-13-0_580.65.06-0ubuntu1_amd64.deb"
COMPAT_DEB_SHA256="1580848c4e09b91fb635b350791a39861c64526522c4607145c72f757dbb2368"
COMPAT_DIR="/opt/cuda-compat-13-0"
WORK_DIR="${WORK_DIR:-/root/compat_test}"

echo "=== [1/4] Checking Docker image: ${IMAGE} ==="
if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
  echo "Pulling ${MIRROR_IMAGE} ..."
  docker pull "${MIRROR_IMAGE}"
  docker tag "${MIRROR_IMAGE}" "${IMAGE}"
  docker rmi "${MIRROR_IMAGE}" || true
else
  echo "Found existing ${IMAGE}"
fi

echo "=== [2/4] Preparing CUDA 13.0 forward-compat libs in ${COMPAT_DIR} ==="
mkdir -p "${WORK_DIR}" "${COMPAT_DIR}"
DEB_PATH="${WORK_DIR}/cuda-compat-13-0_580.65.06.deb"
if [ ! -f "${DEB_PATH}" ] || ! echo "${COMPAT_DEB_SHA256}  ${DEB_PATH}" | sha256sum -c --status; then
  echo "Downloading ${COMPAT_DEB_URL} ..."
  curl -fsSL -o "${DEB_PATH}" "${COMPAT_DEB_URL}"
  echo "${COMPAT_DEB_SHA256}  ${DEB_PATH}" | sha256sum -c -
fi

if [ ! -f "${COMPAT_DIR}/libcuda.so.580.65.06" ]; then
  docker run --rm -v "${WORK_DIR}:/work:ro" -v "${COMPAT_DIR}:/out" \
    --entrypoint bash "${IMAGE}" -lc '
      mkdir -p /tmp/c130 && dpkg-deb -x /work/cuda-compat-13-0_580.65.06.deb /tmp/c130
      cp -a /tmp/c130/usr/local/cuda-13.0/compat/* /out/
    '
fi
ls -lh "${COMPAT_DIR}/libcuda.so.1" "${COMPAT_DIR}/libcuda.so.580.65.06"

echo "=== [3/4] Generating seccomp-safe os.pread patch for disk_offload ==="
PATCH_DST="${COMPAT_DIR}/ngram_embedding_pread.py"
docker run --rm --entrypoint python3 "${IMAGE}" -c '
p = "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ngram_embedding.py"
src = open(p).read()
old1 = "if os.preadv(fd, [row], offset) != row_bytes:"
new1 = "_buf = os.pread(fd, row_bytes, offset)\n            if len(_buf) != row_bytes:"
old2 = "truncated at offset {offset}\"\n                )"
new2 = "truncated at offset {offset}\"\n                )\n            row[:] = memoryview(_buf)"
assert old1 in src and old2 in src, "Upstream ngram_embedding.py changed; inspect patches/ngram_embedding_pread.patch"
print(src.replace(old1, new1, 1).replace(old2, new2, 1))
' > "${PATCH_DST}"
cp -f "${PATCH_DST}" "${REPO_ROOT}/patches/ngram_embedding_pread.py"

echo "=== [4/4] Verifying CUDA, PyTorch BF16, and Marlin kernels in container ==="
docker run --rm --gpus all --ipc=host \
  -e NVIDIA_DISABLE_REQUIRE=1 \
  -v "${COMPAT_DIR}:/opt/compat130:ro" \
  -v "${PATCH_DST}:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ngram_embedding.py:ro" \
  -e LD_LIBRARY_PATH=/opt/compat130:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
  --entrypoint python3 "${IMAGE}" -c '
import torch, vllm
from vllm import _custom_ops as ops
print("vllm:", vllm.__version__, "torch:", torch.__version__, "cuda_avail:", torch.cuda.is_available(), "gpus:", torch.cuda.device_count())
assert torch.cuda.is_available() and torch.cuda.device_count() >= 1
for i in range(torch.cuda.device_count()):
    x = torch.randn(512, 512, device=f"cuda:{i}", dtype=torch.bfloat16)
    _ = (x @ x).sum().item()
    print(f"GPU {i}:", torch.cuda.get_device_name(i), "BF16 OK")
print("awq_marlin_repack:", hasattr(ops, "awq_marlin_repack"), "marlin_gemm:", hasattr(ops, "marlin_gemm"))
'
echo "Setup complete! Next: download model with scripts/dl_xbl916_mp.py, then launch with scripts/vllm_launch_dp_seq.sh or scripts/vllm_launch_opt.sh"
