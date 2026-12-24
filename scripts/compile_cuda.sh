#!/usr/bin/env bash
# Compile CUDA kernels to object files. Does not require a GPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON=python3
fi
ARCH="${CUDA_ARCH:-$("${PYTHON}" "${ROOT}/scripts/detect_cuda_arch.py")}"
ARCH="${ARCH#sm_}"
ARCH="${ARCH//./}"
NVCC="${NVCC:-nvcc}"
if ! command -v "${NVCC}" >/dev/null 2>&1; then
  echo "nvcc not found; skip CUDA compile"
  exit 0
fi
mkdir -p "${ROOT}/build/cuda"
echo "Compiling CUDA rasterizer for sm_${ARCH}"
TORCH_INC="$("${PYTHON}" -c "import torch, pathlib; p=pathlib.Path(torch.__file__).parent; print(p/'include'); print(p/'include'/'torch'/'csrc'/'api'/'include')")"
INC_FLAGS=()
while IFS= read -r line; do
  INC_FLAGS+=("-I${line}")
done <<< "${TORCH_INC}"
PY_INC="$("${PYTHON}" -c "import sysconfig; print(sysconfig.get_path('include'))")"
"${NVCC}" -O3 -std=c++20 -c "${ROOT}/csrc/rasterize_cuda.cu" \
  -o "${ROOT}/build/cuda/rasterize_cuda.o" \
  -gencode "arch=compute_${ARCH},code=sm_${ARCH}" \
  "${INC_FLAGS[@]}" \
  -I"${PY_INC}" \
  -I/usr/include \
  --expt-relaxed-constexpr \
  -Xcompiler -fPIC
echo "Wrote ${ROOT}/build/cuda/rasterize_cuda.o"
