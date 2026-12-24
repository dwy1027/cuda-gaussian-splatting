#!/usr/bin/env bash
# Owner-run GPU pipeline. Writes measurements under results/gpu/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
PYTHON="${PYTHON:-python3}"
if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON="${ROOT}/.venv/bin/python"
fi
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found. GPU numbers remain not measured."
  exit 1
fi
nvidia-smi

ARCH="$("${PYTHON}" scripts/detect_cuda_arch.py)"
export CUDA_ARCH="${CUDA_ARCH:-${ARCH}}"
echo "Using CUDA_ARCH=${CUDA_ARCH}"

"${PYTHON}" -m pip install -r requirements.txt
FORCE_CUDA=1 "${PYTHON}" setup.py build_ext --inplace

mkdir -p results/gpu
{
  echo "command: ${PYTHON} -m pytest -q tests"
  "${PYTHON}" -m pytest -q tests
} | tee results/gpu/pytest.txt

# Full-resolution NeRF-synthetic training if the dataset is present.
if [[ -d data/nerf_synthetic/lego ]]; then
  {
    echo "command: ${PYTHON} scripts/train.py --source nerf --data data/nerf_synthetic/lego --width 800 --height 800 --iterations 30000 --device cuda --out results/gpu/lego"
    "${PYTHON}" scripts/train.py --source nerf --data data/nerf_synthetic/lego --width 800 --height 800 --iterations 30000 --device cuda --out results/gpu/lego
  } | tee results/gpu/lego_train_log.txt
  "${PYTHON}" scripts/eval.py --ply results/gpu/lego/gaussians.ply --source nerf --data data/nerf_synthetic/lego --width 800 --height 800 --device cuda | tee results/gpu/lego_eval.json
else
  echo "NeRF-synthetic lego not found. Run scripts/download_nerf_synthetic.sh first." | tee results/gpu/lego_missing.txt
  {
    echo "command: ${PYTHON} scripts/train.py --source procedural --width 256 --height 256 --iterations 2000 --device cuda --out results/gpu/procedural"
    "${PYTHON}" scripts/train.py --source procedural --width 256 --height 256 --iterations 2000 --device cuda --out results/gpu/procedural
  } | tee results/gpu/procedural_train_log.txt
fi

echo "GPU run complete. Commit results/gpu/ after inspecting the logs."
