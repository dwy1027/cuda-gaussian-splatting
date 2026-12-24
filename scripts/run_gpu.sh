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
mkdir -p results/gpu
nvidia-smi | tee results/gpu/nvidia_smi.txt

ARCH="$("${PYTHON}" scripts/detect_cuda_arch.py)"
export CUDA_ARCH="${CUDA_ARCH:-${ARCH}}"
echo "Using CUDA_ARCH=${CUDA_ARCH}"

"${PYTHON}" -m pip install -r requirements.txt
"${PYTHON}" -m pip install pytest
# Optional LPIPS. Failure leaves LPIPS marked not measured.
"${PYTHON}" -m pip install -r requirements-optional.txt || echo "optional LPIPS deps not installed"

FORCE_CUDA=1 "${PYTHON}" setup.py build_ext --inplace

{
  echo "command: ${PYTHON} -m pytest -q tests"
  "${PYTHON}" -m pytest -q tests
} | tee results/gpu/pytest.txt

{
  echo "command: ${PYTHON} -m pytest -s tests/test_cuda_rasterizer.py tests/test_rasterizer.py::test_cuda_extension_loads_when_gpu_present"
  "${PYTHON}" -m pytest -s tests/test_cuda_rasterizer.py tests/test_rasterizer.py::test_cuda_extension_loads_when_gpu_present
} | tee results/gpu/cuda_parity.txt

if [[ ! -d data/nerf_synthetic/lego ]]; then
  bash scripts/download_nerf_synthetic.sh || true
fi

if [[ -d data/nerf_synthetic/lego ]]; then
  {
    echo "command: ${PYTHON} scripts/train.py --source nerf --data data/nerf_synthetic/lego --width 800 --height 800 --iterations 30000 --device cuda --out results/gpu/lego"
    "${PYTHON}" scripts/train.py --source nerf --data data/nerf_synthetic/lego --width 800 --height 800 --iterations 30000 --device cuda --out results/gpu/lego
  } | tee results/gpu/lego_train_log.txt

  LPIPS_FLAG=()
  if "${PYTHON}" -c "import lpips" >/dev/null 2>&1; then
    LPIPS_FLAG=(--lpips)
  fi
  {
    echo "command: ${PYTHON} scripts/eval.py --ply results/gpu/lego/gaussians.ply --source nerf --data data/nerf_synthetic/lego --width 800 --height 800 --device cuda ${LPIPS_FLAG[*]}"
    "${PYTHON}" scripts/eval.py --ply results/gpu/lego/gaussians.ply --source nerf --data data/nerf_synthetic/lego --width 800 --height 800 --device cuda "${LPIPS_FLAG[@]}"
  } | tee results/gpu/lego_eval.json

  {
    echo "command: ${PYTHON} scripts/bench_fps.py --ply results/gpu/lego/gaussians.ply --width 1920 --height 1080 --frames 30 --device cuda --nerf-data data/nerf_synthetic/lego"
    "${PYTHON}" scripts/bench_fps.py --ply results/gpu/lego/gaussians.ply --width 1920 --height 1080 --frames 30 --device cuda --nerf-data data/nerf_synthetic/lego
  } | tee results/gpu/lego_fps_1080p.json

  {
    echo "command: ${PYTHON} scripts/render.py --ply results/gpu/lego/gaussians.ply --out results/gpu/lego_turntable --width 800 --height 800 --frames 60 --video --device cuda"
    "${PYTHON}" scripts/render.py --ply results/gpu/lego/gaussians.ply --out results/gpu/lego_turntable --width 800 --height 800 --frames 60 --video --device cuda
  } | tee results/gpu/lego_turntable_log.txt
else
  echo "NeRF-synthetic lego not found. Lego training, eval, 1080p FPS, and turntable video: not measured." | tee results/gpu/lego_missing.txt
fi

# Optional Mip-NeRF 360 scene. Set DOWNLOAD_MIPNERF360=1 to fetch the 3.6 GB archive.
if [[ ! -d data/mipnerf360/bonsai ]] && [[ "${DOWNLOAD_MIPNERF360:-0}" == "1" ]]; then
  bash scripts/download_mipnerf360.sh || true
fi

if [[ -d data/mipnerf360/bonsai ]]; then
  {
    echo "command: ${PYTHON} scripts/train.py --source colmap --data data/mipnerf360/bonsai --max-side 800 --iterations 30000 --device cuda --out results/gpu/bonsai"
    "${PYTHON}" scripts/train.py --source colmap --data data/mipnerf360/bonsai --max-side 800 --iterations 30000 --device cuda --out results/gpu/bonsai
  } | tee results/gpu/bonsai_train_log.txt

  LPIPS_FLAG=()
  if "${PYTHON}" -c "import lpips" >/dev/null 2>&1; then
    LPIPS_FLAG=(--lpips)
  fi
  {
    echo "command: ${PYTHON} scripts/eval.py --ply results/gpu/bonsai/gaussians.ply --source colmap --data data/mipnerf360/bonsai --width 800 --height 800 --device cuda ${LPIPS_FLAG[*]}"
    "${PYTHON}" scripts/eval.py --ply results/gpu/bonsai/gaussians.ply --source colmap --data data/mipnerf360/bonsai --max-side 800 --device cuda "${LPIPS_FLAG[@]}"
  } | tee results/gpu/bonsai_eval.json

  {
    echo "command: ${PYTHON} scripts/bench_fps.py --ply results/gpu/bonsai/gaussians.ply --width 1920 --height 1080 --frames 30 --device cuda"
    "${PYTHON}" scripts/bench_fps.py --ply results/gpu/bonsai/gaussians.ply --width 1920 --height 1080 --frames 30 --device cuda
  } | tee results/gpu/bonsai_fps_1080p.json

  {
    echo "command: ${PYTHON} scripts/render.py --ply results/gpu/bonsai/gaussians.ply --out results/gpu/bonsai_turntable --width 800 --height 800 --frames 60 --video --device cuda"
    "${PYTHON}" scripts/render.py --ply results/gpu/bonsai/gaussians.ply --out results/gpu/bonsai_turntable --width 800 --height 800 --frames 60 --video --device cuda
  } | tee results/gpu/bonsai_turntable_log.txt
else
  echo "Mip-NeRF 360 bonsai not present. Optional bonsai training: not measured. Download with DOWNLOAD_MIPNERF360=1 bash scripts/run_gpu.sh or bash scripts/download_mipnerf360.sh." | tee results/gpu/bonsai_missing.txt
fi

echo "GPU run complete. Commit results/gpu/ after inspecting the logs."
