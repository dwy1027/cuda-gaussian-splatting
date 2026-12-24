#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
PYTHON="${ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON=python3
fi
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p results/cpu_demo
{
  echo "command: ${PYTHON} scripts/train.py --source procedural --width 48 --height 48 --iterations 800 --device cpu --out results/cpu_demo"
  "${PYTHON}" scripts/train.py --source procedural --width 48 --height 48 --iterations 800 --device cpu --out results/cpu_demo
} | tee results/cpu_demo/train_log.txt
"${PYTHON}" scripts/render.py --ply results/cpu_demo/gaussians.ply --out results/cpu_demo/offline --width 48 --height 48 --frames 8 --device cpu
echo "CPU demo finished. See results/cpu_demo/"
