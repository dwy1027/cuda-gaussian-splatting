# WSL2 GPU setup (RTX 4090)

These steps assume Windows 11, WSL2 Ubuntu 24.04, an NVIDIA RTX 4090, CUDA Toolkit 13.2, and a working NVIDIA driver on the Windows host.

## 1. Confirm the GPU is visible in WSL

```bash
nvidia-smi
```

You should see the 4090 and a CUDA version reported by the driver.

## 2. Create a Python environment

```bash
cd /mnt/d/cuda/cuda-gaussian-splatting   # or your clone path
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
pip install pytest
```

If the cu132 wheel index is unavailable, install the CUDA build of PyTorch 2.16 that matches your toolkit.

## 3. Build the CUDA extension

The build auto-detects compute capability with `nvidia-smi`. Override with `CUDA_ARCH=89` for the 4090 (sm_89).

```bash
export CUDA_ARCH=89
FORCE_CUDA=1 python setup.py build_ext --inplace
```

## 4. Run tests, including CUDA vs CPU parity

```bash
PYTHONPATH=. pytest -q tests
```

## 5. Download data (optional)

```bash
bash scripts/download_nerf_synthetic.sh
```

COLMAP scenes are not bundled. Place a reconstruction at `data/<scene>/` with `images/` and `sparse/0/`.

## 6. One-command GPU run

```bash
make gpu-all
# or: bash scripts/run_gpu.sh
```

This builds the extension, runs tests, and trains either the full-resolution Lego scene (if downloaded) or a procedural fallback. Logs and metrics are written under `results/gpu/`.

## 7. Full-resolution training and FPS

```bash
python scripts/train.py --source nerf --data data/nerf_synthetic/lego \
  --width 800 --height 800 --iterations 30000 --device cuda --out results/gpu/lego

python scripts/eval.py --ply results/gpu/lego/gaussians.ply --source nerf \
  --data data/nerf_synthetic/lego --width 800 --height 800 --device cuda
```

## 8. Viewer

```bash
python -m gaussian_splatting.viewer --ply results/gpu/lego/gaussians.ply --backend http --device cuda
# open http://127.0.0.1:8765
```

Optional GLFW window (needs a display):

```bash
pip install glfw PyOpenGL
python -m gaussian_splatting.viewer --ply results/gpu/lego/gaussians.ply --backend glfw --device cuda
```

## 9. Commit measured GPU results

After the run, inspect `results/gpu/` and commit the logs, metrics, and rendered images. Do not commit datasets or checkpoints larger than a few megabytes.
