# CUDA 3D Gaussian Splatting from scratch

A from-scratch implementation of 3D Gaussian Splatting (Kerbl, Kopanas, Leimkühler, Drettakis, SIGGRAPH 2023). Official `diff-gaussian-rasterization` and `gsplat` kernels are not used.

3D projection and covariance construction run in PyTorch. The screen-space tile rasterizer, including the analytic backward pass, is a custom NumPy reference on CPU and custom CUDA on GPU.

## Motivation

3DGS represents a scene as anisotropic 3D Gaussians and renders them by projecting each Gaussian to a 2D splat, sorting by depth, and alpha-compositing. This repository rebuilds that pipeline so the math, the CPU reference, and the CUDA kernels can be inspected and checked against each other.

## Architecture

```
 cameras + images
        |
        v
  GaussianModel  (means, log-scales, quaternions, opacity logits, SH up to degree 3)
        |
        v
  EWA projection in PyTorch  (Zwicker et al.)
    3D cov -> camera -> 2D cov, mean, radius, SH color
        |
        v
  screen-space tile rasterizer (16x16) + depth sort
        |
        +-- CPU NumPy reference (forward + analytic backward)
        |
        +-- custom CUDA kernels (forward + analytic backward, CUB scan/sort)
        |
        v
  L1 + D-SSIM loss, Adam, clone/split/prune, SH degree schedule
        |
        v
  PLY export, offline renderer, HTTP / GLFW viewer, PSNR / SSIM / FPS
```

Each Gaussian stores:

- position `μ ∈ R³`
- scale (optimized in log space)
- rotation quaternion
- opacity (optimized as a logit)
- spherical-harmonic coefficients for view-dependent RGB, degree 0..3

Projection builds `Σ = R S Sᵀ Rᵀ`, applies the projective Jacobian, and adds a 0.3 low-pass term on the 2D covariance diagonal. The rasterizer inverts that covariance, evaluates the elliptical Gaussian, and composites front to back:

```
C = Σ_i c_i α_i T_i ,   T_{i+1} = T_i (1 - α_i) ,   α_i = o_i exp(-½ dᵀ Σ₂D⁻¹ d)
```

PyTorch autograd carries rasterizer gradients back through the projection, activations, and SH evaluation.

## Repository layout

```
gaussian_splatting/     Python package (model, projection, CPU/CUDA rasterizers, training)
csrc/rasterize_cuda.cu  CUDA screen-space tile rasterizer and analytic backward
scripts/                train, eval, render, download, CPU demo, GPU run
tests/                  unit tests, float64 gradcheck, CUDA parity (skipped without a GPU)
docs/wsl2.md            owner GPU instructions
results/                measured logs, metrics, and rendered images
```

## Build, run, test

CPU (this environment and CI):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install pytest
PYTHONPATH=. pytest -q tests
bash scripts/run_cpu_demo.sh
```

Or:

```bash
make install-dev
make test
make cpu-demo
```

CUDA compile check (no GPU required):

```bash
make cuda-compile
```

The compile arch is read from `nvidia-smi` when a GPU is present. Otherwise it defaults to `sm_89`. Override with `CUDA_ARCH=89`.

GPU (owner machine):

```bash
make gpu-all
# or: bash scripts/run_gpu.sh
```

See [docs/wsl2.md](docs/wsl2.md) for WSL2 + RTX 4090 steps.

Data download (not committed):

```bash
bash scripts/download_nerf_synthetic.sh
bash scripts/download_mipnerf360.sh
bash scripts/download_colmap_sample.sh
```

Viewer and offline render:

```bash
python -m gaussian_splatting.viewer --ply results/cpu_demo/gaussians.ply --backend http
python scripts/render.py --ply results/cpu_demo/gaussians.ply --out results/cpu_demo/offline --video
```

## Results

All numbers below were produced in this repository. Raw logs and images are under `results/`.

### CPU demo: small synthetic sanity check (measured)

This is a small procedural sanity check, not a NeRF-synthetic or Mip-NeRF 360 benchmark.

Command:

```bash
bash scripts/run_cpu_demo.sh
```

which runs:

```bash
python scripts/train.py --source procedural --width 48 --height 48 --iterations 800 --device cpu --out results/cpu_demo
```

Scene: four Lambertian spheres, 12 training views and 4 held-out views at 48×48, black background. Ground-truth images come from an independent sphere ray tracer.

| Metric | Value |
| --- | --- |
| Train PSNR | 35.24628575642904 |
| Train SSIM | 0.984497606754303 |
| Test PSNR | 31.489113330841064 |
| Test SSIM | 0.9715914726257324 |
| Train time | 284.4790008079999 s |
| Eval FPS (CPU, 16 views) | 5.578390911816608 |
| Gaussians after training | 182 |

Source: `results/cpu_demo/metrics.json` and `results/cpu_demo/train_log.txt`.

Example images:

- `results/cpu_demo/renders/train0_gt.png`
- `results/cpu_demo/renders/train0_pred.png`
- `results/cpu_demo/renders/view_00_gt.png`
- `results/cpu_demo/renders/view_00_pred.png`

Unit tests on this CPU-only machine: `results/pytest_cpu.txt` (`15 passed, 11 skipped`). The skipped tests are the CUDA checks; they skip because no GPU is present.

CUDA kernels compiled for `sm_89` with `nvcc` 12.0: `results/cuda_compile.txt`.

### GPU / RTX 4090 (not measured)

This build environment has no GPU. The following are **not measured**:

- CUDA forward vs CPU max abs error
- CUDA backward vs CPU analytic gradients and finite differences
- NeRF-synthetic Lego training at 800×800 (PSNR / SSIM / LPIPS)
- optional Mip-NeRF 360 bonsai training
- 1080p render FPS
- turntable video export on GPU

Run `bash scripts/run_gpu.sh` on the owner machine and commit `results/gpu/`. That script builds the extension, runs the CUDA tests, trains Lego at 800×800 when the dataset is available, optionally trains Mip-NeRF 360 bonsai, measures 1080p FPS, and writes a turntable mp4.

## Limitations

- 3D projection and covariance evaluation are PyTorch ops. The custom CUDA code is the screen-space tile rasterizer.
- The CPU rasterizer is a correctness reference. It is far slower than the CUDA path.
- CUDA kernels were compiled here, not executed.
- CUDA kernels are float32. Float64 `gradcheck` runs on the CPU reference.
- Distortion-aware camera models (radial / OpenCV) are loaded as pinhole approximations.
- LPIPS is optional and was not installed for the CPU demo.
- Adaptive density control uses the same clone/split/prune rules as 3DGS, with shorter schedules on the CPU demo.

## Tech Stack

- Python 3.12, PyTorch, NumPy, Pillow
- CUDA C++ / CUB for the GPU screen-space rasterizer
- pytest, GitHub Actions
- Optional GLFW / OpenGL viewer; default viewer is a local HTTP page

## References

- Kerbl, B., Kopanas, G., Leimkühler, T., Drettakis, G. [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/). ACM Transactions on Graphics 42(4), 2023.
- Zwicker, M., Pfister, H., van Baar, J., Gross, M. [EWA Splatting](https://doi.org/10.1109/TVCG.2002.1021576). IEEE Transactions on Visualization and Computer Graphics, 2002.
- Ye, V., Li, R., Kerr, J., et al. [gsplat: An Open-Source Library for Gaussian Splatting](https://arxiv.org/abs/2409.06765). arXiv:2409.06765, 2024. Used as a reference only.
- Mildenhall, B., Srinivasan, P. P., Tancik, M., Barron, J. T., Ramamoorthi, R., Ng, R. [NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis](https://www.matthewtancik.com/nerf). ECCV 2020. Source of the synthetic Blender scenes.
- Barron, J. T., Mildenhall, B., Verbin, D., Srinivasan, P. P., Hedman, P. [Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields](https://jonbarron.info/mipnerf360/). CVPR 2022.
- Schönberger, J. L., Frahm, J.-M. [Structure-from-Motion Revisited](https://colmap.github.io/). CVPR 2016. COLMAP sparse model format.
- Sloan, P.-P. [Efficient Spherical Harmonic Evaluation](https://jcgt.org/published/0002/02/06/). Journal of Computer Graphics Techniques, 2013.
- Wang, Z., Bovik, A. C., Sheikh, H. R., Simoncelli, E. P. [Image Quality Assessment: From Error Visibility to Structural Similarity](https://doi.org/10.1109/TIP.2003.819861). IEEE TIP, 2004.

## License

MIT. Copyright (c) 2026 Wenyu Dong.
