"""Build the optional CUDA rasterizer extension."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from setuptools import setup

ROOT = Path(__file__).resolve().parent


def detect_cuda_arch() -> str:
    override = os.environ.get("CUDA_ARCH") or os.environ.get("TORCH_CUDA_ARCH_LIST")
    if override:
        return override.replace("sm_", "").replace(".", "")
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        cap = out.strip().splitlines()[0].strip()
        if cap:
            return cap.replace(".", "")
    except Exception:
        pass
    # Owner GPU is an RTX 4090 (sm_89).
    return "89"


def cuda_extension():
    try:
        import torch
        from torch.utils.cpp_extension import CUDAExtension
    except Exception:
        return []
    if not torch.cuda.is_available() and os.environ.get("FORCE_CUDA", "0") != "1":
        return []
    arch = detect_cuda_arch()
    major, minor = arch[0], arch[1:] if len(arch) > 1 else "0"
    if len(arch) == 2:
        gencode = f"arch=compute_{arch},code=sm_{arch}"
    else:
        gencode = f"arch=compute_{arch},code=sm_{arch}"
    return [
        CUDAExtension(
            name="gaussian_splatting._C",
            sources=[str(ROOT / "csrc" / "rasterize_cuda.cu")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": [
                    "-O3",
                    "-std=c++20",
                    "--use_fast_math",
                    "-lineinfo",
                    f"-gencode={gencode}",
                ],
            },
        )
    ]


ext_modules = cuda_extension()
cmdclass = {}
if ext_modules:
    from torch.utils.cpp_extension import BuildExtension

    cmdclass["build_ext"] = BuildExtension

setup(
    name="cuda-gaussian-splatting",
    version="0.1.0",
    packages=["gaussian_splatting"],
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
