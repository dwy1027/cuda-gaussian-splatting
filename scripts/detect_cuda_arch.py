#!/usr/bin/env python3
"""Print the CUDA compute capability digits (e.g. 89). Defaults to 89 (sm_89)."""

from __future__ import annotations

import os
import subprocess


def detect_cuda_arch() -> str:
    override = os.environ.get("CUDA_ARCH") or os.environ.get("TORCH_CUDA_ARCH_LIST")
    if override:
        return override.replace("sm_", "").replace(".", "").split()[0]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        cap = out.strip().splitlines()[0].strip()
        if cap:
            return cap.replace(".", "")
    except Exception:
        pass
    return "89"


if __name__ == "__main__":
    print(detect_cuda_arch())
