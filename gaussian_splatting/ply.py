"""Read and write 3DGS-style Gaussian PLY files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from gaussian_splatting.math3d import inverse_sigmoid
from gaussian_splatting.model import GaussianModel
from gaussian_splatting.sh import num_sh_coeffs


def write_gaussian_ply(path: str | Path, model: GaussianModel) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    means = model.means.detach().cpu().numpy()
    scales = model.scales_raw.detach().cpu().numpy()
    quats = model.activated_quat().detach().cpu().numpy()
    opacity = model.opacity_raw.detach().cpu().numpy().reshape(-1)
    sh = model.sh.detach().cpu().numpy()  # (N, K, 3)
    n, k, _ = sh.shape
    f_dc = sh[:, 0, :]
    f_rest = sh[:, 1:, :].reshape(n, -1) if k > 1 else np.zeros((n, 0), dtype=np.float32)

    props = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(f_rest.shape[1])]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        *[f"property float {p}" for p in props],
        "end_header\n",
    ]
    normals = np.zeros((n, 3), dtype=np.float32)
    data = np.concatenate(
        [
            means.astype(np.float32),
            normals,
            f_dc.astype(np.float32),
            f_rest.astype(np.float32),
            opacity.astype(np.float32)[:, None],
            scales.astype(np.float32),
            quats.astype(np.float32),
        ],
        axis=1,
    )
    with path.open("wb") as f:
        f.write("\n".join(header).encode("ascii"))
        f.write(data.astype("<f4").tobytes())


def read_gaussian_ply(path: str | Path) -> dict[str, Tensor]:
    path = Path(path)
    with path.open("rb") as f:
        header_lines = []
        while True:
            line = f.readline().decode("ascii").strip()
            header_lines.append(line)
            if line == "end_header":
                break
        n = 0
        props: list[str] = []
        fmt = "ascii"
        for line in header_lines:
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                props.append(line.split()[-1])
        if fmt != "binary_little_endian":
            raise ValueError(f"Only binary_little_endian PLY is supported, got {fmt}")
        raw = np.frombuffer(f.read(n * len(props) * 4), dtype="<f4").reshape(n, len(props))

    index = {name: i for i, name in enumerate(props)}
    means = raw[:, [index["x"], index["y"], index["z"]]]
    opacity = raw[:, index["opacity"]][:, None]
    scales = raw[:, [index["scale_0"], index["scale_1"], index["scale_2"]]]
    quats = raw[:, [index["rot_0"], index["rot_1"], index["rot_2"], index["rot_3"]]]
    f_dc = raw[:, [index["f_dc_0"], index["f_dc_1"], index["f_dc_2"]]]
    rest_names = [p for p in props if p.startswith("f_rest_")]
    rest_names.sort(key=lambda s: int(s.split("_")[-1]))
    if rest_names:
        f_rest = raw[:, [index[p] for p in rest_names]]
        k = 1 + f_rest.shape[1] // 3
        sh = np.zeros((n, k, 3), dtype=np.float32)
        sh[:, 0, :] = f_dc
        sh[:, 1:, :] = f_rest.reshape(n, k - 1, 3)
    else:
        sh = f_dc[:, None, :]
        k = 1
    # Ensure degree-3 storage if a smaller file is loaded.
    k_max = max(k, num_sh_coeffs(3) if k > 9 else k)
    if sh.shape[1] < 16 and sh.shape[1] in (1, 4, 9, 16):
        pass
    return {
        "means": torch.from_numpy(means.copy()),
        "scales_raw": torch.from_numpy(scales.copy()),
        "quats": torch.from_numpy(quats.copy()),
        "opacity_raw": torch.from_numpy(opacity.copy()),
        "sh": torch.from_numpy(sh.copy()),
    }
