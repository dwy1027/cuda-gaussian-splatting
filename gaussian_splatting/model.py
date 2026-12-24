"""Trainable 3D Gaussian scene parameters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from gaussian_splatting.math3d import inverse_sigmoid, normalize_quat
from gaussian_splatting.sh import num_sh_coeffs, rgb_to_sh0


class GaussianModel(nn.Module):
    """3D Gaussians with the standard 3DGS activations.

    Stored parameters (unconstrained):
        means: (N, 3)
        scales_raw: (N, 3)  -> scale = exp(scales_raw)
        quats: (N, 4)       -> rotation = normalize(quats)
        opacity_raw: (N, 1) -> opacity = sigmoid(opacity_raw)
        sh: (N, K, 3)       -> color via spherical harmonics
    """

    def __init__(self, sh_degree: int = 3) -> None:
        super().__init__()
        self.max_sh_degree = sh_degree
        self.active_sh_degree = 0
        self.means = nn.Parameter(torch.zeros(0, 3))
        self.scales_raw = nn.Parameter(torch.zeros(0, 3))
        self.quats = nn.Parameter(torch.zeros(0, 4))
        self.opacity_raw = nn.Parameter(torch.zeros(0, 1))
        self.sh = nn.Parameter(torch.zeros(0, num_sh_coeffs(sh_degree), 3))
        self.max_radii2d: Tensor | None = None
        self.xyz_grad_accum: Tensor | None = None
        self.denom: Tensor | None = None

    @property
    def num_points(self) -> int:
        return int(self.means.shape[0])

    def activated_scale(self) -> Tensor:
        return torch.exp(self.scales_raw)

    def activated_opacity(self) -> Tensor:
        return torch.sigmoid(self.opacity_raw).squeeze(-1)

    def activated_quat(self) -> Tensor:
        return normalize_quat(self.quats)

    def oneup_sh_degree(self) -> None:
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def init_from_points(
        self,
        points: np.ndarray | Tensor,
        colors: np.ndarray | Tensor | None = None,
        spatial_scale: float = 1.0,
    ) -> None:
        if not torch.is_tensor(points):
            points = torch.tensor(np.asarray(points), dtype=torch.float32)
        points = points.float()
        n = points.shape[0]
        if colors is None:
            colors_t = torch.full((n, 3), 0.5, dtype=torch.float32)
        else:
            if not torch.is_tensor(colors):
                colors_t = torch.tensor(np.asarray(colors), dtype=torch.float32)
            else:
                colors_t = colors.float()
            if colors_t.max() > 1.5:
                colors_t = colors_t / 255.0

        dist = _mean_neighbor_distance(points).clamp_min(1e-4 * spatial_scale)
        scales = torch.log(dist.unsqueeze(-1).repeat(1, 3))
        quats = torch.zeros(n, 4)
        quats[:, 0] = 1.0
        opacity = inverse_sigmoid(torch.full((n, 1), 0.1))
        sh = torch.zeros(n, num_sh_coeffs(self.max_sh_degree), 3)
        sh[:, 0, :] = rgb_to_sh0(colors_t.clamp(0.0, 1.0))

        device = self.means.device
        self.means = nn.Parameter(points.to(device))
        self.scales_raw = nn.Parameter(scales.to(device))
        self.quats = nn.Parameter(quats.to(device))
        self.opacity_raw = nn.Parameter(opacity.to(device))
        self.sh = nn.Parameter(sh.to(device))
        self.max_radii2d = torch.zeros(n, device=device)
        self.xyz_grad_accum = torch.zeros(n, 1, device=device)
        self.denom = torch.zeros(n, 1, device=device)
        self.active_sh_degree = 0

    def state_tensors(self) -> dict[str, Tensor]:
        return {
            "means": self.means,
            "scales": self.activated_scale(),
            "quats": self.activated_quat(),
            "opacities": self.activated_opacity(),
            "sh": self.sh,
        }

    def save_ply(self, path: str) -> None:
        from gaussian_splatting.ply import write_gaussian_ply

        write_gaussian_ply(path, self)

    def load_ply(self, path: str) -> None:
        from gaussian_splatting.ply import read_gaussian_ply

        data = read_gaussian_ply(path)
        device = self.means.device
        self.means = nn.Parameter(data["means"].to(device))
        self.scales_raw = nn.Parameter(data["scales_raw"].to(device))
        self.quats = nn.Parameter(data["quats"].to(device))
        self.opacity_raw = nn.Parameter(data["opacity_raw"].to(device))
        self.sh = nn.Parameter(data["sh"].to(device))
        n = self.num_points
        self.max_radii2d = torch.zeros(n, device=device)
        self.xyz_grad_accum = torch.zeros(n, 1, device=device)
        self.denom = torch.zeros(n, 1, device=device)
        k = self.sh.shape[1]
        self.max_sh_degree = {1: 0, 4: 1, 9: 2, 16: 3}[k]
        self.active_sh_degree = self.max_sh_degree


def _mean_neighbor_distance(points: Tensor, k: int = 3) -> Tensor:
    """Approximate mean distance to k nearest neighbors (CPU-friendly)."""
    n = points.shape[0]
    if n == 1:
        return torch.ones(1, dtype=points.dtype)
    # Chunked pairwise distances to keep memory reasonable.
    dists = []
    chunk = 1024
    for i in range(0, n, chunk):
        p = points[i : i + chunk]
        d = torch.cdist(p, points)
        # Exclude self-distance.
        knn = torch.topk(d, k=min(k + 1, n), largest=False).values
        if n > 1:
            knn = knn[:, 1:]
        dists.append(knn.mean(dim=-1))
    return torch.cat(dists, dim=0)


@dataclass
class RenderOutput:
    image: Tensor  # (3, H, W)
    radii: Tensor  # (N,)
    means2d: Tensor  # (N, 2)
    visibility: Tensor  # (N,) bool
    depth: Tensor | None = None
    alpha: Tensor | None = None
