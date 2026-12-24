"""EWA projection of 3D Gaussians to screen-space 2D Gaussians."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from gaussian_splatting.camera import TorchCamera
from gaussian_splatting.math3d import covariance_to_upper, scale_rotation_to_covariance
from gaussian_splatting.sh import sh_to_rgb


# Low-pass variance added to the 2D covariance diagonal (Kerbl et al.).
COV2D_BLUR = 0.3
# Near plane used by 3DGS.
NEAR_PLANE = 0.2


@dataclass
class ProjectedGaussians:
    means2d: Tensor  # (N, 2)
    cov2d: Tensor  # (N, 3)  xx, xy, yy
    conic: Tensor  # (N, 3)  inverse of cov2d
    depths: Tensor  # (N,)
    radii: Tensor  # (N,)
    rgb: Tensor  # (N, 3)
    opacity: Tensor  # (N,)
    visible: Tensor  # (N,) bool
    means_cam: Tensor  # (N, 3)


def project_gaussians(
    means: Tensor,
    scales: Tensor,
    quats: Tensor,
    opacities: Tensor,
    sh: Tensor,
    camera: TorchCamera,
    sh_degree: int,
    cov2d_blur: float = COV2D_BLUR,
) -> ProjectedGaussians:
    """Project anisotropic 3D Gaussians with the EWA Jacobian (Zwicker et al.)."""
    device = means.device
    n = means.shape[0]
    w2c = camera.w2c.to(device=device, dtype=means.dtype)
    r_w2c = w2c[:3, :3]
    t_w2c = w2c[:3, 3]

    means_cam = means @ r_w2c.T + t_w2c
    depths = means_cam[:, 2]
    x, y, z = means_cam.unbind(dim=-1)
    z_safe = z.clamp_min(1e-6)

    fx, fy, cx, cy = camera.fx, camera.fy, camera.cx, camera.cy
    means2d = torch.stack((fx * x / z_safe + cx, fy * y / z_safe + cy), dim=-1)

    cov3d = scale_rotation_to_covariance(scales, quats)
    cov2d = ewa_project_covariance(cov3d, means_cam, r_w2c, fx, fy, cov2d_blur)
    conic, det = invert_cov2d(cov2d)

    # 3-sigma radius from the larger eigenvalue of the 2D covariance.
    mid = 0.5 * (cov2d[:, 0] + cov2d[:, 2])
    disc = (mid * mid - det).clamp_min(0.1)
    lambda_max = mid + torch.sqrt(disc)
    radii = torch.ceil(3.0 * torch.sqrt(lambda_max.clamp_min(1e-8)))

    dirs = means - camera.campos.to(device=device, dtype=means.dtype)
    rgb = sh_to_rgb(sh_degree, sh, dirs)

    visible = (
        (depths > NEAR_PLANE)
        & (det > 1e-12)
        & (radii > 0)
        & (means2d[:, 0] + radii >= 0)
        & (means2d[:, 0] - radii < camera.width)
        & (means2d[:, 1] + radii >= 0)
        & (means2d[:, 1] - radii < camera.height)
        & torch.isfinite(means2d).all(dim=-1)
        & torch.isfinite(cov2d).all(dim=-1)
    )

    radii = torch.where(visible, radii, torch.zeros_like(radii))
    return ProjectedGaussians(
        means2d=means2d,
        cov2d=cov2d,
        conic=conic,
        depths=depths,
        radii=radii,
        rgb=rgb,
        opacity=opacities,
        visible=visible,
        means_cam=means_cam,
    )


def ewa_project_covariance(
    cov3d: Tensor,
    means_cam: Tensor,
    r_w2c: Tensor,
    fx: float,
    fy: float,
    cov2d_blur: float = COV2D_BLUR,
) -> Tensor:
    """Compute the 2D screen-space covariance via the projective Jacobian.

    J = d(pixel) / d(camera xyz), W = R_w2c, Sigma' = J W Sigma W^T J^T.
    Returns packed (xx, xy, yy).
    """
    x, y, z = means_cam.unbind(dim=-1)
    z = z.clamp_min(1e-6)
    zeros = torch.zeros_like(z)
    # J is 2x3 (we only need the image-plane rows).
    j00 = fx / z
    j02 = -fx * x / (z * z)
    j11 = fy / z
    j12 = -fy * y / (z * z)
    j = torch.stack(
        (
            torch.stack((j00, zeros, j02), dim=-1),
            torch.stack((zeros, j11, j12), dim=-1),
        ),
        dim=-2,
    )  # (N, 2, 3)

    w = r_w2c.to(dtype=cov3d.dtype, device=cov3d.device)
    t = j @ w  # (N, 2, 3)
    cov2d_full = t @ cov3d @ t.transpose(-1, -2)  # (N, 2, 2)

    xx = cov2d_full[:, 0, 0] + cov2d_blur
    xy = cov2d_full[:, 0, 1]
    yy = cov2d_full[:, 1, 1] + cov2d_blur
    return torch.stack((xx, xy, yy), dim=-1)


def invert_cov2d(cov2d: Tensor) -> tuple[Tensor, Tensor]:
    xx, xy, yy = cov2d.unbind(dim=-1)
    det = xx * yy - xy * xy
    det_safe = det.clamp_min(1e-12)
    conic = torch.stack((yy / det_safe, -xy / det_safe, xx / det_safe), dim=-1)
    return conic, det


def pack_cov3d_upper(scales: Tensor, quats: Tensor) -> Tensor:
    return covariance_to_upper(scale_rotation_to_covariance(scales, quats))
