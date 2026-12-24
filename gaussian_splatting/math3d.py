"""Geometry helpers: quaternions, covariances, and activations."""

from __future__ import annotations

import torch
from torch import Tensor


def normalize_quat(q: Tensor, eps: float = 1e-8) -> Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(eps)


def quat_to_rotmat(q: Tensor) -> Tensor:
    """Convert unit quaternions (w, x, y, z) to rotation matrices.

    Args:
        q: (..., 4)
    Returns:
        R: (..., 3, 3)
    """
    q = normalize_quat(q)
    w, x, y, z = q.unbind(dim=-1)
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z

    r00 = ww + xx - yy - zz
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = ww - xx + yy - zz
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = ww - xx - yy + zz

    row0 = torch.stack((r00, r01, r02), dim=-1)
    row1 = torch.stack((r10, r11, r12), dim=-1)
    row2 = torch.stack((r20, r21, r22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def scale_rotation_to_covariance(scale: Tensor, quat: Tensor) -> Tensor:
    """World-space covariance Sigma = R S S^T R^T.

    Args:
        scale: (..., 3) positive axis scales
        quat: (..., 4)
    Returns:
        cov: (..., 3, 3)
    """
    r = quat_to_rotmat(quat)
    s = torch.diag_embed(scale)
    m = r @ s
    return m @ m.transpose(-1, -2)


def covariance_to_upper(cov: Tensor) -> Tensor:
    """Pack a symmetric 3x3 covariance as (xx, xy, xz, yy, yz, zz)."""
    return torch.stack(
        (
            cov[..., 0, 0],
            cov[..., 0, 1],
            cov[..., 0, 2],
            cov[..., 1, 1],
            cov[..., 1, 2],
            cov[..., 2, 2],
        ),
        dim=-1,
    )


def upper_to_covariance(upper: Tensor) -> Tensor:
    xx, xy, xz, yy, yz, zz = upper.unbind(dim=-1)
    row0 = torch.stack((xx, xy, xz), dim=-1)
    row1 = torch.stack((xy, yy, yz), dim=-1)
    row2 = torch.stack((xz, yz, zz), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def inverse_sigmoid(x: Tensor, eps: float = 1e-6) -> Tensor:
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


def homogeneous(points: Tensor) -> Tensor:
    ones = torch.ones_like(points[..., :1])
    return torch.cat((points, ones), dim=-1)
