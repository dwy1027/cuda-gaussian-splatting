"""Real spherical harmonics up to degree 3, matching Kerbl et al. 3DGS."""

from __future__ import annotations

import torch
from torch import Tensor

# Constants from the real SH basis used by 3DGS / Sloan JCGT 2013.
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
SH_C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)

# Number of SH coefficients per channel for degrees 0..3
SH_COEFFS = (1, 4, 9, 16)


def num_sh_coeffs(degree: int) -> int:
    if degree < 0 or degree > 3:
        raise ValueError(f"SH degree must be in [0, 3], got {degree}")
    return SH_COEFFS[degree]


def rgb_to_sh0(rgb: Tensor) -> Tensor:
    """Convert linear RGB in [0, 1] to the degree-0 SH DC term."""
    return (rgb - 0.5) / SH_C0


def sh0_to_rgb(sh0: Tensor) -> Tensor:
    return sh0 * SH_C0 + 0.5


def eval_sh(degree: int, sh: Tensor, dirs: Tensor) -> Tensor:
    """Evaluate view-dependent color from SH coefficients.

    Args:
        degree: active SH degree in {0, 1, 2, 3}
        sh: (..., K, 3) coefficients, K >= (degree+1)^2
        dirs: (..., 3) unit view directions (world space, camera to point
            or point to camera; 3DGS uses the direction from camera to the
            Gaussian mean)
    Returns:
        rgb: (..., 3) not clamped
    """
    if degree < 0 or degree > 3:
        raise ValueError(f"SH degree must be in [0, 3], got {degree}")

    result = SH_C0 * sh[..., 0, :]
    if degree == 0:
        return result

    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x, y, z = dirs.unbind(dim=-1)
    result = (
        result
        - SH_C1 * y.unsqueeze(-1) * sh[..., 1, :]
        + SH_C1 * z.unsqueeze(-1) * sh[..., 2, :]
        - SH_C1 * x.unsqueeze(-1) * sh[..., 3, :]
    )
    if degree == 1:
        return result

    xx, yy, zz = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z
    result = (
        result
        + SH_C2[0] * xy.unsqueeze(-1) * sh[..., 4, :]
        + SH_C2[1] * yz.unsqueeze(-1) * sh[..., 5, :]
        + SH_C2[2] * (2.0 * zz - xx - yy).unsqueeze(-1) * sh[..., 6, :]
        + SH_C2[3] * xz.unsqueeze(-1) * sh[..., 7, :]
        + SH_C2[4] * (xx - yy).unsqueeze(-1) * sh[..., 8, :]
    )
    if degree == 2:
        return result

    result = (
        result
        + SH_C3[0] * (y * (3.0 * xx - yy)).unsqueeze(-1) * sh[..., 9, :]
        + SH_C3[1] * (xy * z).unsqueeze(-1) * sh[..., 10, :]
        + SH_C3[2] * (y * (4.0 * zz - xx - yy)).unsqueeze(-1) * sh[..., 11, :]
        + SH_C3[3] * (z * (2.0 * zz - 3.0 * xx - 3.0 * yy)).unsqueeze(-1) * sh[..., 12, :]
        + SH_C3[4] * (x * (4.0 * zz - xx - yy)).unsqueeze(-1) * sh[..., 13, :]
        + SH_C3[5] * (z * (xx - yy)).unsqueeze(-1) * sh[..., 14, :]
        + SH_C3[6] * (x * (xx - 3.0 * yy)).unsqueeze(-1) * sh[..., 15, :]
    )
    return result


def sh_to_rgb(degree: int, sh: Tensor, dirs: Tensor) -> Tensor:
    """SH evaluation with the 3DGS +0.5 bias. Values may exceed [0, 1]."""
    return eval_sh(degree, sh, dirs) + 0.5
