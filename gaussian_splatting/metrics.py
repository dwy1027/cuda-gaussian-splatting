"""Image quality metrics: PSNR, SSIM, optional LPIPS."""

from __future__ import annotations

import torch
from torch import Tensor

from gaussian_splatting.loss import ssim as ssim_metric


def psnr(pred: Tensor, target: Tensor, eps: float = 1e-10) -> float:
    mse = torch.mean((pred - target) ** 2).clamp_min(eps)
    return float((-10.0 * torch.log10(mse)).item())


def ssim(pred: Tensor, target: Tensor) -> float:
    return float(ssim_metric(pred, target).item())


def lpips_score(pred: Tensor, target: Tensor) -> float | None:
    """Return LPIPS if the optional package is installed, else None."""
    try:
        import lpips  # type: ignore
    except ImportError:
        return None
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    # LPIPS expects [-1, 1]
    fn = lpips.LPIPS(net="alex")
    fn = fn.to(pred.device)
    with torch.no_grad():
        val = fn(pred * 2 - 1, target * 2 - 1)
    return float(val.mean().item())
