"""Device-dispatching render entry point."""

from __future__ import annotations

import torch
from torch import Tensor

from gaussian_splatting.camera import TorchCamera
from gaussian_splatting.model import GaussianModel, RenderOutput
from gaussian_splatting.projection import ProjectedGaussians
from gaussian_splatting.rasterizer_cpu import render_cpu


def cuda_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from gaussian_splatting import _C  # noqa: F401
    except Exception:
        return False
    return True


def render(
    model: GaussianModel,
    camera: TorchCamera,
    bg: Tensor | None = None,
    device: str | None = None,
) -> RenderOutput:
    means = model.means
    scales = model.activated_scale()
    quats = model.activated_quat()
    opacities = model.activated_opacity()
    sh = model.sh
    if bg is None:
        bg = torch.zeros(3, dtype=means.dtype, device=means.device)

    use_cuda = (device == "cuda") or (
        device is None and means.is_cuda and cuda_available()
    )
    if use_cuda:
        from gaussian_splatting.rasterizer_cuda import render_cuda

        image, proj = render_cuda(
            means, scales, quats, opacities, sh, camera, model.active_sh_degree, bg
        )
    else:
        image, proj = render_cpu(
            means, scales, quats, opacities, sh, camera, model.active_sh_degree, bg
        )

    if model.max_radii2d is not None:
        with torch.no_grad():
            model.max_radii2d = torch.maximum(model.max_radii2d, proj.radii.detach())

    return RenderOutput(
        image=image,
        radii=proj.radii,
        means2d=proj.means2d,
        visibility=proj.visible,
    )
