"""PyTorch autograd wrapper around the CUDA tile rasterizer."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.autograd import Function

from gaussian_splatting.camera import TorchCamera
from gaussian_splatting.projection import ProjectedGaussians, project_gaussians


def _load_ext():
    try:
        from gaussian_splatting import _C  # type: ignore
        return _C
    except Exception:
        import importlib.util
        import os
        from pathlib import Path

        # Development builds may place the extension next to the package.
        root = Path(__file__).resolve().parent
        for candidate in root.glob("_C*.so"):
            spec = importlib.util.spec_from_file_location("gaussian_splatting._C", candidate)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
        raise


class CudaRasterizeFn(Function):
    @staticmethod
    def forward(
        ctx,
        means2d: Tensor,
        cov2d: Tensor,
        opacity: Tensor,
        rgb: Tensor,
        depths: Tensor,
        radii: Tensor,
        visible: Tensor,
        width: int,
        height: int,
        bg: Tensor,
    ) -> Tensor:
        ext = _load_ext()
        rgb_in = rgb.contiguous()
        image, conic, point_list, ranges, final_T, n_contrib = ext.rasterize_forward(
            means2d.contiguous(),
            cov2d.contiguous(),
            opacity.contiguous(),
            rgb_in,
            depths.contiguous(),
            radii.contiguous(),
            visible.contiguous(),
            int(width),
            int(height),
            bg.contiguous(),
        )
        ctx.save_for_backward(
            means2d, cov2d, conic, opacity, rgb_in, point_list, ranges, final_T, n_contrib, bg
        )
        ctx.width = int(width)
        ctx.height = int(height)
        return image.permute(2, 0, 1).contiguous()

    @staticmethod
    def backward(ctx, dL_dout: Tensor):
        ext = _load_ext()
        (
            means2d,
            cov2d,
            conic,
            opacity,
            rgb,
            point_list,
            ranges,
            final_T,
            n_contrib,
            bg,
        ) = ctx.saved_tensors
        dL_dimage = dL_dout.permute(1, 2, 0).contiguous()
        dmean, dcov, dopacity, drgb = ext.rasterize_backward(
            means2d,
            cov2d,
            conic,
            opacity,
            rgb,
            point_list,
            ranges,
            final_T,
            n_contrib,
            dL_dimage,
            bg,
            ctx.width,
            ctx.height,
        )
        return dmean, dcov, dopacity, drgb, None, None, None, None, None, None


def render_cuda(
    means: Tensor,
    scales: Tensor,
    quats: Tensor,
    opacities: Tensor,
    sh: Tensor,
    camera: TorchCamera,
    sh_degree: int,
    bg: Tensor | None = None,
) -> tuple[Tensor, ProjectedGaussians]:
    if bg is None:
        bg = torch.zeros(3, dtype=means.dtype, device=means.device)
    proj = project_gaussians(means, scales, quats, opacities, sh, camera, sh_degree)
    image = CudaRasterizeFn.apply(
        proj.means2d,
        proj.cov2d,
        proj.opacity,
        proj.rgb,
        proj.depths,
        proj.radii,
        proj.visible,
        camera.width,
        camera.height,
        bg,
    )
    return image, proj
