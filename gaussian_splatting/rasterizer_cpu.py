"""CPU reference rasterizer: tile binning, depth sort, alpha compositing.

The forward and backward passes are written in NumPy so they can be checked
against finite differences without a GPU. A thin PyTorch autograd wrapper
exposes the same math to the training loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.autograd import Function

from gaussian_splatting.camera import TorchCamera
from gaussian_splatting.projection import ProjectedGaussians, project_gaussians

TILE_SIZE = 16
ALPHA_MIN = 1.0 / 255.0
ALPHA_MAX = 0.99
T_STOP = 1e-4


@dataclass
class RasterState:
    """Intermediates needed by the analytic backward pass."""

    final_T: np.ndarray  # (H, W)
    n_contrib: np.ndarray  # (H, W) int32
    means2d: np.ndarray
    conic: np.ndarray
    opacity: np.ndarray
    rgb: np.ndarray
    radii: np.ndarray
    depths: np.ndarray
    visible: np.ndarray
    bg: np.ndarray
    width: int
    height: int
    tile_lists: list[np.ndarray]


def _as_numpy(x: Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    return x.detach().cpu().numpy()


def tile_bounds(width: int, height: int, tile_size: int = TILE_SIZE) -> tuple[int, int]:
    tiles_x = (width + tile_size - 1) // tile_size
    tiles_y = (height + tile_size - 1) // tile_size
    return tiles_x, tiles_y


def bin_gaussians_to_tiles(
    means2d: np.ndarray,
    radii: np.ndarray,
    depths: np.ndarray,
    visible: np.ndarray,
    width: int,
    height: int,
    tile_size: int = TILE_SIZE,
) -> list[np.ndarray]:
    """Assign visible Gaussians to overlapping tiles and depth-sort each tile.

    Returns a list of int arrays, one per tile, holding Gaussian indices in
    front-to-back order. Tile layout is row-major: tile_id = ty * tiles_x + tx.
    """
    tiles_x, tiles_y = tile_bounds(width, height, tile_size)
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(tiles_x * tiles_y)]
    n = means2d.shape[0]
    for i in range(n):
        if not bool(visible[i]) or radii[i] <= 0:
            continue
        mx, my = float(means2d[i, 0]), float(means2d[i, 1])
        r = float(radii[i])
        tx0 = max(0, int(np.floor((mx - r) / tile_size)))
        ty0 = max(0, int(np.floor((my - r) / tile_size)))
        tx1 = min(tiles_x - 1, int(np.floor((mx + r) / tile_size)))
        ty1 = min(tiles_y - 1, int(np.floor((my + r) / tile_size)))
        depth = float(depths[i])
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                buckets[ty * tiles_x + tx].append((depth, i))
    sorted_tiles: list[np.ndarray] = []
    for bucket in buckets:
        if not bucket:
            sorted_tiles.append(np.zeros((0,), dtype=np.int32))
            continue
        bucket.sort(key=lambda item: (item[0], item[1]))
        sorted_tiles.append(np.array([idx for _, idx in bucket], dtype=np.int32))
    return sorted_tiles


def _float_dtype(*arrays: np.ndarray) -> np.dtype:
    for arr in arrays:
        if np.asarray(arr).dtype == np.float64:
            return np.dtype(np.float64)
    return np.dtype(np.float32)


def _invert_cov2d_np(cov2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dtype = cov2d.dtype if cov2d.dtype in (np.float32, np.float64) else np.float32
    xx, xy, yy = cov2d[:, 0], cov2d[:, 1], cov2d[:, 2]
    det = xx * yy - xy * xy
    det_safe = np.maximum(det, 1e-12)
    conic = np.stack((yy / det_safe, -xy / det_safe, xx / det_safe), axis=-1)
    return conic.astype(dtype), det.astype(dtype)


def _eval_alpha(
    mean: np.ndarray,
    conic: np.ndarray,
    opacity: float,
    px: int,
    py: int,
) -> tuple[float, float, float, float] | None:
    """Return (alpha, power, dx, dy) or None if the sample is skipped."""
    dx = float(mean[0]) - (px + 0.5)
    dy = float(mean[1]) - (py + 0.5)
    a, b, c = float(conic[0]), float(conic[1]), float(conic[2])
    power = -0.5 * (a * dx * dx + c * dy * dy) - b * dx * dy
    if power > 0.0:
        return None
    g = float(np.exp(power))
    alpha = min(ALPHA_MAX, opacity * g)
    if alpha < ALPHA_MIN:
        return None
    return alpha, power, dx, dy


def rasterize_forward_numpy(
    means2d: np.ndarray,
    cov2d: np.ndarray,
    opacity: np.ndarray,
    rgb: np.ndarray,
    depths: np.ndarray,
    radii: np.ndarray,
    visible: np.ndarray,
    width: int,
    height: int,
    bg: np.ndarray,
    tile_size: int = TILE_SIZE,
) -> tuple[np.ndarray, RasterState]:
    """Front-to-back tile rasterization.

    Returns:
        image: (H, W, 3) float32
        state: intermediates for backward
    """
    dtype = _float_dtype(means2d, cov2d, opacity, rgb, depths, radii, bg)
    means2d = np.asarray(means2d, dtype=dtype)
    cov2d = np.asarray(cov2d, dtype=dtype)
    opacity = np.asarray(opacity, dtype=dtype).reshape(-1)
    rgb = np.clip(np.asarray(rgb, dtype=dtype), 0.0, None)
    depths = np.asarray(depths, dtype=dtype).reshape(-1)
    radii = np.asarray(radii, dtype=dtype).reshape(-1)
    visible = np.asarray(visible, dtype=bool).reshape(-1)
    bg = np.asarray(bg, dtype=dtype).reshape(3)

    conic, _ = _invert_cov2d_np(cov2d)
    tiles = bin_gaussians_to_tiles(
        means2d, radii, depths, visible, width, height, tile_size
    )
    tiles_x, tiles_y = tile_bounds(width, height, tile_size)

    image = np.empty((height, width, 3), dtype=dtype)
    image[...] = bg
    final_T = np.ones((height, width), dtype=dtype)
    n_contrib = np.zeros((height, width), dtype=np.int32)

    for ty in range(tiles_y):
        for tx in range(tiles_x):
            ids = tiles[ty * tiles_x + tx]
            y0 = ty * tile_size
            x0 = tx * tile_size
            y1 = min(height, y0 + tile_size)
            x1 = min(width, x0 + tile_size)
            if ids.size == 0:
                continue
            for py in range(y0, y1):
                for px in range(x0, x1):
                    T = 1.0
                    color = np.zeros(3, dtype=image.dtype)
                    contrib = 0
                    for gid in ids:
                        contrib += 1
                        sample = _eval_alpha(
                            means2d[gid], conic[gid], float(opacity[gid]), px, py
                        )
                        if sample is None:
                            continue
                        alpha = sample[0]
                        color += (alpha * T) * rgb[gid]
                        T *= 1.0 - alpha
                        if T < T_STOP:
                            break
                    image[py, px] = color + T * bg
                    final_T[py, px] = T
                    n_contrib[py, px] = contrib

    state = RasterState(
        final_T=final_T,
        n_contrib=n_contrib,
        means2d=means2d,
        conic=conic,
        opacity=opacity,
        rgb=rgb,
        radii=radii,
        depths=depths,
        visible=visible,
        bg=bg,
        width=width,
        height=height,
        tile_lists=tiles,
    )
    return image, state


def rasterize_backward_numpy(
    dL_dimage: np.ndarray,
    state: RasterState,
) -> dict[str, np.ndarray]:
    """Analytic gradients of the tile rasterizer w.r.t. 2D Gaussian parameters."""
    dtype = state.means2d.dtype
    dL_dimage = np.asarray(dL_dimage, dtype=dtype)
    height, width = state.height, state.width
    n = state.means2d.shape[0]
    dL_dmean2d = np.zeros((n, 2), dtype=dtype)
    dL_dconic = np.zeros((n, 3), dtype=dtype)
    dL_dopacity = np.zeros((n,), dtype=dtype)
    dL_drgb = np.zeros((n, 3), dtype=dtype)

    tiles = state.tile_lists
    tile_size = TILE_SIZE
    tiles_x, tiles_y = tile_bounds(width, height, tile_size)
    bg = state.bg

    for ty in range(tiles_y):
        for tx in range(tiles_x):
            ids = tiles[ty * tiles_x + tx]
            if ids.size == 0:
                continue
            y0 = ty * tile_size
            x0 = tx * tile_size
            y1 = min(height, y0 + tile_size)
            x1 = min(width, x0 + tile_size)
            for py in range(y0, y1):
                for px in range(x0, x1):
                    last = int(state.n_contrib[py, px])
                    if last == 0:
                        continue
                    dL_dpix = dL_dimage[py, px]
                    visited = ids[:last]
                    T = float(state.final_T[py, px])
                    accum = bg.copy()
                    for gid in visited[::-1]:
                        sample = _eval_alpha(
                            state.means2d[gid],
                            state.conic[gid],
                            float(state.opacity[gid]),
                            px,
                            py,
                        )
                        if sample is None:
                            continue
                        alpha, power, dx, dy = sample
                        g = float(np.exp(power))
                        T = T / max(1.0 - alpha, 1e-6)
                        color = state.rgb[gid]
                        dL_dalpha = float(np.dot((color - accum) * T, dL_dpix))
                        dL_drgb[gid] += (alpha * T) * dL_dpix

                        opac = float(state.opacity[gid])
                        alpha_unclamped = opac * g
                        if alpha_unclamped <= ALPHA_MAX:
                            dL_dopacity[gid] += dL_dalpha * g
                            dL_dpower = dL_dalpha * opac * g
                            a = float(state.conic[gid, 0])
                            b = float(state.conic[gid, 1])
                            c = float(state.conic[gid, 2])
                            dL_dconic[gid, 0] += dL_dpower * (-0.5 * dx * dx)
                            dL_dconic[gid, 1] += dL_dpower * (-dx * dy)
                            dL_dconic[gid, 2] += dL_dpower * (-0.5 * dy * dy)
                            dpower_ddx = -a * dx - b * dy
                            dpower_ddy = -c * dy - b * dx
                            dL_dmean2d[gid, 0] += dL_dpower * dpower_ddx
                            dL_dmean2d[gid, 1] += dL_dpower * dpower_ddy
                        accum = alpha * color + (1.0 - alpha) * accum

    return {
        "means2d": dL_dmean2d,
        "conic": dL_dconic,
        "opacity": dL_dopacity,
        "rgb": dL_drgb,
    }


def cov2d_grad_from_conic(
    cov2d: np.ndarray, conic: np.ndarray, dL_dconic: np.ndarray
) -> np.ndarray:
    """Propagate dL/dconic to dL/dcov2d for packed (xx, xy, yy).

    det = xx*yy - xy^2
    a = yy/det, b = -xy/det, c = xx/det
    """
    xx, xy, yy = cov2d[:, 0], cov2d[:, 1], cov2d[:, 2]
    det = xx * yy - xy * xy
    det2 = np.maximum(det, 1e-12) ** 2
    dA, dB, dC = dL_dconic[:, 0], dL_dconic[:, 1], dL_dconic[:, 2]

    # Jacobian of (a, b, c) w.r.t. (xx, xy, yy)
    da_dxx = -(yy * yy) / det2
    da_dxy = (2.0 * yy * xy) / det2
    da_dyy = -(xy * xy) / det2

    db_dxx = (xy * yy) / det2
    db_dxy = -1.0 / np.maximum(det, 1e-12) - (2.0 * xy * xy) / det2
    db_dyy = (xy * xx) / det2

    dc_dxx = -(xy * xy) / det2
    dc_dxy = (2.0 * xx * xy) / det2
    dc_dyy = -(xx * xx) / det2

    dxx = dA * da_dxx + dB * db_dxx + dC * dc_dxx
    dxy = dA * da_dxy + dB * db_dxy + dC * dc_dxy
    dyy = dA * da_dyy + dB * db_dyy + dC * dc_dyy
    out = np.stack((dxx, dxy, dyy), axis=-1).astype(cov2d.dtype)
    out[det <= 1e-12] = 0.0
    return out


class CpuRasterizeFullFn(Function):
    """Rasterize with cov2d inputs; backward returns cov2d gradients."""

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
        rgb_clamped = rgb.clamp_min(0.0)
        image, state = rasterize_forward_numpy(
            _as_numpy(means2d),
            _as_numpy(cov2d),
            _as_numpy(opacity),
            _as_numpy(rgb_clamped),
            _as_numpy(depths),
            _as_numpy(radii),
            _as_numpy(visible),
            int(width),
            int(height),
            _as_numpy(bg),
        )
        ctx.state = state
        ctx.save_for_backward(cov2d, rgb)
        out = torch.from_numpy(image).to(device=means2d.device, dtype=means2d.dtype)
        return out.permute(2, 0, 1).contiguous()

    @staticmethod
    def backward(ctx, dL_dout: Tensor):
        cov2d, rgb = ctx.saved_tensors
        dL_dimage = dL_dout.permute(1, 2, 0).detach().cpu().numpy()
        grads = rasterize_backward_numpy(dL_dimage, ctx.state)
        d_cov = cov2d_grad_from_conic(
            _as_numpy(cov2d), ctx.state.conic, grads["conic"]
        )
        device = dL_dout.device
        dtype = dL_dout.dtype
        d_means2d = torch.from_numpy(grads["means2d"]).to(device=device, dtype=dtype)
        d_cov2d = torch.from_numpy(d_cov).to(device=device, dtype=dtype)
        d_opacity = torch.from_numpy(grads["opacity"]).to(device=device, dtype=dtype)
        d_rgb = torch.from_numpy(grads["rgb"]).to(device=device, dtype=dtype)
        d_rgb = d_rgb * (rgb > 0).to(dtype=dtype)
        return (
            d_means2d,
            d_cov2d,
            d_opacity,
            d_rgb,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def render_cpu(
    means: Tensor,
    scales: Tensor,
    quats: Tensor,
    opacities: Tensor,
    sh: Tensor,
    camera: TorchCamera,
    sh_degree: int,
    bg: Tensor | None = None,
) -> tuple[Tensor, ProjectedGaussians]:
    """Full CPU render: project + tile rasterize. Image is (3, H, W)."""
    if bg is None:
        bg = torch.zeros(3, dtype=means.dtype, device=means.device)
    proj = project_gaussians(means, scales, quats, opacities, sh, camera, sh_degree)
    image = CpuRasterizeFullFn.apply(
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
