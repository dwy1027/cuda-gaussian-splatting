"""CUDA vs CPU rasterizer checks. Skipped when no GPU is present.

When a CUDA device is available, a missing or unloadable extension is a
failure, not a skip.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gaussian_splatting.camera import Camera, look_at_opencv
from gaussian_splatting.projection import project_gaussians
from gaussian_splatting.rasterizer_cpu import (
    cov2d_grad_from_conic,
    rasterize_backward_numpy,
    rasterize_forward_numpy,
    render_cpu,
)
from gaussian_splatting.sh import rgb_to_sh0

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device not available"
)


def _load_cuda_ext():
    try:
        from gaussian_splatting.rasterizer_cuda import _load_ext

        return _load_ext()
    except Exception as exc:
        pytest.fail(f"CUDA is available but the rasterizer extension failed to load: {exc}")


def _screen_scene(seed: int, n: int, width: int, height: int, overlapping: bool):
    rng = np.random.default_rng(seed)
    if overlapping:
        means2d = rng.normal(loc=[width * 0.5, height * 0.5], scale=1.2, size=(n, 2))
    else:
        means2d = rng.uniform([1.0, 1.0], [width - 1.0, height - 1.0], size=(n, 2))
    cov_xx = rng.uniform(0.8, 2.8, size=n)
    cov_yy = rng.uniform(0.8, 2.8, size=n)
    cov_xy = rng.uniform(-0.35, 0.35, size=n)
    cov2d = np.stack((cov_xx, cov_xy, cov_yy), axis=-1)
    opacity = rng.uniform(0.25, 0.85, size=n)
    rgb = rng.uniform(0.05, 0.95, size=(n, 3))
    depths = rng.uniform(0.4, 4.0, size=n)
    radii = np.full(n, 7.0)
    visible = np.ones(n, dtype=bool)
    bg = np.array([0.02, 0.03, 0.04], dtype=np.float64)
    return {
        "means2d": means2d.astype(np.float64),
        "cov2d": cov2d.astype(np.float64),
        "opacity": opacity.astype(np.float64),
        "rgb": rgb.astype(np.float64),
        "depths": depths.astype(np.float64),
        "radii": radii.astype(np.float64),
        "visible": visible,
        "bg": bg,
        "width": width,
        "height": height,
    }


def _to_cuda_f32(scene: dict) -> dict:
    out = {}
    for key, value in scene.items():
        if key in ("width", "height"):
            out[key] = value
        elif key == "visible":
            out[key] = torch.tensor(value, device="cuda")
        else:
            out[key] = torch.tensor(value, device="cuda", dtype=torch.float32)
    return out


def _cuda_forward(ext, scene_cuda: dict):
    image, conic, point_list, ranges, final_T, n_contrib = ext.rasterize_forward(
        scene_cuda["means2d"].contiguous(),
        scene_cuda["cov2d"].contiguous(),
        scene_cuda["opacity"].contiguous(),
        scene_cuda["rgb"].contiguous(),
        scene_cuda["depths"].contiguous(),
        scene_cuda["radii"].contiguous(),
        scene_cuda["visible"].contiguous(),
        int(scene_cuda["width"]),
        int(scene_cuda["height"]),
        scene_cuda["bg"].contiguous(),
    )
    return image, conic, point_list, ranges, final_T, n_contrib


@pytest.mark.parametrize(
    "seed,n,overlapping",
    [
        (0, 6, True),
        (1, 8, True),
        (2, 10, False),
        (3, 12, True),
    ],
)
def test_cuda_forward_matches_cpu_reference(seed, n, overlapping):
    ext = _load_cuda_ext()
    scene = _screen_scene(seed, n, width=24, height=24, overlapping=overlapping)
    cpu_img, _ = rasterize_forward_numpy(
        scene["means2d"],
        scene["cov2d"],
        scene["opacity"],
        scene["rgb"],
        scene["depths"],
        scene["radii"],
        scene["visible"],
        scene["width"],
        scene["height"],
        scene["bg"],
    )
    cuda_img, *_ = _cuda_forward(ext, _to_cuda_f32(scene))
    cuda_np = cuda_img.detach().cpu().numpy()
    max_abs = float(np.max(np.abs(cuda_np - cpu_img.astype(np.float32))))
    print(
        f"forward seed={seed} n={n} overlapping={overlapping} max_abs_err={max_abs:.6e}"
    )
    assert max_abs < 2e-3, f"CUDA vs CPU max abs error {max_abs}"


def test_cuda_forward_near_plane_and_overlap():
    """Full 3D path: overlapping Gaussians, one of them near the 0.2 near plane."""
    ext = _load_cuda_ext()
    from gaussian_splatting.rasterizer_cuda import render_cuda

    R, t = look_at_opencv(
        np.array([0.0, 0.0, -3.0]), np.zeros(3), up=np.array([0.0, 1.0, 0.0])
    )
    cam_cpu = Camera(
        width=20, height=20, fx=20.0, fy=20.0, cx=10.0, cy=10.0, R=R, t=t
    ).to_torch("cpu")
    cam_gpu = Camera(
        width=20, height=20, fx=20.0, fy=20.0, cx=10.0, cy=10.0, R=R, t=t
    ).to_torch("cuda")

    # Camera looks toward +Z from z=-3, so world z=-2.75 is 0.25 in front of the camera.
    means = torch.tensor(
        [
            [0.00, 0.00, -2.75],
            [0.05, 0.02, 0.00],
            [-0.04, 0.03, 0.10],
            [0.02, -0.05, 0.20],
        ],
        dtype=torch.float32,
    )
    scales = torch.tensor(
        [[0.08, 0.07, 0.06], [0.16, 0.12, 0.10], [0.14, 0.15, 0.11], [0.13, 0.11, 0.12]]
    )
    quats = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.95, 0.1, 0.0, 0.05],
            [0.9, 0.0, 0.2, 0.1],
            [1.0, 0.0, 0.0, 0.0],
        ]
    )
    opac = torch.tensor([0.7, 0.65, 0.6, 0.55])
    sh = torch.zeros(4, 16, 3)
    sh[:, 0, :] = rgb_to_sh0(
        torch.tensor([[0.9, 0.2, 0.1], [0.1, 0.8, 0.2], [0.2, 0.3, 0.9], [0.8, 0.7, 0.2]])
    )

    proj = project_gaussians(means, scales, quats, opac, sh, cam_cpu, 0)
    assert bool(proj.visible.any())
    img_cpu, _ = render_cpu(means, scales, quats, opac, sh, cam_cpu, 0)
    img_gpu, _ = render_cuda(
        means.cuda(), scales.cuda(), quats.cuda(), opac.cuda(), sh.cuda(), cam_gpu, 0
    )
    max_abs = float((img_cpu - img_gpu.cpu()).abs().max())
    print(f"near-plane/overlap full render max_abs_err={max_abs:.6e}")
    assert max_abs < 3e-3
    # Keep the extension import live so a load failure cannot be skipped.
    assert ext is not None


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cuda_backward_matches_cpu_analytic(seed):
    ext = _load_cuda_ext()
    scene = _screen_scene(seed, n=7, width=16, height=16, overlapping=True)
    cpu_img, state = rasterize_forward_numpy(
        scene["means2d"],
        scene["cov2d"],
        scene["opacity"],
        scene["rgb"],
        scene["depths"],
        scene["radii"],
        scene["visible"],
        scene["width"],
        scene["height"],
        scene["bg"],
    )
    rng = np.random.default_rng(seed + 17)
    dL = rng.normal(size=cpu_img.shape).astype(np.float64)
    cpu_grads = rasterize_backward_numpy(dL, state)
    cpu_dcov = cov2d_grad_from_conic(scene["cov2d"], state.conic, cpu_grads["conic"])

    scene_cuda = _to_cuda_f32(scene)
    image, conic, point_list, ranges, final_T, n_contrib = _cuda_forward(ext, scene_cuda)
    dL_cuda = torch.tensor(dL, device="cuda", dtype=torch.float32)
    dmean, dcov, dopacity, drgb = ext.rasterize_backward(
        scene_cuda["means2d"],
        scene_cuda["cov2d"],
        conic,
        scene_cuda["opacity"],
        scene_cuda["rgb"],
        point_list,
        ranges,
        final_T,
        n_contrib,
        dL_cuda.contiguous(),
        scene_cuda["bg"],
        scene["width"],
        scene["height"],
    )
    pairs = {
        "means2d": (dmean.cpu().numpy(), cpu_grads["means2d"]),
        "cov2d": (dcov.cpu().numpy(), cpu_dcov),
        "opacity": (dopacity.cpu().numpy(), cpu_grads["opacity"]),
        "rgb": (drgb.cpu().numpy(), cpu_grads["rgb"]),
    }
    for name, (cuda_g, cpu_g) in pairs.items():
        max_abs = float(np.max(np.abs(cuda_g - cpu_g.astype(np.float32))))
        print(f"backward analytic seed={seed} {name} max_abs_err={max_abs:.6e}")
        assert max_abs < 5e-3, f"{name} CUDA vs CPU grad max abs error {max_abs}"


def test_cuda_backward_matches_finite_differences():
    ext = _load_cuda_ext()
    scene = _screen_scene(4, n=4, width=12, height=12, overlapping=True)
    scene_cuda = _to_cuda_f32(scene)
    image, conic, point_list, ranges, final_T, n_contrib = _cuda_forward(ext, scene_cuda)
    dL = torch.ones_like(image)
    dmean, dcov, dopacity, drgb = ext.rasterize_backward(
        scene_cuda["means2d"],
        scene_cuda["cov2d"],
        conic,
        scene_cuda["opacity"],
        scene_cuda["rgb"],
        point_list,
        ranges,
        final_T,
        n_contrib,
        dL.contiguous(),
        scene_cuda["bg"],
        scene["width"],
        scene["height"],
    )

    def loss_of(updated: dict) -> float:
        img, *_ = _cuda_forward(ext, updated)
        return float(img.sum().item())

    eps = 1e-3
    base = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in scene_cuda.items()}

    def fd_tensor(key: str, index, analytic: float) -> None:
        plus = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in base.items()}
        minus = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in base.items()}
        plus[key][index] += eps
        minus[key][index] -= eps
        fd = (loss_of(plus) - loss_of(minus)) / (2 * eps)
        err = abs(fd - analytic)
        print(f"fd {key}{index} fd={fd:.6e} analytic={analytic:.6e} abs_err={err:.6e}")
        assert err < 8e-3, f"FD mismatch for {key}{index}: fd={fd} analytic={analytic}"

    fd_tensor("means2d", (0, 0), float(dmean[0, 0]))
    fd_tensor("means2d", (1, 1), float(dmean[1, 1]))
    fd_tensor("opacity", (0,), float(dopacity[0]))
    fd_tensor("cov2d", (0, 0), float(dcov[0, 0]))
    fd_tensor("cov2d", (2, 1), float(dcov[2, 1]))
    fd_tensor("rgb", (0, 1), float(drgb[0, 1]))


def test_cuda_gradcheck_float32_small_scene():
    """gradcheck on the CUDA autograd wrapper. Kernels are float32, so this is not float64."""
    _load_cuda_ext()
    from gaussian_splatting.rasterizer_cuda import CudaRasterizeFn

    dtype = torch.float32
    device = torch.device("cuda")
    means2d = torch.tensor([[5.2, 6.1], [6.4, 5.5]], device=device, dtype=dtype, requires_grad=True)
    cov2d = torch.tensor([[1.5, 0.1, 1.4], [1.3, -0.08, 1.6]], device=device, dtype=dtype, requires_grad=True)
    opacity = torch.tensor([0.6, 0.5], device=device, dtype=dtype, requires_grad=True)
    rgb = torch.tensor([[0.7, 0.2, 0.1], [0.15, 0.65, 0.3]], device=device, dtype=dtype, requires_grad=True)
    depths = torch.tensor([1.0, 1.8], device=device, dtype=dtype)
    radii = torch.tensor([5.0, 5.0], device=device, dtype=dtype)
    visible = torch.tensor([True, True], device=device)
    bg = torch.zeros(3, device=device, dtype=dtype)

    def fn(m, c, o, col):
        return CudaRasterizeFn.apply(m, c, o, col, depths, radii, visible, 10, 10, bg)

    # float64 CUDA gradcheck is not possible: the kernels are float32.
    assert torch.autograd.gradcheck(
        fn, (means2d, cov2d, opacity, rgb), eps=1e-3, atol=2e-2, rtol=2e-2
    )
