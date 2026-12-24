import numpy as np
import pytest
import torch

from gaussian_splatting.camera import Camera, look_at_opencv
from gaussian_splatting.rasterizer_cpu import (
    CpuRasterizeFullFn,
    cov2d_grad_from_conic,
    rasterize_backward_numpy,
    rasterize_forward_numpy,
    render_cpu,
)
from gaussian_splatting.sh import rgb_to_sh0


def _tiny_scene():
    means2d = np.array([[3.0, 4.0], [5.0, 4.0]], np.float32)
    cov2d = np.array([[1.5, 0.2, 1.5], [1.2, -0.1, 1.8]], np.float32)
    opacity = np.array([0.7, 0.6], np.float32)
    rgb = np.array([[1.0, 0.2, 0.1], [0.1, 0.8, 0.3]], np.float32)
    depths = np.array([1.0, 2.0], np.float32)
    radii = np.array([6.0, 6.0], np.float32)
    visible = np.array([True, True])
    bg = np.zeros(3, np.float32)
    return means2d, cov2d, opacity, rgb, depths, radii, visible, bg


def test_forward_produces_image():
    means2d, cov2d, opacity, rgb, depths, radii, visible, bg = _tiny_scene()
    img, state = rasterize_forward_numpy(
        means2d, cov2d, opacity, rgb, depths, radii, visible, 8, 8, bg
    )
    assert img.shape == (8, 8, 3)
    assert img.max() > 0.05
    assert state.final_T.min() < 1.0


def test_analytic_backward_matches_finite_differences():
    means2d, cov2d, opacity, rgb, depths, radii, visible, bg = _tiny_scene()
    img, state = rasterize_forward_numpy(
        means2d, cov2d, opacity, rgb, depths, radii, visible, 8, 8, bg
    )
    grads = rasterize_backward_numpy(np.ones_like(img), state)
    d_cov = cov2d_grad_from_conic(cov2d, state.conic, grads["conic"])

    def loss(m=means2d, c=cov2d, o=opacity, r=rgb):
        im, _ = rasterize_forward_numpy(m, c, o, r, depths, radii, visible, 8, 8, bg)
        return float(im.sum())

    eps = 1e-3
    for i in range(2):
        for k in range(2):
            mp, mm = means2d.copy(), means2d.copy()
            mp[i, k] += eps
            mm[i, k] -= eps
            fd = (loss(m=mp) - loss(m=mm)) / (2 * eps)
            assert abs(fd - grads["means2d"][i, k]) < 2e-3
        op, om = opacity.copy(), opacity.copy()
        op[i] += eps
        om[i] -= eps
        fd = (loss(o=op) - loss(o=om)) / (2 * eps)
        assert abs(fd - grads["opacity"][i]) < 5e-3
        for k in range(3):
            cp, cm = cov2d.copy(), cov2d.copy()
            cp[i, k] += eps
            cm[i, k] -= eps
            fd = (loss(c=cp) - loss(c=cm)) / (2 * eps)
            assert abs(fd - d_cov[i, k]) < 5e-3


def test_end_to_end_torch_gradcheck_tiny():
    R, t = look_at_opencv(np.array([0.0, 0.0, -3.0]), np.zeros(3), up=np.array([0.0, 1.0, 0.0]))
    cam = Camera(width=10, height=10, fx=10.0, fy=10.0, cx=5.0, cy=5.0, R=R, t=t).to_torch()
    means = torch.tensor([[0.0, 0.0, 0.0], [0.25, 0.05, 0.1]], dtype=torch.float64, requires_grad=True)
    scales = torch.tensor([[0.18, 0.14, 0.12], [0.12, 0.16, 0.11]], dtype=torch.float64, requires_grad=True)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.1]], dtype=torch.float64, requires_grad=True)
    opac = torch.tensor([0.65, 0.55], dtype=torch.float64, requires_grad=True)
    sh = torch.zeros(2, 16, 3, dtype=torch.float64)
    sh[:, 0, :] = rgb_to_sh0(torch.tensor([[0.8, 0.2, 0.1], [0.1, 0.7, 0.3]], dtype=torch.float64))
    sh.requires_grad_(True)

    img, _ = render_cpu(means, scales, quats, opac, sh, cam, sh_degree=0)
    loss = img.mean()
    loss.backward()

    def f_means(m):
        im, _ = render_cpu(m, scales.detach(), quats.detach(), opac.detach(), sh.detach(), cam, 0)
        return im.mean()

    eps = 1e-3
    mp = means.detach().clone()
    mm = means.detach().clone()
    mp[0, 0] += eps
    mm[0, 0] -= eps
    fd = (f_means(mp) - f_means(mm)) / (2 * eps)
    assert abs(float(fd) - float(means.grad[0, 0])) < 2e-3


def test_cpu_rasterizer_gradcheck_float64():
    """torch.autograd.gradcheck of the CPU tile rasterizer in float64."""
    dtype = torch.float64
    means2d = torch.tensor([[3.2, 4.1], [5.0, 3.7]], dtype=dtype, requires_grad=True)
    cov2d = torch.tensor([[1.6, 0.15, 1.4], [1.3, -0.12, 1.7]], dtype=dtype, requires_grad=True)
    opacity = torch.tensor([0.62, 0.55], dtype=dtype, requires_grad=True)
    rgb = torch.tensor([[0.8, 0.2, 0.15], [0.1, 0.7, 0.35]], dtype=dtype, requires_grad=True)
    depths = torch.tensor([1.0, 2.0], dtype=dtype)
    radii = torch.tensor([6.0, 6.0], dtype=dtype)
    visible = torch.tensor([True, True])
    bg = torch.zeros(3, dtype=dtype)
    width = height = 8

    def fn(m, c, o, col):
        return CpuRasterizeFullFn.apply(
            m, c, o, col, depths, radii, visible, width, height, bg
        )

    assert torch.autograd.gradcheck(
        fn, (means2d, cov2d, opacity, rgb), eps=1e-6, atol=1e-4, rtol=1e-3
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_extension_loads_when_gpu_present():
    try:
        from gaussian_splatting.rasterizer_cuda import _load_ext

        ext = _load_ext()
    except Exception as exc:
        pytest.fail(f"CUDA is available but the rasterizer extension failed to load: {exc}")
    assert hasattr(ext, "rasterize_forward")
    assert hasattr(ext, "rasterize_backward")
