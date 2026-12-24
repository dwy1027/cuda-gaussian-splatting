import torch

from gaussian_splatting.math3d import quat_to_rotmat, scale_rotation_to_covariance
from gaussian_splatting.sh import eval_sh, rgb_to_sh0, sh_to_rgb


def test_identity_quaternion():
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    r = quat_to_rotmat(q)[0]
    assert torch.allclose(r, torch.eye(3), atol=1e-6)


def test_covariance_axis_aligned():
    scale = torch.tensor([[1.0, 2.0, 3.0]])
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    cov = scale_rotation_to_covariance(scale, quat)[0]
    expected = torch.diag(torch.tensor([1.0, 4.0, 9.0]))
    assert torch.allclose(cov, expected, atol=1e-6)


def test_sh_degree0_recovers_rgb():
    rgb = torch.tensor([[0.2, 0.4, 0.7]])
    sh = torch.zeros(1, 16, 3)
    sh[:, 0, :] = rgb_to_sh0(rgb)
    dirs = torch.tensor([[0.0, 1.0, 0.0]])
    out = sh_to_rgb(0, sh, dirs)
    assert torch.allclose(out, rgb, atol=1e-5)


def test_sh_degree_increases_coeff_usage():
    sh = torch.randn(2, 16, 3)
    dirs = torch.nn.functional.normalize(torch.randn(2, 3), dim=-1)
    c0 = eval_sh(0, sh, dirs)
    c3 = eval_sh(3, sh, dirs)
    assert c0.shape == (2, 3)
    assert not torch.allclose(c0, c3)
