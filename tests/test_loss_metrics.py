import torch

from gaussian_splatting.loss import photometric_loss, ssim
from gaussian_splatting.metrics import psnr


def test_psnr_identical():
    x = torch.rand(3, 8, 8)
    assert psnr(x, x) > 80.0


def test_ssim_identical():
    x = torch.rand(3, 16, 16)
    assert float(ssim(x, x)) > 0.99


def test_photometric_loss_decreases_when_closer():
    target = torch.zeros(3, 8, 8)
    far = torch.ones(3, 8, 8)
    near = torch.full((3, 8, 8), 0.1)
    l_far, _ = photometric_loss(far, target)
    l_near, _ = photometric_loss(near, target)
    assert float(l_near) < float(l_far)
