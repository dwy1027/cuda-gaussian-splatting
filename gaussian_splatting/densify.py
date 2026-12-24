"""Adaptive density control: clone, split, prune, opacity reset."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from gaussian_splatting.math3d import inverse_sigmoid
from gaussian_splatting.model import GaussianModel


def accumulate_densify_stats(model: GaussianModel, means2d: Tensor, visibility: Tensor) -> None:
    if model.xyz_grad_accum is None or means2d.grad is None:
        return
    vis = visibility.detach()
    grad = means2d.grad.detach()
    norms = grad.norm(dim=-1, keepdim=True)
    model.xyz_grad_accum[vis] += norms[vis]
    model.denom[vis] += 1


def densify_and_prune(
    model: GaussianModel,
    optimizer: torch.optim.Optimizer,
    scene_extent: float,
    grad_threshold: float = 0.0002,
    min_opacity: float = 0.005,
    percent_dense: float = 0.01,
    max_screen_size: float | None = None,
) -> torch.optim.Optimizer:
    grads = model.xyz_grad_accum / model.denom.clamp_min(1.0)
    grads = torch.nan_to_num(grads.squeeze(-1), nan=0.0)
    scales = model.activated_scale()
    max_scale = scales.max(dim=-1).values

    clone_mask = (grads >= grad_threshold) & (max_scale <= percent_dense * scene_extent)
    split_mask = (grads >= grad_threshold) & (max_scale > percent_dense * scene_extent)

    new_means = []
    new_scales = []
    new_quats = []
    new_opacity = []
    new_sh = []

    if clone_mask.any():
        new_means.append(model.means[clone_mask])
        new_scales.append(model.scales_raw[clone_mask])
        new_quats.append(model.quats[clone_mask])
        new_opacity.append(model.opacity_raw[clone_mask])
        new_sh.append(model.sh[clone_mask])

    if split_mask.any():
        n_split = int(split_mask.sum().item())
        stds = scales[split_mask].repeat(2, 1)
        samples = torch.randn_like(stds) * stds
        # Two children offset along a random direction in the local frame.
        from gaussian_splatting.math3d import quat_to_rotmat

        rots = quat_to_rotmat(model.quats[split_mask]).repeat(2, 1, 1)
        offsets = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1)
        new_means.append(model.means[split_mask].repeat(2, 1) + offsets)
        new_scales.append(torch.log(scales[split_mask].repeat(2, 1) / 1.6))
        new_quats.append(model.quats[split_mask].repeat(2, 1))
        new_opacity.append(model.opacity_raw[split_mask].repeat(2, 1))
        new_sh.append(model.sh[split_mask].repeat(2, 1, 1))

    prune_mask = model.activated_opacity() < min_opacity
    if max_screen_size is not None and model.max_radii2d is not None:
        prune_mask = prune_mask | (model.max_radii2d > max_screen_size)
    prune_mask = prune_mask | (max_scale > 0.1 * scene_extent)
    # Parents that were split are removed.
    prune_mask = prune_mask | split_mask

    keep = ~prune_mask
    means = model.means[keep]
    scales_raw = model.scales_raw[keep]
    quats = model.quats[keep]
    opacity_raw = model.opacity_raw[keep]
    sh = model.sh[keep]

    if new_means:
        means = torch.cat([means, *new_means], dim=0)
        scales_raw = torch.cat([scales_raw, *new_scales], dim=0)
        quats = torch.cat([quats, *new_quats], dim=0)
        opacity_raw = torch.cat([opacity_raw, *new_opacity], dim=0)
        sh = torch.cat([sh, *new_sh], dim=0)

    device = model.means.device
    model.means = nn.Parameter(means.detach().to(device))
    model.scales_raw = nn.Parameter(scales_raw.detach().to(device))
    model.quats = nn.Parameter(quats.detach().to(device))
    model.opacity_raw = nn.Parameter(opacity_raw.detach().to(device))
    model.sh = nn.Parameter(sh.detach().to(device))
    n = model.num_points
    model.max_radii2d = torch.zeros(n, device=device)
    model.xyz_grad_accum = torch.zeros(n, 1, device=device)
    model.denom = torch.zeros(n, 1, device=device)
    return rebuild_optimizer(model, optimizer)


def prune_only(
    model: GaussianModel,
    optimizer: torch.optim.Optimizer,
    min_opacity: float = 0.005,
) -> torch.optim.Optimizer:
    keep = model.activated_opacity() >= min_opacity
    if bool(keep.all()):
        return optimizer
    device = model.means.device
    model.means = nn.Parameter(model.means[keep].detach())
    model.scales_raw = nn.Parameter(model.scales_raw[keep].detach())
    model.quats = nn.Parameter(model.quats[keep].detach())
    model.opacity_raw = nn.Parameter(model.opacity_raw[keep].detach())
    model.sh = nn.Parameter(model.sh[keep].detach())
    n = model.num_points
    model.max_radii2d = torch.zeros(n, device=device)
    model.xyz_grad_accum = torch.zeros(n, 1, device=device)
    model.denom = torch.zeros(n, 1, device=device)
    return rebuild_optimizer(model, optimizer)


def reset_opacity(model: GaussianModel, optimizer: torch.optim.Optimizer, value: float = 0.01) -> None:
    with torch.no_grad():
        new_raw = inverse_sigmoid(torch.full_like(model.opacity_raw, value))
        model.opacity_raw.copy_(new_raw)
    # Clear Adam moments for opacity.
    for group in optimizer.param_groups:
        if group.get("name") == "opacity":
            for p in group["params"]:
                state = optimizer.state.get(p)
                if state:
                    state["exp_avg"].zero_()
                    state["exp_avg_sq"].zero_()


def rebuild_optimizer(model: GaussianModel, old: torch.optim.Optimizer) -> torch.optim.Optimizer:
    lrs = {g["name"]: g["lr"] for g in old.param_groups}
    return make_optimizer(model, lrs)


def make_optimizer(model: GaussianModel, lrs: dict[str, float] | None = None) -> torch.optim.Adam:
    defaults = {
        "means": 1.6e-4,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacity": 5e-2,
        "sh": 2.5e-3,
    }
    if lrs:
        defaults.update(lrs)
    groups = [
        {"params": [model.means], "lr": defaults["means"], "name": "means"},
        {"params": [model.scales_raw], "lr": defaults["scales"], "name": "scales"},
        {"params": [model.quats], "lr": defaults["quats"], "name": "quats"},
        {"params": [model.opacity_raw], "lr": defaults["opacity"], "name": "opacity"},
        {"params": [model.sh], "lr": defaults["sh"], "name": "sh"},
    ]
    return torch.optim.Adam(groups, lr=0.0, eps=1e-15)


def update_means_lr(optimizer: torch.optim.Optimizer, iteration: int, max_steps: int, init_lr: float, final_lr: float) -> None:
    t = min(1.0, iteration / max(1, max_steps))
    # Exponential decay in log space, matching the 3DGS schedule shape.
    lr = init_lr * (final_lr / init_lr) ** t
    for group in optimizer.param_groups:
        if group.get("name") == "means":
            group["lr"] = lr
