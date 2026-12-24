"""Training loop for 3D Gaussian Splatting."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from gaussian_splatting.camera import Camera, resize_camera
from gaussian_splatting.densify import (
    accumulate_densify_stats,
    densify_and_prune,
    make_optimizer,
    prune_only,
    reset_opacity,
    update_means_lr,
)
from gaussian_splatting.loss import photometric_loss
from gaussian_splatting.metrics import psnr, ssim
from gaussian_splatting.model import GaussianModel
from gaussian_splatting.render_api import render


@dataclass
class TrainConfig:
    iterations: int = 400
    sh_degree: int = 3
    sh_degree_interval: int = 100
    densify_from: int = 80
    densify_until: int = 280
    densify_interval: int = 40
    opacity_reset_interval: int = 0
    lambda_dssim: float = 0.2
    scene_extent: float = 1.5
    means_lr_init: float = 1.6e-3
    means_lr_final: float = 1.6e-5
    log_interval: int = 20
    seed: int = 0
    white_background: bool = False
    device: str = "cpu"


def _to_chw(image: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(image)).to(device=device, dtype=torch.float32)
    return t.permute(2, 0, 1).contiguous()


def evaluate_views(
    model: GaussianModel,
    cameras: list[Camera],
    device: torch.device,
    bg: torch.Tensor,
) -> dict[str, float]:
    psnrs, ssims = [], []
    model_device = model.means.device
    with torch.no_grad():
        for cam in cameras:
            gt = _to_chw(cam.image, device)
            out = render(model, cam.to_torch(device), bg=bg)
            pred = out.image.clamp(0.0, 1.0)
            psnrs.append(psnr(pred, gt))
            ssims.append(ssim(pred, gt))
    return {
        "psnr": float(np.mean(psnrs)) if psnrs else 0.0,
        "ssim": float(np.mean(ssims)) if ssims else 0.0,
        "n_views": len(cameras),
        "n_gaussians": model.num_points,
        "device": str(model_device),
    }


def save_image(path: Path, image_chw: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = image_chw.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8)).save(path)


def train_scene(
    train_cams: list[Camera],
    test_cams: list[Camera],
    points: np.ndarray,
    colors: np.ndarray,
    out_dir: str | Path,
    cfg: TrainConfig | None = None,
) -> dict:
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bg_val = 1.0 if cfg.white_background else 0.0
    bg = torch.full((3,), bg_val, device=device)

    model = GaussianModel(sh_degree=cfg.sh_degree).to(device)
    model.init_from_points(points, colors, spatial_scale=cfg.scene_extent)
    optimizer = make_optimizer(
        model,
        {
            "means": cfg.means_lr_init,
            "scales": 5e-3,
            "quats": 1e-3,
            "opacity": 5e-2,
            "sh": 2.5e-3,
        },
    )

    history = []
    t0 = time.perf_counter()
    pbar = tqdm(range(1, cfg.iterations + 1), desc="train")
    for it in pbar:
        update_means_lr(
            optimizer, it, cfg.iterations, cfg.means_lr_init, cfg.means_lr_final
        )
        if it % cfg.sh_degree_interval == 0:
            model.oneup_sh_degree()

        cam = train_cams[(it - 1) % len(train_cams)]
        gt = _to_chw(cam.image, device)
        out = render(model, cam.to_torch(device), bg=bg)
        if out.means2d.requires_grad:
            out.means2d.retain_grad()
        pred = out.image
        loss, stats = photometric_loss(pred, gt, lambda_dssim=cfg.lambda_dssim)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        with torch.no_grad():
            if out.means2d.grad is not None:
                accumulate_densify_stats(model, out.means2d, out.visibility)
            optimizer.step()
            model.quats.data = model.quats.data / model.quats.data.norm(
                dim=-1, keepdim=True
            ).clamp_min(1e-8)

        if (
            cfg.densify_from <= it <= cfg.densify_until
            and it % cfg.densify_interval == 0
        ):
            optimizer = densify_and_prune(
                model, optimizer, scene_extent=cfg.scene_extent
            )
        if cfg.opacity_reset_interval > 0 and it % cfg.opacity_reset_interval == 0:
            reset_opacity(model, optimizer)
            optimizer = prune_only(model, optimizer)

        if it % cfg.log_interval == 0 or it == 1 or it == cfg.iterations:
            train_psnr = psnr(pred.detach().clamp(0, 1), gt)
            row = {
                "iter": it,
                "loss": float(loss.detach()),
                "train_psnr": train_psnr,
                "n_gaussians": model.num_points,
                "sh_degree": model.active_sh_degree,
                **stats,
            }
            history.append(row)
            pbar.set_postfix(loss=f"{row['loss']:.4f}", psnr=f"{train_psnr:.2f}", n=model.num_points)

    train_time = time.perf_counter() - t0

    # Timed evaluation renders.
    t1 = time.perf_counter()
    train_metrics = evaluate_views(model, train_cams, device, bg)
    test_metrics = evaluate_views(model, test_cams, device, bg) if test_cams else {}
    eval_time = time.perf_counter() - t1
    n_eval = len(train_cams) + len(test_cams)
    fps = n_eval / eval_time if eval_time > 0 else 0.0

    # Save renders.
    vis_dir = out_dir / "renders"
    vis_dir.mkdir(exist_ok=True)
    with torch.no_grad():
        for i, cam in enumerate(test_cams or train_cams[:4]):
            pred = render(model, cam.to_torch(device), bg=bg).image.clamp(0, 1)
            save_image(vis_dir / f"view_{i:02d}_pred.png", pred)
            if cam.image is not None:
                save_image(vis_dir / f"view_{i:02d}_gt.png", _to_chw(cam.image, device))
        # Train preview
        cam0 = train_cams[0]
        pred0 = render(model, cam0.to_torch(device), bg=bg).image.clamp(0, 1)
        save_image(vis_dir / "train0_pred.png", pred0)
        save_image(vis_dir / "train0_gt.png", _to_chw(cam0.image, device))

    model.save_ply(str(out_dir / "gaussians.ply"))

    result = {
        "config": asdict(cfg),
        "train_time_sec": train_time,
        "eval_time_sec": eval_time,
        "eval_fps": fps,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "n_gaussians": model.num_points,
        "resolution": [train_cams[0].width, train_cams[0].height],
        "n_train": len(train_cams),
        "n_test": len(test_cams),
    }
    with (out_dir / "metrics.json").open("w") as f:
        json.dump(result, f, indent=2)
    return result
