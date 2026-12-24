"""Offline image and orbit-video renderer."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from gaussian_splatting.camera import Camera
from gaussian_splatting.model import GaussianModel
from gaussian_splatting.procedural import make_orbit_cameras
from gaussian_splatting.render_api import render
from gaussian_splatting.trainer import save_image


def load_model_from_ply(path: str | Path, device: str = "cpu") -> GaussianModel:
    model = GaussianModel(sh_degree=3).to(device)
    model.load_ply(str(path))
    return model


def render_views(
    model: GaussianModel,
    cameras: list[Camera],
    out_dir: str | Path,
    bg: float = 0.0,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = model.means.device
    bg_t = torch.full((3,), bg, device=device)
    with torch.no_grad():
        for i, cam in enumerate(cameras):
            img = render(model, cam.to_torch(device), bg=bg_t).image.clamp(0, 1)
            save_image(out_dir / f"frame_{i:04d}.png", img)


def render_orbit_video(
    model: GaussianModel,
    out_path: str | Path,
    width: int = 256,
    height: int = 256,
    n_frames: int = 60,
    fps: int = 24,
    bg: float = 0.0,
) -> None:
    cams = make_orbit_cameras(n_frames, width, height)
    device = model.means.device
    bg_t = torch.full((3,), bg, device=device)
    frames = []
    with torch.no_grad():
        for cam in cams:
            img = render(model, cam.to_torch(device), bg=bg_t).image.clamp(0, 1)
            arr = (img.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            frames.append(arr)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, frames, fps=fps)
