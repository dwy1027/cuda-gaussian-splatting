"""NeRF-synthetic (Blender) dataset loader."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from gaussian_splatting.camera import Camera, fov2focal, nerf_c2w_to_opencv_w2c


def load_nerf_synthetic(
    root: str | Path,
    split: str = "train",
    white_background: bool = True,
) -> list[Camera]:
    root = Path(root)
    meta_path = root / f"transforms_{split}.json"
    with meta_path.open() as f:
        meta = json.load(f)
    fovx = float(meta["camera_angle_x"])
    cams: list[Camera] = []
    for frame in meta["frames"]:
        rel = frame["file_path"]
        img_path = root / f"{rel}.png"
        if not img_path.exists():
            img_path = root / rel
        image = None
        width = height = None
        if img_path.exists():
            raw = np.asarray(Image.open(img_path).convert("RGBA")).astype(np.float32) / 255.0
            rgb, alpha = raw[..., :3], raw[..., 3:4]
            if white_background:
                image = rgb * alpha + (1.0 - alpha)
            else:
                image = rgb * alpha
            height, width = image.shape[:2]
        c2w = np.array(frame["transform_matrix"], dtype=np.float64)
        R, t = nerf_c2w_to_opencv_w2c(c2w)
        if width is None:
            width = height = 800
        fx = fov2focal(fovx, width)
        fy = fx
        cams.append(
            Camera(
                width=width,
                height=height,
                fx=fx,
                fy=fy,
                cx=width * 0.5,
                cy=height * 0.5,
                R=R,
                t=t,
                image=image,
                image_path=str(img_path),
                name=Path(rel).name,
            )
        )
    return cams


def random_points_in_nerf_bbox(n: int = 10000, bound: float = 1.3) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.random.uniform(-bound, bound, size=(n, 3)).astype(np.float32)
    rgb = np.random.uniform(0.0, 1.0, size=(n, 3)).astype(np.float32)
    return xyz, rgb
