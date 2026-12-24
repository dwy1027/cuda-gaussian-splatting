"""Pinhole cameras and dataset conventions (COLMAP / NeRF-synthetic)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


# NeRF / Blender cameras look down -Z with +Y up (OpenGL).
# COLMAP / OpenCV cameras look down +Z with +Y down.
OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


@dataclass
class Camera:
    """Pinhole camera with OpenCV convention: +X right, +Y down, +Z forward."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    # World-to-camera rotation and translation: X_cam = R @ X_world + t
    R: np.ndarray  # (3, 3)
    t: np.ndarray  # (3,)
    image: np.ndarray | None = None  # (H, W, 3) float32 in [0, 1]
    image_path: str | None = None
    name: str = ""

    def world_view_transform(self) -> np.ndarray:
        """4x4 world-to-camera matrix."""
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = self.R
        w2c[:3, 3] = self.t
        return w2c

    def camera_center(self) -> np.ndarray:
        return -self.R.T @ self.t

    def to_torch(self, device: torch.device | str = "cpu") -> "TorchCamera":
        w2c = torch.tensor(self.world_view_transform(), dtype=torch.float32, device=device)
        return TorchCamera(
            width=self.width,
            height=self.height,
            fx=float(self.fx),
            fy=float(self.fy),
            cx=float(self.cx),
            cy=float(self.cy),
            w2c=w2c,
            campos=torch.tensor(self.camera_center(), dtype=torch.float32, device=device),
        )


@dataclass
class TorchCamera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    w2c: Tensor  # (4, 4)
    campos: Tensor  # (3,)


def fov2focal(fov_rad: float, pixels: int) -> float:
    return pixels / (2.0 * np.tan(fov_rad * 0.5))


def focal2fov(focal: float, pixels: int) -> float:
    return 2.0 * np.arctan(pixels / (2.0 * focal))


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """COLMAP quaternion (w, x, y, z) to rotation matrix."""
    w, x, y, z = qvec.astype(np.float64)
    n = np.linalg.norm([w, x, y, z])
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def nerf_c2w_to_opencv_w2c(c2w_gl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a NeRF/Blender camera-to-world matrix to OpenCV R, t."""
    c2w_cv = c2w_gl @ OPENGL_TO_OPENCV
    w2c = np.linalg.inv(c2w_cv)
    return w2c[:3, :3].copy(), w2c[:3, 3].copy()


def look_at_opencv(
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build OpenCV world-to-camera R, t from a look-at pose."""
    if up is None:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    n = np.linalg.norm(right)
    if n < 1e-8:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(forward, up)
        n = np.linalg.norm(right)
    right = right / n
    down = np.cross(forward, right)
    # Camera axes in world: X=right, Y=down, Z=forward
    r_c2w = np.stack([right, down, forward], axis=1)
    r_w2c = r_c2w.T
    t = -r_w2c @ eye
    return r_w2c, t


def resize_camera(cam: Camera, width: int, height: int) -> Camera:
    sx = width / cam.width
    sy = height / cam.height
    image = None
    if cam.image is not None:
        from PIL import Image

        pil = Image.fromarray((np.clip(cam.image, 0, 1) * 255).astype(np.uint8))
        pil = pil.resize((width, height), Image.Resampling.LANCZOS)
        image = np.asarray(pil).astype(np.float32) / 255.0
    return Camera(
        width=width,
        height=height,
        fx=cam.fx * sx,
        fy=cam.fy * sy,
        cx=cam.cx * sx,
        cy=cam.cy * sy,
        R=cam.R.copy(),
        t=cam.t.copy(),
        image=image,
        image_path=cam.image_path,
        name=cam.name,
    )
