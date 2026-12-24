"""COLMAP sparse reconstruction loader (text and binary)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from PIL import Image

from gaussian_splatting.camera import Camera, qvec_to_rotmat


CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
}


def load_colmap_scene(
    root: str | Path,
    images_dir: str = "images",
    sparse_dir: str = "sparse/0",
) -> tuple[list[Camera], np.ndarray, np.ndarray]:
    root = Path(root)
    sparse = root / sparse_dir
    if (sparse / "cameras.bin").exists():
        cameras_intr = _read_cameras_bin(sparse / "cameras.bin")
        images_meta = _read_images_bin(sparse / "images.bin")
        xyz, rgb = _read_points3d_bin(sparse / "points3D.bin")
    elif (sparse / "cameras.txt").exists():
        cameras_intr = _read_cameras_txt(sparse / "cameras.txt")
        images_meta = _read_images_txt(sparse / "images.txt")
        xyz, rgb = _read_points3d_txt(sparse / "points3D.txt")
    else:
        raise FileNotFoundError(f"No COLMAP model found under {sparse}")

    image_root = root / images_dir
    cams: list[Camera] = []
    for meta in images_meta:
        cam_model = cameras_intr[meta["camera_id"]]
        path = image_root / meta["name"]
        image = None
        if path.exists():
            image = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
        cams.append(
            Camera(
                width=cam_model["width"],
                height=cam_model["height"],
                fx=cam_model["fx"],
                fy=cam_model["fy"],
                cx=cam_model["cx"],
                cy=cam_model["cy"],
                R=meta["R"],
                t=meta["t"],
                image=image,
                image_path=str(path),
                name=meta["name"],
            )
        )
    cams.sort(key=lambda c: c.name)
    return cams, xyz, rgb


def _read_cameras_txt(path: Path) -> dict[int, dict]:
    cams = {}
    with path.open() as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            model = parts[1]
            width, height = int(parts[2]), int(parts[3])
            params = list(map(float, parts[4:]))
            cams[cam_id] = _intrinsics_from_model(model, width, height, params)
    return cams


def _read_images_txt(path: Path) -> list[dict]:
    images = []
    with path.open() as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith("#")]
    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        qvec = np.array(list(map(float, parts[1:5])), dtype=np.float64)
        tvec = np.array(list(map(float, parts[5:8])), dtype=np.float64)
        images.append(
            {
                "camera_id": int(parts[8]),
                "name": parts[9],
                "R": qvec_to_rotmat(qvec),
                "t": tvec,
            }
        )
    return images


def _read_points3d_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xyz, rgb = [], []
    with path.open() as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            xyz.append(list(map(float, parts[1:4])))
            rgb.append(list(map(int, parts[4:7])))
    if not xyz:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    return np.asarray(xyz, np.float32), np.asarray(rgb, np.float32) / 255.0


def _read_cameras_bin(path: Path) -> dict[int, dict]:
    cams = {}
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cam_id, model_id, width, height = struct.unpack("<IiQQ", f.read(24))
            name, nparams = CAMERA_MODELS.get(model_id, ("PINHOLE", 4))
            params = struct.unpack("<" + "d" * nparams, f.read(8 * nparams))
            cams[cam_id] = _intrinsics_from_model(name, int(width), int(height), params)
    return cams


def _read_images_bin(path: Path) -> list[dict]:
    images = []
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            image_id = struct.unpack("<I", f.read(4))[0]
            qvec = np.array(struct.unpack("<dddd", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<ddd", f.read(24)), dtype=np.float64)
            camera_id = struct.unpack("<I", f.read(4))[0]
            name_bytes = bytearray()
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name_bytes.extend(c)
            npts = struct.unpack("<Q", f.read(8))[0]
            f.read(npts * 24)  # x, y, point3D_id
            images.append(
                {
                    "id": image_id,
                    "camera_id": camera_id,
                    "name": name_bytes.decode("utf-8"),
                    "R": qvec_to_rotmat(qvec),
                    "t": tvec,
                }
            )
    return images


def _read_points3d_bin(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xyz, rgb = [], []
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(8)  # point id
            xyz.append(struct.unpack("<ddd", f.read(24)))
            rgb.append(struct.unpack("<BBB", f.read(3)))
            f.read(8)  # error
            track_len = struct.unpack("<Q", f.read(8))[0]
            f.read(track_len * 8)
    if not xyz:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    return np.asarray(xyz, np.float32), np.asarray(rgb, np.float32) / 255.0


def _intrinsics_from_model(model: str, width: int, height: int, params) -> dict:
    params = list(params)
    if model == "SIMPLE_PINHOLE":
        fx = fy = params[0]
        cx, cy = params[1], params[2]
    elif model == "PINHOLE":
        fx, fy, cx, cy = params[:4]
    elif model in ("SIMPLE_RADIAL", "RADIAL"):
        fx = fy = params[0]
        cx, cy = params[1], params[2]
    elif model == "OPENCV":
        fx, fy, cx, cy = params[:4]
    else:
        raise ValueError(f"Unsupported COLMAP camera model: {model}")
    return {"width": width, "height": height, "fx": fx, "fy": fy, "cx": cx, "cy": cy}
