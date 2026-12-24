"""Procedural multi-view scenes with an independent sphere ray tracer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gaussian_splatting.camera import Camera, look_at_opencv


@dataclass
class Sphere:
    center: np.ndarray
    radius: float
    color: np.ndarray


def default_spheres() -> list[Sphere]:
    return [
        Sphere(np.array([0.0, 0.0, 0.0]), 0.45, np.array([0.85, 0.25, 0.20])),
        Sphere(np.array([0.55, 0.15, 0.10]), 0.22, np.array([0.20, 0.55, 0.90])),
        Sphere(np.array([-0.40, 0.25, -0.15]), 0.18, np.array([0.25, 0.80, 0.35])),
        Sphere(np.array([0.05, -0.40, 0.20]), 0.16, np.array([0.95, 0.80, 0.20])),
    ]


def render_spheres(
    spheres: list[Sphere],
    camera: Camera,
    bg: np.ndarray | None = None,
) -> np.ndarray:
    """Lambertian sphere ray tracer used as independent ground truth."""
    if bg is None:
        bg = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    h, w = camera.height, camera.width
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    dirs_cam = np.stack(
        (
            (xs + 0.5 - camera.cx) / camera.fx,
            (ys + 0.5 - camera.cy) / camera.fy,
            np.ones_like(xs, dtype=np.float64),
        ),
        axis=-1,
    )
    dirs_cam = dirs_cam / np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
    r_c2w = camera.R.T
    dirs = dirs_cam @ r_c2w.T
    origin = camera.camera_center()

    image = np.broadcast_to(bg, (h, w, 3)).copy()
    best_t = np.full((h, w), np.inf, dtype=np.float64)
    light = np.array([0.4, 0.7, -0.5], dtype=np.float64)
    light = light / np.linalg.norm(light)

    for sph in spheres:
        oc = origin - sph.center
        b = 2.0 * np.sum(dirs * oc, axis=-1)
        c = np.sum(oc * oc, axis=-1) - sph.radius * sph.radius
        disc = b * b - 4.0 * c
        hit = disc > 0
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        t = (-b - sqrt_disc) * 0.5
        use = hit & (t > 1e-4) & (t < best_t)
        if not np.any(use):
            continue
        best_t[use] = t[use]
        pts = origin + dirs * t[..., None]
        nrm = (pts - sph.center) / sph.radius
        ndotl = np.clip(np.sum(nrm * light, axis=-1), 0.0, 1.0)
        shade = 0.25 + 0.75 * ndotl
        color = sph.color[None, None, :] * shade[..., None]
        image[use] = color[use]
    return image.astype(np.float32)


def make_orbit_cameras(
    n: int,
    width: int,
    height: int,
    radius: float = 2.4,
    elevation_deg: float = 25.0,
    fx: float | None = None,
) -> list[Camera]:
    if fx is None:
        fx = 0.9 * width
    fy = fx
    cams = []
    elev = np.deg2rad(elevation_deg)
    for i in range(n):
        az = 2.0 * np.pi * i / n
        eye = np.array(
            [
                radius * np.cos(elev) * np.cos(az),
                radius * np.sin(elev),
                radius * np.cos(elev) * np.sin(az),
            ],
            dtype=np.float64,
        )
        R, t = look_at_opencv(eye, np.zeros(3), up=np.array([0.0, 1.0, 0.0]))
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
                name=f"orbit_{i:03d}",
            )
        )
    return cams


def build_procedural_scene(
    width: int = 48,
    height: int = 48,
    n_train: int = 12,
    n_test: int = 4,
) -> tuple[list[Camera], list[Camera], np.ndarray, np.ndarray]:
    spheres = default_spheres()
    train_cams = make_orbit_cameras(n_train, width, height, elevation_deg=20.0)
    test_cams = make_orbit_cameras(n_test, width, height, elevation_deg=35.0)
    # Offset test azimuths so they are not a subset of train views.
    for i, cam in enumerate(test_cams):
        az = 2.0 * np.pi * (i + 0.5) / n_test
        elev = np.deg2rad(35.0)
        radius = 2.4
        eye = np.array(
            [
                radius * np.cos(elev) * np.cos(az),
                radius * np.sin(elev),
                radius * np.cos(elev) * np.sin(az),
            ]
        )
        cam.R, cam.t = look_at_opencv(eye, np.zeros(3), up=np.array([0.0, 1.0, 0.0]))

    for cam in train_cams + test_cams:
        cam.image = render_spheres(spheres, cam)

    rng = np.random.default_rng(0)
    # Initialize points near the sphere surfaces plus a few interior samples.
    pts = []
    cols = []
    for sph in spheres:
        n = 40
        dirs = rng.normal(size=(n, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        pts.append(sph.center + dirs * sph.radius * rng.uniform(0.2, 1.0, size=(n, 1)))
        cols.append(np.broadcast_to(sph.color, (n, 3)))
    xyz = np.concatenate(pts, axis=0).astype(np.float32)
    rgb = np.concatenate(cols, axis=0).astype(np.float32)
    return train_cams, test_cams, xyz, rgb
