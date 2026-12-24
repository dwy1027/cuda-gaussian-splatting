#!/usr/bin/env python3
"""Train a 3D Gaussian Splatting scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gaussian_splatting.camera import resize_camera
from gaussian_splatting.dataset_colmap import load_colmap_scene
from gaussian_splatting.dataset_nerf import load_nerf_synthetic, random_points_in_nerf_bbox
from gaussian_splatting.procedural import build_procedural_scene
from gaussian_splatting.trainer import TrainConfig, train_scene


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["procedural", "nerf", "colmap"], default="procedural")
    p.add_argument("--data", type=str, default="")
    p.add_argument("--out", type=str, default="results/run")
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--height", type=int, default=48)
    p.add_argument("--iterations", type=int, default=400)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--white-background", action="store_true")
    p.add_argument("--n-train", type=int, default=12)
    p.add_argument("--n-test", type=int, default=4)
    p.add_argument("--opacity-reset-interval", type=int, default=0)
    p.add_argument("--max-side", type=int, default=0, help="For COLMAP scenes, resize so the long side equals this value.")
    args = p.parse_args()

    if args.source == "procedural":
        train_cams, test_cams, xyz, rgb = build_procedural_scene(
            args.width, args.height, args.n_train, args.n_test
        )
        extent = 1.5
        white = False
    elif args.source == "nerf":
        train_cams = load_nerf_synthetic(args.data, "train", white_background=True)
        test_cams = load_nerf_synthetic(args.data, "test", white_background=True)
        if args.width > 0 and args.height > 0:
            train_cams = [resize_camera(c, args.width, args.height) for c in train_cams]
            test_cams = [resize_camera(c, args.width, args.height) for c in test_cams]
        xyz, rgb = random_points_in_nerf_bbox(2000)
        extent = 1.3
        white = True
    else:
        cams, xyz, rgb = load_colmap_scene(args.data)
        # Hold out every 8th view.
        train_cams = [c for i, c in enumerate(cams) if i % 8 != 0]
        test_cams = [c for i, c in enumerate(cams) if i % 8 == 0]
        if args.max_side > 0:
            def _fit(cam):
                scale = args.max_side / max(cam.width, cam.height)
                w = max(1, int(round(cam.width * scale)))
                h = max(1, int(round(cam.height * scale)))
                return resize_camera(cam, w, h)
            train_cams = [_fit(c) for c in train_cams]
            test_cams = [_fit(c) for c in test_cams]
        elif args.width > 0 and args.height > 0:
            train_cams = [resize_camera(c, args.width, args.height) for c in train_cams]
            test_cams = [resize_camera(c, args.width, args.height) for c in test_cams]
        extent = float(((xyz.max(0) - xyz.min(0)) ** 2).sum() ** 0.5) * 0.5
        white = args.white_background

    cfg = TrainConfig(
        iterations=args.iterations,
        device=args.device,
        white_background=white or args.white_background,
        scene_extent=extent,
        opacity_reset_interval=(
            args.opacity_reset_interval
            if args.opacity_reset_interval > 0
            else (3000 if args.iterations >= 3000 else 0)
        ),
        densify_from=500 if args.iterations >= 3000 else 80,
        densify_until=min(15000, max(80, args.iterations - 20)) if args.iterations >= 3000 else min(280, args.iterations - 20),
        densify_interval=100 if args.iterations >= 3000 else 40,
        sh_degree_interval=1000 if args.iterations >= 3000 else 100,
    )
    result = train_scene(train_cams, test_cams, xyz, rgb, args.out, cfg)
    print(json.dumps({k: result[k] for k in result if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
