#!/usr/bin/env python3
"""Measure render FPS for a trained PLY at a chosen resolution."""

from __future__ import annotations

import argparse
import json
import time

import torch

from gaussian_splatting.camera import resize_camera
from gaussian_splatting.dataset_nerf import load_nerf_synthetic
from gaussian_splatting.offline_render import load_model_from_ply
from gaussian_splatting.procedural import make_orbit_cameras
from gaussian_splatting.render_api import render


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ply", required=True)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--nerf-data", default="")
    p.add_argument("--bg", type=float, default=0.0)
    args = p.parse_args()

    model = load_model_from_ply(args.ply, device=args.device)
    device = model.means.device
    if args.nerf_data:
        cams = load_nerf_synthetic(args.nerf_data, "test", white_background=True)
        cams = [resize_camera(c, args.width, args.height) for c in cams[: args.frames]]
        bg = 1.0
    else:
        cams = make_orbit_cameras(args.frames, args.width, args.height)
        bg = args.bg
    bg_t = torch.full((3,), bg, device=device)

    with torch.no_grad():
        for cam in cams[: args.warmup]:
            render(model, cam.to_torch(device), bg=bg_t)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for cam in cams:
            render(model, cam.to_torch(device), bg=bg_t)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    out = {
        "width": args.width,
        "height": args.height,
        "frames": len(cams),
        "seconds": elapsed,
        "fps": len(cams) / elapsed if elapsed > 0 else 0.0,
        "n_gaussians": model.num_points,
        "device": str(device),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
